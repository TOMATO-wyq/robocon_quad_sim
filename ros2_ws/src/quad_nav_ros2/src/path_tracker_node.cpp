#include "quad_nav_ros2/path_tracker_node.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace quad_nav_ros2 {

namespace {

// Pure integer nanosecond timestamp validation (never calls rclcpp::Time, which throws on negative sec).
// Rejects negative sec, nanosec >= 1e9, and unset zero timestamp (0, 0).
bool parse_valid_stamp_ns(const builtin_interfaces::msg::Time& stamp, int64_t& stamp_ns_out) noexcept {
    if (stamp.sec < 0 || stamp.nanosec >= 1000000000U) {
        return false;
    }
    if (stamp.sec == 0 && stamp.nanosec == 0U) {
        return false;
    }
    stamp_ns_out = static_cast<int64_t>(stamp.sec) * 1000000000LL + static_cast<int64_t>(stamp.nanosec);
    return true;
}

bool quat_to_yaw(double w, double x, double y, double z, double& yaw_out) noexcept {
    if (!std::isfinite(w) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return false;
    }
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    if (!std::isfinite(n) || n < 1e-6) {
        return false;
    }
    w /= n;
    x /= n;
    y /= n;
    z /= n;
    yaw_out = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    return std::isfinite(yaw_out);
}

}  // namespace

PathTrackerNode::PathTrackerNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("path_tracker_node", options) {
    const auto odom_topic = this->declare_parameter<std::string>("odom_topic", "/quad_nav/odom");
    const auto odom_status_topic = this->declare_parameter<std::string>("odom_status_topic", "/quad_nav/odom_status");
    const auto path_topic = this->declare_parameter<std::string>("path_topic", "/quad_nav/path");
    const auto cmd_topic = this->declare_parameter<std::string>("cmd_vel_topic", "/quad_nav/cmd_vel");

    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");
    if (odom_frame_id_.empty() || base_frame_id_.empty()) {
        throw std::invalid_argument("odom_frame_id and base_frame_id must not be empty");
    }

    control_rate_hz_ = this->declare_parameter<double>("control_rate_hz", 50.0);
    if (!std::isfinite(control_rate_hz_) || control_rate_hz_ <= 0.0 || control_rate_hz_ > 500.0) {
        throw std::invalid_argument("control_rate_hz must be finite in (0, 500]");
    }
    control_dt_s_ = 1.0 / control_rate_hz_;

    odom_timeout_sec_ = this->declare_parameter<double>("odom_timeout_sec", 0.15);
    if (!std::isfinite(odom_timeout_sec_) || odom_timeout_sec_ <= 0.0) {
        throw std::invalid_argument("odom_timeout_sec must be finite and > 0");
    }

    max_pos_var_m2_ = this->declare_parameter<double>("max_pos_var_m2", 1.0);
    if (!std::isfinite(max_pos_var_m2_) || max_pos_var_m2_ <= 0.0) {
        throw std::invalid_argument("max_pos_var_m2 must be finite and > 0");
    }

    quad_nav_core::PathTrackerConfig cfg{};
    cfg.cruise_speed_m_s = this->declare_parameter<double>("cruise_speed_m_s", cfg.cruise_speed_m_s);
    cfg.kp_xy = this->declare_parameter<double>("kp_xy", cfg.kp_xy);
    cfg.kd_xy = this->declare_parameter<double>("kd_xy", cfg.kd_xy);
    cfg.ki_xy = this->declare_parameter<double>("ki_xy", cfg.ki_xy);
    cfg.kp_yaw = this->declare_parameter<double>("kp_yaw", cfg.kp_yaw);
    cfg.kd_yaw = this->declare_parameter<double>("kd_yaw", cfg.kd_yaw);
    cfg.ki_yaw = this->declare_parameter<double>("ki_yaw", cfg.ki_yaw);
    cfg.max_vx_fwd_m_s = this->declare_parameter<double>("max_vx_fwd_m_s", cfg.max_vx_fwd_m_s);
    cfg.max_vx_bwd_m_s = this->declare_parameter<double>("max_vx_bwd_m_s", cfg.max_vx_bwd_m_s);
    cfg.max_vy_m_s = this->declare_parameter<double>("max_vy_m_s", cfg.max_vy_m_s);
    cfg.max_wz_rad_s = this->declare_parameter<double>("max_wz_rad_s", cfg.max_wz_rad_s);
    cfg.goal_pos_tol_m = this->declare_parameter<double>("goal_pos_tol_m", cfg.goal_pos_tol_m);
    cfg.goal_yaw_tol_rad = this->declare_parameter<double>("goal_yaw_tol_rad", cfg.goal_yaw_tol_rad);
    // High-speed fast-gait brief-flight debounce (default 0 = disabled, preserving Stage 3
    // immediate zero-support stop contract; set 1..2 only for explicit high-speed cruise).
    cfg.brief_flight_max_ticks = static_cast<int32_t>(
        this->declare_parameter<int64_t>("brief_flight_max_ticks", cfg.brief_flight_max_ticks));
    cfg.brief_flight_min_speed_m_s = this->declare_parameter<double>(
        "brief_flight_min_speed_m_s", cfg.brief_flight_min_speed_m_s);
    cfg.odom_timeout_s = odom_timeout_sec_;

    const auto cfg_st = tracker_.configure(cfg);
    if (cfg_st != quad_nav_core::Status::kOk) {
        throw std::invalid_argument(
            std::string("Invalid PathTrackerConfig: ") + quad_nav_core::status_to_string(cfg_st));
    }

    auto reliable_qos = rclcpp::QoS(rclcpp::KeepLast(20)).reliable();

    cmd_pub_ = this->create_publisher<geometry_msgs::msg::TwistStamped>(cmd_topic, reliable_qos);
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, reliable_qos,
        std::bind(&PathTrackerNode::on_odom, this, std::placeholders::_1));
    odom_status_sub_ = this->create_subscription<geometry_msgs::msg::Vector3Stamped>(
        odom_status_topic, reliable_qos,
        std::bind(&PathTrackerNode::on_odom_status, this, std::placeholders::_1));
    path_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        path_topic, reliable_qos,
        std::bind(&PathTrackerNode::on_path, this, std::placeholders::_1));

    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(control_dt_s_));
    timer_ = this->create_wall_timer(period, std::bind(&PathTrackerNode::on_timer, this));

    RCLCPP_INFO(
        this->get_logger(),
        "path_tracker_node started | odom=%s status=%s path=%s -> cmd_vel=%s | rate=%.1fHz | timeout=%.3fs",
        odom_topic.c_str(), odom_status_topic.c_str(), path_topic.c_str(), cmd_topic.c_str(),
        control_rate_hz_, odom_timeout_sec_);
}

void PathTrackerNode::stop_and_clear_path() {
    has_valid_path_ = false;
    tracker_.reset();
    publish_cmd(0.0, 0.0, 0.0);
}

void PathTrackerNode::stop_and_clear_odom() {
    has_valid_odom_ = false;
    tracker_.reset();
    publish_cmd(0.0, 0.0, 0.0);
}

void PathTrackerNode::on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg) {
    int64_t ns = 0;
    if (msg->header.frame_id != odom_frame_id_ || !parse_valid_stamp_ns(msg->header.stamp, ns)) return;
    handle_odom_event(pairs_.status(ns, *msg, tracker_.config().min_confidence, odom_timeout_sec_));
}

void PathTrackerNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
    int64_t ns = 0;
    if (msg->header.frame_id != odom_frame_id_ || msg->child_frame_id != base_frame_id_ ||
        !parse_valid_stamp_ns(msg->header.stamp, ns)) return;
    handle_odom_event(pairs_.odom(ns, *msg, max_pos_var_m2_, odom_timeout_sec_));
}

void PathTrackerNode::handle_odom_event(OdomPairBuffer::Event event) {
    if (event == OdomPairBuffer::Event::kGap || event == OdomPairBuffer::Event::kFault ||
        (has_valid_odom_ && pairs_.skewed())) {
        stop_and_clear_odom();
    } else if (event == OdomPairBuffer::Event::kReady) {
        last_odom_state_ = pairs_.state();
        last_odom_rx_steady_ = pairs_.received();
        has_valid_odom_ = true;
    }
}

void PathTrackerNode::on_path(const nav_msgs::msg::Path::SharedPtr msg) {
    // 1. Strict frame_id check: reject mismatched frame (e.g. "map" != "odom")
    if (msg->header.frame_id != odom_frame_id_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Rejecting Path with frame_id='%s' (expected '%s').",
            msg->header.frame_id.c_str(), odom_frame_id_.c_str());
        return;
    }

    int64_t stamp_ns = 0;
    const bool has_valid_stamp = parse_valid_stamp_ns(msg->header.stamp, stamp_ns);

    // 2. Unstamped (0, 0) empty path in odom frame acts as an explicit stop/clear command
    if (msg->poses.empty() && !has_valid_stamp &&
        msg->header.stamp.sec == 0 && msg->header.stamp.nanosec == 0U) {
        stop_and_clear_path();
        return;
    }

    // 3. Strict integer nanosecond timestamp check & immediate watermark advance (even on fault/empty!)
    if (!has_valid_stamp) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Rejecting Path with invalid/zero timestamp (sec=%d, nanosec=%u).",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
        return;
    }
    if (has_last_path_stamp_ && stamp_ns <= last_path_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Rejecting Path with duplicate or regressing timestamp.");
        return;
    }
    has_last_path_stamp_ = true;
    last_path_stamp_ns_ = stamp_ns;

    if (msg->poses.empty()) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Empty Path received -> clearing active path and locking ZERO velocity.");
        stop_and_clear_path();
        return;
    }

    // 4. Per-pose frame_id check (any non-empty pose frame_id must match odom_frame_id_)
    for (const auto& ps : msg->poses) {
        if (!ps.header.frame_id.empty() && ps.header.frame_id != odom_frame_id_) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Rejecting Path containing pose with mismatched frame_id='%s' -> locking ZERO.",
                ps.header.frame_id.c_str());
            stop_and_clear_path();
            return;
        }
    }

    // 5. Malformed / <2 poses / NaN/Inf path while moving -> immediately clear active path and lock ZERO!
    if (msg->poses.size() < 2) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Short Path (size=%zu) -> clearing active path and locking ZERO velocity.", msg->poses.size());
        stop_and_clear_path();
        return;
    }

    std::vector<Eigen::Vector3d> xyh;
    xyh.reserve(msg->poses.size());
    for (const auto& ps : msg->poses) {
        const auto& p = ps.pose.position;
        const auto& o = ps.pose.orientation;
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "NaN/Inf Path position received -> clearing active path and locking ZERO velocity.");
            stop_and_clear_path();
            return;
        }
        double yaw = 0.0;
        if (!quat_to_yaw(o.w, o.x, o.y, o.z, yaw)) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Invalid Path quaternion received -> clearing active path and locking ZERO velocity.");
            stop_and_clear_path();
            return;
        }
        xyh.emplace_back(p.x, p.y, yaw);
    }

    quad_nav_core::Path2D path{};
    const auto build_st = quad_nav_core::build_path2d_from_poses(xyh, path);
    if (build_st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Degenerate/invalid Path (%s) -> clearing active path and locking ZERO velocity.",
            quad_nav_core::status_to_string(build_st));
        stop_and_clear_path();
        return;
    }

    const auto set_st = tracker_.set_path(path);
    if (set_st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Failed to install Path (%s) -> clearing active path and locking ZERO velocity.",
            quad_nav_core::status_to_string(set_st));
        stop_and_clear_path();
        return;
    }

    has_valid_path_ = true;
}

void PathTrackerNode::on_timer() {
    if (!has_valid_odom_ || !has_valid_path_) {
        tracker_.reset();
        publish_cmd(0.0, 0.0, 0.0);
        return;
    }

    if (last_odom_state_.health != quad_nav_core::LegOdomHealth::kHealthy ||
        last_odom_state_.confidence < tracker_.config().min_confidence) {
        publish_cmd(0.0, 0.0, 0.0);
        return;
    }

    const auto now_steady = std::chrono::steady_clock::now();
    const double odom_age_s = std::chrono::duration<double>(now_steady - last_odom_rx_steady_).count();

    quad_nav_core::TrackerOutput out{};
    const auto st = tracker_.track(last_odom_state_, control_dt_s_, out, odom_age_s);
    if (st != quad_nav_core::Status::kOk ||
        !std::isfinite(out.vx_cmd) || !std::isfinite(out.vy_cmd) || !std::isfinite(out.wz_cmd)) {
        publish_cmd(0.0, 0.0, 0.0);
        return;
    }

    publish_cmd(out.vx_cmd, out.vy_cmd, out.wz_cmd);
}

void PathTrackerNode::publish_cmd(double vx, double vy, double wz) {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = this->get_clock()->now();
    msg.header.frame_id = base_frame_id_;
    msg.twist.linear.x = vx;
    msg.twist.linear.y = vy;
    msg.twist.linear.z = 0.0;
    msg.twist.angular.x = 0.0;
    msg.twist.angular.y = 0.0;
    msg.twist.angular.z = wz;
    cmd_pub_->publish(msg);
}

}  // namespace quad_nav_ros2
