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

quad_nav_core::LegOdomHealth parse_health_enum(double raw_val) noexcept {
    if (!std::isfinite(raw_val)) {
        return quad_nav_core::LegOdomHealth::kFault;
    }
    const long long iv = std::llround(raw_val);
    if (iv < 0 || iv > 4) {
        return quad_nav_core::LegOdomHealth::kFault;
    }
    return static_cast<quad_nav_core::LegOdomHealth>(iv);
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
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (!msg->header.frame_id.empty() && msg->header.frame_id != odom_frame_id_) {
        return;
    }

    StampedOdomStatus item{};
    item.stamp_ns = stamp_ns;
    if (!std::isfinite(msg->vector.x) || !std::isfinite(msg->vector.y) || !std::isfinite(msg->vector.z) ||
        msg->vector.y < 0.0 || msg->vector.y > 1.0) {
        item.health = quad_nav_core::LegOdomHealth::kFault;
        item.confidence = 0.0;
        item.stance_legs = 0;
    } else {
        item.health = parse_health_enum(msg->vector.x);
        item.confidence = msg->vector.y;
        item.stance_legs = static_cast<int32_t>(std::llround(msg->vector.z));
    }

    has_odom_status_ = true;
    odom_status_buf_.push_back(item);
    while (odom_status_buf_.size() > kMaxStatusBuf) {
        odom_status_buf_.pop_front();
    }

    // Same-stamp or newer health degradation immediately propagates to active odom state
    if (has_valid_odom_ && stamp_ns >= last_odom_stamp_ns_) {
        if (stamp_ns == last_odom_stamp_ns_ ||
            item.health != quad_nav_core::LegOdomHealth::kHealthy ||
            item.confidence < tracker_.config().min_confidence) {
            last_odom_state_.health = item.health;
            last_odom_state_.confidence = item.confidence;
            last_odom_state_.active_stance_legs = item.stance_legs;
            if (item.health != quad_nav_core::LegOdomHealth::kHealthy ||
                item.confidence < tracker_.config().min_confidence) {
                publish_cmd(0.0, 0.0, 0.0);
            }
        }
    }
}

void PathTrackerNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Odometry with invalid timestamp (sec=%d, nanosec=%u).",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
        return;
    }
    if (!msg->header.frame_id.empty() && msg->header.frame_id != odom_frame_id_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Odometry with mismatched frame_id '%s' (expected '%s').",
            msg->header.frame_id.c_str(), odom_frame_id_.c_str());
        return;
    }
    if (has_valid_odom_ && stamp_ns <= last_odom_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring duplicate or regressing Odometry timestamp.");
        return;
    }

    const auto& pos = msg->pose.pose.position;
    const auto& ori = msg->pose.pose.orientation;
    const auto& lin = msg->twist.twist.linear;
    const auto& ang = msg->twist.twist.angular;

    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) ||
        !std::isfinite(ori.w) || !std::isfinite(ori.x) || !std::isfinite(ori.y) || !std::isfinite(ori.z) ||
        !std::isfinite(lin.x) || !std::isfinite(lin.y) || !std::isfinite(lin.z) ||
        !std::isfinite(ang.x) || !std::isfinite(ang.y) || !std::isfinite(ang.z)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Non-finite Odometry received -> clearing odom state and locking ZERO velocity.");
        stop_and_clear_odom();
        return;
    }

    const double q_norm = std::sqrt(
        ori.w * ori.w + ori.x * ori.x + ori.y * ori.y + ori.z * ori.z);
    if (!std::isfinite(q_norm) || q_norm < 1e-6) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Zero/invalid Odometry quaternion -> clearing odom state and locking ZERO velocity.");
        stop_and_clear_odom();
        return;
    }

    const double var_x = msg->pose.covariance[0];
    const double var_y = msg->pose.covariance[7];
    if (!std::isfinite(var_x) || !std::isfinite(var_y) || var_x < 0.0 || var_y < 0.0) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Invalid Odometry covariance -> clearing odom state and locking ZERO velocity.");
        stop_and_clear_odom();
        return;
    }

    const Eigen::Quaterniond q_ob(
        ori.w / q_norm, ori.x / q_norm, ori.y / q_norm, ori.z / q_norm);
    const Eigen::Vector3d v_body(lin.x, lin.y, lin.z);
    const Eigen::Vector3d v_odom = q_ob.toRotationMatrix() * v_body;

    quad_nav_core::LegOdomState st{};
    st.sim_time_s = static_cast<double>(stamp_ns) * 1e-9;
    st.initialized = true;

    // Populate real health & confidence from same-stamp /quad_nav/odom_status when available
    bool matched_status = false;
    for (auto it = odom_status_buf_.rbegin(); it != odom_status_buf_.rend(); ++it) {
        if (it->stamp_ns == stamp_ns) {
            st.health = it->health;
            st.confidence = it->confidence;
            st.active_stance_legs = it->stance_legs;
            matched_status = true;
            break;
        }
    }
    if (!matched_status && has_odom_status_ && !odom_status_buf_.empty()) {
        // Inherit latest status until exact same-stamp status arrives (prevents 1-tick race on AIRBORNE)
        const auto& latest_s = odom_status_buf_.back();
        st.health = latest_s.health;
        st.confidence = latest_s.confidence;
        st.active_stance_legs = latest_s.stance_legs;
        matched_status = true;
    }
    const double xy_var = var_x + var_y;
    if (!matched_status) {
        if (xy_var > max_pos_var_m2_) {
            st.health = quad_nav_core::LegOdomHealth::kDegraded;
            st.confidence = 0.0;
        } else {
            st.health = quad_nav_core::LegOdomHealth::kHealthy;
            st.confidence = 1.0;
        }
    } else if (xy_var > max_pos_var_m2_) {
        st.health = quad_nav_core::LegOdomHealth::kDegraded;
        st.confidence = 0.0;
    }

    st.pos_odom = {pos.x, pos.y, pos.z};
    st.quat_odom_body_wxyz = {q_ob.w(), q_ob.x(), q_ob.y(), q_ob.z()};
    st.vel_body = {v_body.x(), v_body.y(), v_body.z()};
    st.vel_odom = {v_odom.x(), v_odom.y(), v_odom.z()};
    st.ang_vel_body = {ang.x, ang.y, ang.z};

    has_valid_odom_ = true;
    last_odom_stamp_ns_ = stamp_ns;
    last_odom_rx_steady_ = std::chrono::steady_clock::now();
    last_odom_state_ = st;

    if (st.health != quad_nav_core::LegOdomHealth::kHealthy ||
        st.confidence < tracker_.config().min_confidence) {
        publish_cmd(0.0, 0.0, 0.0);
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

    // 2. Empty path in odom frame acts as an explicit stop/clear command even if unstamped
    if (msg->poses.empty()) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Empty Path received -> clearing active path and locking ZERO velocity.");
        stop_and_clear_path();
        return;
    }

    // 3. Strict integer nanosecond timestamp check (rejects t<=0, negative sec, duplicate, and regressing stamps)
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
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

    // 4. Per-pose frame_id check (any non-empty pose frame_id must match odom_frame_id_)
    for (const auto& ps : msg->poses) {
        if (!ps.header.frame_id.empty() && ps.header.frame_id != odom_frame_id_) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Rejecting Path containing pose with mismatched frame_id='%s'.",
                ps.header.frame_id.c_str());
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
    has_last_path_stamp_ = true;
    last_path_stamp_ns_ = stamp_ns;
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
