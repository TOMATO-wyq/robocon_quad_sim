#include "quad_nav_ros2/path_tracker_node.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace quad_nav_ros2 {

namespace {

// Pure integer nanosecond timestamp validation (never calls rclcpp::Time, which throws on negative sec).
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

bool parse_optional_stamp_ns(
    const builtin_interfaces::msg::Time& stamp,
    bool& has_stamp_out,
    int64_t& stamp_ns_out) noexcept {
    if (stamp.sec < 0 || stamp.nanosec >= 1000000000U) {
        return false;
    }
    if (stamp.sec == 0 && stamp.nanosec == 0U) {
        has_stamp_out = false;
        stamp_ns_out = 0;
        return true;
    }
    has_stamp_out = true;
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
    path_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        path_topic, reliable_qos,
        std::bind(&PathTrackerNode::on_path, this, std::placeholders::_1));

    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(control_dt_s_));
    timer_ = this->create_wall_timer(period, std::bind(&PathTrackerNode::on_timer, this));

    RCLCPP_INFO(
        this->get_logger(),
        "path_tracker_node started | odom=%s path=%s -> cmd_vel=%s | rate=%.1fHz | timeout=%.3fs",
        odom_topic.c_str(), path_topic.c_str(), cmd_topic.c_str(),
        control_rate_hz_, odom_timeout_sec_);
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
            "Ignoring Odometry with non-finite pose or twist values.");
        return;
    }

    const double q_norm = std::sqrt(
        ori.w * ori.w + ori.x * ori.x + ori.y * ori.y + ori.z * ori.z);
    if (!std::isfinite(q_norm) || q_norm < 1e-6) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Odometry with zero/invalid orientation quaternion.");
        return;
    }

    const double var_x = msg->pose.covariance[0];
    const double var_y = msg->pose.covariance[7];
    if (!std::isfinite(var_x) || !std::isfinite(var_y) || var_x < 0.0 || var_y < 0.0) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Odometry with invalid pose covariance.");
        return;
    }

    const Eigen::Quaterniond q_ob(
        ori.w / q_norm, ori.x / q_norm, ori.y / q_norm, ori.z / q_norm);
    const Eigen::Vector3d v_body(lin.x, lin.y, lin.z);
    const Eigen::Vector3d v_odom = q_ob.toRotationMatrix() * v_body;

    quad_nav_core::LegOdomState st{};
    st.sim_time_s = static_cast<double>(stamp_ns) * 1e-9;
    st.initialized = true;
    const double xy_var = var_x + var_y;
    if (xy_var > max_pos_var_m2_) {
        st.health = quad_nav_core::LegOdomHealth::kDegraded;
        st.confidence = 0.0;
    } else {
        st.health = quad_nav_core::LegOdomHealth::kHealthy;
        st.confidence = 1.0;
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
}

void PathTrackerNode::on_path(const nav_msgs::msg::Path::SharedPtr msg) {
    bool has_stamp = false;
    int64_t stamp_ns = 0;
    if (!parse_optional_stamp_ns(msg->header.stamp, has_stamp, stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Path with invalid timestamp (sec=%d, nanosec=%u).",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
        return;
    }
    if (has_stamp && has_last_path_stamp_ && stamp_ns < last_path_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Path with regressing timestamp.");
        return;
    }

    if (msg->poses.size() < 2) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Path with fewer than 2 poses (size=%zu).", msg->poses.size());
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
                "Ignoring Path containing non-finite position.");
            return;
        }
        double yaw = 0.0;
        if (!quat_to_yaw(o.w, o.x, o.y, o.z, yaw)) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Ignoring Path containing invalid orientation quaternion.");
            return;
        }
        xyh.emplace_back(p.x, p.y, yaw);
    }

    quad_nav_core::Path2D path{};
    const auto build_st = quad_nav_core::build_path2d_from_poses(xyh, path);
    if (build_st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Path rejected by quad_nav_core: %s",
            quad_nav_core::status_to_string(build_st));
        return;
    }

    const auto set_st = tracker_.set_path(path);
    if (set_st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Failed to install Path in PathTracker: %s",
            quad_nav_core::status_to_string(set_st));
        return;
    }

    has_valid_path_ = true;
    if (has_stamp) {
        has_last_path_stamp_ = true;
        last_path_stamp_ns_ = stamp_ns;
    }
}

void PathTrackerNode::on_timer() {
    if (!has_valid_odom_ || !has_valid_path_) {
        tracker_.reset();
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
