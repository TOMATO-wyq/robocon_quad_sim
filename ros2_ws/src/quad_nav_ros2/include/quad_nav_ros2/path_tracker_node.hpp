#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <string>

#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>

#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/path_tracker.hpp"

namespace quad_nav_ros2 {

class PathTrackerNode : public rclcpp::Node {
public:
    explicit PathTrackerNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    struct PendingOdomSample {
        int64_t stamp_ns = 0;
        bool has_odom = false;
        bool odom_valid = false;
        quad_nav_core::LegOdomState odom{};
        bool has_status = false;
        bool status_valid = false;
        quad_nav_core::LegOdomHealth health = quad_nav_core::LegOdomHealth::kUninitialized;
        double confidence = 0.0;
        int32_t stance_legs = 0;
    };

    void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg);
    void on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg);
    void on_path(const nav_msgs::msg::Path::SharedPtr msg);
    void on_timer();
    PendingOdomSample& get_or_create_pending_odom(int64_t stamp_ns);
    void try_commit_paired_odom(int64_t stamp_ns);
    void stop_and_clear_path();
    void stop_and_clear_odom();
    void publish_cmd(double vx, double vy, double wz);

    std::string odom_frame_id_;
    std::string base_frame_id_;
    double control_rate_hz_ = 50.0;
    double control_dt_s_ = 0.02;
    double odom_timeout_sec_ = 0.15;
    double max_pos_var_m2_ = 1.0;

    bool has_seen_odom_stamp_ = false;
    int64_t last_seen_odom_stamp_ns_ = 0;
    bool has_seen_status_stamp_ = false;
    int64_t last_seen_status_stamp_ns_ = 0;

    bool has_valid_odom_ = false;
    bool has_committed_odom_ = false;
    int64_t last_committed_odom_stamp_ns_ = 0;
    std::chrono::steady_clock::time_point last_odom_rx_steady_{};
    quad_nav_core::LegOdomState last_odom_state_{};

    std::deque<PendingOdomSample> pending_odom_buf_;
    static constexpr std::size_t kMaxPendingBuf = 32;

    bool has_valid_path_ = false;
    bool has_last_path_stamp_ = false;
    int64_t last_path_stamp_ns_ = 0;

    quad_nav_core::PathTracker tracker_;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3Stamped>::SharedPtr odom_status_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub_;
    rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace quad_nav_ros2
