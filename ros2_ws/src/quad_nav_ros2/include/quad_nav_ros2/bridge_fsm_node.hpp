#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_ros2 {

class BridgeFsmNode : public rclcpp::Node {
public:
    explicit BridgeFsmNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    struct StampedOdomStatus {
        int64_t stamp_ns = 0;
        quad_nav_core::LegOdomHealth health = quad_nav_core::LegOdomHealth::kUninitialized;
        double confidence = 0.0;
        int32_t stance_legs = 0;
    };

    void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg);
    void on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg);
    void on_bridge_track(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
    void on_bridge_status(const std_msgs::msg::String::SharedPtr msg);
    void on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg);
    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
    void on_timer();

    void publish_cmd(double vx, double vy, double wz);
    void publish_state_json(const quad_nav_core::BridgeFsmOutput& out);
    void publish_markers(const quad_nav_core::BridgeFsmOutput& out);

    std::string odom_frame_id_;
    std::string base_frame_id_;

    double control_rate_hz_ = 50.0;
    double control_dt_s_ = 0.02;
    double odom_timeout_sec_ = 0.15;
    double max_pos_var_m2_ = 0.50;

    quad_nav_core::BridgeSkillFSM fsm_{};

    // Canonical joint name -> index [0..11] mapping (tolerates out-of-order /joint_states)
    std::unordered_map<std::string, std::size_t> canonical_joint_index_;

    bool has_odom_ = false;
    int64_t last_odom_stamp_ns_ = 0;
    std::chrono::steady_clock::time_point last_odom_rx_steady_{};
    quad_nav_core::LegOdomState latest_odom_{};

    bool has_odom_status_ = false;
    std::deque<StampedOdomStatus> odom_status_buf_;
    static constexpr std::size_t kMaxStatusBuf = 32;

    bool has_joints_ = false;
    int64_t last_joint_stamp_ns_ = 0;
    std::array<double, quad_nav_core::kNumJoints> latest_q_ = {};

    bool has_imu_ = false;
    int64_t last_imu_stamp_ns_ = 0;
    std::array<double, 4> latest_imu_tilt_wxyz_ = {1.0, 0.0, 0.0, 0.0};

    // Latest bridge track & optional status metadata
    bool has_track_ = false;
    bool pending_new_vision_ = false;
    bool pending_vision_valid_ = false;
    int64_t last_track_stamp_ns_ = 0;
    quad_nav_core::BridgeTrackState latest_track_{};

    double status_width_m_ = 0.40;
    double status_height_m_ = 0.10;
    bool status_length_known_ = false;
    double status_length_m_ = 3.00;
    bool has_status_msg_ = false;

    double fsm_sim_time_s_ = 0.0;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3Stamped>::SharedPtr odom_status_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr track_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;

    rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace quad_nav_ros2
