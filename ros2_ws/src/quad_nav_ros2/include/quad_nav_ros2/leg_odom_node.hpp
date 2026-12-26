#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>

#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_ros2 {

class LegOdomNode : public rclcpp::Node {
public:
    explicit LegOdomNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    struct StampedImu {
        int64_t stamp_ns = 0;
        builtin_interfaces::msg::Time stamp_msg{};
        std::array<double, 3> gyro_body{};
        std::array<double, 3> acc_body{};
    };

    struct StampedJoints {
        int64_t stamp_ns = 0;
        builtin_interfaces::msg::Time stamp_msg{};
        std::array<double, quad_nav_core::kNumJoints> q{};
        std::array<double, quad_nav_core::kNumJoints> dq{};
    };

    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
    void on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg);
    void try_fuse_latest();
    void publish_outputs(
        const builtin_interfaces::msg::Time& stamp,
        const quad_nav_core::LegOdomState& state);

    std::string odom_frame_id_;
    std::string base_frame_id_;
    bool publish_tf_ = true;
    bool publish_path_ = true;
    double max_sync_diff_sec_ = 0.025;
    int64_t max_sync_diff_ns_ = 25000000LL;
    std::size_t max_path_poses_ = 2000;

    std::unordered_map<std::string, std::size_t> canonical_joint_index_;

    bool has_last_imu_ = false;
    int64_t last_imu_stamp_ns_ = 0;
    bool has_last_joints_ = false;
    int64_t last_joints_stamp_ns_ = 0;
    bool has_last_fused_ = false;
    int64_t last_fused_stamp_ns_ = 0;
    bool has_last_fused_imu_ = false;
    int64_t last_fused_imu_stamp_ns_ = 0;
    bool has_last_fused_joint_ = false;
    int64_t last_fused_joint_stamp_ns_ = 0;

    std::deque<StampedImu> imu_buffer_;
    std::deque<StampedJoints> joint_buffer_;
    static constexpr std::size_t kMaxBufferSize = 32;

    quad_nav_core::LegOdomEstimator estimator_;
    nav_msgs::msg::Path path_msg_;

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr odom_status_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
    std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
};

}  // namespace quad_nav_ros2
