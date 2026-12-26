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
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <vector>

#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_ros2 {

class BridgeFsmNode : public rclcpp::Node {
public:
    explicit BridgeFsmNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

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

    void on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    void on_depth_image(const sensor_msgs::msg::Image::SharedPtr msg);
    void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg);
    void on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg);
    void on_bridge_track(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
    void on_bridge_status(const std_msgs::msg::String::SharedPtr msg);
    void on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg);
    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
    void on_timer();
    PendingOdomSample& get_or_create_pending_odom(int64_t stamp_ns);
    void try_commit_paired_odom(int64_t stamp_ns);

    void publish_cmd(double vx, double vy, double wz);
    void publish_state_json(const quad_nav_core::BridgeFsmOutput& out);
    void publish_markers(const quad_nav_core::BridgeFsmOutput& out);

    std::string odom_frame_id_;
    std::string base_frame_id_;

    double control_rate_hz_ = 50.0;
    double control_dt_s_ = 0.02;
    double odom_timeout_sec_ = 0.15;
    double joint_timeout_sec_ = 0.25;
    double max_pos_var_m2_ = 0.50;

    quad_nav_core::CameraExtrinsics extrinsics_{};
    std::array<double, 16> T_body_optical_{};
    quad_nav_core::CameraIntrinsics cam_intrinsics_{};
    bool has_cam_info_ = false;
    std::string cam_frame_id_;

    quad_nav_core::BridgeSkillFSM fsm_{};

    // Canonical joint name -> index [0..11] mapping (tolerates out-of-order /joint_states)
    std::unordered_map<std::string, std::size_t> canonical_joint_index_;

    bool has_seen_odom_stamp_ = false;
    int64_t last_seen_odom_stamp_ns_ = 0;
    bool has_seen_status_stamp_ = false;
    int64_t last_seen_status_stamp_ns_ = 0;

    bool has_odom_ = false;
    int64_t last_odom_stamp_ns_ = 0;
    std::chrono::steady_clock::time_point last_odom_rx_steady_{};
    quad_nav_core::LegOdomState latest_odom_{};

    std::deque<PendingOdomSample> pending_odom_buf_;
    static constexpr std::size_t kMaxPendingBuf = 32;

    bool has_joints_ = false;
    int64_t last_joint_stamp_ns_ = 0;
    std::chrono::steady_clock::time_point last_joint_rx_steady_{};
    std::array<double, quad_nav_core::kNumJoints> latest_q_ = {};

    bool has_imu_ = false;
    int64_t last_imu_stamp_ns_ = 0;
    std::array<double, 4> latest_imu_tilt_wxyz_ = {1.0, 0.0, 0.0, 0.0};

    bool pending_depth_ = false;
    int64_t last_depth_stamp_ns_ = 0;
    int64_t depth_frame_counter_ = 0;
    double pending_depth_time_s_ = 0.0;
    double pending_depth_valid_ratio_ = 0.0;
    std::vector<float> pending_depth_buf_;
    std::vector<uint8_t> pending_mask_buf_;
    std::array<double, 4> pending_depth_imu_wxyz_ = {1.0, 0.0, 0.0, 0.0};

    quad_nav_core::BridgeFsmOutput last_fsm_out_{};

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

    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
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
