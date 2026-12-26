#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "quad_nav_core/bridge_detector.hpp"
#include "quad_nav_core/obstacle_track.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_ros2 {

class BridgeDetectorNode : public rclcpp::Node {
public:
    explicit BridgeDetectorNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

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
    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
    void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg);
    void on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg);
    void on_depth_image(const sensor_msgs::msg::Image::SharedPtr msg);
    PendingOdomSample& get_or_create_pending_odom(int64_t stamp_ns);
    void try_commit_paired_odom(int64_t stamp_ns);
    bool has_unpaired_or_invalid_odom_near(int64_t depth_stamp_ns) const noexcept;

    void publish_markers(
        const builtin_interfaces::msg::Time& stamp,
        const quad_nav_core::BridgeDetectionResult& det,
        const quad_nav_core::BridgeTrackState& track);

    void publish_status_json(
        const quad_nav_core::BridgeDetectionResult& det,
        const quad_nav_core::BridgeTrackState& track,
        bool vision_valid);

    std::string odom_frame_id_;
    std::string base_frame_id_;

    quad_nav_core::CameraExtrinsics extrinsics_{};
    std::array<double, 16> T_body_optical_{};
    quad_nav_core::CameraIntrinsics intrinsics_{};
    bool has_camera_info_ = false;

    bool has_imu_ = false;
    int64_t last_imu_stamp_ns_ = 0;
    std::array<double, 4> latest_imu_quat_wxyz_ = {1.0, 0.0, 0.0, 0.0};
    double max_imu_age_sec_ = 0.20;
    int64_t max_imu_age_ns_ = 200000000LL;

    bool has_seen_odom_stamp_ = false;
    int64_t last_seen_odom_stamp_ns_ = 0;
    bool has_seen_status_stamp_ = false;
    int64_t last_seen_status_stamp_ns_ = 0;
    bool has_odom_ = false;
    int64_t last_odom_stamp_ns_ = 0;
    bool has_fault_odom_stamp_ = false;
    int64_t last_fault_odom_stamp_ns_ = 0;
    double max_odom_pos_var_m2_ = 0.09;
    std::deque<PendingOdomSample> pending_odom_buf_;
    static constexpr std::size_t kMaxPendingBuf = 32;

    bool has_last_depth_stamp_ = false;
    int64_t last_depth_stamp_ns_ = 0;
    int64_t frame_counter_ = 0;

    quad_nav_core::BridgeDetector detector_{};
    quad_nav_core::ObstacleTrackBank track_bank_{};

    std::vector<float> depth_m_scratch_;
    std::vector<uint8_t> valid_mask_scratch_;

    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3Stamped>::SharedPtr odom_status_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;

    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr track_pose_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
};

}  // namespace quad_nav_ros2
