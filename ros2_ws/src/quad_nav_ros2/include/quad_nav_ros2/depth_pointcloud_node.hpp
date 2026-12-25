#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "quad_nav_core/depth_projection.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_ros2 {

class DepthPointCloudNode : public rclcpp::Node {
public:
    explicit DepthPointCloudNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    void on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
    void on_depth_image(const sensor_msgs::msg::Image::SharedPtr msg);

    void publish_static_camera_tf();
    void publish_gravity_tf(
        const builtin_interfaces::msg::Time& stamp,
        const std::array<double, 4>& quat_wxyz);

    static sensor_msgs::msg::PointCloud2 build_pointcloud2(
        const std_msgs::msg::Header& header,
        const std::string& frame_id,
        const std::vector<quad_nav_core::Point3f>& points);

    // Parameters
    std::string base_frame_id_;
    std::string gravity_frame_id_;
    std::string camera_optical_frame_id_;
    bool publish_static_tf_ = true;
    bool publish_gravity_tf_ = true;
    bool allow_identity_imu_fallback_ = false;
    double max_imu_age_sec_ = 0.20;
    int64_t max_imu_age_ns_ = 200000000LL;

    quad_nav_core::CameraExtrinsics extrinsics_;
    std::array<double, 16> T_body_optical_ = {};
    quad_nav_core::PointCloudConfig pc_cfg_;

    // Cached dynamic sensor state
    bool has_camera_info_ = false;
    quad_nav_core::CameraIntrinsics intrinsics_ = {};

    bool has_imu_ = false;
    int64_t last_imu_stamp_ns_ = 0;
    std::array<double, 4> latest_imu_quat_wxyz_ = {1.0, 0.0, 0.0, 0.0};

    bool has_last_depth_stamp_ = false;
    int64_t last_depth_stamp_ns_ = 0;
    int64_t frame_counter_ = 0;

    // Reusable scratch buffers
    std::vector<float> depth_m_scratch_;
    std::vector<uint8_t> valid_mask_scratch_;
    quad_nav_core::ProjectionOutput projection_out_;

    // ROS 2 interfaces
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pc_base_link_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pc_base_gravity_pub_;

    std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;
    std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
};

}  // namespace quad_nav_ros2
