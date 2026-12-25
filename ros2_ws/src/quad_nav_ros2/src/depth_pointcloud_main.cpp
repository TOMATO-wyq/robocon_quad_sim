#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "quad_nav_ros2/depth_pointcloud_node.hpp"

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<quad_nav_ros2::DepthPointCloudNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
