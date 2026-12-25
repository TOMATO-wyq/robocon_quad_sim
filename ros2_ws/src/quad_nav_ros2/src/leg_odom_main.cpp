#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "quad_nav_ros2/leg_odom_node.hpp"

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<quad_nav_ros2::LegOdomNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
