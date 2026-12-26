#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "quad_nav_ros2/bridge_fsm_node.hpp"

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<quad_nav_ros2::BridgeFsmNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
