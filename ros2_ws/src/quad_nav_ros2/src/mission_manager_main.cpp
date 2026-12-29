#include <exception>
#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "quad_nav_ros2/mission_manager_node.hpp"

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    try {
        auto node = std::make_shared<quad_nav_ros2::MissionManagerNode>();
        rclcpp::spin(node);
    } catch (const std::exception& e) {
        RCLCPP_FATAL(
            rclcpp::get_logger("mission_manager_node"),
            "Failed to start mission_manager_node due to invalid configuration: %s",
            e.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
