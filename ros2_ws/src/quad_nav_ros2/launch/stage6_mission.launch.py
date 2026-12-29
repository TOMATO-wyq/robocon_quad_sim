from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    launch_rviz = LaunchConfiguration("launch_rviz")
    rviz_cfg = PathJoinSubstitution([
        FindPackageShare("quad_nav_ros2"),
        "rviz",
        "stage6_mission.rviz",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("relay_route", default_value=""),
        DeclareLaunchArgument("launch_rviz", default_value="false"),
        DeclareLaunchArgument(
            "course_yaml",
            default_value=PathJoinSubstitution([FindPackageShare("quad_nav_ros2"), "configs", "course.yaml"]),
        ),
        # Single-parent TF tree preserved: odom -> base_link (leg_odom_node) -> base_gravity (depth_pointcloud_node)
        Node(
            package="quad_nav_ros2",
            executable="depth_pointcloud_node",
            name="depth_pointcloud_node",
            output="screen",
        ),
        Node(
            package="quad_nav_ros2",
            executable="leg_odom_node",
            name="leg_odom_node",
            output="screen",
        ),
        Node(
            package="quad_nav_ros2",
            executable="mission_manager_node",
            name="mission_manager_node",
            output="screen",
            parameters=[{
                "course_yaml": LaunchConfiguration("course_yaml"),
                "relay_route": LaunchConfiguration("relay_route"),
            }],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_cfg],
            condition=IfCondition(launch_rviz),
        ),
    ])
