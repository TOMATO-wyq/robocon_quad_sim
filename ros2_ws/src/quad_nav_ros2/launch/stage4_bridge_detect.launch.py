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
        "stage4_bridge_detect.rviz",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("launch_rviz", default_value="false"),
        DeclareLaunchArgument("width_min_m", default_value="0.35"),
        DeclareLaunchArgument("width_max_m", default_value="0.45"),
        DeclareLaunchArgument("height_min_m", default_value="0.07"),
        DeclareLaunchArgument("height_max_m", default_value="0.13"),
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
            executable="bridge_detector_node",
            name="bridge_detector_node",
            output="screen",
            parameters=[{
                "width_min_m": LaunchConfiguration("width_min_m"),
                "width_max_m": LaunchConfiguration("width_max_m"),
                "height_min_m": LaunchConfiguration("height_min_m"),
                "height_max_m": LaunchConfiguration("height_max_m"),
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
