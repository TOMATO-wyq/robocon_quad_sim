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
        "stage5_bridge_fsm.rviz",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("launch_rviz", default_value="false"),
        DeclareLaunchArgument("default_bridge_width_m", default_value="0.40"),
        DeclareLaunchArgument("default_bridge_length_m", default_value="3.00"),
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
        ),
        Node(
            package="quad_nav_ros2",
            executable="bridge_fsm_node",
            name="bridge_fsm_node",
            output="screen",
            parameters=[{
                "default_bridge_width_m": LaunchConfiguration("default_bridge_width_m"),
                "default_bridge_length_m": LaunchConfiguration("default_bridge_length_m"),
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
