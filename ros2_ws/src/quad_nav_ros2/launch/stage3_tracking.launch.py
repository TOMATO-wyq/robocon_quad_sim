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
        "stage3_tracking.rviz",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("launch_rviz", default_value="false"),
        DeclareLaunchArgument("control_rate_hz", default_value="50.0"),
        DeclareLaunchArgument("odom_timeout_sec", default_value="0.15"),
        DeclareLaunchArgument("cruise_speed_m_s", default_value="0.38"),
        Node(
            package="quad_nav_ros2",
            executable="leg_odom_node",
            name="leg_odom_node",
            output="screen",
        ),
        Node(
            package="quad_nav_ros2",
            executable="path_tracker_node",
            name="path_tracker_node",
            output="screen",
            parameters=[{
                "control_rate_hz": LaunchConfiguration("control_rate_hz"),
                "odom_timeout_sec": LaunchConfiguration("odom_timeout_sec"),
                "cruise_speed_m_s": LaunchConfiguration("cruise_speed_m_s"),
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
