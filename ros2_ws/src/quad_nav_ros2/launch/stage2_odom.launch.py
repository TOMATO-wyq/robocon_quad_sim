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
        "stage2_odom.rviz",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("launch_rviz", default_value="false"),
        DeclareLaunchArgument("max_sync_diff_sec", default_value="0.005"),
        DeclareLaunchArgument("publish_tf", default_value="true"),
        DeclareLaunchArgument("publish_path", default_value="true"),
        Node(
            package="quad_nav_ros2",
            executable="leg_odom_node",
            name="leg_odom_node",
            output="screen",
            parameters=[{
                "max_sync_diff_sec": LaunchConfiguration("max_sync_diff_sec"),
                "publish_tf": LaunchConfiguration("publish_tf"),
                "publish_path": LaunchConfiguration("publish_path"),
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
