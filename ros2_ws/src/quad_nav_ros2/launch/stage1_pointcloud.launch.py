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
        "stage1_pointcloud.rviz",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("launch_rviz", default_value="false"),
        DeclareLaunchArgument("min_depth_m", default_value="0.28"),
        DeclareLaunchArgument("max_depth_m", default_value="3.50"),
        DeclareLaunchArgument("enable_voxel_downsample", default_value="false"),
        DeclareLaunchArgument("voxel_size_m", default_value="0.01"),
        Node(
            package="quad_nav_ros2",
            executable="depth_pointcloud_node",
            name="depth_pointcloud_node",
            output="screen",
            parameters=[{
                "min_depth_m": LaunchConfiguration("min_depth_m"),
                "max_depth_m": LaunchConfiguration("max_depth_m"),
                "enable_voxel_downsample": LaunchConfiguration("enable_voxel_downsample"),
                "voxel_size_m": LaunchConfiguration("voxel_size_m"),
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
