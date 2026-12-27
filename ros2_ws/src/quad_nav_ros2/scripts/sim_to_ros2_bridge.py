#!/usr/bin/env python3
"""
轻量仿真 -> ROS 2 Humble 传感桥接工具（运行于系统 ROS 2 Python 3.10 环境）。

支持将 robocon_quad_sim 导出的白名单传感包 (.npz) 实时发布到标准 ROS 2 话题：
- 阶段 1 字段（若存在 depth_m）：
  - /camera/depth/image_rect_raw (sensor_msgs/Image, 32FC1, meters)
  - /camera/depth/camera_info    (sensor_msgs/CameraInfo)
  - /camera/color/image_raw      (sensor_msgs/Image, rgb8, 若存在)
- 阶段 2 字段（若存在 joint_q / joint_dq）：
  - /joint_states                (sensor_msgs/JointState, 12 关节名称+位置+速度)
- 公共机载 IMU：
  - /imu/data                    (sensor_msgs/Imu, 角速度+比力+可选消偏航倾角四元数)

用法示例：
  source /opt/ros/humble/setup.bash
  source ros2_ws/install/setup.bash
  ros2 run quad_nav_ros2 sim_to_ros2_bridge.py --npz reports/stage1_preview/stage1_ros2_sample.npz --rate 25 --loop
  ros2 run quad_nav_ros2 sim_to_ros2_bridge.py --npz reports/stage2_preview/stage2_ros2_sample.npz --rate 50
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState

DEFAULT_JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_shank_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_shank_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_shank_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_shank_joint",
)


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return sec, max(0, nanosec)


class SimToRos2BridgeNode(Node):
    def __init__(self, npz_path: Path, rate_hz: float, loop: bool, wait_sub_timeout_s: float = 3.0) -> None:
        super().__init__("sim_to_ros2_bridge")
        data = np.load(npz_path, allow_pickle=False)
        self.timestamps = np.asarray(data["timestamps"], dtype=np.float64)
        self.num_frames = int(self.timestamps.shape[0])

        self.imu_ang_vel = np.asarray(data["imu_ang_vel"], dtype=np.float64)  # [N, 3]
        self.imu_lin_acc = np.asarray(data["imu_lin_acc"], dtype=np.float64)  # [N, 3]
        self.imu_quat_wxyz = (
            np.asarray(data["imu_quat_wxyz"], dtype=np.float64)
            if "imu_quat_wxyz" in data.files
            else None
        )

        # Optional Stage 1 depth / RGB streams
        self.depths = np.asarray(data["depth_m"], dtype=np.float32) if "depth_m" in data.files else None
        self.K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3) if "K" in data.files else None
        self.rgbs = np.asarray(data["rgb"], dtype=np.uint8) if "rgb" in data.files else None
        self.height = int(self.depths.shape[1]) if self.depths is not None else 0
        self.width = int(self.depths.shape[2]) if self.depths is not None else 0

        # Optional Stage 2 joint_states stream
        self.joint_q = np.asarray(data["joint_q"], dtype=np.float64) if "joint_q" in data.files else None
        self.joint_dq = np.asarray(data["joint_dq"], dtype=np.float64) if "joint_dq" in data.files else None
        if "joint_names" in data.files:
            self.joint_names = [str(x) for x in data["joint_names"].tolist()]
        else:
            self.joint_names = list(DEFAULT_JOINT_NAMES)

        self.loop = bool(loop)
        self.idx = 0
        self.time_offset_s = 0.0
        self.finished = False
        self.dt_step_s = (
            float(np.median(np.diff(self.timestamps)))
            if self.num_frames >= 2
            else (1.0 / max(1e-3, rate_hz))
        )

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
        self.joint_pub = (
            self.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
            if (self.joint_q is not None and self.joint_dq is not None)
            else None
        )
        self.depth_pub = (
            self.create_publisher(Image, "/camera/depth/image_rect_raw", qos_profile_sensor_data)
            if (self.depths is not None and self.K is not None)
            else None
        )
        self.info_pub = (
            self.create_publisher(CameraInfo, "/camera/depth/camera_info", reliable_qos)
            if (self.depths is not None and self.K is not None)
            else None
        )
        self.rgb_pub = (
            self.create_publisher(Image, "/camera/color/image_raw", qos_profile_sensor_data)
            if self.rgbs is not None and self.depth_pub is not None
            else None
        )

        self.wait_sub_timeout_s = max(0.0, float(wait_sub_timeout_s))
        self._start_monotonic = time.monotonic()
        self._subs_ready = (self.wait_sub_timeout_s <= 0.0)
        self._subs_matched_at: float | None = None

        self.timer = self.create_timer(1.0 / max(1e-3, rate_hz), self._on_timer)
        self.get_logger().info(
            f"Loaded {self.num_frames} frames from {npz_path} | "
            f"depth={self.depth_pub is not None} joints={self.joint_pub is not None} | "
            f"rate={rate_hz:.1f}Hz loop={self.loop} wait_sub_timeout={self.wait_sub_timeout_s:.1f}s"
        )

    def _has_active_subscriber(self) -> bool:
        pubs = [self.imu_pub]
        if self.joint_pub is not None:
            pubs.append(self.joint_pub)
        if self.depth_pub is not None:
            pubs.append(self.depth_pub)
        if self.info_pub is not None:
            pubs.append(self.info_pub)
        if self.rgb_pub is not None:
            pubs.append(self.rgb_pub)
        return all(p.get_subscription_count() >= 1 for p in pubs)

    def _on_timer(self) -> None:
        if not self._subs_ready:
            now = time.monotonic()
            if self._has_active_subscriber():
                if self._subs_matched_at is None:
                    self._subs_matched_at = now
                if now - self._subs_matched_at >= 0.15:
                    self._subs_ready = True
                else:
                    return
            elif now - self._start_monotonic >= self.wait_sub_timeout_s:
                self.get_logger().warn(
                    f"Not all enabled topics matched within {self.wait_sub_timeout_s:.1f}s; starting replay anyway."
                )
                self._subs_ready = True
            else:
                self._subs_matched_at = None
                return

        if self.idx >= self.num_frames:
            if self.loop:
                span = float(self.timestamps[-1] - self.timestamps[0]) if self.num_frames >= 2 else 0.0
                self.time_offset_s += span + max(0.02, self.dt_step_s)
                self.idx = 0
            else:
                self.finished = True
                self.timer.cancel()
                self.get_logger().info("Replay finished.")
                return

        i = self.idx
        self.idx += 1
        t_s = float(self.timestamps[i]) + self.time_offset_s
        sec, nanosec = _sec_to_stamp(t_s)

        # 1. Optional CameraInfo
        if self.info_pub is not None and self.K is not None:
            info = CameraInfo()
            info.header.stamp.sec = sec
            info.header.stamp.nanosec = nanosec
            info.header.frame_id = "camera_color_optical_frame"
            info.width = self.width
            info.height = self.height
            info.distortion_model = "plumb_bob"
            info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
            info.k = self.K.reshape(9).tolist()
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.p = [
                float(self.K[0, 0]), 0.0, float(self.K[0, 2]), 0.0,
                0.0, float(self.K[1, 1]), float(self.K[1, 2]), 0.0,
                0.0, 0.0, 1.0, 0.0,
            ]
            self.info_pub.publish(info)

        # 2. Imu
        w = self.imu_ang_vel[i]
        a = self.imu_lin_acc[i]
        imu = Imu()
        imu.header.stamp.sec = sec
        imu.header.stamp.nanosec = nanosec
        imu.header.frame_id = "base_link"
        if self.imu_quat_wxyz is not None:
            q = self.imu_quat_wxyz[i]
            imu.orientation.w = float(q[0])
            imu.orientation.x = float(q[1])
            imu.orientation.y = float(q[2])
            imu.orientation.z = float(q[3])
            imu.orientation_covariance = [0.0] * 9
        else:
            imu.orientation.w = 1.0
            imu.orientation_covariance = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        imu.angular_velocity.x = float(w[0])
        imu.angular_velocity.y = float(w[1])
        imu.angular_velocity.z = float(w[2])
        imu.angular_velocity_covariance = [0.0] * 9
        imu.linear_acceleration.x = float(a[0])
        imu.linear_acceleration.y = float(a[1])
        imu.linear_acceleration.z = float(a[2])
        imu.linear_acceleration_covariance = [0.0] * 9
        self.imu_pub.publish(imu)

        # 3. Optional JointState
        if self.joint_pub is not None and self.joint_q is not None and self.joint_dq is not None:
            js = JointState()
            js.header.stamp.sec = sec
            js.header.stamp.nanosec = nanosec
            js.header.frame_id = "base_link"
            js.name = self.joint_names
            js.position = [float(v) for v in self.joint_q[i]]
            js.velocity = [float(v) for v in self.joint_dq[i]]
            self.joint_pub.publish(js)

        # 4. Optional Depth Image (32FC1 meters)
        if self.depth_pub is not None and self.depths is not None:
            depth_msg = Image()
            depth_msg.header.stamp.sec = sec
            depth_msg.header.stamp.nanosec = nanosec
            depth_msg.header.frame_id = "camera_color_optical_frame"
            depth_msg.height = self.height
            depth_msg.width = self.width
            depth_msg.encoding = "32FC1"
            depth_msg.is_bigendian = 0
            depth_msg.step = self.width * 4
            depth_msg.data = np.ascontiguousarray(self.depths[i], dtype=np.float32).tobytes()
            self.depth_pub.publish(depth_msg)

            # 5. Optional RGB
            if self.rgb_pub is not None and self.rgbs is not None:
                rgb_msg = Image()
                rgb_msg.header = depth_msg.header
                rgb_msg.height = self.height
                rgb_msg.width = self.width
                rgb_msg.encoding = "rgb8"
                rgb_msg.is_bigendian = 0
                rgb_msg.step = self.width * 3
                rgb_msg.data = np.ascontiguousarray(self.rgbs[i], dtype=np.uint8).tobytes()
                self.rgb_pub.publish(rgb_msg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay Stage 1/2 whitelist sensor npz to ROS 2 Humble.")
    parser.add_argument("--npz", type=Path, required=True, help="Path to exported whitelist .npz file")
    parser.add_argument("--rate", type=float, default=25.0, help="Publish rate in Hz")
    parser.add_argument("--loop", action="store_true", help="Loop playback for RViz2 inspection")
    parser.add_argument("--wait-sub-timeout", type=float, default=3.0, help="Wait up to N seconds for all enabled topic subscribers before frame 0")
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = SimToRos2BridgeNode(args.npz, args.rate, args.loop, wait_sub_timeout_s=args.wait_sub_timeout)
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
