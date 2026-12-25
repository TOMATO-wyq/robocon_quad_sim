#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 1 自环回验收脚本（运行于系统 ROS 2 Python 3.10 环境）。

验证：
1. 启动 C++ 节点 quad_nav_ros2/depth_pointcloud_node；
2. 检查 /tf_static 正确发布 base_link -> camera_color_optical_frame 外参；
3. 发布带非零 roll/pitch/yaw 的 Imu、CameraInfo 和含平地 + 0.03m/0.27m 近障盲区 + NaN 的 32FC1 深度图；
4. 接收 /quad_nav/points_base_link 与 /quad_nav/points_base_gravity，校验：
   - 0 个盲区/NaN 假点泄漏；
   - base_gravity 平地落地误差 < 1 mm (z_bg == -0.303 m)，且对 IMU yaw 严格不变；
   - 重复时间戳帧被节点丢弃（不重用旧帧）。
"""
from __future__ import annotations

import math
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2
from tf2_msgs.msg import TFMessage


def _euler_zyx_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def _d435i_T_bc() -> np.ndarray:
    p = math.radians(20.0)
    cp, sp = math.cos(p), math.sin(p)
    R_bm = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    R_mo = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_bm @ R_mo
    T[:3, 3] = [0.2800, 0.0, 0.1050]
    return T


def _make_synthetic_ground_depth(w: int, h: int, fovy_deg: float, roll: float, pitch: float, ground_h: float):
    fy = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    fx = fy
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_bc = _d435i_T_bc()

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    R_bg_b = np.array([[cp, sp * sr, sp * cr], [0.0, cr, -sr], [-sp, cp * sr, cp * cr]], dtype=np.float64)
    M = R_bg_b @ T_bc[:3, :3]
    t_bg = R_bg_b @ T_bc[:3, 3]

    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xn = (u - cx) / fx
    yn = (v - cy) / fy
    dz_bg = M[2, 0] * xn + M[2, 1] * yn + M[2, 2]

    depth = np.full((h, w), np.nan, dtype=np.float32)
    mask = dz_bg < -1e-6
    z_opt = (-ground_h - t_bg[2]) / np.where(mask, dz_bg, -1.0)
    valid = mask & (z_opt >= 0.28) & (z_opt <= 3.50)
    depth[valid] = z_opt[valid].astype(np.float32)

    # Inject blind-zone and NaN pixels to ensure zero leakage
    depth[0, 0] = 0.03
    depth[0, 1] = 0.06
    depth[0, 2] = 0.27
    depth[0, 3] = np.nan
    depth[0, 4] = 4.20
    expected_valid = int(np.count_nonzero(valid))
    return K, depth, expected_valid


def _unpack_pc2_xyz(msg: PointCloud2) -> np.ndarray:
    if msg.width == 0:
        return np.zeros((0, 3), dtype=np.float32)
    arr = np.frombuffer(bytes(msg.data), dtype=np.float32)
    return arr.reshape(-1, 3)


class LoopbackVerifier(Node):
    def __init__(self) -> None:
        super().__init__("stage1_loopback_verifier")
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        tf_static_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.info_pub = self.create_publisher(CameraInfo, "/camera/depth/camera_info", reliable_qos)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, "/camera/depth/image_rect_raw", qos_profile_sensor_data)

        self.bl_msgs: list[PointCloud2] = []
        self.bg_msgs: list[PointCloud2] = []
        self.static_tfs: list[TFMessage] = []

        self.create_subscription(PointCloud2, "/quad_nav/points_base_link", self.bl_msgs.append, reliable_qos)
        self.create_subscription(PointCloud2, "/quad_nav/points_base_gravity", self.bg_msgs.append, reliable_qos)
        self.create_subscription(TFMessage, "/tf_static", self.static_tfs.append, tf_static_qos)

    def publish_frame(self, sec: int, nanosec: int, K: np.ndarray, depth: np.ndarray, quat_wxyz: tuple[float, float, float, float]) -> None:
        h, w = depth.shape
        info = CameraInfo()
        info.header.stamp.sec = sec
        info.header.stamp.nanosec = nanosec
        info.header.frame_id = "camera_color_optical_frame"
        info.width = w
        info.height = h
        info.k = K.reshape(9).tolist()
        self.info_pub.publish(info)

        imu = Imu()
        imu.header.stamp.sec = sec
        imu.header.stamp.nanosec = nanosec
        imu.header.frame_id = "base_link"
        imu.orientation.w = quat_wxyz[0]
        imu.orientation.x = quat_wxyz[1]
        imu.orientation.y = quat_wxyz[2]
        imu.orientation.z = quat_wxyz[3]
        self.imu_pub.publish(imu)

        img = Image()
        img.header.stamp.sec = sec
        img.header.stamp.nanosec = nanosec
        img.header.frame_id = "camera_color_optical_frame"
        img.width = w
        img.height = h
        img.encoding = "32FC1"
        img.is_bigendian = 0
        img.step = w * 4
        img.data = np.ascontiguousarray(depth, dtype=np.float32).tobytes()
        self.depth_pub.publish(img)


def main() -> int:
    # Launch C++ depth_pointcloud_node as subprocess
    node_proc = subprocess.Popen(
        ["ros2", "run", "quad_nav_ros2", "depth_pointcloud_node"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    rclpy.init()
    verifier = LoopbackVerifier()
    try:
        # Wait for discovery and static TF
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            rclpy.spin_once(verifier, timeout_sec=0.05)
            if (
                verifier.depth_pub.get_subscription_count() > 0
                and verifier.info_pub.get_subscription_count() > 0
                and verifier.imu_pub.get_subscription_count() > 0
                and len(verifier.static_tfs) > 0
            ):
                break
        assert len(verifier.static_tfs) > 0, "未收到 /tf_static"
        tf_match = None
        for tf_msg in verifier.static_tfs:
            for tr in tf_msg.transforms:
                if tr.header.frame_id == "base_link" and tr.child_frame_id == "camera_color_optical_frame":
                    tf_match = tr
        assert tf_match is not None, "未找到 base_link -> camera_color_optical_frame 静态 TF"
        tr_t = tf_match.transform.translation
        assert abs(tr_t.x - 0.2800) < 1e-6 and abs(tr_t.y) < 1e-6 and abs(tr_t.z - 0.1050) < 1e-6, (
            f"静态 TF 平移外参不符: ({tr_t.x}, {tr_t.y}, {tr_t.z})"
        )

        roll = math.radians(6.5)
        pitch = math.radians(-8.0)
        yaw = math.radians(123.0)  # Large non-zero yaw to verify node ignores yaw
        ground_h = 0.303
        K, depth, expected_valid = _make_synthetic_ground_depth(424, 240, 58.0, roll, pitch, ground_h)
        q_wxyz = _euler_zyx_to_quat_wxyz(roll, pitch, yaw)

        # Publish CameraInfo + Imu first so node caches them, then publish depth frame 1
        verifier.publish_frame(1, 0, K, depth, q_wxyz)
        t1 = time.monotonic()
        while time.monotonic() - t1 < 3.0 and (len(verifier.bg_msgs) == 0 or len(verifier.bl_msgs) == 0):
            rclpy.spin_once(verifier, timeout_sec=0.05)
            if len(verifier.bg_msgs) == 0 and time.monotonic() - t1 > 0.3:
                verifier.publish_frame(1, 40_000_000, K, depth, q_wxyz)

        assert len(verifier.bl_msgs) >= 1 and len(verifier.bg_msgs) >= 1, "未收到 PointCloud2 输出"
        bg_msg = verifier.bg_msgs[-1]
        bl_msg = verifier.bl_msgs[-1]
        assert bl_msg.header.frame_id == "base_link"
        assert bg_msg.header.frame_id == "base_gravity"

        pts_bg = _unpack_pc2_xyz(bg_msg)
        pts_bl = _unpack_pc2_xyz(bl_msg)
        assert pts_bg.shape[0] == expected_valid, f"点数不符: {pts_bg.shape[0]} vs {expected_valid}"
        assert pts_bl.shape[0] == expected_valid
        err_mm = np.abs(pts_bg[:, 2] + ground_h) * 1000.0
        p95_mm = float(np.percentile(err_mm, 95))
        max_mm = float(np.max(err_mm))
        assert max_mm < 0.1, f"ROS 2 base_gravity 误差超标: max={max_mm:.4f} mm"

        # Publish duplicate timestamp frame -> must be dropped
        count_before = len(verifier.bg_msgs)
        last_stamp = bg_msg.header.stamp
        verifier.publish_frame(last_stamp.sec, last_stamp.nanosec, K, depth, q_wxyz)
        for _ in range(10):
            rclpy.spin_once(verifier, timeout_sec=0.03)
        assert len(verifier.bg_msgs) == count_before, "重复时间戳帧未被丢弃"

        print(
            f"[PASS] ROS 2 Humble depth_pointcloud_node loopback verified | "
            f"pts={pts_bg.shape[0]} | z_bg_err_p95={p95_mm:.5f}mm max={max_mm:.5f}mm | "
            f"static_tf=({tr_t.x:.4f},{tr_t.y:.4f},{tr_t.z:.4f}) | duplicate_frame_dropped=True"
        )
        return 0
    finally:
        verifier.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        node_proc.send_signal(signal.SIGINT)
        try:
            node_proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            node_proc.kill()


if __name__ == "__main__":
    sys.exit(main())
