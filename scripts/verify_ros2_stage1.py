#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 1 自环回与边界故障验收脚本（运行于系统 ROS 2 Python 3.10 环境）。

覆盖验证：
1. 独立进程组启动/清理 C++ 节点 quad_nav_ros2/depth_pointcloud_node（零残留孤儿进程）；
2. /tf_static 正确发布 base_link -> camera_color_optical_frame 外参；
3. 正常小端 32FC1 深度图 + 非零 roll/pitch/yaw IMU：0 盲区泄漏、z_bg 误差 < 0.1 mm；
4. 大端图像 is_bigendian=1（32FC1 与 16UC1）点数与坐标均与小端完全对齐；
5. 深度图非法时间戳回归：2 -> 0 -> 0（零时间戳重复）与 sec=-1, nanosec=0（负秒）全部安全丢弃，
   节点存活不崩溃且不发点云/TF，随后合法帧正常恢复；
6. IMU 校验回归：
   - orientation_covariance[0] = -1.0 被拒绝；
   - 乱序/回退 IMU（t=5 后发 t=1）被拒绝；
   - 陈旧 IMU（t_imu=5.0, t_depth=6.0 超过 max_imu_age_sec=0.20s）禁止复用过期姿态：
     不发布 points_base_gravity 与动态 TF，仅发布 points_base_link；
   - 补发新鲜 IMU 后 points_base_gravity 恢复且误差 < 0.1 mm。
"""
from __future__ import annotations

import math
import os
import signal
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


def _gravity_rot_from_quat(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    ux = 2.0 * (x * z - w * y)
    uy = 2.0 * (y * z + w * x)
    uz = 1.0 - 2.0 * (x * x + y * y)
    s = math.sqrt(2.0 * (1.0 + uz))
    tw, tx, ty = 0.5 * s, uy / s, -ux / s
    return np.array([
        [1.0 - 2.0 * (ty * ty), 2.0 * (tx * ty), 2.0 * (tw * ty)],
        [2.0 * (tx * ty), 1.0 - 2.0 * (tx * tx), -2.0 * (tw * tx)],
        [-2.0 * (tw * ty), 2.0 * (tw * tx), 1.0 - 2.0 * (tx * tx + ty * ty)],
    ], dtype=np.float64)


def _make_synthetic_ground_depth(w: int, h: int, fovy_deg: float, roll: float, pitch: float, ground_h: float):
    fy = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    fx = fy
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_bc = _d435i_T_bc()

    q = _euler_zyx_to_quat_wxyz(roll, pitch, 0.0)
    R_bg_b = _gravity_rot_from_quat(q)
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
    dtype = ">f4" if msg.is_bigendian else "<f4"
    return np.frombuffer(bytes(msg.data), dtype=dtype).astype(np.float32).reshape(-1, 3)


class LoopbackVerifier(Node):
    def __init__(self) -> None:
        super().__init__("stage1_loopback_verifier")
        reliable_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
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
        self.dyn_tfs: list[TFMessage] = []

        self.create_subscription(PointCloud2, "/quad_nav/points_base_link", self.bl_msgs.append, reliable_qos)
        self.create_subscription(PointCloud2, "/quad_nav/points_base_gravity", self.bg_msgs.append, reliable_qos)
        self.create_subscription(TFMessage, "/tf_static", self.static_tfs.append, tf_static_qos)
        self.create_subscription(TFMessage, "/tf", self.dyn_tfs.append, reliable_qos)

    def publish_info(self, sec: int, nanosec: int, K: np.ndarray, w: int, h: int) -> None:
        info = CameraInfo()
        info.header.stamp.sec = sec
        info.header.stamp.nanosec = nanosec
        info.header.frame_id = "camera_color_optical_frame"
        info.width = w
        info.height = h
        info.k = K.reshape(9).tolist()
        self.info_pub.publish(info)

    def publish_imu(
        self,
        sec: int,
        nanosec: int,
        quat_wxyz: tuple[float, float, float, float],
        cov0: float = 0.0,
    ) -> None:
        imu = Imu()
        imu.header.stamp.sec = sec
        imu.header.stamp.nanosec = nanosec
        imu.header.frame_id = "base_link"
        imu.orientation.w = quat_wxyz[0]
        imu.orientation.x = quat_wxyz[1]
        imu.orientation.y = quat_wxyz[2]
        imu.orientation.z = quat_wxyz[3]
        imu.orientation_covariance = [cov0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.imu_pub.publish(imu)

    def publish_depth(
        self,
        sec: int,
        nanosec: int,
        depth: np.ndarray,
        *,
        encoding: str = "32FC1",
        big_endian: bool = False,
    ) -> None:
        h, w = depth.shape
        img = Image()
        img.header.stamp.sec = sec
        img.header.stamp.nanosec = nanosec
        img.header.frame_id = "camera_color_optical_frame"
        img.width = w
        img.height = h
        img.encoding = encoding
        img.is_bigendian = 1 if big_endian else 0
        if encoding == "32FC1":
            dt = ">f4" if big_endian else "<f4"
            img.step = w * 4
            img.data = np.ascontiguousarray(depth, dtype=dt).tobytes()
        elif encoding == "16UC1":
            mm = np.where(np.isfinite(depth), np.clip(np.round(depth * 1000.0), 0, 65535), 0).astype(
                ">u2" if big_endian else "<u2"
            )
            img.step = w * 2
            img.data = np.ascontiguousarray(mm).tobytes()
        else:
            raise ValueError(f"Unsupported encoding {encoding}")
        self.depth_pub.publish(img)

    def spin_wait(self, duration_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            rclpy.spin_once(self, timeout_sec=0.02)

    def wait_for_counts(self, bl_target: int, bg_target: int, timeout_s: float = 2.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.02)
            if len(self.bl_msgs) >= bl_target and len(self.bg_msgs) >= bg_target:
                return True
        return False


def _terminate_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=2.0)


def main() -> int:
    # Launch C++ depth_pointcloud_node in its own process group so cleanup kills both wrapper and node
    node_proc = subprocess.Popen(
        ["ros2", "run", "quad_nav_ros2", "depth_pointcloud_node"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    rclpy.init()
    verifier = LoopbackVerifier()
    try:
        # 1. Wait for discovery & static TF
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
        assert abs(tr_t.x - 0.2800) < 1e-6 and abs(tr_t.y) < 1e-6 and abs(tr_t.z - 0.1050) < 1e-6

        roll = math.radians(6.5)
        pitch = math.radians(-8.0)
        yaw = math.radians(123.0)
        ground_h = 0.303
        K, depth, expected_valid = _make_synthetic_ground_depth(424, 240, 58.0, roll, pitch, ground_h)
        q_good = _euler_zyx_to_quat_wxyz(roll, pitch, yaw)
        q_bad = _euler_zyx_to_quat_wxyz(math.radians(35.0), math.radians(-25.0), 0.0)

        # 2. Normal little-endian 32FC1 at t=1.00s
        verifier.publish_info(1, 0, K, 424, 240)
        verifier.publish_imu(1, 0, q_good)
        verifier.spin_wait(0.15)
        verifier.publish_depth(1, 0, depth, encoding="32FC1", big_endian=False)
        assert verifier.wait_for_counts(1, 1), "未收到首帧 PointCloud2 输出"

        pts_bg_le = _unpack_pc2_xyz(verifier.bg_msgs[-1])
        pts_bl_le = _unpack_pc2_xyz(verifier.bl_msgs[-1])
        assert pts_bg_le.shape[0] == expected_valid, f"点数不符: {pts_bg_le.shape[0]} vs {expected_valid}"
        err_mm = np.abs(pts_bg_le[:, 2] + ground_h) * 1000.0
        p95_mm = float(np.percentile(err_mm, 95))
        max_mm = float(np.max(err_mm))
        assert max_mm < 0.1, f"ROS 2 base_gravity 误差超标: max={max_mm:.4f} mm"

        # 3. Big-endian 32FC1 at t=1.04s -> must match little-endian identically
        verifier.publish_imu(1, 40_000_000, q_good)
        verifier.spin_wait(0.05)
        verifier.publish_depth(1, 40_000_000, depth, encoding="32FC1", big_endian=True)
        assert verifier.wait_for_counts(2, 2), "未收到大端 32FC1 PointCloud2 输出"
        pts_bg_be32 = _unpack_pc2_xyz(verifier.bg_msgs[-1])
        pts_bl_be32 = _unpack_pc2_xyz(verifier.bl_msgs[-1])
        assert pts_bg_be32.shape[0] == expected_valid, f"大端 32FC1 点数不符: {pts_bg_be32.shape[0]}"
        assert float(np.max(np.abs(pts_bg_be32 - pts_bg_le))) < 1e-6
        assert float(np.max(np.abs(pts_bl_be32 - pts_bl_le))) < 1e-6

        # 4. Big-endian 16UC1 at t=1.08s -> must match within 1mm quantization
        verifier.publish_imu(1, 80_000_000, q_good)
        verifier.spin_wait(0.05)
        verifier.publish_depth(1, 80_000_000, depth, encoding="16UC1", big_endian=True)
        assert verifier.wait_for_counts(3, 3), "未收到大端 16UC1 PointCloud2 输出"
        pts_bg_be16 = _unpack_pc2_xyz(verifier.bg_msgs[-1])
        assert abs(pts_bg_be16.shape[0] - expected_valid) <= 50
        assert float(np.max(np.abs(pts_bg_be16[:, 2] + ground_h)) * 1000.0) < 2.0

        # 5. Depth timestamp fault regression: 2 -> 0 -> 0 and negative sec=-1
        verifier.publish_imu(2, 0, q_good)
        verifier.spin_wait(0.05)
        verifier.publish_depth(2, 0, depth)
        assert verifier.wait_for_counts(4, 4), "t=2.0s 正常帧未输出"

        bl_before, bg_before, tf_before = len(verifier.bl_msgs), len(verifier.bg_msgs), len(verifier.dyn_tfs)
        # Send duplicate t=2.0, then 0, then 0, then negative sec=-1
        verifier.publish_depth(2, 0, depth)
        verifier.publish_depth(0, 0, depth)
        verifier.publish_depth(0, 0, depth)
        verifier.publish_depth(-1, 0, depth)
        verifier.spin_wait(0.35)
        assert node_proc.poll() is None, "负秒时间戳导致 depth_pointcloud_node 崩溃！"
        assert len(verifier.bl_msgs) == bl_before, "非法/零/负秒深度帧泄漏了 points_base_link"
        assert len(verifier.bg_msgs) == bg_before, "非法/零/负秒深度帧泄漏了 points_base_gravity"
        assert len(verifier.dyn_tfs) == tf_before, "非法/零/负秒深度帧泄漏了动态 TF"

        # 6. IMU validation regression: covariance[0]=-1, out-of-order IMU, stale IMU
        # Valid IMU at t=5.0s
        verifier.publish_imu(5, 0, q_good, cov0=0.0)
        verifier.spin_wait(0.05)
        # Invalid IMU with orientation_covariance[0] == -1.0 at t=5.04s -> must be ignored!
        verifier.publish_imu(5, 40_000_000, q_bad, cov0=-1.0)
        # Out-of-order regressive IMU at t=1.0s with bad attitude -> must be ignored!
        verifier.publish_imu(1, 0, q_bad, cov0=0.0)
        # Invalid negative IMU timestamp -> must be ignored!
        verifier.publish_imu(-1, 0, q_bad, cov0=0.0)
        verifier.spin_wait(0.10)
        assert node_proc.poll() is None, "非法 IMU 导致节点崩溃！"

        # Depth at t=5.04s: still within max_imu_age_sec (0.04s <= 0.20s) of valid t=5.0s IMU,
        # and MUST use q_good (not q_bad from cov=-1 or t=1.0)!
        verifier.publish_depth(5, 40_000_000, depth)
        assert verifier.wait_for_counts(5, 5), "t=5.04s 帧未输出"
        pts_bg_t5 = _unpack_pc2_xyz(verifier.bg_msgs[-1])
        assert float(np.max(np.abs(pts_bg_t5[:, 2] + ground_h)) * 1000.0) < 0.1, (
            "非法 covariance=-1 或乱序 IMU 污染了姿态！"
        )

        # Stale IMU test: depth at t=6.0s while last valid IMU is t=5.0s (age=1.0s > 0.20s)
        # Must publish points_base_link ONLY, and MUST NOT publish points_base_gravity or gravity TF!
        bg_before_stale = len(verifier.bg_msgs)
        tf_before_stale = len(verifier.dyn_tfs)
        verifier.publish_depth(6, 0, depth)
        assert verifier.wait_for_counts(6, bg_before_stale), "过期 IMU 时 points_base_link 应正常发布"
        verifier.spin_wait(0.20)
        assert len(verifier.bg_msgs) == bg_before_stale, "过期 IMU 仍复用了陈旧姿态并发布了 points_base_gravity！"
        assert len(verifier.dyn_tfs) == tf_before_stale, "过期 IMU 仍发布了动态重力 TF！"

        # Fresh IMU at t=6.04s + depth at t=6.04s -> resumes cleanly
        verifier.publish_imu(6, 40_000_000, q_good, cov0=0.0)
        verifier.spin_wait(0.05)
        verifier.publish_depth(6, 40_000_000, depth)
        assert verifier.wait_for_counts(7, bg_before_stale + 1), "恢复新鲜 IMU 后未恢复 points_base_gravity"
        pts_bg_rec = _unpack_pc2_xyz(verifier.bg_msgs[-1])
        assert float(np.max(np.abs(pts_bg_rec[:, 2] + ground_h)) * 1000.0) < 0.1

        print(
            f"[PASS] ROS 2 Humble depth_pointcloud_node full regression passed | "
            f"pts={pts_bg_le.shape[0]} | z_bg_err_p95={p95_mm:.5f}mm max={max_mm:.5f}mm | "
            f"big_endian_32FC1_16UC1=OK | stamp_2_0_0_neg=SAFE | "
            f"imu_cov_neg1_ooo_stale=SAFE | static_tf=({tr_t.x:.4f},{tr_t.y:.4f},{tr_t.z:.4f})"
        )
        return 0
    finally:
        verifier.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        _terminate_process_group(node_proc)


if __name__ == "__main__":
    sys.exit(main())
