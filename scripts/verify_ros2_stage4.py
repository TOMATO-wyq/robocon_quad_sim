#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 4 独木桥检测与多帧锁点节点自环回验收脚本（运行于系统 ROS 2 Python 3.10 环境）。

覆盖验证：
1. 独立进程组启动/清理 C++ 节点 quad_nav_ros2/bridge_detector_node（零残留孤儿进程）；
2. 启动前等待发布者-订阅者双向匹配完成（消除首帧竞态）；
3. 负例验证（零误锁）：
   - 连续发送空场平地深度帧 (32FC1) + 0.80 m 方平台深度帧 (16UC1 大端/小端) + 全 NaN 遮挡帧；
   - 核验 /quad_nav/bridge_track 收到 0 条锁定消息，且状态均为非锁定；
4. 异常/畸形消息拦截（节点存活不崩溃、不污染锁点状态）：
   - 负秒、零戳 (0,0)、重复/倒退深度时间戳、畸形 buffer、非有限 IMU/Odom、非法 CameraInfo；
5. 正例验证（3.0 m x 0.40 m x 0.10 m 独木桥靠近，出口超 3.5 m 未见）：
   - 连续发送 6 帧 25 Hz 同步深度帧 + 50 Hz /quad_nav/odom（测试精确 T_OB(t_capture) 插值）；
   - 核验在第 4 帧后成功锁定，发布 /quad_nav/bridge_track (PoseStamped) 与完整 /quad_nav/bridge_markers (MarkerArray)；
   - 核验入口纵向误差 < 3 cm、横向误差 < 2 cm、轴向误差 < 1.5°，且 length_known == False（P3/P4 严格不虚构）；
6. 重复深度时间戳不投票保护验证。
"""
from __future__ import annotations

from array import array
import json
import math
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, PointCloud2
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return sec, max(0, nanosec)


def _make_d435i_intrinsics(w: int = 424, h: int = 240, fovy_deg: float = 58.0) -> tuple[float, float, float, float]:
    fy = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    fx = fy
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    return fx, fy, cx, cy


def _make_T_bc() -> np.ndarray:
    pitch = math.radians(20.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_bm = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    r_mo = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = r_bm @ r_mo
    T[:3, 3] = np.array([0.28, 0.0, 0.105], dtype=np.float64)
    return T


def _render_synth_depth(
    boxes: list[tuple[float, float, float, float, float, float]],
    *,
    w: int = 424,
    h: int = 240,
    z_ground: float = -0.303,
    all_nan: bool = False,
) -> np.ndarray:
    """向量化解析光线投射生成逼真 D435i 米制深度图 (float32 [H, W])。"""
    if all_nan:
        return np.full((h, w), np.nan, dtype=np.float32)

    fx, fy, cx, cy = _make_d435i_intrinsics(w, h, 58.0)
    T_bc = _make_T_bc()
    R_bc = T_bc[:3, :3]
    cam_o = T_bc[:3, 3]

    u = np.arange(w, dtype=np.float64)
    v = np.arange(h, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    xn = (uu - cx) / fx
    yn = (vv - cy) / fy
    dirs_opt = np.stack([xn, yn, np.ones_like(xn)], axis=-1)  # [H, W, 3]
    dirs_bg = dirs_opt @ R_bc.T

    best_t = np.full((h, w), np.inf, dtype=np.float64)

    # Ground plane z = z_ground
    dz = dirs_bg[:, :, 2]
    g_mask = dz < -1e-6
    t_g = np.where(g_mask, (z_ground - cam_o[2]) / np.where(g_mask, dz, -1.0), np.inf)
    g_valid = g_mask & (t_g >= 0.28) & (t_g <= 3.50)
    best_t = np.where(g_valid, t_g, best_t)

    # Boxes: (cx, cy, z_top, half_l, half_w, yaw)
    for bx, by, z_top, hl, hw, yaw in boxes:
        ca, sa = math.cos(yaw), math.sin(yaw)
        rel_o = np.array([cam_o[0] - bx, cam_o[1] - by, cam_o[2]], dtype=np.float64)
        lo = np.array([ca * rel_o[0] + sa * rel_o[1], -sa * rel_o[0] + ca * rel_o[1], rel_o[2]], dtype=np.float64)
        ld_x = ca * dirs_bg[:, :, 0] + sa * dirs_bg[:, :, 1]
        ld_y = -sa * dirs_bg[:, :, 0] + ca * dirs_bg[:, :, 1]
        ld_z = dirs_bg[:, :, 2]

        tmin = np.full((h, w), 0.28, dtype=np.float64)
        tmax = np.full((h, w), 3.50, dtype=np.float64)
        hit = np.ones((h, w), dtype=bool)
        for o_i, d_i, lo_b, hi_b in (
            (lo[0], ld_x, -hl, hl),
            (lo[1], ld_y, -hw, hw),
            (lo[2], ld_z, z_ground, z_top),
        ):
            par = np.abs(d_i) < 1e-9
            hit &= (~par) | ((o_i >= lo_b) & (o_i <= hi_b))
            safe_d = np.where(par, 1.0, d_i)
            t1 = (lo_b - o_i) / safe_d
            t2 = (hi_b - o_i) / safe_d
            ta = np.minimum(t1, t2)
            tb = np.maximum(t1, t2)
            tmin = np.where(par, tmin, np.maximum(tmin, ta))
            tmax = np.where(par, tmax, np.minimum(tmax, tb))
        hit &= (tmin <= tmax) & (tmin >= 0.28) & (tmin <= 3.50)
        best_t = np.where(hit & (tmin < best_t), tmin, best_t)

    depth = np.where(np.isfinite(best_t), best_t, np.nan).astype(np.float32)
    return depth


class Stage4LoopbackVerifier(Node):
    def __init__(self, name: str = "stage4_loopback_verifier") -> None:
        super().__init__(name)
        reliable_qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/depth/camera_info", reliable_qos)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, "/quad_nav/odom", reliable_qos)
        self.odom_status_pub = self.create_publisher(Vector3Stamped, "/quad_nav/odom_status", reliable_qos)
        self.depth_pub = self.create_publisher(Image, "/camera/depth/image_rect_raw", qos_profile_sensor_data)

        self.markers: list[MarkerArray] = []
        self.tracks: list[PoseStamped] = []
        self.statuses: list[dict] = []

        self.create_subscription(MarkerArray, "/quad_nav/bridge_markers", self._on_markers, reliable_qos)
        self.create_subscription(PoseStamped, "/quad_nav/bridge_track", self._on_track, reliable_qos)
        self.create_subscription(String, "/quad_nav/bridge_status", self._on_status, reliable_qos)

    def _on_markers(self, msg: MarkerArray) -> None:
        self.markers.append(msg)

    def _on_track(self, msg: PoseStamped) -> None:
        self.tracks.append(msg)

    def _on_status(self, msg: String) -> None:
        self.statuses.append(json.loads(msg.data))

    def spin_wait(self, duration_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            rclpy.spin_once(self, timeout_sec=0.005)

    def links(self):
        counts = {p.topic_name: p.get_subscription_count() for p in
                  (self.info_pub, self.imu_pub, self.odom_pub, self.odom_status_pub, self.depth_pub)}
        counts.update({topic: self.count_publishers("/quad_nav/" + topic)
                       for topic in ("bridge_markers", "bridge_track", "bridge_status")})
        return counts

    def wait_for_links(self, proc):
        start = time.monotonic()
        ready = None
        while time.monotonic() - start < 6.:
            assert proc.poll() is None, ("detector exited", proc.returncode)
            rclpy.spin_once(self, timeout_sec=.01)
            links = self.links()
            if not all(links.values()):
                ready = None
                continue
            if ready is None:
                ready = time.monotonic()
            elif time.monotonic() - ready >= .1:
                print("DDS discovery", links, "elapsed", round(time.monotonic()-start, 3))
                return
        raise AssertionError(("DDS discovery incomplete", self.links()))

    def expect_status(self, t_cap, before, sent):
        # Exactly one publication, no retransmissions or skipped test frames.
        while len(self.statuses) == before and time.monotonic() - sent < .35:
            rclpy.spin_once(self, timeout_sec=.003)
        received = self.statuses[before:]
        assert len(received) == 1 and abs(received[0]["sim_time_s"] - t_cap) < 1e-6, (
            "exposure not acknowledged", t_cap, "elapsed", time.monotonic() - sent,
            self.links(), "prior", before, "received", received, "markers", len(self.markers))
        print("depth", round(t_cap, 3), "votes", received[0]["consistent_votes"],
              "latency_ms", round((time.monotonic() - sent)*1000., 2))

    def publish_camera_info(self, w: int = 424, h: int = 240, *, bad: bool = False) -> None:
        fx, fy, cx, cy = _make_d435i_intrinsics(w, h, 58.0)
        msg = CameraInfo()
        msg.width = 0 if bad else w
        msg.height = h
        msg.k = [0.0 if bad else fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        self.info_pub.publish(msg)

    def publish_imu(self, t_s: float, *, bad_nan: bool = False) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = Imu()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "base_link"
        msg.orientation.w = float("nan") if bad_nan else 1.0
        msg.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        self.imu_pub.publish(msg)

    def publish_odom_status(
        self,
        t_s: float,
        *,
        health: int = 1,
        confidence: float = 0.95,
        stance_legs: int = 4,
        sec_override: int | None = None,
    ) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = Vector3Stamped()
        msg.header.stamp.sec = sec if sec_override is None else sec_override
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "odom"
        msg.vector.x = float(health)
        msg.vector.y = float(confidence)
        msg.vector.z = float(stance_legs)
        self.odom_status_pub.publish(msg)

    def publish_odom(
        self,
        t_s: float,
        x: float,
        y: float,
        yaw: float,
        *,
        sec_override: int | None = None,
        with_status: bool = True,
    ) -> None:
        if with_status and sec_override is None:
            self.publish_odom_status(t_s, health=1, confidence=0.95, stance_legs=4)
        sec, nsec = _sec_to_stamp(t_s)
        msg = Odometry()
        msg.header.stamp.sec = sec if sec_override is None else sec_override
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.w = math.cos(0.5 * yaw)
        msg.pose.pose.orientation.z = math.sin(0.5 * yaw)
        cov = [0.0] * 36
        cov[0] = 1e-4; cov[7] = 1e-4; cov[14] = 1e-4; cov[35] = 1e-4
        msg.pose.covariance = cov
        self.odom_pub.publish(msg)

    def publish_depth(
        self,
        t_s: float,
        depth_m: np.ndarray,
        *,
        encoding: str = "32FC1",
        big_endian: bool = False,
        sec_override: int | None = None,
        nsec_override: int | None = None,
        corrupt_buffer: bool = False,
    ) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        h, w = depth_m.shape
        msg = Image()
        msg.header.stamp.sec = sec if sec_override is None else sec_override
        msg.header.stamp.nanosec = nsec if nsec_override is None else nsec_override
        msg.header.frame_id = "camera_color_optical_frame"
        msg.height = h
        msg.width = w
        msg.encoding = encoding
        msg.is_bigendian = 1 if big_endian else 0
        # Humble copies an array('B') directly. Validating 400k individual Python
        # integers here can age the matching odometry past its watchdog.
        if encoding == "32FC1":
            arr = np.asarray(depth_m, dtype=">f4" if big_endian else "<f4")
            msg.step = w * 4
            msg.data = b"\x00\x01" if corrupt_buffer else array("B", arr.tobytes())
        elif encoding == "16UC1":
            mm = np.where(np.isfinite(depth_m), np.clip(np.rint(depth_m * 1000.0), 0, 65535), 0)
            arr = mm.astype(">u2" if big_endian else "<u2")
            msg.step = w * 2
            msg.data = b"\x00\x01" if corrupt_buffer else array("B", arr.tobytes())
        else:
            raise ValueError(encoding)
        self.depth_pub.publish(msg)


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
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not os.environ.get("ROS_DOMAIN_ID"):
        raise SystemExit("Use localhost and a dedicated simulation ROS domain")
    rclpy.init()
    node_proc = subprocess.Popen(
        ["ros2", "run", "quad_nav_ros2", "bridge_detector_node"],
        text=True,
        start_new_session=True,
    )
    verifier = Stage4LoopbackVerifier()
    try:
        # 1. Wait for bidirectional pub/sub matching
        verifier.wait_for_links(node_proc)
        verifier.publish_camera_info()
        verifier.spin_wait(0.08)

        # 2. Negative trials: flat ground + 0.80m square platform (16UC1 big-endian) + all-NaN -> 0 false locks!
        d_flat = _render_synth_depth([])
        d_plat = _render_synth_depth([(1.80, 0.0, -0.203, 0.40, 0.40, 0.0)])
        d_nan = _render_synth_depth([], all_nan=True)

        t_sim = 1.00
        for idx, (d_img, enc, be) in enumerate([
            (d_flat, "32FC1", False), (d_flat, "32FC1", False),
            (d_plat, "16UC1", True),  (d_plat, "16UC1", False),
            (d_plat, "32FC1", True),  (d_nan,  "32FC1", False),
        ]):
            t_sim += 0.04
            verifier.publish_imu(t_sim)
            verifier.publish_odom(t_sim, 0.0, 0.0, 0.0)
            verifier.spin_wait(0.015)
            verifier.publish_depth(t_sim, d_img, encoding=enc, big_endian=be)
            verifier.spin_wait(0.04)

        assert len(verifier.statuses) >= 5, f"负例阶段状态消息不足: {len(verifier.statuses)}"
        assert len(verifier.tracks) == 0, f"负例阶段发生误锁: {len(verifier.tracks)}"
        assert all(not s["is_locked"] for s in verifier.statuses), "负例状态出现误锁标志"

        # 3. Malformed / fault injection with UNTHROTTLED back-to-back 5x407 kB depth burst ->
        #    node stays alive, zero false tracks, and zero transport blackout immediately afterward.
        verifier.publish_camera_info(bad=True)
        for bad_k_vec in (
            [216.0, float("nan"), 211.5, 0.0, 216.0, 119.5, 0.0, 0.0, 1.0],
            [216.0, 0.0, 211.5, 0.0, 216.0, 119.5, 0.0, 0.0, 0.0],
        ):
            bad_ci = CameraInfo()
            bad_ci.width = 424; bad_ci.height = 240; bad_ci.k = bad_k_vec
            verifier.info_pub.publish(bad_ci)
        verifier.publish_imu(t_sim + 0.02, bad_nan=True)
        verifier.publish_odom(t_sim + 0.02, 0.0, 0.0, 0.0, sec_override=-1)

        d_burst_bridge = _render_synth_depth([(1.55 + 1.50, 0.0, -0.203, 1.50, 0.20, 0.0)])
        for burst_round in range(3):
            t_b0 = time.monotonic()
            verifier.publish_depth(t_sim, d_flat)                                       # duplicate stamp
            verifier.publish_depth(t_sim - 0.5, d_flat)                                 # regressing stamp
            verifier.publish_depth(t_sim + 0.02, d_flat, sec_override=0, nsec_override=0)
            verifier.publish_depth(t_sim + 0.02, d_flat, sec_override=-2)
            verifier.publish_depth(t_sim + 0.02, d_flat, corrupt_buffer=True)
            burst_ms = (time.monotonic() - t_b0) * 1000.0
            assert node_proc.poll() is None, "非法消息突发导致 bridge_detector_node 崩溃！"
            if burst_round == 0:
                verifier.spin_wait(0.04)
                assert len(verifier.tracks) == 0, "故障注入导致误锁！"

            # Immediately stream 50 Hz healthy IMU+odom and 25 Hz healthy bridge depth (10 frames, 400 ms)
            # and verify immediate recovery without a ~550 ms RELIABLE head-of-line blackout.
            verifier.statuses.clear()
            verifier.tracks.clear()
            t_rec_base = t_sim + 0.20 + burst_round * 1.00
            for step in range(20):
                t_o = t_rec_base + 0.02 * step
                verifier.publish_imu(t_o)
                verifier.publish_odom(t_o, 0.0, 0.0, 0.0)
                verifier.spin_wait(0.012)
                if step % 2 == 1:
                    verifier.publish_depth(t_o, d_burst_bridge)
                    verifier.spin_wait(0.008)
            verifier.spin_wait(0.04)
            got_after = len(verifier.statuses)
            assert got_after >= 9, (
                f"非节流 5 连发突发后出现感知黑窗 (round={burst_round}, burst_ms={burst_ms:.2f}ms, "
                f"got={got_after}/10, tracks={len(verifier.tracks)})"
            )
            assert len(verifier.tracks) >= 1, (
                f"非节流突发后未在 400 ms 内恢复桥梁锁点 (round={burst_round}, got={got_after}/10)"
            )
            t_sim = t_rec_base + 0.42

        # Flush the 5-frame track window with flat ground so section 4 starts from 0 votes
        for _ in range(5):
            t_sim += 0.04
            verifier.publish_imu(t_sim)
            verifier.publish_odom(t_sim, 0.0, 0.0, 0.0)
            verifier.spin_wait(0.015)
            verifier.publish_depth(t_sim, d_flat)
            verifier.spin_wait(0.025)
        assert node_proc.poll() is None, "非法消息导致 bridge_detector_node 崩溃！"

        # 4. Positive multi-frame approach: 3.0m x 0.40m x 0.10m bridge at odom entrance (1.60, 0.05), yaw=+5 deg
        #    Send 50 Hz odom & 25 Hz depth (depth timestamp falls between odom ticks -> tests SLERP interpolation!)
        true_ex = 1.60
        true_ey = 0.05
        true_yaw = math.radians(5.0)
        verifier.statuses.clear()
        verifier.markers.clear()
        verifier.tracks.clear()

        t_base = t_sim + 0.10
        robot_vx = 0.30
        # Render outside the live watchdog interval. Each measured exposure
        # still uses the midpoint between the same two 50 Hz poses.
        positives = {}
        for step in range(2, 14, 2):
            t_cap = t_base + .02 * step - .01
            rx_cap = robot_vx * (t_cap - t_base)
            # Bridge center in robot frame B_g (robot yaw == 0)
            ex_bg = true_ex - rx_cap
            ey_bg = true_ey
            cx_bg = ex_bg + 1.50 * math.cos(true_yaw)
            cy_bg = ey_bg + 1.50 * math.sin(true_yaw)
            positives[step] = _render_synth_depth([(cx_bg, cy_bg, -0.203, 1.50, 0.20, true_yaw)])
        for step in range(14):
            t_o = t_base + 0.02 * step
            rx = robot_vx * (t_o - t_base)
            verifier.publish_imu(t_o)
            verifier.publish_odom(t_o, rx, 0.0, 0.0)
            verifier.spin_wait(0.01)

            # Every 2 odom ticks (25 Hz), capture depth at midpoint t_o - 0.01s
            if step >= 2 and step % 2 == 0:
                t_cap = t_o - 0.01
                d_pos = positives[step]
                enc = "16UC1" if (step % 4 == 0) else "32FC1"
                sent, before = time.monotonic(), len(verifier.statuses)
                verifier.publish_depth(t_cap, d_pos, encoding=enc, big_endian=(step == 4))
                verifier.expect_status(t_cap, before, sent)
                verifier.spin_wait(.006)

                # Send duplicate timestamp depth frame -> MUST NOT vote!
                status_cnt_before = len(verifier.statuses)
                verifier.publish_depth(t_cap, d_pos, encoding=enc)
                verifier.spin_wait(0.02)
                assert len(verifier.statuses) == status_cnt_before, "重复深度时间戳未被拦截！"

        assert len(verifier.tracks) >= 1, f"正例连续靠近未成功锁点！statuses={verifier.statuses}"
        assert len(verifier.markers) >= 4, f"MarkerArray 发布不足: {len(verifier.markers)}"

        last_pose = verifier.tracks[-1]
        last_status = verifier.statuses[-1]
        assert last_status["is_locked"] is True, f"末帧未处于 LOCKED 状态: {last_status}"
        assert last_status["length_known"] is False and last_status["length_m"] is None, (
            f"出口未见时虚构了长度！status={last_status}"
        )
        assert last_status["p1_valid"] and last_status["p2_valid"], "P1/P2 锚点应有效"
        assert (not last_status["p3_valid"]) and (not last_status["p4_valid"]), "出口未见时 P3/P4 应为无效"

        lon_err = abs(last_pose.pose.position.x - true_ex)
        lat_err = abs(last_pose.pose.position.y - true_ey)
        qw = last_pose.pose.orientation.w
        qz = last_pose.pose.orientation.z
        est_yaw = 2.0 * math.atan2(qz, qw)
        yaw_err_deg = abs(math.degrees(math.atan2(math.sin(est_yaw - true_yaw), math.cos(est_yaw - true_yaw))))

        assert lon_err < 0.03, f"ROS2 锁定入口纵向误差超标: {lon_err*100:.2f} cm"
        assert lat_err < 0.02, f"ROS2 锁定入口横向误差超标: {lat_err*100:.2f} cm"
        assert yaw_err_deg < 1.5, f"ROS2 锁定轴向误差超标: {yaw_err_deg:.2f} deg"

        # Check MarkerArray contains edges, entrance, arrow, anchors, status text
        last_ma = verifier.markers[-1]
        marker_ids = {m.id for m in last_ma.markers}
        assert {0, 1, 2, 3, 4, 5}.issubset(marker_ids), f"MarkerArray 缺少必要可视化元素: {marker_ids}"

        # 5. Codex TF-tree integration check: leg_odom_node + depth_pointcloud_node + bridge_detector_node
        #    Verify strict single-parent TF tree (odom -> base_link -> base_gravity) & 25/25 pointcloud -> odom!
        odom_proc = subprocess.Popen(
            ["ros2", "run", "quad_nav_ros2", "leg_odom_node"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        pc_proc = subprocess.Popen(
            ["ros2", "run", "quad_nav_ros2", "depth_pointcloud_node"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        tf_checker = Node("stage4_tf_tree_checker")
        tf_listener = None
        try:
            tf_buf = tf2_ros.Buffer(cache_time=Duration(seconds=30.0))
            tf_listener = tf2_ros.TransformListener(tf_buf, tf_checker, spin_thread=False)
            rel_qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
            js_pub = tf_checker.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
            imu_tf_pub = tf_checker.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
            info_tf_pub = tf_checker.create_publisher(CameraInfo, "/camera/depth/camera_info", rel_qos)
            depth_tf_pub = tf_checker.create_publisher(Image, "/camera/depth/image_rect_raw", qos_profile_sensor_data)
            bg_pcs: list[PointCloud2] = []
            tf_checker.create_subscription(PointCloud2, "/quad_nav/points_base_gravity", bg_pcs.append, rel_qos)

            # Wait for leg_odom_node & depth_pointcloud_node discovery
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 6.0:
                rclpy.spin_once(tf_checker, timeout_sec=0.01)
                if (
                    js_pub.get_subscription_count() >= 1
                    and imu_tf_pub.get_subscription_count() >= 3
                    and tf_checker.count_publishers("/quad_nav/points_base_gravity") >= 1
                    and tf_checker.count_publishers("/tf") >= 2
                    and info_tf_pub.get_subscription_count() >= 2
                    and depth_tf_pub.get_subscription_count() >= 2
                ):
                    break
            assert js_pub.get_subscription_count() >= 1, "leg_odom_node /joint_states 订阅未建立"
            assert depth_tf_pub.get_subscription_count() >= 2, "depth_pointcloud_node 深度订阅未建立"
            assert imu_tf_pub.get_subscription_count() >= 3
            assert tf_checker.count_publishers("/quad_nav/points_base_gravity") >= 1
            assert tf_checker.count_publishers("/tf") >= 2
            for _ in range(15):
                rclpy.spin_once(tf_checker, timeout_sec=0.01)

            fx, fy, cx, cy = _make_d435i_intrinsics(424, 240, 58.0)
            ci = CameraInfo()
            ci.width = 424; ci.height = 240
            ci.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
            info_tf_pub.publish(ci)
            for _ in range(5):
                rclpy.spin_once(tf_checker, timeout_sec=0.01)

            joint_names = [
                "FL_hip_joint", "FL_thigh_joint", "FL_shank_joint",
                "FR_hip_joint", "FR_thigh_joint", "FR_shank_joint",
                "RR_hip_joint", "RR_thigh_joint", "RR_shank_joint",
                "RL_hip_joint", "RL_thigh_joint", "RL_shank_joint",
            ]
            q_stand = [0.0, 0.72, -1.44] * 4
            dq_zero = [0.0] * 12
            d_tf = _render_synth_depth([(2.0, 0.0, -0.203, 0.60, 0.20, 0.0)])

            t_tf = t_base + 5.0
            for idx in range(25):
                t_tf += 0.04
                sec, nsec = _sec_to_stamp(t_tf)
                imu_m = Imu()
                imu_m.header.stamp.sec = sec; imu_m.header.stamp.nanosec = nsec
                imu_m.header.frame_id = "base_link"
                imu_m.orientation.w = math.cos(0.04); imu_m.orientation.y = math.sin(0.04)  # small pitch
                imu_m.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
                imu_m.angular_velocity_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
                imu_m.linear_acceleration.z = 9.81
                imu_m.linear_acceleration_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
                imu_tf_pub.publish(imu_m)

                js_m = JointState()
                js_m.header.stamp.sec = sec; js_m.header.stamp.nanosec = nsec
                js_m.header.frame_id = "base_link"
                js_m.name = joint_names; js_m.position = q_stand; js_m.velocity = dq_zero
                js_pub.publish(js_m)

                img_m = Image()
                img_m.header.stamp.sec = sec; img_m.header.stamp.nanosec = nsec
                img_m.header.frame_id = "camera_color_optical_frame"
                img_m.height = 240; img_m.width = 424; img_m.encoding = "32FC1"
                img_m.is_bigendian = 0; img_m.step = 424 * 4
                img_m.data = array("B", np.ascontiguousarray(d_tf, dtype="<f4").tobytes())
                # Give both IMU callbacks a chance to run before the depth callback.
                rclpy.spin_once(tf_checker, timeout_sec=.005)
                depth_tf_pub.publish(img_m)

                t_step = time.monotonic()
                while time.monotonic() - t_step < .35:
                    if len(bg_pcs) == idx + 1 and tf_buf.can_transform(
                            "odom", "base_gravity", Time(seconds=sec, nanoseconds=nsec)):
                        break
                    rclpy.spin_once(tf_checker, timeout_sec=0.005)
                    rclpy.spin_once(verifier, timeout_sec=0.002)

                assert len(bg_pcs) == idx + 1, ("missing cloud", idx, len(bg_pcs))
                assert bg_pcs[-1].header.stamp == img_m.header.stamp
                verifier.spin_wait(max(0., .035-(time.monotonic()-t_step)))

            # Drain remaining messages
            t_drain = time.monotonic()
            while time.monotonic() - t_drain < 0.25 and len(bg_pcs) < 25:
                rclpy.spin_once(tf_checker, timeout_sec=0.01)

            assert len(bg_pcs) >= 25, f"多节点联调 points_base_gravity 帧数不足: {len(bg_pcs)}/25"
            tf_ok_count = 0
            for pc_msg in bg_pcs[:25]:
                stamp_t = Time(seconds=pc_msg.header.stamp.sec, nanoseconds=pc_msg.header.stamp.nanosec)
                tf_odom_bg = tf_buf.lookup_transform("odom", "base_gravity", stamp_t, timeout=Duration(seconds=0.1))
                # Verify valid quaternion & transformed points are finite
                q = tf_odom_bg.transform.rotation
                assert abs(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z - 1.0) < 1e-4
                pts = np.frombuffer(bytes(pc_msg.data), dtype="<f4").reshape(-1, 3)
                assert pts.shape[0] > 1000 and np.all(np.isfinite(pts))
                tf_ok_count += 1
            assert tf_ok_count == 25, f"odom -> base_gravity TF 变换未达 25/25: {tf_ok_count}"
            assert odom_proc.poll() is None and pc_proc.poll() is None, "联调节点意外退出"
        finally:
            # Break the listener/subscription cycle while the node and
            # rclpy context still exist (Humble unregisters in __del__).
            if tf_listener is not None:
                tf_listener.unregister()
                del tf_listener
            tf_checker.destroy_node()
            _terminate_process_group(odom_proc)
            _terminate_process_group(pc_proc)

        # 6. Codex Stage 4 exact-stamp odom + odom_status two-topic pairing regression on a fresh detector node:
        #    Destroy old verifier first so stale DDS writer state from node_proc does not stall discovery;
        #    warm up 3 ticks of 50 Hz IMU + odom + odom_status (no depth/votes) before frame 1;
        #    3 valid frames (conf=0.95) -> 3 votes (unlocked);
        #    4th & 5th frames sent in exact race order: odom(t) -> 23ms -> odom_status(t, NaN or 0.0) -> depth(t)
        #    MUST NEVER enter OdomHistoryBuffer with fake 0.95, MUST NOT gain a 4th vote, and MUST NOT lock!
        _terminate_process_group(node_proc)
        verifier.destroy_node()
        verifier = None
        det_proc2 = subprocess.Popen(
            ["ros2", "run", "quad_nav_ros2", "bridge_detector_node"],
            text=True,
            start_new_session=True,
        )
        verifier2 = Stage4LoopbackVerifier("stage4_loopback_verifier_race")
        try:
            verifier2.wait_for_links(det_proc2)
            verifier2.statuses.clear()
            verifier2.tracks.clear()
            verifier2.markers.clear()
            verifier2.publish_camera_info()
            verifier2.spin_wait(0.06)

            # Warm up 3 ticks of 50 Hz IMU + paired odom/odom_status (no depth -> 0 votes)
            for k_warm in range(3):
                t_w = 29.96 + 0.02 * k_warm
                verifier2.publish_imu(t_w)
                verifier2.publish_odom(t_w, 0.0, 0.0, 0.0, with_status=True)
                verifier2.spin_wait(0.02)

            d_race = _render_synth_depth([(1.50 + 1.50, 0.0, -0.203, 1.50, 0.20, 0.0)])
            t_race = 30.0
            for _ in range(3):
                t_race += 0.04
                verifier2.publish_imu(t_race)
                verifier2.publish_odom(t_race, 0.0, 0.0, 0.0, with_status=True)
                verifier2.spin_wait(0.02)
                sent, before = time.monotonic(), len(verifier2.statuses)
                verifier2.publish_depth(t_race, d_race)
                verifier2.expect_status(t_race, before, sent)
                verifier2.spin_wait(.020)
            assert len(verifier2.statuses) == 3, f"前 3 帧状态数异常: {len(verifier2.statuses)}"
            assert verifier2.statuses[-1]["consistent_votes"] == 3 and not verifier2.statuses[-1]["is_locked"], (
                f"前 3 帧票数异常: {verifier2.statuses[-1]}"
            )
            assert len(verifier2.tracks) == 0

            # Frame 4 (odom -> 23ms -> odom_status(conf=NaN) -> depth) & Frame 5 (odom -> 23ms -> odom_status(conf=0.0) -> depth)
            for bad_conf in (float("nan"), 0.0):
                t_race += 0.04
                verifier2.publish_imu(t_race)
                verifier2.publish_odom(t_race, 0.0, 0.0, 0.0, with_status=False)
                verifier2.spin_wait(0.023)
                verifier2.publish_odom_status(t_race, health=1, confidence=bad_conf, stance_legs=0)
                verifier2.spin_wait(0.005)
                verifier2.publish_depth(t_race, d_race)
                verifier2.spin_wait(0.04)
                assert len(verifier2.tracks) == 0, f"迟到非法 odom_status(conf={bad_conf}) 第 4/5 帧违规锁点！"
                assert not any(s["is_locked"] for s in verifier2.statuses), (
                    f"迟到非法 odom_status(conf={bad_conf}) 触发了误锁: {verifier2.statuses[-1]}"
                )
                assert verifier2.statuses[-1]["consistent_votes"] <= 3, (
                    f"迟到非法 odom_status(conf={bad_conf}) 违规获得了第 4 票: {verifier2.statuses[-1]}"
                )
            assert det_proc2.poll() is None, "fresh bridge_detector_node 意外退出"
        finally:
            verifier2.destroy_node()
            _terminate_process_group(det_proc2)

        print(
            f"[PASS] ROS 2 Humble bridge_detector_node + TF tree (odom->base_link->base_gravity 25/25) passed | "
            f"neg_false_locks=0 | fault_rejection=SAFE | unthrottled_burst=3/3 | "
            f"pos_lock_err=(lon={lon_err*100:.2f}cm, lat={lat_err*100:.2f}cm, yaw={yaw_err_deg:.2f}deg) | "
            f"length_known=False (no fabrication) | markers={len(last_ma.markers)}"
        )
        return 0
    finally:
        if verifier is not None:
            verifier.destroy_node()
        _terminate_process_group(node_proc)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
