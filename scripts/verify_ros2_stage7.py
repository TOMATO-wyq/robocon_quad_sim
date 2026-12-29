#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 7 mission_manager_node (relay_route 模式) + leg_odom_node 双节点验收脚本。

验证要点：
1. 启动 leg_odom_node + mission_manager_node(relay_route:=configs/relay_2027.json)，确认零孤儿退出；
2. 单一速度出口 /quad_nav/mission_cmd_vel（无其它竞争速度发布者）；
3. TF 树分离与单父约束：leg_odom_node 发布 odom -> base_link，mission_manager_node 独立发布 map -> odom；
4. 严格 5 ms 深度-IMU 时戳对齐与同戳 /quad_nav/rear_stance 协同；
5. 正常喂入桥前有效深度图进入 BRIDGE 推进，注入持续悬空失支撑（AIRBORNE/stance=0）立刻归零并锁存 HOLD(lost_support)；
6. 校验 /quad_nav/mission_state JSON 携带完整 relay 状态报告（phase, map_odom, dynamic_rejected, prior_rejected）。
"""
from __future__ import annotations

import json
import math
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parents[1]
RELAY_ROUTE = ROOT / "configs" / "relay_2027.json"

CANONICAL_JOINTS = [
    "FL_hip_joint", "FL_thigh_joint", "FL_shank_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_shank_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_shank_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_shank_joint",
]
STAND_Q = [0.0, 0.72, -1.44] * 4
IMG_W, IMG_H = 160, 120
FX, FY, CX, CY = 120.0, 120.0, 80.0, 60.0


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return sec, max(0, nanosec)


def _ns_to_stamp(stamp_ns: int) -> tuple[int, int]:
    return int(stamp_ns // 1_000_000_000), int(stamp_ns % 1_000_000_000)


def _start_node(exe: str, extra_args: list[str] | None = None) -> subprocess.Popen:
    cmd = ["ros2", "run", "quad_nav_ros2", exe]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


def _stop_proc_group(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGINT)
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
                proc.wait(timeout=2.0)
    except ProcessLookupError:
        pass
    finally:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def _render_flat_ground_depth() -> bytes:
    pitch = math.radians(20.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam_z, z_gnd = 0.0975, -0.303
    buf = bytearray(IMG_W * IMG_H * 4)
    for v in range(IMG_H):
        yn = (v - CY) / FY
        dz = -cp * yn - sp
        t = (z_gnd - cam_z) / dz if dz < -1e-4 else 1e9
        val = float(t) if 0.28 <= t <= 3.50 else float("nan")
        row = struct.pack("<f", val) * IMG_W
        buf[v * IMG_W * 4 : (v + 1) * IMG_W * 4] = row
    return bytes(buf)


class Stage7Verifier(Node):
    def __init__(self) -> None:
        super().__init__("stage7_relay_verifier")
        reliable = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
        self.cam_info_pub = self.create_publisher(CameraInfo, "/camera/depth/camera_info", reliable)
        self.depth_pub = self.create_publisher(Image, "/camera/depth/image_rect_raw", qos_profile_sensor_data)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, "/quad_nav/odom", reliable)
        self.odom_status_pub = self.create_publisher(Vector3Stamped, "/quad_nav/odom_status", reliable)
        self.rear_stance_pub = self.create_publisher(Vector3Stamped, "/quad_nav/rear_stance", reliable)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)

        self.cmds: list[TwistStamped] = []
        self.states: list[dict] = []
        self.tf_edges: dict[str, set[str]] = {}
        self.tf_stamps_ns: dict[str, list[int]] = {}
        self.create_subscription(TwistStamped, "/quad_nav/mission_cmd_vel", self.cmds.append, reliable)
        self.create_subscription(String, "/quad_nav/mission_state", self._on_state, reliable)
        self.create_subscription(TFMessage, "/tf", self._on_tf, reliable)

    def _on_state(self, msg: String) -> None:
        self.states.append(json.loads(msg.data))

    def _on_tf(self, msg: TFMessage) -> None:
        for tr in msg.transforms:
            self.tf_edges.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)
            st_ns = int(tr.header.stamp.sec) * 1_000_000_000 + int(tr.header.stamp.nanosec)
            self.tf_stamps_ns.setdefault(tr.child_frame_id, []).append(st_ns)

    def wait_matched(self, *, expect_odom_sub: bool = True, timeout_s: float = 6.0) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.01)
            ok = (
                self.cam_info_pub.get_subscription_count() >= 1
                and self.depth_pub.get_subscription_count() >= 1
                and self.imu_pub.get_subscription_count() >= 1
                and self.joint_pub.get_subscription_count() >= 1
                and self.count_publishers("/quad_nav/mission_cmd_vel") == 1
                and self.count_publishers("/quad_nav/mission_state") == 1
            )
            if expect_odom_sub:
                ok = ok and self.odom_pub.get_subscription_count() >= 1 and self.odom_status_pub.get_subscription_count() >= 1 and self.rear_stance_pub.get_subscription_count() >= 1
            if ok:
                return
        raise RuntimeError("等待 stage7 mission_manager_node 话题匹配超时")

    def publish_cam_info(self, t_s: float | None = None, *, stamp_ns: int | None = None) -> None:
        sec, nsec = _ns_to_stamp(stamp_ns) if stamp_ns is not None else _sec_to_stamp(float(t_s))
        msg = CameraInfo()
        msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nsec
        msg.header.frame_id = "camera_depth_optical_frame"
        msg.width, msg.height = IMG_W, IMG_H
        msg.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
        self.cam_info_pub.publish(msg)

    def publish_depth(self, t_s: float | None, raw: bytes, *, stamp_ns: int | None = None) -> None:
        sec, nsec = _ns_to_stamp(stamp_ns) if stamp_ns is not None else _sec_to_stamp(float(t_s))
        msg = Image()
        msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nsec
        msg.header.frame_id = "camera_depth_optical_frame"
        msg.width, msg.height = IMG_W, IMG_H
        msg.encoding = "32FC1"
        msg.is_bigendian = 0
        msg.step = IMG_W * 4
        msg.data = raw
        self.depth_pub.publish(msg)

    def publish_imu(self, t_s: float | None = None, acc_z: float = 9.81, *, stamp_ns: int | None = None) -> None:
        sec, nsec = _ns_to_stamp(stamp_ns) if stamp_ns is not None else _sec_to_stamp(float(t_s))
        msg = Imu()
        msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nsec
        msg.header.frame_id = "base_link"
        msg.orientation.w = 1.0
        msg.linear_acceleration.z = acc_z
        msg.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        msg.angular_velocity_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        msg.linear_acceleration_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        self.imu_pub.publish(msg)

    def publish_joints(self, t_s: float | None = None, *, stamp_ns: int | None = None) -> None:
        sec, nsec = _ns_to_stamp(stamp_ns) if stamp_ns is not None else _sec_to_stamp(float(t_s))
        msg = JointState()
        msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nsec
        msg.name = list(CANONICAL_JOINTS)
        msg.position = list(STAND_Q)
        msg.velocity = [0.0] * 12
        self.joint_pub.publish(msg)

    def publish_odom_bundle(
        self,
        t_s: float | None,
        x: float,
        *,
        health: int = 1,
        conf: float = 0.92,
        stance: int = 4,
        stamp_ns: int | None = None,
    ) -> None:
        sec, nsec = _ns_to_stamp(stamp_ns) if stamp_ns is not None else _sec_to_stamp(float(t_s))
        od = Odometry()
        od.header.stamp.sec, od.header.stamp.nanosec = sec, nsec
        od.header.frame_id = "odom"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x = x
        od.pose.pose.position.z = 0.303
        od.pose.pose.orientation.w = 1.0
        od.pose.covariance[0] = 1e-4
        od.pose.covariance[7] = 1e-4
        od.pose.covariance[35] = 1e-4
        self.odom_pub.publish(od)

        st = Vector3Stamped()
        st.header.stamp.sec, st.header.stamp.nanosec = sec, nsec
        st.header.frame_id = "odom"
        st.vector.x = float(health)
        st.vector.y = float(conf)
        st.vector.z = float(stance)
        self.odom_status_pub.publish(st)

        rs = Vector3Stamped()
        rs.header.stamp.sec, rs.header.stamp.nanosec = sec, nsec
        rs.header.frame_id = "odom"
        rs.vector.x = 0.95 if stance > 0 else 0.0
        rs.vector.y = 0.95 if stance > 0 else 0.0
        rs.vector.z = float(stance)
        self.rear_stance_pub.publish(rs)


def _run_dual_node_tf_and_relay_check() -> dict:
    p_odom = _start_node("leg_odom_node")
    p_mgr = _start_node("mission_manager_node", ["--ros-args", "-p", f"relay_route:={RELAY_ROUTE}"])
    node = Stage7Verifier()
    try:
        node.wait_matched(expect_odom_sub=False)
        raw = _render_flat_ground_depth()
        t = 10.0
        node.publish_cam_info(t)
        for k in range(30):
            t += 0.02
            node.publish_imu(t)
            node.publish_joints(t)
            if k % 2 == 0:
                node.publish_depth(t, raw)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.022:
                rclpy.spin_once(node, timeout_sec=0.004)
        assert p_odom.poll() is None and p_mgr.poll() is None, "Stage 7 ROS 2 节点意外退出"
        # Single-parent TF tree: map -> odom -> base_link
        assert node.tf_edges.get("odom") == {"map"}, f"Missing or multi-parent map->odom TF: {node.tf_edges}"
        assert node.tf_edges.get("base_link") == {"odom"}, f"Missing or multi-parent odom->base_link TF: {node.tf_edges}"
        assert node.states and "relay" in node.states[-1], "mission_state missing relay report"
        rel = node.states[-1]["relay"]
        assert "dynamic_rejected" in rel and "prior_rejected" in rel
        assert rel["phase"] == "BRIDGE"
        # Single velocity outlet check
        assert node.count_publishers("/quad_nav/mission_cmd_vel") == 1
        assert node.count_publishers("/quad_nav/cmd_vel") == 0
        assert node.count_publishers("/quad_nav/fsm_cmd_vel") == 0
        return {
            "tf_parents": {k: sorted(v) for k, v in node.tf_edges.items()},
            "relay_phase": rel["phase"],
            "map_odom": rel["map_odom"],
            "cmd_count": len(node.cmds),
        }
    finally:
        node.destroy_node()
        _stop_proc_group(p_mgr)
        _stop_proc_group(p_odom)


def _run_unix_epoch_and_genuine_airborne_check() -> dict:
    """
    P0-1 & P0-2 + P1-1 ROS 2 regressions:
    1) Feed real Unix epoch timestamps (~1.79e9 s, non-zero sub-microsecond nanosec 123456789)
       with apply_course_bypass:=true -> MUST NOT deadlock on double->llround precision loss,
       MUST publish /quad_nav/mission_state (with bypassed_stages) and exact-stamp map->odom TF;
    2) Inject genuine sustained AIRBORNE (health=3, stance=0) -> MUST zero /quad_nav/mission_cmd_vel
       immediately, keep publishing /quad_nav/mission_state, latch HOLD(lost_support) after >=8 ticks,
       and STAY latched in HOLD(lost_support) with (0,0,0) even after healthy odom resumes!
    """
    course_yaml = ROOT / "configs" / "course.yaml"
    p_mgr = _start_node(
        "mission_manager_node",
        [
            "--ros-args",
            "-p", f"relay_route:={RELAY_ROUTE}",
            "-p", f"course_yaml:={course_yaml}",
            "-p", "apply_course_bypass:=true",
        ],
    )
    node = Stage7Verifier()
    try:
        node.wait_matched(expect_odom_sub=True)
        raw = _render_flat_ground_depth()
        # Real ~1.79e9 s Unix epoch with tricky odd nanoseconds (cannot be represented exactly in float64)
        base_ns = 1_790_000_000 * 1_000_000_000 + 123_456_789
        node.publish_cam_info(stamp_ns=base_ns)
        expected_stamps = set()
        # 1) Warmup 16 healthy ticks at ~1.79e9 s Unix epoch
        for k in range(1, 17):
            ns = base_ns + k * 20_000_000
            expected_stamps.add(ns)
            node.publish_imu(stamp_ns=ns)
            node.publish_joints(stamp_ns=ns)
            node.publish_odom_bundle(None, 0.0, health=1, conf=0.92, stance=4, stamp_ns=ns)
            if k % 2 == 0:
                node.publish_depth(None, raw, stamp_ns=ns)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.025:
                rclpy.spin_once(node, timeout_sec=0.004)
        assert len(node.states) >= 6, f"Deadlock under 1.79e9 s Unix epoch stamps! states={len(node.states)}"
        assert node.tf_edges.get("odom") == {"map"}, f"Missing map->odom TF under Unix epoch: {node.tf_edges}"
        tf_ns = node.tf_stamps_ns.get("odom", [])
        assert any(s in expected_stamps for s in tf_ns), f"TF stamp lost nanosecond precision: {tf_ns[-3:]}"
        rel_init = node.states[-1]["relay"]
        assert rel_init["phase"] == "BRIDGE", f"Unexpected phase under Unix epoch: {rel_init}"
        bp_types = {b["type"] for b in rel_init.get("bypassed_stages", [])}
        assert {"platform_gap", "rough_pit"}.issubset(bp_types), f"Missing course.yaml bypassed_stages: {rel_init}"

        # 2) Inject 14 ticks of GENUINE AIRBORNE (health=3, stance=0) -> MUST zero cmd immediately
        #    AND keep publishing state AND latch HOLD(lost_support)!
        states_before = len(node.states)
        for k in range(17, 31):
            ns = base_ns + k * 20_000_000
            node.publish_imu(stamp_ns=ns)
            node.publish_joints(stamp_ns=ns)
            node.publish_odom_bundle(None, 0.0, health=3, conf=0.20, stance=0, stamp_ns=ns)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.025:
                rclpy.spin_once(node, timeout_sec=0.004)
            c_air = node.cmds[-1].twist
            assert (float(c_air.linear.x), float(c_air.linear.y), float(c_air.angular.z)) == (0.0, 0.0, 0.0)
        assert len(node.states) > states_before + 4, (
            f"mission_state stopped publishing during genuine AIRBORNE: before={states_before}, after={len(node.states)}"
        )
        mid = node.states[-1]["relay"]
        assert mid["phase"] == "HOLD" and mid["reason"] == "lost_support", (
            f"Genuine AIRBORNE (health=3) failed to latch HOLD(lost_support): {mid}"
        )

        # 3) Resume 8 healthy ticks -> HOLD(lost_support) MUST remain latched with exact zero velocity!
        for k in range(31, 39):
            ns = base_ns + k * 20_000_000
            node.publish_imu(stamp_ns=ns)
            node.publish_joints(stamp_ns=ns)
            node.publish_odom_bundle(None, 0.0, health=1, conf=0.92, stance=4, stamp_ns=ns)
            if k % 2 == 0:
                node.publish_depth(None, raw, stamp_ns=ns)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.025:
                rclpy.spin_once(node, timeout_sec=0.004)
        after = node.states[-1]["relay"]
        assert after["phase"] == "HOLD" and after["reason"] == "lost_support", (
            f"HOLD(lost_support) unexpectedly released after healthy resume: {after}"
        )
        c_final = node.cmds[-1].twist
        assert (float(c_final.linear.x), float(c_final.linear.y), float(c_final.angular.z)) == (0.0, 0.0, 0.0)
        return {
            "unix_epoch_states": len(node.states),
            "exact_tf_stamp_preserved": True,
            "bypassed_stages": sorted(bp_types),
            "genuine_airborne_latched_hold": True,
            "phase_after_resume": after["phase"],
            "reason_after_resume": after["reason"],
        }
    finally:
        node.destroy_node()
        _stop_proc_group(p_mgr)


def _run_bridge_cross_degraded_no_camera_stale_check() -> dict:
    """
    F3 ROS 2 regression:
    Drive mission_manager_node (relay mode, real ~1.798e9 s Unix epoch) onto the bridge deck
    in CROSS, then inject 15 consecutive ticks (0.30 s) of DEGRADED (health=2, stance=2, conf=0.35)
    with valid depth images:
    - MUST NOT drop valid depth or falsely trip HOLD(camera_stale);
    - MUST clamp /quad_nav/mission_cmd_vel to exact (0,0,0) while DEGRADED;
    - MUST keep fresh updating during DEGRADED and resume positive CROSS velocity once HEALTHY returns!
    """
    from verify_ros2_stage5 import _render_synth_bridge_depth

    p_mgr = _start_node(
        "mission_manager_node",
        [
            "--ros-args",
            "-p", f"relay_route:={RELAY_ROUTE}",
            "-p", "mount_pos_body_m:=[0.2495,0.0,0.0975]",
        ],
    )
    node = Stage7Verifier()
    try:
        node.wait_matched(expect_odom_sub=True)
        base_ns = 1_798_000_000 * 1_000_000_000 + 987_654_321
        node.publish_cam_info(stamp_ns=base_ns)
        x = 0.0
        deg_start = None
        saw_degraded_zero_cmd = 0
        max_deg_age = 0.0
        resumed_positive_vx = False
        for k in range(360):
            until = time.monotonic() + 0.024
            ns = base_ns + 20_000_000 * k
            in_deg = (deg_start is not None and 0 <= k - deg_start < 15)
            h = 2 if in_deg else 1
            raw = _render_synth_bridge_depth(x, 0.0, 0.0, bridge_x0=0.8) if k % 2 == 0 else None
            node.publish_imu(stamp_ns=ns)
            node.publish_joints(stamp_ns=ns)
            node.publish_odom_bundle(
                None, x, health=h, stance=2 if in_deg else 4, conf=0.35 if in_deg else 0.94, stamp_ns=ns
            )
            if raw is not None:
                node.publish_depth(None, raw, stamp_ns=ns)
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.001)
            if not node.states or not node.cmds:
                continue
            st = node.states[-1]
            rel = st["relay"]
            vx = float(node.cmds[-1].twist.linear.x)
            if deg_start is None and x > 1.30 and "CROSS" in st["active_skill_state"].upper():
                deg_start = k + 1
            if in_deg:
                assert rel["phase"] == "BRIDGE", f"F3 false HOLD during bridge CROSS DEGRADED: {rel}"
                assert rel["reason"] != "camera_stale", f"F3 false camera_stale: {rel}"
                assert abs(vx) < 1e-9, f"Expected zero cmd during DEGRADED, got vx={vx}"
                saw_degraded_zero_cmd += 1
                if rel["fresh"] > 0.0:
                    max_deg_age = max(max_deg_age, float(rel["now"]) - float(rel["fresh"]))
            elif deg_start is not None and k >= deg_start + 15:
                assert rel["phase"] == "BRIDGE", f"F3 failed after DEGRADED recovery: {rel}"
                if vx > 0.05:
                    resumed_positive_vx = True
            x += 0.02 * vx
            if deg_start is not None and k - deg_start >= 25:
                break
        assert deg_start is not None, "Did not reach bridge CROSS before injecting DEGRADED"
        assert saw_degraded_zero_cmd >= 10, f"Too few DEGRADED ticks observed: {saw_degraded_zero_cmd}"
        assert max_deg_age <= 0.08, f"Depth freshness stalled during ROS 2 DEGRADED: max_deg_age={max_deg_age:.3f}s"
        assert resumed_positive_vx, f"Did not resume positive CROSS velocity after DEGRADED: {node.states[-1]}"
        last_rel = node.states[-1]["relay"]
        return {
            "deg_start_tick": deg_start,
            "degraded_ticks_observed": saw_degraded_zero_cmd,
            "max_degraded_depth_age_s": round(max_deg_age, 4),
            "end_phase": last_rel["phase"],
            "end_reason": last_rel["reason"],
            "resumed_positive_vx": resumed_positive_vx,
        }
    finally:
        node.destroy_node()
        _stop_proc_group(p_mgr)


def main() -> int:
    rclpy.init()
    try:
        tf_res = _run_dual_node_tf_and_relay_check()
        hold_res = _run_unix_epoch_and_genuine_airborne_check()
        deg_res = _run_bridge_cross_degraded_no_camera_stale_check()
        print("[PASS] Stage 7 ROS 2 mission_manager_node(relay_route) + leg_odom_node verified!")
        print("  dual_node_tf:", json.dumps(tf_res))
        print("  epoch_and_airborne:", json.dumps(hold_res))
        print("  bridge_cross_degraded:", json.dumps(deg_res))
        return 0
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
