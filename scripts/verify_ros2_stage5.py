#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 5 bridge_fsm_node 自环回验收脚本（运行于系统 ROS 2 Python 3.10 环境）。

覆盖验证：
1. 独立进程组启动/清理 C++ 节点 quad_nav_ros2/bridge_fsm_node（零残留孤儿进程）；
2. 启动前等待发布者-订阅者双向匹配完成（消除首帧竞态）；
3. 畸形/异常消息拦截（负秒、零戳、非有限姿态/关节、乱序关节名正常映射）；
4. 完整自主闭环验证：
   - 驱动 SEARCH -> LOCK -> ALIGN -> CROSS -> VERIFY -> NEXT 全状态转移；
   - 核验后段盲区接力期间停止视觉更新后，依然由 odom + FK(q) 稳定走过出口并确认后足清线才切 NEXT；
   - 核验 /quad_nav/fsm_cmd_vel、/quad_nav/fsm_state 与 /quad_nav/fsm_markers（含 HUD、路径、四足包络、冻结边线与净空带）；
5. 预期外早丢失视觉安全阻止验证：
   - 独立新节点在远距 ALIGN 阶段连续注入视觉丢帧/无效状态；
   - 核验立即进入 HOLD (UNEXPECTED_EARLY_VISION_LOSS) 并输出精确零速 (0, 0, 0)，绝不入桥！
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray


CANONICAL_JOINTS = [
    "FL_hip_joint", "FL_thigh_joint", "FL_shank_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_shank_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_shank_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_shank_joint",
]
STAND_Q = [
    0.0, 0.72, -1.44,
    0.0, 0.72, -1.44,
    0.0, 0.72, -1.44,
    0.0, 0.72, -1.44,
]


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return sec, max(0, nanosec)


def _start_fsm_node(extra_args: list[str] | None = None) -> subprocess.Popen:
    cmd = ["ros2", "run", "quad_nav_ros2", "bridge_fsm_node"]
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


class Stage5LoopbackVerifier(Node):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        reliable_qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
        self.odom_pub = self.create_publisher(Odometry, "/quad_nav/odom", reliable_qos)
        self.odom_status_pub = self.create_publisher(Vector3Stamped, "/quad_nav/odom_status", reliable_qos)
        self.track_pub = self.create_publisher(PoseStamped, "/quad_nav/bridge_track", reliable_qos)
        self.status_pub = self.create_publisher(String, "/quad_nav/bridge_status", reliable_qos)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)

        self.cmds: list[TwistStamped] = []
        self.states: list[dict] = []
        self.markers: list[MarkerArray] = []

        self.create_subscription(TwistStamped, "/quad_nav/fsm_cmd_vel", self._on_cmd, reliable_qos)
        self.create_subscription(String, "/quad_nav/fsm_state", self._on_state, reliable_qos)
        self.create_subscription(MarkerArray, "/quad_nav/fsm_markers", self._on_markers, reliable_qos)

    def _on_cmd(self, msg: TwistStamped) -> None:
        self.cmds.append(msg)

    def _on_state(self, msg: String) -> None:
        self.states.append(json.loads(msg.data))

    def _on_markers(self, msg: MarkerArray) -> None:
        self.markers.append(msg)

    def wait_matched(self, timeout_s: float = 5.0) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.01)
            if (
                self.odom_pub.get_subscription_count() >= 1
                and self.odom_status_pub.get_subscription_count() >= 1
                and self.track_pub.get_subscription_count() >= 1
                and self.joint_pub.get_subscription_count() >= 1
                and self.imu_pub.get_subscription_count() >= 1
                and self.count_publishers("/quad_nav/fsm_cmd_vel") >= 1
                and self.count_publishers("/quad_nav/fsm_state") >= 1
                and self.count_publishers("/quad_nav/fsm_markers") >= 1
            ):
                return
        raise RuntimeError("等待 bridge_fsm_node 话题匹配超时")

    def publish_odom(
        self,
        t_s: float,
        x: float,
        y: float,
        yaw: float,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
        *,
        bad_stamp: bool = False,
        bad_nan: bool = False,
    ) -> None:
        sec, nsec = (-1, 0) if bad_stamp else _sec_to_stamp(t_s)
        msg = Odometry()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x = float("nan") if bad_nan else float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.w = math.cos(0.5 * yaw)
        msg.pose.pose.orientation.z = math.sin(0.5 * yaw)
        msg.twist.twist.linear.x = float(vx)
        msg.twist.twist.linear.y = float(vy)
        msg.twist.twist.angular.z = float(wz)
        cov = [0.0] * 36
        cov[0] = 1e-4
        cov[7] = 1e-4
        cov[14] = 1e-4
        cov[35] = 1e-4
        msg.pose.covariance = cov
        self.odom_pub.publish(msg)

    def publish_odom_status(
        self, t_s: float, health: int = 1, confidence: float = 0.95, stance_legs: int = 4
    ) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = Vector3Stamped()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "odom"
        msg.vector.x = float(health)
        msg.vector.y = float(confidence)
        msg.vector.z = float(stance_legs)
        self.odom_status_pub.publish(msg)

    def publish_joints(self, t_s: float, *, reversed_order: bool = True, bad_nan: bool = False) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = JointState()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        names = list(reversed(CANONICAL_JOINTS)) if reversed_order else list(CANONICAL_JOINTS)
        pos = list(reversed(STAND_Q)) if reversed_order else list(STAND_Q)
        if bad_nan:
            pos[0] = float("nan")
        msg.name = names
        msg.position = pos
        msg.velocity = [0.0] * len(names)
        self.joint_pub.publish(msg)

    def publish_imu(self, t_s: float, *, bad_nan: bool = False) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = Imu()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "base_link"
        msg.orientation.w = float("nan") if bad_nan else 1.0
        msg.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        self.imu_pub.publish(msg)

    def publish_bridge_track(self, t_s: float, ex: float, ey: float, yaw: float) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = PoseStamped()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "odom"
        msg.pose.position.x = float(ex)
        msg.pose.position.y = float(ey)
        msg.pose.position.z = -0.20
        msg.pose.orientation.w = math.cos(0.5 * yaw)
        msg.pose.orientation.z = math.sin(0.5 * yaw)
        self.track_pub.publish(msg)

    def publish_bridge_status(
        self,
        *,
        width_m: float = 0.40,
        height_m: float = 0.10,
        length_known: bool = True,
        length_m: float = 1.50,
        vision_valid: bool = True,
    ) -> None:
        msg = String()
        msg.data = json.dumps({
            "width_m": width_m,
            "height_m": height_m,
            "length_known": length_known,
            "length_m": length_m if length_known else None,
            "vision_valid": vision_valid,
            "is_locked": vision_valid,
        })
        self.status_pub.publish(msg)


def _run_full_crossing_scenario() -> dict:
    proc = _start_fsm_node()
    node = Stage5LoopbackVerifier("stage5_verifier_cross")
    try:
        node.wait_matched()
        # Inject malformed messages first -> node must stay alive and ignore them
        node.publish_odom(0.0, 0.0, 0.0, 0.0, bad_stamp=True)
        node.publish_odom(1.0, 0.0, 0.0, 0.0, bad_nan=True)
        node.publish_joints(1.0, bad_nan=True)
        node.publish_imu(1.0, bad_nan=True)

        t_sim = 1.0
        rx, ry, ryaw = 0.20, 0.05, 0.04
        vx, vy, wz = 0.0, 0.0, 0.0
        seen_states: set[str] = set()
        marker_ns_seen: set[str] = set()

        # Closed-loop kinematic drive at ~50 Hz until NEXT (bridge: entrance=1.30, L=1.20 -> exit=2.50)
        for k in range(560):
            t_sim += 0.02
            node.publish_odom_status(t_sim, health=1, confidence=0.95, stance_legs=4)
            node.publish_odom(t_sim, rx, ry, ryaw, vx, vy, wz)
            node.publish_joints(t_sim, reversed_order=True)
            node.publish_imu(t_sim)
            if ("SEARCH" in seen_states) and k >= 6 and rx < 1.85:
                if k % 2 == 0:
                    node.publish_bridge_status(width_m=0.40, length_known=True, length_m=1.20, vision_valid=True)
                    node.publish_bridge_track(t_sim, 1.30, 0.0, 0.0)
            elif rx >= 1.85 and k % 2 == 0:
                # Forced blind zone before exit (exit at 2.50 m) -> pure odom + FK(q) handover!
                node.publish_bridge_status(width_m=0.40, length_known=True, length_m=1.20, vision_valid=False)

            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 0.022:
                rclpy.spin_once(node, timeout_sec=0.004)

            if node.states:
                st = node.states[-1]
                seen_states.add(st["state"])
                if st["state"] == "NEXT":
                    break
            if node.cmds:
                c = node.cmds[-1].twist
                vx, vy, wz = float(c.linear.x), float(c.linear.y), float(c.angular.z)
                cy, sy = math.cos(ryaw), math.sin(ryaw)
                rx += (cy * vx - sy * vy) * 0.02
                ry += (sy * vx + cy * vy) * 0.02
                ryaw = math.atan2(math.sin(ryaw + wz * 0.02), math.cos(ryaw + wz * 0.02))
            if node.markers:
                for m in node.markers[-1].markers:
                    marker_ns_seen.add(m.ns)

        assert proc.poll() is None, "bridge_fsm_node 意外退出"
        required_states = {"SEARCH", "ALIGN", "CROSS", "VERIFY", "NEXT"}
        assert required_states.issubset(seen_states), f"缺少必要状态: got={seen_states}"
        last_st = node.states[-1]
        assert last_st["all_feet_cleared_exit"] is True, f"未确认四足清线即切 NEXT: {last_st}"
        assert last_st["rear_foot_min_s_past_exit_m"] >= 0.035, f"后足清线裕量不足: {last_st}"
        assert last_st["blind_mode_active"] is True, f"未进入盲区接力模式: {last_st}"
        assert {"fsm_hud", "fsm_path", "fk_feet", "clearance_corridor"}.issubset(marker_ns_seen), (
            f"MarkerArray 缺少必要可视化元素: {marker_ns_seen}"
        )
        return {
            "seen_states": sorted(seen_states),
            "final_x": round(rx, 3),
            "rear_foot_past_exit_m": round(float(last_st["rear_foot_min_s_past_exit_m"]), 4),
            "marker_namespaces": sorted(marker_ns_seen),
        }
    finally:
        node.destroy_node()
        _stop_proc_group(proc)


def _run_early_vision_loss_hold_scenario() -> dict:
    proc = _start_fsm_node()
    node = Stage5LoopbackVerifier("stage5_verifier_hold")
    try:
        node.wait_matched()
        t_sim = 10.0
        rx = 0.0
        entered_align = False
        hold_state: dict | None = None

        for k in range(120):
            t_sim += 0.02
            node.publish_odom_status(t_sim, health=1, confidence=0.95, stance_legs=4)
            node.publish_odom(t_sim, rx, 0.0, 0.0, 0.2, 0.0, 0.0)
            node.publish_joints(t_sim, reversed_order=False)
            node.publish_imu(t_sim)
            if not entered_align:
                node.publish_bridge_status(width_m=0.40, length_known=False, vision_valid=True)
                node.publish_bridge_track(t_sim, 1.60, 0.0, 0.0)
            else:
                # Unexpected early vision drop at dist = 1.6 m (> 0.78 m blind window!)
                node.publish_bridge_status(width_m=0.40, length_known=False, vision_valid=False)

            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 0.022:
                rclpy.spin_once(node, timeout_sec=0.004)

            if node.states:
                st = node.states[-1]
                if st["state"] in ("LOCK", "ALIGN"):
                    entered_align = True
                if st["state"] == "HOLD":
                    hold_state = st
                    break
            rx += 0.004

        assert proc.poll() is None, "bridge_fsm_node 在丢帧测试中意外退出"
        assert hold_state is not None, "预期外早丢失视觉未触发 HOLD"
        assert hold_state["hold_reason"] == "UNEXPECTED_EARLY_VISION_LOSS", f"错误 HOLD 原因: {hold_state}"
        last_cmd = node.cmds[-1].twist
        assert abs(last_cmd.linear.x) < 1e-9 and abs(last_cmd.linear.y) < 1e-9 and abs(last_cmd.angular.z) < 1e-9, (
            f"HOLD 状态未输出精确零速: {last_cmd}"
        )
        return {
            "hold_reason": hold_state["hold_reason"],
            "stop_x": round(rx, 3),
        }
    finally:
        node.destroy_node()
        _stop_proc_group(proc)


def main() -> int:
    rclpy.init()
    try:
        cross_res = _run_full_crossing_scenario()
        hold_res = _run_early_vision_loss_hold_scenario()
        print("[PASS] Stage 5 ROS 2 bridge_fsm_node loopback verified!")
        print("  full_crossing:", json.dumps(cross_res))
        print("  early_loss_hold:", json.dumps(hold_res))
        return 0
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
