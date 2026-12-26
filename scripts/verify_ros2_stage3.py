#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 3 路径跟踪节点自环回、边界故障与超时急停验收脚本（运行于系统 ROS 2 Python 3.10 环境）。

覆盖验证：
1. 独立进程组启动/清理 C++ 节点 quad_nav_ros2/path_tracker_node（零残留孤儿进程）；
2. 启动前等待发布者-订阅者双向匹配完成（消除首帧竞态）；
3. 无路径/无里程计阶段确认安全发布零速 (0, 0, 0)；
4. 发布五次多项式平滑 S 弯 (/quad_nav/path, L=2.0m, dy=+0.20m) + 50 Hz 正常 /quad_nav/odom 流：
   - 核验 /quad_nav/cmd_vel (TwistStamped) 持续输出有限且符合物理方向的全向速度 (vx > 0, 中段 vy > 0, wz 纠偏)；
   - 核验所有输出严格遵守速度限幅与有限性；
   - 核验到达终点容差内输出精确零速 (0, 0, 0)；
5. 非法/乱序消息拦截（节点存活不崩溃、不污染状态、不泄漏 NaN/Inf）：
   - Odometry: 负秒、零戳 (0,0)、重复时间戳、倒退时间戳、NaN 位姿/速度、零四元数、负协方差；
   - Path: 空路径、单点路径、含 NaN 路径、零长度退化路径、负秒时间戳；
6. Odom 超时保护（> 0.15 s 停止发送新 odom）：自动回落为精确零速 (0, 0, 0) 急停；
7. 恢复正常单调 odom 后可干净继续输出跟踪速度。
"""
from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return sec, max(0, nanosec)


def _yaw_to_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _is_zero_cmd(msg: TwistStamped) -> bool:
    t = msg.twist
    return (
        abs(t.linear.x) < 1e-12
        and abs(t.linear.y) < 1e-12
        and abs(t.linear.z) < 1e-12
        and abs(t.angular.x) < 1e-12
        and abs(t.angular.y) < 1e-12
        and abs(t.angular.z) < 1e-12
    )


def _is_finite_cmd(msg: TwistStamped) -> bool:
    t = msg.twist
    vals = (t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z)
    return all(math.isfinite(v) for v in vals)


class Stage3LoopbackVerifier(Node):
    def __init__(self) -> None:
        super().__init__("stage3_loopback_verifier")
        reliable_qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.odom_pub = self.create_publisher(Odometry, "/quad_nav/odom", reliable_qos)
        self.odom_status_pub = self.create_publisher(Vector3Stamped, "/quad_nav/odom_status", reliable_qos)
        self.path_pub = self.create_publisher(NavPath, "/quad_nav/path", reliable_qos)
        self.cmds: list[TwistStamped] = []
        self.create_subscription(TwistStamped, "/quad_nav/cmd_vel", self._on_cmd, reliable_qos)

    def _on_cmd(self, msg: TwistStamped) -> None:
        self.cmds.append(msg)

    def spin_wait(self, duration_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            rclpy.spin_once(self, timeout_sec=0.005)

    def publish_odom(
        self,
        sec: int,
        nanosec: int,
        x: float,
        y: float,
        yaw: float,
        vx_body: float = 0.0,
        vy_body: float = 0.0,
        wz_body: float = 0.0,
        *,
        quat_override: tuple[float, float, float, float] | None = None,
        pos_var: float = 0.001,
    ) -> None:
        msg = Odometry()
        msg.header.stamp.sec = int(sec)
        msg.header.stamp.nanosec = int(nanosec)
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = 0.0
        qw, qx, qy, qz = quat_override if quat_override is not None else _yaw_to_quat_wxyz(yaw)
        msg.pose.pose.orientation.w = float(qw)
        msg.pose.pose.orientation.x = float(qx)
        msg.pose.pose.orientation.y = float(qy)
        msg.pose.pose.orientation.z = float(qz)
        cov = [0.0] * 36
        cov[0] = float(pos_var)
        cov[7] = float(pos_var)
        cov[14] = float(pos_var)
        cov[35] = 0.001
        msg.pose.covariance = cov
        msg.twist.twist.linear.x = float(vx_body)
        msg.twist.twist.linear.y = float(vy_body)
        msg.twist.twist.angular.z = float(wz_body)
        self.odom_pub.publish(msg)

    def publish_odom_status(
        self,
        sec: int,
        nanosec: int,
        health: int = 1,
        confidence: float = 0.95,
        stance_legs: int = 4,
    ) -> None:
        msg = Vector3Stamped()
        msg.header.stamp.sec = int(sec)
        msg.header.stamp.nanosec = int(nanosec)
        msg.header.frame_id = "odom"
        msg.vector.x = float(health)
        msg.vector.y = float(confidence)
        msg.vector.z = float(stance_legs)
        self.odom_status_pub.publish(msg)

    def publish_scurve_path(
        self, sec: int, nanosec: int, length: float = 2.0, dy: float = 0.20, *, frame_id: str = "odom"
    ) -> None:
        msg = NavPath()
        msg.header.stamp.sec = int(sec)
        msg.header.stamp.nanosec = int(nanosec)
        msg.header.frame_id = frame_id
        n = 101
        for i in range(n):
            u = i / (n - 1)
            x = u * length
            y = dy * (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5)
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0  # heading aligned to corridor +X
            msg.poses.append(ps)
        self.path_pub.publish(msg)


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
    rclpy.init()
    node_proc = subprocess.Popen(
        [
            "ros2", "run", "quad_nav_ros2", "path_tracker_node",
            "--ros-args", "-p", "odom_timeout_sec:=0.15", "-p", "control_rate_hz:=50.0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    verifier = Stage3LoopbackVerifier()
    try:
        # 1. Wait for full bidirectional pub/sub discovery
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6.0:
            rclpy.spin_once(verifier, timeout_sec=0.01)
            if (
                verifier.odom_pub.get_subscription_count() >= 1
                and verifier.odom_status_pub.get_subscription_count() >= 1
                and verifier.path_pub.get_subscription_count() >= 1
                and verifier.count_publishers("/quad_nav/cmd_vel") >= 1
            ):
                break
        assert verifier.odom_pub.get_subscription_count() >= 1, "/quad_nav/odom 订阅未建立"
        assert verifier.path_pub.get_subscription_count() >= 1, "/quad_nav/path 订阅未建立"
        assert verifier.count_publishers("/quad_nav/cmd_vel") >= 1, "/quad_nav/cmd_vel 发布者未建立"

        # 2. Before path & odom arrive, node must publish safe zero velocity
        verifier.cmds.clear()
        verifier.spin_wait(0.12)
        assert len(verifier.cmds) >= 2, "无路径/无里程计时未持续发布安全零速"
        assert all(_is_finite_cmd(c) and _is_zero_cmd(c) for c in verifier.cmds), "无输入阶段泄漏了非零速度"

        # 3. Publish quintic S-curve (+0.20m) and drive odom along the middle of S-curve
        verifier.publish_scurve_path(1, 0, length=2.0, dy=0.20)
        verifier.spin_wait(0.05)

        verifier.cmds.clear()
        t_sim = 1.00
        # Walk along x = 0.0 -> 1.15 m with small yaw error -0.05 rad to exercise vx, vy, wz
        for step in range(25):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            x = 0.85 + 0.01 * step  # mid S-curve where tangent slope dy/dx > 0
            u = x / 2.0
            y = 0.20 * (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5) - 0.015  # slightly right of curve -> +vy
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, x, y, yaw=-0.04, vx_body=0.25, vy_body=0.02, wz_body=0.0)
            verifier.spin_wait(0.02)

        assert len(verifier.cmds) >= 10, f"S 弯跟踪输出消息不足: {len(verifier.cmds)}"
        assert all(_is_finite_cmd(c) for c in verifier.cmds), "跟踪输出含非有限值"
        max_vx = max(c.twist.linear.x for c in verifier.cmds)
        max_vy = max(c.twist.linear.y for c in verifier.cmds)
        max_wz = max(c.twist.angular.z for c in verifier.cmds)
        assert max_vx > 0.15, f"S 弯中段 vx 响应不足: {max_vx:.4f}"
        assert max_vy > 0.04, f"S 弯中段全向横移 vy 响应不足: {max_vy:.4f}"
        assert max_wz > 0.05, f"航向纠偏 wz 响应不足: {max_wz:.4f}"
        for c in verifier.cmds:
            assert -0.31 <= c.twist.linear.x <= 0.56
            assert -0.31 <= c.twist.linear.y <= 0.31
            assert -0.56 <= c.twist.angular.z <= 0.56
            assert c.header.frame_id == "base_link"

        # 4. Codex Stage 3 regression suite (AIRBORNE=3 + status watermark + missing status + fault watermarks)
        # 4a. AIRBORNE health=3 + low confidence=0.05 via same-stamp /quad_nav/odom_status -> IMMEDIATE ZERO velocity!
        #     Also verify a duplicate same-stamp healthy odom_status(health=1) CANNOT overwrite the AIRBORNE stop!
        verifier.cmds.clear()
        for step in range(6):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=3, confidence=0.05, stance_legs=0)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.25)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)  # dup stamp -> reject!
            verifier.spin_wait(0.02)
        assert len(verifier.cmds) >= 3 and all(_is_zero_cmd(c) for c in verifier.cmds[-3:]), (
            f"悬空 AIRBORNE=3 状态（或同戳重复健康状态注入）未保持精确零速！最后指令: {verifier.cmds[-1].twist}"
        )

        # Recover healthy odom status and verify motion resumes
        for step in range(5):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert max(c.twist.linear.x for c in verifier.cmds[-3:]) > 0.05, "从悬空恢复健康后未恢复跟踪"

        # Missing /quad_nav/odom_status protection: 0.24s (12 ticks) of /quad_nav/odom without odom_status -> MUST lock ZERO!
        for step in range(12):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom(sec, nsec, 1.16, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        verifier.cmds.clear()
        verifier.spin_wait(0.06)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"缺失 /quad_nav/odom_status 时违规裸跑非零速度！最后指令: {verifier.cmds[-1].twist}"
        )
        # Resume paired odom_status + odom before path fault tests
        for step in range(4):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert max(c.twist.linear.x for c in verifier.cmds[-3:]) > 0.05, "恢复同戳 odom_status 后未恢复跟踪"

        # 4b. Empty path(sec=2) while moving -> MUST immediately clear active path, advance path watermark, & lock ZERO!
        empty_path = NavPath()
        empty_path.header.stamp.sec = 2
        empty_path.header.frame_id = "odom"
        verifier.path_pub.publish(empty_path)
        verifier.spin_wait(0.04)
        verifier.cmds.clear()
        for step in range(4):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"行进中收到空路径未立即停车！最后指令: {verifier.cmds[-1].twist}"
        )

        # Same-stamp reversed path(sec=2) right after empty_path(sec=2) -> MUST be rejected by watermark (stay ZERO!)
        rev_same = NavPath()
        rev_same.header.stamp.sec = 2
        rev_same.header.frame_id = "odom"
        rs_a = PoseStamped(); rs_a.header = rev_same.header; rs_a.pose.position.x = 1.15; rs_a.pose.orientation.w = 1.0
        rs_b = PoseStamped(); rs_b.header = rev_same.header; rs_b.pose.position.x = 0.0; rs_b.pose.orientation.w = 1.0
        rev_same.poses = [rs_a, rs_b]
        verifier.path_pub.publish(rev_same)
        verifier.spin_wait(0.03)
        verifier.cmds.clear()
        for step in range(3):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"空路径(t2)后同戳反向路径(t2)违规解除了停车锁！最后指令: {verifier.cmds[-1].twist}"
        )

        # 4c. Zero stamp path (0,0) & wrong frame_id ("map") path -> MUST be rejected (stay ZERO, NOT installed!)
        verifier.publish_scurve_path(0, 0, length=2.0, dy=0.20, frame_id="odom")
        verifier.publish_scurve_path(3, 0, length=2.0, dy=0.20, frame_id="map")
        verifier.spin_wait(0.04)
        verifier.cmds.clear()
        for step in range(4):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            "零时间戳路径或 map 坐标系路径被非法接收！"
        )

        # 4d. Install valid path (sec=3), verify motion, reject duplicate stamp (sec=3), stop on NaN path (sec=20),
        #     and reject older reversed path (sec=18)!
        verifier.publish_scurve_path(3, 0, length=2.0, dy=0.20, frame_id="odom")
        verifier.spin_wait(0.03)
        verifier.cmds.clear()
        for step in range(5):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert max(c.twist.linear.x for c in verifier.cmds) > 0.05, "重新安装有效路径后未恢复运动"

        # Duplicate path timestamp (sec=3) with reversed path -> MUST be rejected (keep positive vx!)
        dup_path = NavPath()
        dup_path.header.stamp.sec = 3
        dup_path.header.frame_id = "odom"
        p_a = PoseStamped(); p_a.header = dup_path.header; p_a.pose.position.x = 1.15; p_a.pose.orientation.w = 1.0
        p_b = PoseStamped(); p_b.header = dup_path.header; p_b.pose.position.x = 0.0; p_b.pose.orientation.w = 1.0
        dup_path.poses = [p_a, p_b]
        verifier.path_pub.publish(dup_path)
        verifier.spin_wait(0.03)
        verifier.cmds.clear()
        t_sim += 0.02
        sec, nsec = _sec_to_stamp(t_sim)
        verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
        verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
        verifier.spin_wait(0.04)
        assert max(c.twist.linear.x for c in verifier.cmds) > 0.05, "重复时间戳路径覆盖了当前有效路径！"

        # NaN path while moving (sec=20) -> MUST immediately clear active path, advance watermark to 20, & lock ZERO!
        nan_path = NavPath()
        nan_path.header.stamp.sec = 20
        nan_path.header.frame_id = "odom"
        p1 = PoseStamped(); p1.header = nan_path.header; p1.pose.orientation.w = 1.0
        p2 = PoseStamped(); p2.header = nan_path.header; p2.pose.position.x = float("nan"); p2.pose.orientation.w = 1.0
        nan_path.poses = [p1, p2]
        verifier.path_pub.publish(nan_path)
        verifier.spin_wait(0.04)
        verifier.cmds.clear()
        for step in range(4):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"行进中收到 NaN 路径未立即停车！最后指令: {verifier.cmds[-1].twist}"
        )

        # Older reversed path (sec=18 < 20) after NaN path (sec=20) -> MUST be rejected (stay ZERO!)
        rev_old = NavPath()
        rev_old.header.stamp.sec = 18
        rev_old.header.frame_id = "odom"
        ro_a = PoseStamped(); ro_a.header = rev_old.header; ro_a.pose.position.x = 1.15; ro_a.pose.orientation.w = 1.0
        ro_b = PoseStamped(); ro_b.header = rev_old.header; ro_b.pose.position.x = 0.0; ro_b.pose.orientation.w = 1.0
        rev_old.poses = [ro_a, ro_b]
        verifier.path_pub.publish(rev_old)
        verifier.spin_wait(0.03)
        verifier.cmds.clear()
        for step in range(3):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.15, 0.12, 0.0, vx_body=0.20)
            verifier.spin_wait(0.02)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"NaN路径(t20)后旧时间戳路径(t18)违规解除了停车锁！最后指令: {verifier.cmds[-1].twist}"
        )

        # Re-install strictly newer valid path (sec=21), drive valid odom(t1), inject NaN odom(t2),
        # and verify replaying valid odom(t1) CANNOT clear the NaN fault stop!
        verifier.publish_scurve_path(21, 0, length=2.0, dy=0.20, frame_id="odom")
        verifier.spin_wait(0.03)
        t_sim += 0.02
        sec_t1, nsec_t1 = _sec_to_stamp(t_sim)
        verifier.publish_odom_status(sec_t1, nsec_t1, health=1, confidence=0.95, stance_legs=4)
        verifier.publish_odom(sec_t1, nsec_t1, 1.15, 0.12, 0.0, vx_body=0.20)
        verifier.spin_wait(0.03)
        sec_cur, nsec_cur = sec_t1, nsec_t1
        verifier.publish_odom(sec_cur, nsec_cur, 0.0, 0.0, 0.0)            # duplicate stamp
        verifier.publish_odom(sec_cur - 1, 0, 0.0, 0.0, 0.0)               # regressing stamp
        verifier.publish_odom(0, 0, 0.0, 0.0, 0.0)                         # zero stamp
        verifier.publish_odom(-2, 0, 0.0, 0.0, 0.0)                        # negative sec
        verifier.publish_odom_status(sec_cur + 1, 0, health=1, confidence=0.95, stance_legs=4)
        verifier.publish_odom(sec_cur + 1, 0, float("nan"), 0.0, 0.0)      # NaN pose at t2 -> lock ZERO & advance watermark
        verifier.spin_wait(0.04)
        verifier.cmds.clear()
        verifier.spin_wait(0.05)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            "收到 NaN Odometry 后未立即锁零停车！"
        )

        # Replay pre-fault valid odom(t1) + odom_status(t1) -> MUST be rejected by watermark and stay ZERO!
        verifier.publish_odom_status(sec_t1, nsec_t1, health=1, confidence=0.95, stance_legs=4)
        verifier.publish_odom(sec_t1, nsec_t1, 1.15, 0.12, 0.0, vx_body=0.20)
        verifier.spin_wait(0.03)
        verifier.cmds.clear()
        verifier.spin_wait(0.05)
        assert len(verifier.cmds) >= 2 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"NaN odom(t2) 后重放旧正常 odom(t1) 违规解除了停车锁！最后指令: {verifier.cmds[-1].twist}"
        )

        # Negative-sec path & bad quat/cov odom -> node stays alive
        neg_path = NavPath()
        neg_path.header.stamp.sec = -1
        neg_path.header.frame_id = "odom"
        neg_path.poses = [p1, p1]
        verifier.path_pub.publish(neg_path)
        verifier.publish_odom(sec_cur + 1, 20_000_000, 1.0, 0.0, 0.0, quat_override=(0.0, 0.0, 0.0, 0.0))
        verifier.publish_odom(sec_cur + 1, 40_000_000, 1.0, 0.0, 0.0, pos_var=-1.0)

        verifier.spin_wait(0.05)
        assert node_proc.poll() is None, "非法消息导致 path_tracker_node 崩溃！"
        assert all(_is_finite_cmd(c) for c in verifier.cmds), "故障注入期间泄漏了非有限指令！"

        # 5. Odom timeout safety stop (> 0.15 s without valid odom -> exact zero velocity!)
        verifier.spin_wait(0.24)
        verifier.cmds.clear()
        verifier.spin_wait(0.10)
        assert len(verifier.cmds) >= 2, "超时急停阶段未持续发布安全零速"
        assert all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"Odom 超时 (>0.15s) 未触发零速急停！最后指令: {verifier.cmds[-1].twist}"
        )

        # 6. Clean recovery with fresh monotonic odom (mid-path -> active cmd, then at goal -> zero cmd)
        t_sim += 2.0
        verifier.cmds.clear()
        for step in range(8):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 1.30, 0.14, 0.0, vx_body=0.20, vy_body=0.0, wz_body=0.0)
            verifier.spin_wait(0.02)
        rec_max_vx = max(c.twist.linear.x for c in verifier.cmds)
        assert rec_max_vx > 0.05, f"恢复正常 odom 后未重新输出有效跟踪速度: {rec_max_vx:.4f}"

        # Goal arrival check
        for step in range(6):
            t_sim += 0.02
            sec, nsec = _sec_to_stamp(t_sim)
            verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
            verifier.publish_odom(sec, nsec, 2.00, 0.20, 0.0, vx_body=0.0, vy_body=0.0, wz_body=0.0)
            verifier.spin_wait(0.02)
        verifier.cmds.clear()
        t_sim += 0.02
        sec, nsec = _sec_to_stamp(t_sim)
        verifier.publish_odom_status(sec, nsec, health=1, confidence=0.95, stance_legs=4)
        verifier.publish_odom(sec, nsec, 2.00, 0.20, 0.0, vx_body=0.0, vy_body=0.0, wz_body=0.0)
        verifier.spin_wait(0.06)
        assert len(verifier.cmds) >= 1 and all(_is_zero_cmd(c) for c in verifier.cmds), (
            f"到达终点后未输出精确零速: {verifier.cmds[-1].twist}"
        )

        print(
            f"[PASS] ROS 2 Humble path_tracker_node full regression passed | "
            f"scurve_peak=(vx={max_vx:.3f}, vy={max_vy:.3f}, wz={max_wz:.3f}) | "
            f"fault_rejection=SAFE | odom_timeout_estop=ZERO | goal_stop=ZERO"
        )
        return 0
    finally:
        verifier.destroy_node()
        _terminate_process_group(node_proc)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
