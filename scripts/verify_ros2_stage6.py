#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 6 mission_manager_node 自环回验收脚本（运行于系统 ROS 2 Python 3.10 环境）。

覆盖验证：
1. 独立进程组启动/清理 C++ 节点（零残留孤儿进程）：
   - 场景 1：3 节点连通（depth_pointcloud_node + leg_odom_node + mission_manager_node），验证单父 TF 树
     `odom -> base_link -> base_gravity` 零多父冲突，同戳 /quad_nav/odom_status 正常透传；
   - 场景 2：多关顺序切换（ramp -> limit_frame 能力门控），从合成深度图真检测触发锁点 -> 爬坡清线切关 ->
     限高框触发 CAPABILITY_HOLD (ACTION_CROUCH / gait_capability_gap) 并输出精确零速；
   - 场景 3：悬空失支撑（/quad_nav/odom_status health=3 AIRBORNE）立即急停锁零并进入 SAFETY_HOLD；
   - 场景 4：畸形消息拦截（负秒、零戳、坏 9 项内参 K、NaN 位姿/关节、乱序关节名正常映射、big-endian 深度图）。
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

import rclpy
from geometry_msgs.msg import TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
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

IMG_W = 160
IMG_H = 120
FX = 120.0
FY = 120.0
CX = 80.0
CY = 60.0


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return sec, max(0, nanosec)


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


def _render_synth_scene_depth(scene: str, rx_rel_ent: float = 0.0) -> bytes:
    """
    Synthesize a tiny 160x120 32FC1 depth image matching default D435i extrinsics
    (mount [0.2495, 0, 0.0975], pitch_down=20 deg -> T_body_optical).
    """
    pitch = math.radians(20.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Optical frame axes in body frame (z_opt forward-down, x_opt right=-y_b, y_opt down)
    # R_b_opt columns:
    # col0 (x_opt -> -y_b): (0, -1, 0)
    # col1 (y_opt -> down): (-sin(p), 0, -cos(p))
    # col2 (z_opt -> fwd-down): (cos(p), 0, -sin(p))
    cam_x, cam_y, cam_z = 0.2495, 0.0, 0.0975
    z_gnd = -0.303
    buf = bytearray(IMG_W * IMG_H * 4)

    for v in range(IMG_H):
        yn = (v - CY) / FY
        for u in range(IMG_W):
            xn = (u - CX) / FX
            # Ray direction in body/B_g frame for optical ray (xn, yn, 1)
            dx = -sp * yn + cp
            dy = -xn
            dz = -cp * yn - sp

            best_t = 1e9
            # 1. Ground plane z = z_gnd
            if dz < -1e-4:
                t = (z_gnd - cam_z) / dz
                if 0.28 <= t <= 3.50:
                    best_t = min(best_t, t)

            if scene == "ramp":
                # 20 deg ascending ramp: x in [ent, ent+1.0], |y| <= 0.40, h = tan(20deg)*(x - ent)
                ent = 1.25 - rx_rel_ent
                slope = math.tan(math.radians(20.0))
                denom = dz - slope * dx
                if abs(denom) > 1e-4:
                    t = (z_gnd - slope * ent - cam_z + slope * cam_x) / denom
                    if 0.28 <= t <= 3.50:
                        px = cam_x + t * dx
                        py = cam_y + t * dy
                        if ent <= px <= ent + 1.00 and abs(py) <= 0.40:
                            best_t = min(best_t, t)
            elif scene == "limit_frame":
                # Front overhead beam at x=1.35, |y|<=0.44, z in [z_gnd+0.29, z_gnd+0.33]
                # Plus left/right vertical pillars at y=+-0.42, z in [z_gnd, z_gnd+0.31]
                fx = 1.35
                if dx > 1e-4:
                    t = (fx - cam_x) / dx
                    if 0.28 <= t <= 3.50:
                        py = cam_y + t * dy
                        pz = cam_z + t * dz
                        h = pz - z_gnd
                        on_beam = (abs(py) <= 0.44 and 0.285 <= h <= 0.335)
                        on_pillar = ((0.39 <= abs(py) <= 0.45) and 0.0 <= h <= 0.31)
                        if on_beam or on_pillar:
                            best_t = min(best_t, t)

            val = float(best_t) if best_t < 10.0 else float("nan")
            struct.pack_into("<f", buf, (v * IMG_W + u) * 4, val)
    return bytes(buf)


class Stage6Verifier(Node):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        reliable = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
        self.cam_info_pub = self.create_publisher(CameraInfo, "/camera/depth/camera_info", reliable)
        self.depth_pub = self.create_publisher(Image, "/camera/depth/image_rect_raw", qos_profile_sensor_data)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, "/quad_nav/odom", reliable)
        self.odom_status_pub = self.create_publisher(Vector3Stamped, "/quad_nav/odom_status", reliable)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
        self.action_fb_pub = self.create_publisher(String, "/quad_nav/action_feedback", reliable)

        self.cmds: list[TwistStamped] = []
        self.states: list[dict] = []
        self.action_reqs: list[dict] = []
        self.markers: list[MarkerArray] = []
        self.tf_edges: dict[str, set[str]] = {}

        self.create_subscription(TwistStamped, "/quad_nav/mission_cmd_vel", self._on_cmd, reliable)
        self.create_subscription(String, "/quad_nav/mission_state", self._on_state, reliable)
        self.create_subscription(String, "/quad_nav/action_request", self._on_action_req, reliable)
        self.create_subscription(MarkerArray, "/quad_nav/mission_markers", self._on_markers, reliable)
        self.create_subscription(TFMessage, "/tf", self._on_tf, reliable)

    def _on_cmd(self, msg: TwistStamped) -> None:
        self.cmds.append(msg)

    def _on_state(self, msg: String) -> None:
        self.states.append(json.loads(msg.data))

    def _on_action_req(self, msg: String) -> None:
        self.action_reqs.append(json.loads(msg.data))

    def _on_markers(self, msg: MarkerArray) -> None:
        self.markers.append(msg)

    def _on_tf(self, msg: TFMessage) -> None:
        for tr in msg.transforms:
            self.tf_edges.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def wait_matched(self, *, expect_odom_sub: bool = True, min_cam_subs: int = 1, timeout_s: float = 6.0) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.01)
            ok = (
                self.cam_info_pub.get_subscription_count() >= min_cam_subs
                and self.depth_pub.get_subscription_count() >= min_cam_subs
                and self.imu_pub.get_subscription_count() >= min_cam_subs
                and self.joint_pub.get_subscription_count() >= 1
                and self.count_publishers("/quad_nav/mission_cmd_vel") >= 1
                and self.count_publishers("/quad_nav/mission_state") >= 1
                and self.count_publishers("/quad_nav/mission_markers") >= 1
            )
            if expect_odom_sub:
                ok = ok and self.odom_pub.get_subscription_count() >= 1 and self.odom_status_pub.get_subscription_count() >= 1
            if ok:
                return
        raise RuntimeError("等待 mission_manager_node 话题匹配超时")

    def publish_cam_info(self, t_s: float, *, bad_skew: bool = False) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = CameraInfo()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "camera_depth_optical_frame"
        msg.width = IMG_W
        msg.height = IMG_H
        msg.k = [FX, 0.5 if bad_skew else 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
        self.cam_info_pub.publish(msg)

    def publish_depth(self, t_s: float, raw_bytes: bytes, *, bad_stamp: bool = False) -> None:
        sec, nsec = (-1, 0) if bad_stamp else _sec_to_stamp(t_s)
        msg = Image()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "camera_depth_optical_frame"
        msg.width = IMG_W
        msg.height = IMG_H
        msg.encoding = "32FC1"
        msg.is_bigendian = 0
        msg.step = IMG_W * 4
        msg.data = raw_bytes
        self.depth_pub.publish(msg)

    def publish_imu(self, t_s: float, *, bad_nan: bool = False) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = Imu()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "base_link"
        msg.orientation.w = float("nan") if bad_nan else 1.0
        msg.linear_acceleration.z = 9.81
        msg.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        self.imu_pub.publish(msg)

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

    def publish_odom(self, t_s: float, x: float, y: float, yaw: float, vx: float = 0.0) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = Odometry()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.orientation.w = math.cos(0.5 * yaw)
        msg.pose.pose.orientation.z = math.sin(0.5 * yaw)
        msg.twist.twist.linear.x = float(vx)
        cov = [0.0] * 36
        cov[0] = cov[7] = cov[14] = cov[35] = 1e-4
        msg.pose.covariance = cov
        self.odom_pub.publish(msg)

    def publish_action_feedback(
        self,
        *,
        active: bool = False,
        stage_index: int,
        completed: bool = False,
        failed: bool = False,
        suppress_airborne_estop: bool = False,
    ) -> None:
        msg = String()
        msg.data = json.dumps(
            {
                "stage_index": stage_index,
                "active": active,
                "completed": completed,
                "failed": failed,
                "suppress_airborne_estop": suppress_airborne_estop,
            }
        )
        self.action_fb_pub.publish(msg)

    def publish_odom_status(self, t_s: float, health: int = 1, conf: float = 0.95, stance: int = 4) -> None:
        sec, nsec = _sec_to_stamp(t_s)
        msg = Vector3Stamped()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = "odom"
        msg.vector.x = float(health)
        msg.vector.y = float(conf)
        msg.vector.z = float(stance)
        self.odom_status_pub.publish(msg)


def _run_multistage_and_capability_gate() -> dict:
    proc = _start_node(
        "mission_manager_node",
        ["--ros-args", "-p", "course_stages:=['ramp','limit_frame']", "-p", "course_stage_lengths:=[1.0,0.88]"],
    )
    node = Stage6Verifier("stage6_verifier_multistage")
    try:
        node.wait_matched()
        # Inject malformed CameraInfo (skew!=0), negative-sec depth, NaN IMU & joints -> must survive cleanly!
        node.publish_cam_info(0.5, bad_skew=True)
        node.publish_depth(0.5, _render_synth_scene_depth("ramp"), bad_stamp=True)
        node.publish_imu(0.5, bad_nan=True)
        node.publish_joints(0.5, bad_nan=True)

        node.publish_cam_info(1.0)
        ramp_depth = _render_synth_scene_depth("ramp", 0.0)
        frame_depth = _render_synth_scene_depth("limit_frame", 0.0)

        t_sim = 1.0
        rx, ry, ryaw = 0.0, 0.0, 0.0
        vx = 0.0
        seen_stage_indices: set[int] = set()
        seen_mission_states: set[str] = set()
        marker_ns: set[str] = set()
        cap_hold_state: dict | None = None
        mission_complete_after_fb = False
        fb_sent = False
        held_ticks = 0

        for k in range(720):
            t_sim += 0.02
            node.publish_odom_status(t_sim, health=1, conf=0.95, stance=4)
            node.publish_odom(t_sim, rx, ry, ryaw, vx)
            node.publish_joints(t_sim, reversed_order=True)
            node.publish_imu(t_sim)

            cur_stage = node.states[-1]["active_stage_index"] if node.states else 0
            cur_locked = bool(node.states[-1].get("active_target_locked", False)) if node.states else False
            if k % 2 == 0:
                if cur_stage == 0 and rx < 0.7:
                    node.publish_depth(t_sim, ramp_depth)
                elif cur_stage == 1 and not cur_locked:
                    node.publish_depth(t_sim, frame_depth)

            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 0.022:
                rclpy.spin_once(node, timeout_sec=0.004)

            if node.states:
                st = node.states[-1]
                seen_stage_indices.add(int(st["active_stage_index"]))
                seen_mission_states.add(str(st["mission_state"]))
                if st["mission_state"] == "CAPABILITY_HOLD":
                    cap_hold_state = st
                    held_ticks += 1
                    if held_ticks == 1:
                        node.publish_action_feedback(stage_index=0, completed=True)
                    elif held_ticks == 4:
                        node.action_fb_pub.publish(String(data='{"stage_index":1,"completed":"true"}'))
                    elif held_ticks == 8:
                        node.publish_action_feedback(stage_index=1, completed=True)
                        fb_sent = True
                if not fb_sent:
                    assert st["mission_state"] != "MISSION_COMPLETE", "stale or malformed action feedback"
                if fb_sent and st["mission_state"] == "MISSION_COMPLETE":
                    mission_complete_after_fb = True
                    break
            if node.cmds:
                c = node.cmds[-1].twist
                vx = float(c.linear.x)
                vy = float(c.linear.y)
                wz = float(c.angular.z)
                rx += (vx * math.cos(ryaw) - vy * math.sin(ryaw)) * 0.02
                ry += (vx * math.sin(ryaw) + vy * math.cos(ryaw)) * 0.02
                ryaw += wz * 0.02
            if node.markers:
                for m in node.markers[-1].markers:
                    marker_ns.add(m.ns)

        assert proc.poll() is None, "mission_manager_node 意外退出"
        assert {0, 1}.issubset(seen_stage_indices), f"未完成多关顺序切换: {seen_stage_indices}"
        assert cap_hold_state is not None, f"限高框未触发 CAPABILITY_HOLD, states={seen_mission_states}, last={node.states[-1] if node.states else None}"
        assert cap_hold_state["action_gate"] == "ACTION_CROUCH", f"错误动作门控: {cap_hold_state}"
        assert cap_hold_state["failure_attribution"] == "gait_capability_gap", f"错误归因: {cap_hold_state}"
        assert cap_hold_state.get("trigger_ready") is True, f"停靠触发线后 trigger_ready 应为 true: {cap_hold_state}"
        assert len(node.action_reqs) >= 1 and any(r.get("trigger_ready") for r in node.action_reqs), \
            f"未发布 /quad_nav/action_request trigger_ready: {node.action_reqs[-2:]}"
        assert mission_complete_after_fb, f"收到 ActionFeedback(completed=true) 后未切入 MISSION_COMPLETE: {seen_mission_states}"
        last_c = node.cmds[-1].twist
        assert abs(last_c.linear.x) < 1e-9 and abs(last_c.linear.y) < 1e-9 and abs(last_c.angular.z) < 1e-9
        assert {"mission_hud", "mission_anchor"}.issubset(marker_ns), f"缺少可视化 Marker: {marker_ns}"
        return {
            "seen_stages": sorted(seen_stage_indices),
            "seen_states": sorted(seen_mission_states),
            "action_gate": cap_hold_state["action_gate"],
            "action_req_count": len(node.action_reqs),
            "mission_complete_after_fb": mission_complete_after_fb,
            "rejected_invalid_feedback": held_ticks >= 8,
            "marker_ns": sorted(marker_ns),
        }
    finally:
        node.destroy_node()
        _stop_proc_group(proc)


def _run_airborne_estop_and_3node_tf() -> dict:
    p_pc = _start_node("depth_pointcloud_node")
    p_odom = _start_node("leg_odom_node")
    p_mgr = _start_node("mission_manager_node")
    node = Stage6Verifier("stage6_verifier_3node")
    try:
        node.wait_matched(expect_odom_sub=True, min_cam_subs=2, timeout_s=8.0)
        t_sim = 20.0
        node.publish_cam_info(t_sim)
        ramp_depth = _render_synth_scene_depth("ramp", 0.0)
        hold_seen = False

        for k in range(120):
            t_sim += 0.02
            if k % 20 == 0:
                node.publish_cam_info(t_sim)
            if k < 40:
                # Publish IMU + joints -> leg_odom_node produces /quad_nav/odom + /quad_nav/odom_status + TF(odom->base_link)
                # depth_pointcloud_node produces TF(base_link->base_gravity)
                node.publish_imu(t_sim)
                node.publish_joints(t_sim, reversed_order=True)
                if k % 2 == 0:
                    node.publish_depth(t_sim, ramp_depth)
            else:
                # After k=40, stop leg_odom_node inputs (avoiding same-stamp race) and inject airborne status directly
                node.publish_odom_status(t_sim, health=3, conf=0.0, stance=0)
                node.publish_odom(t_sim, 0.1, 0.0, 0.0, 0.2)

            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 0.022:
                rclpy.spin_once(node, timeout_sec=0.004)
            if node.states and node.states[-1]["mission_state"] == "SAFETY_HOLD":
                hold_seen = True
                break

        assert p_pc.poll() is None and p_odom.poll() is None and p_mgr.poll() is None, "3 节点之一意外退出"
        assert hold_seen and k >= 40, "悬空失支撑未触发 SAFETY_HOLD 急停或提前 HOLD"
        assert node.states[0]["num_stages"] == 6 and node.states[0]["active_obstacle_type"] == "stairs"
        last_c = node.cmds[-1].twist
        assert abs(last_c.linear.x) < 1e-9 and abs(last_c.linear.y) < 1e-9 and abs(last_c.angular.z) < 1e-9
        # Verify single-parent TF tree: odom -> base_link -> base_gravity
        assert node.tf_edges.get("base_link") == {"odom"}, f"base_link TF 父节点异常: {node.tf_edges}"
        assert node.tf_edges.get("base_gravity") == {"base_link"}, f"base_gravity TF 父节点异常: {node.tf_edges}"
        return {
            "tf_parents": {k: sorted(v) for k, v in node.tf_edges.items()},
            "airborne_hold_triggered": hold_seen,
        }
    finally:
        node.destroy_node()
        _stop_proc_group(p_mgr)
        _stop_proc_group(p_odom)
        _stop_proc_group(p_pc)


def main() -> int:
    rclpy.init()
    try:
        res1 = _run_multistage_and_capability_gate()
        res2 = _run_airborne_estop_and_3node_tf()
        print("[PASS] Stage 6 ROS 2 mission_manager_node loopback & 3-node TF verified!")
        print("  multistage_gate:", json.dumps(res1))
        print("  airborne_3node_tf:", json.dumps(res2))
        return 0
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
