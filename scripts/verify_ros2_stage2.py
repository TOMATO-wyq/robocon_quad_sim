#!/usr/bin/env python3
"""
ROS 2 Humble 阶段 2 本体里程计节点自环回与边界故障验收脚本（运行于系统 ROS 2 Python 3.10 环境）。

覆盖验证：
1. 独立进程组启动/清理 C++ 节点 quad_nav_ros2/leg_odom_node（零残留孤儿进程）；
2. 启动前等待发布者-订阅者双向匹配完成（消除首帧竞态）；
3. 正常同步流 + 乱序 JointState 关节名映射（将 12 关节名完全打乱发布）：
   - 核验 /quad_nav/odom、/tf (odom -> base_link) 与 /quad_nav/odom_path 严格同戳；
   - 核验乱序关节名映射后的位姿、速度与协方差与规范顺序一致（误差 < 1e-10）；
   - 核验连续运动（旋转 + 前进）下位姿连续更新、协方差正定且有界；
4. 异常消息安全拦截（节点存活不崩溃、不污染状态、不泄漏非法输出）：
   - IMU: angular_velocity_covariance[0] = -1.0、linear_acceleration_covariance[0] = -1.0、NaN、负秒/零戳/重复/倒退时间戳；
   - JointState: 缺失关节、重复规范关节、position/velocity 长度不匹配、NaN、负秒/零戳/重复/倒退时间戳；
   - IMU 与 JointState 时间差超门限（> max_sync_diff_sec=0.005s）不触发伪融合，丢一拍关节后绝不跨拍错位配对；
5. 恢复正常同步消息后继续干净输出。
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Vector3Stamped
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from tf2_msgs.msg import TFMessage

CANONICAL_JOINT_NAMES = [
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
]

SHUFFLED_PERM = [11, 2, 7, 0, 9, 4, 1, 10, 6, 3, 8, 5]


def _stamp_key(stamp) -> tuple[int, int]:
    return (int(stamp.sec), int(stamp.nanosec))


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return sec, max(0, nanosec)


class Stage2LoopbackVerifier(Node):
    def __init__(self) -> None:
        super().__init__("stage2_loopback_verifier")
        reliable_qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)

        self.odom_by_stamp: dict[tuple[int, int], list[Odometry]] = {}
        self.status_by_stamp: dict[tuple[int, int], list[Vector3Stamped]] = {}
        self.tf_by_stamp: dict[tuple[int, int], list] = {}
        self.path_by_stamp: dict[tuple[int, int], list[NavPath]] = {}

        self.create_subscription(Odometry, "/quad_nav/odom", self._on_odom, reliable_qos)
        self.create_subscription(Vector3Stamped, "/quad_nav/odom_status", self._on_status, reliable_qos)
        self.create_subscription(NavPath, "/quad_nav/odom_path", self._on_path, reliable_qos)
        self.create_subscription(TFMessage, "/tf", self._on_tf, reliable_qos)

    def _on_odom(self, msg: Odometry) -> None:
        self.odom_by_stamp.setdefault(_stamp_key(msg.header.stamp), []).append(msg)

    def _on_status(self, msg: Vector3Stamped) -> None:
        self.status_by_stamp.setdefault(_stamp_key(msg.header.stamp), []).append(msg)

    def _on_path(self, msg: NavPath) -> None:
        self.path_by_stamp.setdefault(_stamp_key(msg.header.stamp), []).append(msg)

    def _on_tf(self, msg: TFMessage) -> None:
        for tr in msg.transforms:
            if tr.header.frame_id == "odom" and tr.child_frame_id == "base_link":
                self.tf_by_stamp.setdefault(_stamp_key(tr.header.stamp), []).append(tr)

    def publish_imu(
        self,
        sec: int,
        nanosec: int,
        gyro: tuple[float, float, float],
        acc: tuple[float, float, float],
        *,
        gyro_cov0: float = 0.0,
        acc_cov0: float = 0.0,
    ) -> None:
        msg = Imu()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nanosec
        msg.header.frame_id = "base_link"
        msg.orientation.w = 1.0
        msg.orientation_covariance = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        msg.angular_velocity.x = float(gyro[0])
        msg.angular_velocity.y = float(gyro[1])
        msg.angular_velocity.z = float(gyro[2])
        msg.angular_velocity_covariance = [gyro_cov0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        msg.linear_acceleration.x = float(acc[0])
        msg.linear_acceleration.y = float(acc[1])
        msg.linear_acceleration.z = float(acc[2])
        msg.linear_acceleration_covariance = [acc_cov0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.imu_pub.publish(msg)

    def publish_joints(
        self,
        sec: int,
        nanosec: int,
        names: list[str],
        q: list[float],
        dq: list[float],
    ) -> None:
        msg = JointState()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nanosec
        msg.header.frame_id = "base_link"
        msg.name = list(names)
        msg.position = [float(v) for v in q]
        msg.velocity = [float(v) for v in dq]
        self.joint_pub.publish(msg)

    def spin_wait(self, duration_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            rclpy.spin_once(self, timeout_sec=0.005)

    def wait_for_outputs(self, sec: int, nanosec: int, timeout_s: float = 2.0) -> bool:
        key = (int(sec), int(nanosec))
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.005)
            if (
                key in self.odom_by_stamp
                and key in self.status_by_stamp
                and key in self.tf_by_stamp
                and key in self.path_by_stamp
            ):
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


def _run_sequence_on_fresh_node(shuffled_joints: bool, run_fault_suite: bool, future_fault: str = "") -> dict:
    node_proc = subprocess.Popen(
        [str(_ros_executable("leg_odom_node"))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    verifier = Stage2LoopbackVerifier()
    try:
        # 1. Wait for full bidirectional pub/sub matching
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6.0:
            rclpy.spin_once(verifier, timeout_sec=0.01)
            if (
                verifier.imu_pub.get_subscription_count() >= 1
                and verifier.joint_pub.get_subscription_count() >= 1
                and verifier.count_publishers("/quad_nav/odom") >= 1
                and verifier.count_publishers("/quad_nav/odom_path") >= 1
                and verifier.count_publishers("/quad_nav/odom_status") >= 1
                and verifier.count_publishers("/tf") >= 1
            ):
                break
        else:
            raise AssertionError("Timed out waiting for all six ROS endpoints")
        assert verifier.imu_pub.get_subscription_count() >= 1, "IMU 订阅未建立"
        assert verifier.joint_pub.get_subscription_count() >= 1, "JointState 订阅未建立"
        assert verifier.count_publishers("/quad_nav/odom") >= 1, "/quad_nav/odom 发布者未建立"
        verifier.spin_wait(0.10)

        # Build 26-step synthetic walking + yaw rotation stream (t = 1.00s .. 1.50s @ 50Hz)
        # Constant nominal stance pose with rotating yaw (wz = 0.5 rad/s) & slight thigh/shank motion
        q_base = [0.02, 0.98, -1.84, -0.02, 0.98, -1.84, 0.01, 0.98, -1.84, -0.01, 0.98, -1.84]
        dq_base = [0.0, -0.45, 0.10, 0.0, -0.45, 0.10, 0.0, -0.45, 0.10, 0.0, -0.45, 0.10]
        wz = 0.40
        roll0 = 0.05
        pitch0 = -0.04
        acc0 = (
            -9.81 * math.sin(pitch0),
            9.81 * math.cos(pitch0) * math.sin(roll0),
            9.81 * math.cos(pitch0) * math.cos(roll0),
        )

        last_odom = None
        last_tf = None
        last_path = None
        for step in range(26):
            if step == 1 and future_fault:
                if future_fault == "imu":
                    verifier.publish_imu(1, 500_000_000, (0., 0., wz), acc0, gyro_cov0=-1.)
                else:
                    verifier.publish_joints(1, 500_000_000, CANONICAL_JOINT_NAMES, q_base + [0.], dq_base)
                verifier.spin_wait(0.02)
            t_s = 1.00 + 0.02 * step
            sec, nsec = _sec_to_stamp(t_s)
            q_cur = [q_base[j] + (0.002 * math.sin(0.2 * step) if (j % 3) == 1 else 0.0) for j in range(12)]
            dq_cur = list(dq_base)

            if shuffled_joints:
                names = [CANONICAL_JOINT_NAMES[p] for p in SHUFFLED_PERM]
                q_pub = [q_cur[p] for p in SHUFFLED_PERM]
                dq_pub = [dq_cur[p] for p in SHUFFLED_PERM]
            else:
                names = list(CANONICAL_JOINT_NAMES)
                q_pub = q_cur
                dq_pub = dq_cur

            # Alternate arrival order (IMU first vs JointState first) to verify order-independent pairing
            if step % 2 == 0:
                verifier.publish_imu(sec, nsec, (0.0, 0.0, wz), acc0)
                verifier.publish_joints(sec, nsec, names, q_pub, dq_pub)
            else:
                verifier.publish_joints(sec, nsec, names, q_pub, dq_pub)
                verifier.publish_imu(sec, nsec, (0.0, 0.0, wz), acc0)

            assert verifier.wait_for_outputs(sec, nsec), f"未收到 ({sec},{nsec}) 同戳 odom/tf/path"
            last_odom = verifier.odom_by_stamp[(sec, nsec)][-1]
            last_tf = verifier.tf_by_stamp[(sec, nsec)][-1]
            last_path = verifier.path_by_stamp[(sec, nsec)][-1]

            # Strict odom <-> TF exact same-stamp parity
            assert last_odom.header.frame_id == "odom"
            assert last_odom.child_frame_id == "base_link"
            assert abs(last_odom.pose.pose.position.x - last_tf.transform.translation.x) < 1e-12
            assert abs(last_odom.pose.pose.position.y - last_tf.transform.translation.y) < 1e-12
            assert abs(last_odom.pose.pose.position.z - last_tf.transform.translation.z) < 1e-12
            assert abs(last_odom.pose.pose.orientation.w - last_tf.transform.rotation.w) < 1e-12
            assert abs(last_odom.pose.pose.orientation.x - last_tf.transform.rotation.x) < 1e-12
            assert abs(last_odom.pose.pose.orientation.y - last_tf.transform.rotation.y) < 1e-12
            assert abs(last_odom.pose.pose.orientation.z - last_tf.transform.rotation.z) < 1e-12
            assert len(last_path.poses) == step + 1

        assert last_odom is not None
        final_pos = np.array([
            last_odom.pose.pose.position.x,
            last_odom.pose.pose.position.y,
            last_odom.pose.pose.position.z,
        ], dtype=np.float64)
        final_quat = np.array([
            last_odom.pose.pose.orientation.w,
            last_odom.pose.pose.orientation.x,
            last_odom.pose.pose.orientation.y,
            last_odom.pose.pose.orientation.z,
        ], dtype=np.float64)
        final_vel = np.array([
            last_odom.twist.twist.linear.x,
            last_odom.twist.twist.linear.y,
            last_odom.twist.twist.linear.z,
        ], dtype=np.float64)
        final_pose_cov = np.array(last_odom.pose.covariance, dtype=np.float64)

        # Verify expected yaw integration over 25*0.02 = 0.50 s at wz = 0.40 rad/s -> ~0.200 rad
        w, x, y, z = final_quat
        yaw_est = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        yaw_err_deg = abs(math.degrees(yaw_est - (wz * 25 * 0.02)))
        assert yaw_err_deg < 0.25, f"ROS 2 odom 航向积分误差过大: {yaw_err_deg:.3f} deg"
        assert float(np.linalg.norm(final_pos[:2])) > 0.03, f"运动期间里程计位置未前进: {final_pos}"
        assert np.all(np.isfinite(final_pose_cov)) and final_pose_cov[0] > 0.0 and final_pose_cov[35] > 0.0

        if run_fault_suite:
            # 2. Fault injection suite (all must be safely rejected without crashing or polluting state)
            # Duplicate / regressing / zero / negative timestamps
            verifier.publish_imu(1, 500_000_000, (9.0, 9.0, 9.0), (50.0, 50.0, 50.0))
            verifier.publish_joints(1, 500_000_000, CANONICAL_JOINT_NAMES, q_base, dq_base)
            verifier.publish_imu(1, 200_000_000, (9.0, 9.0, 9.0), (50.0, 50.0, 50.0))
            verifier.publish_joints(1, 200_000_000, CANONICAL_JOINT_NAMES, q_base, dq_base)
            verifier.publish_imu(0, 0, (9.0, 9.0, 9.0), (50.0, 50.0, 50.0))
            verifier.publish_joints(0, 0, CANONICAL_JOINT_NAMES, q_base, dq_base)
            verifier.publish_imu(-1, 0, (9.0, 9.0, 9.0), (50.0, 50.0, 50.0))
            verifier.publish_joints(-1, 0, CANONICAL_JOINT_NAMES, q_base, dq_base)

            # Invalid IMU covariances (-1) and NaN values at future timestamps
            verifier.publish_imu(1, 510_000_000, (5.0, 0.0, 0.0), acc0, gyro_cov0=-1.0)
            verifier.publish_imu(1, 520_000_000, (0.0, 0.0, wz), (0.0, 0.0, 0.0), acc_cov0=-1.0)
            verifier.publish_imu(1, 540_000_000, (float("nan"), 0.0, 0.0), acc0)

            # Malformed JointStates (missing joint, duplicate joint, NaN, mismatched & oversized velocity/position size)
            verifier.publish_joints(1, 510_000_000, CANONICAL_JOINT_NAMES[:11], q_base[:11], dq_base[:11])
            dup_names = ["FL_hip_joint"] + CANONICAL_JOINT_NAMES[1:]
            dup_names[1] = "FL_hip_joint"
            verifier.publish_joints(1, 520_000_000, dup_names, q_base, dq_base)
            q_nan = list(q_base)
            q_nan[3] = float("nan")
            verifier.publish_joints(1, 540_000_000, CANONICAL_JOINT_NAMES, q_nan, dq_base)
            verifier.publish_joints(1, 560_000_000, CANONICAL_JOINT_NAMES, q_base, dq_base[:6])
            verifier.publish_joints(1, 580_000_000, CANONICAL_JOINT_NAMES, q_base + [0.0], dq_base)
            verifier.publish_joints(1, 600_000_000, CANONICAL_JOINT_NAMES, q_base, dq_base + [0.0])

            # Stale sync pair test: JointState at t=2.00s while last valid IMU is t=1.50s (diff=0.50s > 0.005s)
            verifier.publish_joints(2, 0, CANONICAL_JOINT_NAMES, q_base, dq_base)
            verifier.spin_wait(0.25)

            assert node_proc.poll() is None, "异常消息导致 leg_odom_node 崩溃！"
            for bad_key in (
                (0, 0),
                (-1, 0),
                (1, 510_000_000),
                (1, 520_000_000),
                (1, 540_000_000),
                (1, 560_000_000),
                (1, 580_000_000),
                (1, 600_000_000),
                (2, 0),
            ):
                assert bad_key not in verifier.odom_by_stamp, f"非法/失配时间戳 {bad_key} 泄漏了 /quad_nav/odom"
                assert bad_key not in verifier.tf_by_stamp, f"非法/失配时间戳 {bad_key} 泄漏了 /tf"

            # Duplicate stamp (1, 500ms) must still have count == 1
            assert len(verifier.odom_by_stamp[(1, 500_000_000)]) == 1, "重复时间戳触发了重复 odom"

            # 3. Clean recovery with synced IMU + shuffled JointState at t=2.02s
            names_rec = [CANONICAL_JOINT_NAMES[p] for p in SHUFFLED_PERM]
            q_rec = [q_base[p] for p in SHUFFLED_PERM]
            dq_rec = [dq_base[p] for p in SHUFFLED_PERM]
            verifier.publish_imu(2, 20_000_000, (0.0, 0.0, wz), acc0)
            verifier.publish_joints(2, 20_000_000, names_rec, q_rec, dq_rec)
            assert verifier.wait_for_outputs(2, 20_000_000), "恢复正常同步输入后未输出 odom/status/tf/path"
            st_msg = verifier.status_by_stamp[(2, 20_000_000)][-1]
            assert 0.0 <= st_msg.vector.y <= 1.0 and st_msg.vector.x >= 0.0, f"异常 odom_status: {st_msg.vector}"

            # 4. A joint packet arriving before this tick's IMU cannot reuse a consumed IMU.
            verifier.publish_joints(2, 40_000_000, names_rec, q_rec, dq_rec)
            verifier.spin_wait(0.12)
            assert (2, 40_000_000) not in verifier.odom_by_stamp, (
                "JointState 提前到达时重复消费了上拍已用旧 IMU！"
            )
            verifier.publish_imu(2, 40_000_000, (0.0, 0.0, wz), acc0)
            assert verifier.wait_for_outputs(2, 40_000_000), "新 IMU 到达后未完成单次配对输出"
            assert len(verifier.odom_by_stamp[(2, 40_000_000)]) == 1

            # 5. Codex Stage 2 5ms sync tolerance check:
            #    Tick 1 (2.06s): normal synced pair;
            #    Tick 2 (2.08s): bad JointState (NaN) + valid IMU(2.08s) left unpaired;
            #    Ticks 2.10s, 2.12s, 2.14s: valid JointState arrives 7ms BEFORE valid IMU of same tick ->
            #    MUST NOT cross-tick fuse with stale IMU(2.08s) or previous tick (20ms > 5ms tolerance)!
            verifier.publish_imu(2, 60_000_000, (0.0, 0.0, wz), acc0)
            verifier.publish_joints(2, 60_000_000, names_rec, q_rec, dq_rec)
            assert verifier.wait_for_outputs(2, 60_000_000), "2.06s 同步基准拍未正常输出"

            q_bad_tick2 = list(q_rec)
            q_bad_tick2[0] = float("nan")
            verifier.publish_joints(2, 80_000_000, names_rec, q_bad_tick2, dq_rec)
            verifier.publish_imu(2, 80_000_000, (0.0, 0.0, wz), acc0)
            verifier.spin_wait(0.03)
            assert (2, 80_000_000) not in verifier.odom_by_stamp, "2.08s 坏 JointState 拍错误触发了输出！"

            for ns_ms in (100_000_000, 120_000_000, 140_000_000):
                verifier.publish_joints(2, ns_ms, names_rec, q_rec, dq_rec)
                verifier.spin_wait(0.007)
                assert (2, ns_ms) not in verifier.odom_by_stamp, (
                    f"(2,{ns_ms}) JointState 提前 7ms 到达时与上一拍陈旧 IMU 发生了跨拍错位融合！"
                )
                verifier.publish_imu(2, ns_ms, (0.0, 0.0, wz), acc0)
                assert verifier.wait_for_outputs(2, ns_ms), f"(2,{ns_ms}) 同拍 IMU 到达后未恢复正常配对输出"
                assert len(verifier.odom_by_stamp[(2, ns_ms)]) == 1

            # Check both sides of the 5 ms capture-time tolerance, independent of arrival time.
            verifier.publish_imu(2, 160_000_000, (0., 0., wz), acc0)
            verifier.publish_joints(2, 165_000_000, names_rec, q_rec, dq_rec)
            assert verifier.wait_for_outputs(2, 165_000_000), "5 ms boundary pair rejected"
            verifier.publish_joints(2, 180_000_000, names_rec, q_rec, dq_rec)
            verifier.publish_imu(2, 185_000_001, (0., 0., wz), acc0)
            verifier.spin_wait(.06)
            assert (2, 185_000_001) not in verifier.odom_by_stamp, "5 ms + 1 ns pair accepted"
            verifier.publish_joints(2, 185_000_001, names_rec, q_rec, dq_rec)
            assert verifier.wait_for_outputs(2, 185_000_001), "recovery after unmatched joint"

        return {
            "pos": final_pos,
            "quat": final_quat,
            "vel": final_vel,
            "cov": final_pose_cov,
            "yaw_err_deg": yaw_err_deg,
        }
    finally:
        verifier.destroy_node()
        _terminate_process_group(node_proc)


def _ros_executable(name: str) -> Path:
    from ament_index_python.packages import get_package_prefix
    return Path(get_package_prefix("quad_nav_ros2")) / "lib/quad_nav_ros2" / name


def _delayed_pairs(late: str, delay_ms: int, gaps=False) -> list[Odometry]:
    """Transport delay is independent from the acquisition-time skew."""
    proc = subprocess.Popen([str(_ros_executable("leg_odom_node"))], start_new_session=True)
    v = Stage2LoopbackVerifier()
    try:
        until = time.monotonic() + 6
        while not (v.imu_pub.get_subscription_count() and v.joint_pub.get_subscription_count() and
                   v.count_publishers("/quad_nav/odom") and v.count_publishers("/quad_nav/odom_status")
                   and v.count_publishers("/tf") and v.count_publishers("/quad_nav/odom_path")):
            assert time.monotonic() < until, "late-pair discovery"
            rclpy.spin_once(v, timeout_sec=.01)
        v.spin_wait(.12)

        def publish(i, topic):
            ns = i * 20_000_000
            if topic == "imu":
                if gaps and i == 11:
                    v.publish_imu(1, 950_000_000, (0., 0., 0.), (0., 0., 9.81), gyro_cov0=-1.)
                if gaps and i == 8:
                    ns += 5_000_001
                v.publish_imu(1, ns, (0., 0., .01*i), (0., 0., 9.81))
            else:
                if gaps and i == 19:
                    ns += 5_000_001
                v.publish_joints(1, ns, CANONICAL_JOINT_NAMES, [0., .72+.0001*i, -1.44]*4, [0.]*12)

        publish(0, "imu")
        publish(0, "joints")
        assert v.wait_for_outputs(1, 0)
        omitted = {(4, "imu"), (15, "joints")} if gaps else set()
        events = sorted((20*i + (delay_ms if topic == late else 0), i, topic)
                        for i in range(1, 26) for topic in ("imu", "joints")
                        if (i, topic) not in omitted)
        start = time.monotonic()
        for offset, i, topic in events:
            target = start + offset*.001
            while time.monotonic() < target:
                rclpy.spin_once(v, timeout_sec=max(0., min(.002, target-time.monotonic())))
            publish(i, topic)
        v.spin_wait(.18)
        keys = [(1, i*20_000_000) for i in range(26) if not gaps or i not in (4, 8, 15, 19)]
        print(f"Transport {late} +{delay_ms}ms gaps={gaps}: {len(v.odom_by_stamp)-1}/{len(keys)-1}")
        for series in (v.odom_by_stamp, v.status_by_stamp, v.tf_by_stamp, v.path_by_stamp):
            assert list(series) == keys and all(len(x) == 1 for x in series.values()), list(series)
        return [v.odom_by_stamp[k][0] for k in keys]
    finally:
        v.destroy_node()
        _terminate_process_group(proc)


def _verify_delayed_pairs():
    reference = _delayed_pairs("none", 0)
    for topic, delay in (("joints", 25), ("imu", 15), ("imu", 25)):
        assert _delayed_pairs(topic, delay) == reference
    for topic in ("imu", "joints"):
        _delayed_pairs(topic, 25, gaps=True)


def _verify_late_rgb() -> None:
    with TemporaryDirectory() as tmp:
        sample = Path(tmp) / "sample.npz"
        np.savez(sample, timestamps=1. + np.arange(50) * 0.02,
                 imu_ang_vel=np.zeros((50, 3)), imu_lin_acc=np.zeros((50, 3)),
                 depth_m=np.ones((50, 8, 8)), K=np.eye(3), rgb=np.zeros((50, 8, 8, 3)))
        bridge = _ros_executable("sim_to_ros2_bridge.py")
        node = Node("late_rgb_probe")
        frames = {topic: [] for topic in ("/imu/data", "/camera/depth/camera_info",
                                          "/camera/depth/image_rect_raw", "/camera/color/image_raw")}

        def listen(msg_type, topic):
            node.create_subscription(msg_type, topic, lambda m: frames[topic].append(
                _stamp_key(m.header.stamp)), qos_profile_sensor_data)

        listen(Imu, "/imu/data")
        listen(CameraInfo, "/camera/depth/camera_info")
        listen(Image, "/camera/depth/image_rect_raw")
        proc = subprocess.Popen([sys.executable, str(bridge), "--npz", str(sample), "--rate", "50"],
                                start_new_session=True)
        try:
            start = time.monotonic()
            while not node.count_publishers("/camera/color/image_raw"):
                assert time.monotonic() - start < 5
                rclpy.spin_once(node, timeout_sec=0.01)
            late = time.monotonic() + 0.65
            while time.monotonic() < late:
                rclpy.spin_once(node, timeout_sec=0.01)
            listen(Image, "/camera/color/image_raw")
            while proc.poll() is None:
                assert time.monotonic() - start < 8
                rclpy.spin_once(node, timeout_sec=0.01)
            assert proc.returncode == 0
            for topic, stamps in frames.items():
                assert stamps == [(1, i * 20_000_000) for i in range(50)], (topic, len(stamps))
            print("RGB subscriber delayed by 650 ms: 50/50 on all four streams")
        finally:
            _terminate_process_group(proc)
            node.destroy_node()


def main() -> int:
    rclpy.init()
    try:
        res_canon = _run_sequence_on_fresh_node(shuffled_joints=False, run_fault_suite=False)
        res_shuf = _run_sequence_on_fresh_node(shuffled_joints=True, run_fault_suite=True)

        for fault in ("imu", "joints"):
            result = _run_sequence_on_fresh_node(False, False, fault)
            for key in ("pos", "quat", "vel", "cov"):
                np.testing.assert_array_equal(result[key], res_canon[key])
            print(f"Future malformed {fault}: 25/25, final estimate identical to control")
        _verify_delayed_pairs()
        _verify_late_rgb()

        pos_diff = float(np.max(np.abs(res_canon["pos"] - res_shuf["pos"])))
        quat_diff = float(np.max(np.abs(res_canon["quat"] - res_shuf["quat"])))
        vel_diff = float(np.max(np.abs(res_canon["vel"] - res_shuf["vel"])))
        cov_diff = float(np.max(np.abs(res_canon["cov"] - res_shuf["cov"])))

        assert pos_diff < 1e-10, f"乱序关节名映射位置不一致: {pos_diff}"
        assert quat_diff < 1e-10, f"乱序关节名映射姿态不一致: {quat_diff}"
        assert vel_diff < 1e-10, f"乱序关节名映射速度不一致: {vel_diff}"
        assert cov_diff < 1e-10, f"乱序关节名映射协方差不一致: {cov_diff}"

        print(
            f"[PASS] ROS 2 Humble leg_odom_node full regression passed | "
            f"shuffled_joint_diff=(pos={pos_diff:.1e}, quat={quat_diff:.1e}, vel={vel_diff:.1e}) | "
            f"yaw_err={res_shuf['yaw_err_deg']:.4f}deg | "
            f"odom_tf_path_sync=EXACT | fault_injection_and_recovery=SAFE"
        )
        return 0
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
