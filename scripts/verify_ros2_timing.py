#!/usr/bin/env python3
"""Offline Humble regression for faults between the two halves of an odom pair."""
from contextlib import contextmanager
from pathlib import Path
import os
import subprocess
import time

import rclpy
from ament_index_python.packages import get_package_prefix

from verify_ros2_stage3 import Stage3LoopbackVerifier, _is_zero_cmd
from verify_ros2_stage4 import Stage4LoopbackVerifier, _render_synth_depth
from verify_ros2_stage5 import Stage5LoopbackVerifier, CANONICAL_JOINTS, STAND_Q
from verify_ros2_stage6 import Stage6Verifier
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry


@contextmanager
def running(exe, node, *args):
    binary = Path(get_package_prefix("quad_nav_ros2")) / "lib/quad_nav_ros2" / exe
    output = {"path_tracker_node": "cmd_vel", "bridge_detector_node": "bridge_status",
              "bridge_fsm_node": "fsm_cmd_vel", "mission_manager_node": "mission_cmd_vel"}[exe]
    pub_topics = [p for p in node.publishers if p.topic_name not in ("/rosout", "/parameter_events")]
    out_topics = (["bridge_markers", "bridge_track", "bridge_status"]
                  if exe == "bridge_detector_node" else [output])

    def _all_drained():
        return (all(node.count_publishers("/quad_nav/" + t) == 0 for t in out_topics) and
                all(p.get_subscription_count() == 0 for p in pub_topics))

    def _all_matched():
        return (all(node.count_publishers("/quad_nav/" + t) > 0 for t in out_topics) and
                all(p.get_subscription_count() > 0 for p in pub_topics))

    # Drain any exiting DDS endpoints from a preceding test before spawning
    clear_deadline = time.monotonic() + 2.5
    while not _all_drained() and time.monotonic() < clear_deadline:
        rclpy.spin_once(node, timeout_sec=0.01)

    proc = subprocess.Popen([str(binary), *args])
    try:
        deadline = time.monotonic() + 6.0
        stable_since = None
        while time.monotonic() < deadline:
            assert proc.poll() is None, exe
            rclpy.spin_once(node, timeout_sec=0.01)
            if not _all_matched():
                stable_since = None
                continue
            if stable_since is None:
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= 0.15:
                break
        assert stable_since is not None and _all_matched(), exe

        # Confirm live data-plane delivery before tick 0 of any timing assertion
        # (prevents FastDDS cold-start SEDP/SHM first-packet drops on single-core loopback
        # without relaxing any algorithm freshness, gap, watchdog, or vote check).
        if exe == "bridge_detector_node":
            nan_probe = _render_synth_depth([], all_nan=True)
            ready_ok = False
            for attempt in range(6):
                t_probe = 0.04 + 0.04 * attempt
                node.publish_camera_info()
                spin(node, 0.03)
                node.publish_imu(t_probe)
                node.publish_odom_status(t_probe)
                node.publish_odom(t_probe, 0.0, 0.0, 0.0, with_status=False)
                spin(node, 0.015)
                before = len(node.statuses)
                node.publish_depth(t_probe, nan_probe)
                wait_end = time.monotonic() + 0.35
                while len(node.statuses) == before and time.monotonic() < wait_end:
                    assert proc.poll() is None, exe
                    rclpy.spin_once(node, timeout_sec=0.005)
                if len(node.statuses) > before:
                    ready_ok = True
                    break
            assert ready_ok, f"{exe}: data-plane readiness handshake failed before test start"
            # Wait > 0.10 s so OdomPairBuffer starts cleanly at the test epoch (t=0.96+ s)
            spin(node, 0.12)
            node.statuses.clear()
            node.tracks.clear()
            node.markers.clear()
        elif hasattr(node, "cmds"):
            cmd_deadline = time.monotonic() + 3.5
            while not node.cmds and time.monotonic() < cmd_deadline:
                assert proc.poll() is None, exe
                rclpy.spin_once(node, timeout_sec=0.01)
            assert node.cmds, f"{exe}: no initial readiness command received before test start"
            node.cmds.clear()
        else:
            spin(node, 0.20)
        yield node
        assert proc.poll() is None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        # Drain all DDS endpoints of the exited node before destroying verifier
        drain_deadline = time.monotonic() + 2.5
        while not _all_drained() and time.monotonic() < drain_deadline:
            rclpy.spin_once(node, timeout_sec=0.01)
        node.destroy_node()


def spin(node, duration):
    end = time.monotonic() + duration
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.003)


def tracker():
    failures = []
    with running("path_tracker_node", Stage3LoopbackVerifier()) as n:
        n.publish_scurve_path(1, 0)

        def moving(sec, ns):
            n.publish_odom(sec, ns, 0., 0., 0.)
            n.publish_odom_status(sec, ns)
            spin(n, 0.06)
            assert n.cmds and not _is_zero_cmd(n.cmds[-1]), ("no recovery", sec, ns)

        def stopped(case):
            n.cmds.clear()
            spin(n, 0.065)
            assert n.cmds
            if not all(map(_is_zero_cmd, n.cmds)):
                failures.append(case)

        for sec, fault in enumerate(("airborne", "nan", "inf"), 1):
            moving(sec, 0)
            if fault == "airborne":
                n.publish_odom_status(sec, 20_000_000)
                n.publish_odom_status(sec, 40_000_000, health=3)
            else:
                n.publish_odom(sec, 20_000_000, 0., 0., 0.)
                n.publish_odom(sec, 40_000_000, float(fault), 0., 0.)
            spin(n, 0.035)
            assert _is_zero_cmd(n.cmds[-1]), fault
            if fault == "airborne":
                n.publish_odom(sec, 20_000_000, 0., 0., 0.)
            else:
                n.publish_odom_status(sec, 20_000_000)
            stopped(fault)
            moving(sec, 60_000_000)

        for sec, odom_first in ((4, True), (5, False)):
            moving(sec, 0)
            for step in range(1, 18):
                if odom_first:
                    n.publish_odom(sec, step * 20_000_000, 0., 0., 0.)
                else:
                    n.publish_odom_status(sec, step * 20_000_000)
                spin(n, 0.02)
            assert all(map(_is_zero_cmd, n.cmds[-4:]))
            if odom_first:
                n.publish_odom_status(sec, 20_000_000)
            else:
                n.publish_odom(sec, 20_000_000, 0., 0., 0.)
            stopped("stale status" if odom_first else "stale odom")
            moving(sec, 360_000_000)

        # No capture-time skew. Age must be measured at first receipt of either topic.
        for sec, odom_first in ((6, True), (7, False)):
            moving(sec, 0)
            if odom_first:
                n.publish_odom(sec, 20_000_000, 0., 0., 0.)
            else:
                n.publish_odom_status(sec, 20_000_000)
            spin(n, 0.21)
            assert _is_zero_cmd(n.cmds[-1])
            if odom_first:
                n.publish_odom_status(sec, 20_000_000)
            else:
                n.publish_odom(sec, 20_000_000, 0., 0., 0.)
            stopped("expired single packet")
            moving(sec, 40_000_000)
    assert not failures, failures


def detector(fault):
    image = _render_synth_depth([(3., 0., -0.203, 1.5, 0.2, 0.)])
    tag = str(fault).replace("-", "neg").replace(".", "_")
    with running("bridge_detector_node", Stage4LoopbackVerifier(f"timing_det_{tag}")) as n:
        def send_and_wait(t, votes):
            count = len(n.statuses)
            n.publish_depth(t, image)
            # Allow > 3.0 s FastDDS reliable RTPS heartbeat retransmit if a UDP fragment of the
            # 407 KB depth image drops on single-core loopback (no algorithm assertion relaxed).
            deadline = time.monotonic() + 4.5
            while len(n.statuses) == count and time.monotonic() < deadline:
                rclpy.spin_once(n, timeout_sec=.005)
            assert len(n.statuses) == count + 1, (fault, t, "missing detector status", count)
            state = n.statuses[-1]
            assert abs(state["sim_time_s"] - t) < 1e-6, (fault, t, state)
            assert state["consistent_votes"] == votes, (fault, t, state)

        n.publish_camera_info()
        spin(n, .08)
        n.publish_camera_info()
        spin(n, .08)
        # Warm the two independent DDS subscriptions at 50 Hz before the
        # first exposure. These odometry-only ticks cannot cast a vote.
        for i in range(-2, 8):
            t = 1. + i * 0.02
            n.publish_imu(t)
            n.publish_odom_status(t, confidence=float("nan") if i == 6 and fault == "conf" else 0.95,
                                  stance_legs=fault if i == 6 and not isinstance(fault, str) else 4)
            if i != 6 or fault != "conf":
                n.publish_odom(t, float("nan") if i == 6 and fault == "x" else 0., 0., 0., with_status=False)
            spin(n, 0.020)
            if i in (0, 2, 4):
                send_and_wait(t, i // 2 + 1)
        assert len(n.statuses) == 3
        for t in (1.12, 1.13):
            n.publish_depth(t, image)
            spin(n, 0.04)
            assert not n.tracks and not any(s["is_locked"] for s in n.statuses), (fault, t)
            assert len(n.statuses) == 3, (fault, t, "invalid depth voted")
        for i in range(5):
            t = 1.16 + 0.04 * i
            n.publish_imu(t)
            n.publish_odom_status(t, stance_legs=i)
            n.publish_odom(t, 0., 0., 0., with_status=False)
            spin(n, 0.025)
            send_and_wait(t, i + 1)
            assert n.statuses[-1]["is_locked"] == (i >= 3), (fault, "old votes survived", i)
        spin(n, .04)
        assert n.tracks, ("no recovery", fault)


def downstream(exe):
    mission = exe == "mission_manager_node"
    probe = Stage6Verifier if mission else Stage5LoopbackVerifier
    args = ["--ros-args", "-p", "course_stages:=['narrow_bridge']"] if mission else []
    with running(exe, probe("downstream_timing"), *args) as n:
        # No prior estimate. A complete pair may not be manufactured from invalid input.
        bad = JointState()
        bad.header.stamp.sec = 1
        bad.name = list(CANONICAL_JOINTS) + [CANONICAL_JOINTS[0]]
        bad.position = list(STAND_Q) + [0.]
        bad.velocity = [0.] * 13
        n.joint_pub.publish(bad)
        n.publish_odom_status(1.)
        n.publish_odom(1., 0., 0., 0.)
        spin(n, 0.05)
        assert not n.states and n.cmds and all(map(_is_zero_cmd, n.cmds)), "duplicate joints"
        n.publish_joints(1.02)
        n.publish_imu(1.02)
        spin(n, 0.05)
        assert n.states, "valid joints not accepted"
        n.publish_odom_status(1.04)
        invalid = Odometry()
        invalid.header.stamp.sec = 1
        invalid.header.stamp.nanosec = 40_000_000
        invalid.pose.pose.orientation.w = 1.
        invalid.child_frame_id = "base_link"
        n.odom_pub.publish(invalid)
        spin(n, 0.025)
        # The previous complete pair is over 100 ms old by now. Supply
        # a joint sample from the recovery epoch, not the old 1.02 sample.
        n.publish_joints(1.04)
        n.publish_odom(1.04, 0., 0., 0.)
        spin(n, 0.04)
        assert not _is_zero_cmd(n.cmds[-1]), "empty frame blocked subsequent valid pair"
        # Duplicate stamps cannot extend the watchdog, even if joints are still arriving.
        for _ in range(10):
            n.publish_odom(1.04, 0., 0., 0.)
            n.publish_odom_status(1.04)
            n.publish_joints(1.04)
            spin(n, 0.02)
        assert all(map(_is_zero_cmd, n.cmds[-2:])), "duplicate-pair renewal"

    with running(exe, probe("stale_pair"), *args) as n:
        for i in range(17):
            t = 1. + 0.02 * i
            n.publish_odom(t, 0., 0., 0.)
            n.publish_joints(t)
            n.publish_imu(t)
            spin(n, 0.02)
        n.publish_odom_status(1.)
        spin(n, 0.08)
        assert n.cmds and all(map(_is_zero_cmd, n.cmds)), "late status renewed stale odometry"
        for t in (1.34, 1.36, 1.38):
            n.publish_joints(t)
            n.publish_odom_status(t)
            n.publish_odom(t, 0., 0., 0.)
            spin(n, 0.025)
        assert not _is_zero_cmd(n.cmds[-1]), "new pair did not recover"
        # A valid transient DEGRADED observation stops the ROS command immediately.
        # It is not a malformed measurement or a permanent FSM fault.
        n.publish_joints(1.40)
        n.publish_odom_status(1.40, 2, 0.7, 2)
        n.publish_odom(1.40, 0., 0., 0.)
        spin(n, 0.045)
        assert _is_zero_cmd(n.cmds[-1]), "degraded odometry did not stop"
        n.publish_joints(1.42)
        n.publish_odom_status(1.42)
        n.publish_odom(1.42, 0., 0., 0.)
        spin(n, 0.05)
        assert not _is_zero_cmd(n.cmds[-1]), "transient degradation latched a fault"

        n.publish_odom_status(1.44)
        n.publish_odom_status(1.46, 3, 0.05, 0)
        spin(n, 0.025)
        assert _is_zero_cmd(n.cmds[-1]), "airborne did not stop"
        n.cmds.clear()
        n.publish_odom(1.44, 0., 0., 0.)
        spin(n, 0.07)
        assert n.cmds and all(map(_is_zero_cmd, n.cmds)), "old odom restarted motion"


def joint_timeout(exe):
    mission = exe == "mission_manager_node"
    probe = Stage6Verifier if mission else Stage5LoopbackVerifier
    args = ["--ros-args", "-p", "course_stages:=['narrow_bridge']"] if mission else []
    with running(exe, probe("joint_gap"), *args) as n:
        def pair(t):
            n.publish_imu(t)
            n.publish_odom_status(t)
            n.publish_odom(t, 0., 0., 0.)
            spin(n, .021)

        # Joint stamps may trail by two 50 Hz ticks in steady operation.
        for i in range(28):
            t = 1. + i*.02
            if i < 5 or 7 <= i < 9:
                n.publish_joints(t)
            pair(t)
            if i in (6, 8):
                assert not _is_zero_cmd(n.cmds[-1]), ("not moving before timeout", exe)
        assert all(map(_is_zero_cmd, n.cmds[-3:])), (exe, "joint watchdog")
        n.cmds.clear()
        n.publish_joints(1.18)
        spin(n, .040)
        for i in range(28, 32):
            pair(1. + i*.02)
        assert n.cmds, exe
        single = max(abs(m.twist.linear.x) for m in n.cmds)
        single_safe = all(map(_is_zero_cmd, n.cmds))
        n.cmds.clear()
        for i in range(32, 50):
            t = 1. + i*.02
            n.publish_joints(t - .44)
            pair(t)
        delayed = max(abs(m.twist.linear.x) for m in n.cmds)
        print(exe, "late once", single, "late stream", delayed)
        assert single_safe and all(map(_is_zero_cmd, n.cmds)), (exe, "stale joints restarted motion")
        for i in range(50, 54):
            t = 1. + i*.02
            n.publish_joints(t)
            pair(t)
        assert not _is_zero_cmd(n.cmds[-1]), (exe, "matched fresh input did not recover")
        # Fresh pairs alone must stop when joint capture age exceeds 45 ms
        # even before the 250 ms receive-time watchdog elapses.
        for i in range(54, 59):
            pair(1. + i*.02)
        assert _is_zero_cmd(n.cmds[-1]), (exe, "capture watchdog")
        # Re-establish motion with fresh synchronized joints before testing a 120 ms
        # wall-clock gap (> 100 ms OdomPairBuffer gap, < 150 ms default odom_timeout_sec
        # so the FSM is NOT latched in permanent ODOM_TIMEOUT).
        for i in range(59, 62):
            t = 1. + i*.02
            n.publish_joints(t)
            pair(t)
        assert not _is_zero_cmd(n.cmds[-1]), (exe, "did not resume before 120 ms gap")
        spin(n, .12)
        pair(2.34)
        n.cmds.clear()
        pair(2.36)
        pair(2.38)
        assert n.cmds and all(map(_is_zero_cmd, n.cmds)), (exe, "fresh pair after 120 ms gap reused stale joint")
        for t in (2.40, 2.42):
            n.publish_joints(t)
            pair(t)
        assert not _is_zero_cmd(n.cmds[-1]), (exe, "fresh synchronized joints did not recover after 120 ms gap")

    # Dedicated receive-time watchdog check with odom_timeout_sec=0.50 (> 280 ms pause > 250 ms joint watchdog)
    # so the assertion is non-vacuous and verifies both stale rejection and fresh recovery.
    long_args = ["--ros-args", "-p", "odom_timeout_sec:=0.50"]
    if mission:
        long_args += ["-p", "course_stages:=['narrow_bridge']"]
    with running(exe, probe("joint_wall_rx"), *long_args) as n:
        def pair_rx(t):
            n.publish_imu(t)
            n.publish_odom_status(t)
            n.publish_odom(t, 0., 0., 0.)
            spin(n, .021)

        for i in range(6):
            t = 1. + i*.02
            n.publish_joints(t)
            pair_rx(t)
        assert not _is_zero_cmd(n.cmds[-1]), (exe, "long-odom instance not moving before 280 ms pause")
        spin(n, .28)
        assert _is_zero_cmd(n.cmds[-1]), (exe, "joint receive watchdog did not stop at 280 ms")
        n.cmds.clear()
        pair_rx(1.12)
        pair_rx(1.14)
        assert n.cmds and all(map(_is_zero_cmd, n.cmds)), (exe, "fresh pair after 280 ms pause reused stale joint")
        for t in (1.16, 1.18):
            n.publish_joints(t)
            pair_rx(t)
        assert not _is_zero_cmd(n.cmds[-1]), (exe, "fresh synchronized joints did not recover after 280 ms pause")


def main():
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not os.environ.get("ROS_DOMAIN_ID"):
        raise SystemExit("Use a dedicated simulation ROS_DOMAIN_ID and ROS_LOCALHOST_ONLY=1")
    rclpy.init()
    try:
        failures = []
        for case in ("tracker", "conf", "x", -1, 5, 1.5, "bridge_fsm_node", "mission_manager_node"):
            try:
                if case == "tracker":
                    tracker()
                elif case in ("bridge_fsm_node", "mission_manager_node"):
                    downstream(case)
                    joint_timeout(case)
                else:
                    detector(case)
                print("PASS", case)
            except AssertionError as err:
                failures.append((case, str(err)))
        assert not failures, failures
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
