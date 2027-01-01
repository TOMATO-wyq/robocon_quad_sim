#!/usr/bin/env python3
"""Isolated Humble loopback. Never launch against an external ROS graph."""
import os
import time

import rclpy

from verify_ros2_stage4 import Stage4LoopbackVerifier, _render_synth_depth
from verify_ros2_timing import running, spin


def detector_gap(missing, case):
    bridge = _render_synth_depth([(3., 0., -.203, 1.5, .20, 0.)])
    flat = _render_synth_depth([])
    label = (missing, case)
    with running("bridge_detector_node", Stage4LoopbackVerifier(f"disc_{missing}_{case}")) as n:
        def feed(t, omit=None):
            n.publish_imu(t)
            if omit != "status":
                n.publish_odom_status(t)
            if omit != "odom":
                n.publish_odom(t, 0., 0., 0., with_status=False)
            spin(n, .020)

        def observe(t, image=bridge):
            start = len(n.statuses)
            n.publish_depth(t, image)
            # Allow up to 3.5 s for FastDDS RELIABLE heartbeat recovery on single-core UDP loopback
            # without altering any detector freshness, gap, or vote assertion.
            deadline = time.monotonic() + 3.5
            while len(n.statuses) == start and time.monotonic() < deadline:
                rclpy.spin_once(n, timeout_sec=.003)
            assert len(n.statuses) == start + 1, (label, "no status", t)
            state = n.statuses[-1]
            assert abs(state["sim_time_s"] - t) < 1e-6, (label, t, state)
            return state

        n.publish_camera_info()
        spin(n, .08)
        n.publish_camera_info()
        spin(n, .08)
        for i in range(-2, 6):
            t = 1. + i * .02
            feed(t)
            if i in (0, 2, 4):
                assert observe(t)["consistent_votes"] == i // 2 + 1, (label, "warmup", t)
        if case in ("flat", "burst"):
            feed(1.12)
            assert observe(1.12)["is_locked"]
            spin(n, .02)
            assert len(n.tracks) == 1
            if case == "burst":
                # Original unpaced malformed burst, after a positive lock.
                n.publish_imu(1.14, bad_nan=True)
                n.publish_odom(1.14, 0., 0., 0., sec_override=-1)
                n.publish_depth(1.12, flat)
                n.publish_depth(.62, flat)
                n.publish_depth(1.14, flat, sec_override=0, nsec_override=0)
                n.publish_depth(1.14, flat, sec_override=-2)
                n.publish_depth(1.14, flat, corrupt_buffer=True)
                spin(n, .06)
                assert len(n.tracks)==1 and len(n.statuses)==4, label
            # Thirty missing exposures while the opposite side continues at 50 Hz.
            for i in range(1, 61 if case == "flat" else 9):
                feed(1.12 + .02 * i, missing)
            if case == "burst":
                # A depth from the broken interval cannot republish the old lock.
                n.publish_depth(1.26, bridge)
                spin(n, .15)
                assert len(n.tracks)==1 and len(n.statuses)==4, label
            t = 2.34 if case == "flat" else 1.30
            feed(t)
            state = observe(t, flat)
            spin(n, .02)
            print(label, "recovered flat", state["verdict"], "locked", state["is_locked"],
                  "track count", len(n.tracks), "x", n.tracks[-1].pose.position.x)
            assert not state["is_locked"] and len(n.tracks) == 1, label
        elif case == "jitter":
            feed(1.12, missing)
            spin(n, .012)
            if missing == "odom":
                n.publish_odom(1.12, 0., 0., 0., with_status=False)
            else:
                n.publish_odom_status(1.12)
            spin(n, .010)
            state = observe(1.12)
            assert state["is_locked"] and state["consistent_votes"] == 4, label
            print(label, "healthy fourth vote")
            return
        else:
            feed(1.12, missing)
            if case != "capture_gap":
                spin(n, .145)
            t = 1.26 if case == "capture_gap" else 1.14
            if case == "late_half":
                if missing == "odom":
                    n.publish_odom(1.12, 0., 0., 0., with_status=False)
                else:
                    n.publish_odom_status(1.12)
                spin(n, .01)
            feed(t)
            n.publish_depth(t - .02, bridge)
            spin(n, .035)
            print(label, "late exposure", len(n.statuses), "statuses", len(n.tracks), "tracks")
            assert len(n.statuses) == 3 and not n.tracks, label
        for i in range(1, 5):
            feed(t + .04*i - .02)
            feed(t + .04*i)
            state = observe(t + .04*i)
            assert state["consistent_votes"] == i and state["is_locked"] == (i == 4), (label, i, state)
        spin(n, .02)
        assert len(n.tracks) == 1 + int(case in ("flat","burst")), (label, "new lock")


def main():
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not os.environ.get("ROS_DOMAIN_ID"):
        raise SystemExit("Use localhost and a dedicated simulation ROS domain")
    rclpy.init()
    failures = []
    try:
        for missing in ("odom", "status"):
            for case in ("jitter", "gap", "flat", "late_half", "capture_gap", "burst"):
                try:
                    detector_gap(missing, case)
                except AssertionError as exc:
                    print("FAIL", exc)
                    failures.append((missing, case))
        assert not failures, failures
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
