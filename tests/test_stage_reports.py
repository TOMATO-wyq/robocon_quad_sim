"""Offline scoring and report integrity regressions, without starting ROS."""
import json
import math
import sys

import numpy as np
import pytest

from quad_nav.eval.mission_metrics import arena_exit_reached, course_exit_checks


@pytest.mark.parametrize("mode", [[], ["--skip-ros2"]])
def test_stage2_failed_run_does_not_retain_a_pass(tmp_path, monkeypatch, mode):
    from scripts import run_stage2_demo

    report = tmp_path / "stage2_metrics.json"
    report.write_text('{"all_passed":true}')

    def fail(**kwargs):
        raise RuntimeError("injected initialization failure")

    monkeypatch.setattr(sys, "argv", ["stage2", "--out-dir", str(tmp_path), *mode])
    monkeypatch.setattr(run_stage2_demo, "MuJoCoSim2SimRunner", fail)
    with pytest.raises(RuntimeError, match="injected"):
        run_stage2_demo.main()
    assert json.loads(report.read_text()) == {"stage": 2, "mode": "incomplete", "all_passed": False}


def test_arena_exit_requires_position_inside_the_right_lane():
    assert arena_exit_reached("rough_pit", np.array([-6.2, .40, .3]))
    assert not arena_exit_reached("rough_pit", np.array([-6.2, .52, .3]))
    assert not arena_exit_reached("rough_pit", np.array([-5.6, .40, .3]))
    assert arena_exit_reached("stairs", np.array([-4.8, -2., .66]))
    assert not arena_exit_reached("stairs", np.array([-5.7, -2., .66]))
    assert not arena_exit_reached("stairs", np.array([-4.8, -2., .30]))
    assert not arena_exit_reached("ramp", np.array([-6.2, -1., .3]))


def test_three_stage_score_tracks_rotated_exits_and_detects_early_clear():
    route = [
        dict(type="l_piles_slalom", gap_m=1., lat_m=0., yaw_rad=0., length_m=2.70),
        dict(type="narrow_bridge", gap_m=1., lat_m=0., yaw_rad=0., length_m=2.50),
        dict(type="stairs", gap_m=1., lat_m=0., yaw_rad=0., length_m=.8),
    ]
    # L turn at (5.15, 0), second origin (5.15, 2.55), bridge exit y=6.05.
    positions = [[5.15, 2.2, .3], [5.15, 6.25, .3], [5.15, 8.35, .66]]
    assert all(c["reached"] for c in course_exit_checks(route, positions))
    positions[1][1] = 6.
    checks = course_exit_checks(route, positions)
    assert [c["reached"] for c in checks] == [True, False, True]
    assert math.isclose(checks[1]["past_exit_m"], -.05)
