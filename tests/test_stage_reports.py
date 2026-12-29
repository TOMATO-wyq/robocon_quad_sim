"""MuJoCo replay, offline scoring and report integrity regressions."""
import json
import math
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from quad_nav.eval.mission_metrics import PoleContactReplay, arena_exit_reached, course_exit_checks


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


@pytest.mark.parametrize(("prefix", "procedural"), [("L_pile_", False), ("c6_c_", True)])
def test_offline_pole_replay_finds_transient_contact_without_mutating_simulation(prefix, procedural):
    # This fixture starts in contact and separates before the first 50 Hz sample.
    poles = "".join(
        f'<geom name="{prefix}{i}" type="cylinder" size=".05 .05" pos="{i} 0 .05"/>'
        for i in range(6)
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option timestep=".005" gravity="0 0 0"/><worldbody>' + poles +
        '<body pos="0 0 .12"><freejoint/><geom type="sphere" size=".03"/></body>'
        '</worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    data.qvel[2] = 3.
    runner = SimpleNamespace(model=model, data=data, control_decimation=4)
    replay = PoleContactReplay(runner, procedural=procedural)
    for _ in range(4):
        mujoco.mj_step(model, data)
    assert not data.ncon
    replay.record(runner)
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    score = replay.score(runner)
    assert score == {"physics_steps": 4, "contact_steps": 1, "hit_poles": [prefix + "0"]}
    assert np.array_equal(qpos, data.qpos) and np.array_equal(qvel, data.qvel)
    data.qpos[0] += .001
    with pytest.raises(RuntimeError, match="does not match"):
        replay.score(runner)
    with pytest.raises(ValueError, match="six slalom poles"):
        PoleContactReplay(runner, procedural=not procedural)


@pytest.mark.parametrize("trial_id", [5, 60, 69, 95])
def test_stage6_slalom_replay_checks_all_six_poles_and_required_circles(trial_id):
    from scripts.run_stage6_demo import _run_single_stage_chunk

    # The original path hit all six poles on trial 5. Trials 60 and 69 cover short-arm transitions.
    # Trial 95 caught the left rear shank when recentering before the last pole.
    trial, = _run_single_stage_chunk(("l_piles_slalom", [trial_id], 202706))
    assert trial["passed"] and trial["exit_reached"] and not trial["fell"]
    assert all(trial["circle_dists_m"][k] <= .35 for k in ("A", "C", "B"))
    pr = trial["pole_replay"]
    assert pr["physics_steps"] == trial["steps"] * 4
    assert pr["contact_steps"] == 0 and pr["hit_poles"] == []
    assert pr["projection_clear"] is True
    assert pr["mesh_above_post_centre_steps"] == [0] * 6
    assert pr["passages"]["alternating"] is True and pr["passages"]["ordered"] is True
    assert pr["passages"]["centre_in_150mm"] == [True, True, True]
