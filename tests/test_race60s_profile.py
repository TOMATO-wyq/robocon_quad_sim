"""
Unit tests for 60s race profile (safe vs race_60s), monotone Bezier slalom entry,
merged smooth north bypass clearance, and VisionDebug global P0..P5 pole slot IDs.
"""
from __future__ import annotations

import ctypes
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from quad_nav.core_bindings import (
    _QncLegOdomState,
    _QncPathPoint2D,
    _QncPoleSlalomDetection,
    _QncPoleSlalomFsmConfig,
    _QncPoleSlalomFsmOutput,
    get_core_lib,
)
from tools.workbench.vision_debug import VisionDebugProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
COURSE_YAML = REPO_ROOT / "configs" / "course_full_loop_temp.yaml"


def _load_full_loop_module():
    path = REPO_ROOT / "scripts" / "run_full_loop_demo.py"
    name = "_test_full_loop_demo"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dual_profiles_safe_compat_and_race60s_config() -> None:
    mod = _load_full_loop_module()
    raw_cfg = yaml.safe_load(COURSE_YAML.read_text(encoding="utf-8"))

    safe_cfg, safe_ov = mod.apply_course_profile(raw_cfg, "safe")
    assert safe_cfg["active_profile"] == "safe"
    assert safe_cfg["odom_policy"] == raw_cfg["odom_policy"]

    race_cfg, race_ov = mod.apply_course_profile(raw_cfg, "race_60s")
    assert race_cfg["active_profile"] == "race_60s"
    assert race_cfg["odom_policy"]["bypass_merge_seg2_seg3"] is True
    assert race_cfg["odom_policy"]["rolling_reloc_enabled"] is True
    for overrides in (safe_ov, race_ov):
        ramp = overrides["ramp_fsm_overrides"]
        assert ramp["verify_max_tilt_rad"] <= 0.09
        assert ramp["verify_max_speed_m_s"] <= 0.18
        assert ramp["verify_settle_ticks"] >= 5
    for course in (safe_cfg, race_cfg):
        assert [st["obstacle_type"] for st in course["stages"] if st["mode"] == "bypass"] == [
            "tire_array", "limit_frame", "stepping_stones",
        ]
        pit = course["stages"][7]
        assert pit["mode"] == "traverse" and pit["id"] == "seg8_rough_pit"
        assert pit["arm2_length_m"] == 1.48 and pit["l_turn_deg"] == 90.0
    pf = race_ov["pole_fsm_overrides"]
    assert pf["curve_mode"] == "tight_tangent"
    assert pf["tight_monotone_entry"] is True
    assert 0.07 <= pf["tight_circle_a_ecc_m"] <= 0.115
    assert 0.07 <= pf["tight_circle_b_ecc_m"] <= 0.115
    bf = race_ov["bridge_fsm_overrides"]
    assert bf["align_flythrough_ext_m"] > 0.4
    assert bf["cross_speed_m_s"] >= 0.70

    with pytest.raises(ValueError):
        mod.apply_course_profile(raw_cfg, "unknown_profile")


def test_merged_north_bypass_curve_collision_free() -> None:
    mod = _load_full_loop_module()
    raw_cfg = yaml.safe_load(COURSE_YAML.read_text(encoding="utf-8"))
    race_cfg, _ = mod.apply_course_profile(raw_cfg, "race_60s")
    boxes = race_cfg["static_exclusion_boxes"]
    bounds = race_cfg["bounds"]
    st2 = race_cfg["stages"][1]
    st3 = race_cfg["stages"][2]
    xy, s, _, _, v_prof = mod.generate_merged_north_bypass_curve(
        (-3.55, -2.00), st2, st3, boxes, bounds, race_cfg["odom_policy"]
    )
    assert len(xy) > 50
    assert float(s[-1]) < 7.6
    assert float(v_prof.max()) <= float(race_cfg["odom_policy"]["transit_cruise_speed_m_s"]) + 1e-6
    for px, py in xy:
        assert bounds[0] + 0.40 <= px <= bounds[2] - 0.40
        assert bounds[1] + 0.40 <= py <= bounds[3] - 0.40
        for bname, brect in boxes.items():
            min_req = 0.44 if bname in ("tire_array", "limit_frame") else (0.32 if bname == "stairs" else 0.40)
            assert mod.box_dist(brect, float(px), float(py)) >= min_req, f"Collision near {bname} at ({px:.2f},{py:.2f})"


def test_cpp_pole_slalom_monotone_bezier_entry_zero_reverse_hook() -> None:
    lib = get_core_lib()
    cfg = _QncPoleSlalomFsmConfig()
    lib.qnc_default_pole_slalom_fsm_config(ctypes.byref(cfg))
    cfg.curve_mode = 1  # kTightTangent
    cfg.tight_monotone_entry = 1
    cfg.tight_circle_a_ecc_m = 0.085
    cfg.tight_circle_b_ecc_m = 0.085
    cfg.tight_pole_radius_m = 0.365
    cfg.tight_corner_radius_m = 0.385
    cfg.tight_exit_realign_enabled = 0
    cfg.tight_exit_speed_m_s = 0.45

    fsm = lib.qnc_pole_slalom_fsm_create(ctypes.byref(cfg))
    assert fsm, "Failed to create PoleSlalomSkillFSM with monotone entry config"
    try:
        # Robot at x=-0.60, y=0.0, yaw=0.0; Circle A at (0.0, 0.0); P0..P3 at (0.45 + 0.90*k, 0.0); P4=(3.15, 0.90), P5=(3.15, 1.80)
        odom = _QncLegOdomState()
        odom.struct_size = ctypes.sizeof(_QncLegOdomState)
        odom.initialized = 1
        odom.health = 1  # HEALTHY
        odom.confidence = 0.95
        odom.pos_odom[0] = -0.60
        odom.pos_odom[1] = 0.0
        odom.pos_odom[2] = 0.30
        odom.quat_odom_body_wxyz[0] = 1.0
        odom.active_stance_legs = 4

        det = _QncPoleSlalomDetection()
        det.struct_size = ctypes.sizeof(_QncPoleSlalomDetection)
        det.verdict = 1  # PASS
        det.num_poles = 4
        poles_bg = [(1.05, 0.0), (1.95, 0.0), (2.85, 0.0), (3.75, 0.0)]
        for i, (px, py) in enumerate(poles_bg):
            det.pole_centers_bg[2 * i] = px
            det.pole_centers_bg[2 * i + 1] = py
            det.pole_radii_m[i] = 0.05
            det.pole_heights_m[i] = 0.25
        det.l_graph_valid = 1
        det.confidence = 0.95

        q_zero = (ctypes.c_double * 12)()
        out = _QncPoleSlalomFsmOutput()
        out.struct_size = ctypes.sizeof(_QncPoleSlalomFsmOutput)
        # Feed 2 detection frames (min_pole_votes = 2) to lock L-array and build monotone path
        for k in range(2):
            t_s = 0.02 * (k + 1)
            odom.sim_time_s = t_s
            det.sim_time_s = t_s
            det.is_duplicate_frame = 0
            rc = lib.qnc_pole_slalom_fsm_step(fsm, t_s, ctypes.byref(odom), 0.0, q_zero, ctypes.byref(det), ctypes.byref(out))
            assert rc == 0

        assert out.state == 3  # kCross
        assert out.approaching_a == 0  # Unified seamless monotone path, no separate stop-and-rotate A approach!

        # Closed-loop kinematic rollout of the C++ monotone Bezier + bitangent slalom path
        dt = 0.02
        rx, ry, ryaw = -0.60, 0.0, 0.0
        traj = [(rx, ry)]
        for step_k in range(2, 1800):
            t_s = dt * (step_k + 1)
            c, s = math.cos(ryaw), math.sin(ryaw)
            rx += (c * float(out.vx_cmd) - s * float(out.vy_cmd)) * dt
            ry += (s * float(out.vx_cmd) + c * float(out.vy_cmd)) * dt
            ryaw += float(out.wz_cmd) * dt
            traj.append((rx, ry))

            odom.sim_time_s = t_s
            odom.pos_odom[0] = rx
            odom.pos_odom[1] = ry
            odom.quat_odom_body_wxyz[0] = math.cos(0.5 * ryaw)
            odom.quat_odom_body_wxyz[3] = math.sin(0.5 * ryaw)
            odom.vel_body[0] = float(out.vx_cmd)
            odom.vel_body[1] = float(out.vy_cmd)
            odom.ang_vel_body[2] = float(out.wz_cmd)
            rc = lib.qnc_pole_slalom_fsm_step(fsm, t_s, ctypes.byref(odom), 0.0, q_zero, None, ctypes.byref(out))
            assert rc == 0
            if out.skill_completed:
                break

        assert out.skill_completed == 1, f"Slalom kinematic rollout did not finish (state={out.state})"
        pts = np.array(traj, dtype=np.float64)

        # 1. Strictly zero reverse hook (y >= -0.005 m) on entire approach x <= 0.02
        approach_pts = pts[pts[:, 0] <= 0.02]
        assert len(approach_pts) >= 10
        assert float(approach_pts[:, 1].min()) >= -0.005, f"Reverse hook detected! min_y={approach_pts[:, 1].min():.4f}"

        # 2. Required circles A (0.0, 0.0), C (3.15+0.45/sqrt2, -0.45/sqrt2), B (3.15, 2.25) all passed well inside 150 mm
        ca = np.array([0.0, 0.0])
        cc = np.array([3.15 + 0.45 / math.sqrt(2.0), -0.45 / math.sqrt(2.0)])
        cb = np.array([3.15, 2.25])
        da = float(np.linalg.norm(pts - ca, axis=1).min())
        dc = float(np.linalg.norm(pts - cc, axis=1).min())
        db = float(np.linalg.norm(pts - cb, axis=1).min())
        assert da <= 0.115, f"Circle A dist {da:.4f}m > 0.115m"
        assert dc <= 0.115, f"Circle C dist {dc:.4f}m > 0.115m"
        assert db <= 0.115, f"Circle B dist {db:.4f}m > 0.115m"

        # 3. Minimum pole clearance >= 0.27 m on all 6 poles
        poles_all = np.array([[0.45, 0.0], [1.35, 0.0], [2.25, 0.0], [3.15, 0.0], [3.15, 0.90], [3.15, 1.80]])
        for k, pole in enumerate(poles_all):
            dp = float(np.linalg.norm(pts - pole, axis=1).min())
            assert dp >= 0.27, f"Pole P{k} clearance {dp:.4f}m < 0.27m"
    finally:
        lib.qnc_pole_slalom_fsm_destroy(fsm)


def test_vision_debug_global_pole_slot_ids_remain_stable_across_fov_shifts() -> None:
    vdbg = VisionDebugProcessor()
    try:
        dummy_pdet = SimpleNamespace(corner_detected=False, long_arm_yaw_bg=0.0, short_arm_yaw_bg=math.pi / 2.0)
        full_l_poles = [
            [3.30, -2.00],  # P0
            [4.20, -2.00],  # P1
            [5.10, -2.00],  # P2
            [6.00, -2.00],  # P3 (corner)
            [6.00, -1.10],  # P4
            [6.00, -0.20],  # P5
        ]

        # Frame 1: robot at entry A seeing P0, P1, P2
        slots_f1 = vdbg._resolve_global_pole_slots(
            [(3.31, -2.01), (4.19, -2.00), (5.11, -1.99)],
            (2.26, -2.00, 0.0),
            pdet=dummy_pdet,
            live_pole_slots_map=None,
        )
        assert slots_f1 == [0, 1, 2]

        # Frame 2: robot passed P0; raw detector now returns [P1, P2, P3] at indices 0, 1, 2
        # Global slot tracker MUST keep them labeled [1, 2, 3] instead of jumping to [0, 1, 2]!
        slots_f2 = vdbg._resolve_global_pole_slots(
            [(4.21, -2.01), (5.09, -2.00), (6.01, -2.01)],
            (3.75, -1.70, 0.15),
            pdet=dummy_pdet,
            live_pole_slots_map=None,
        )
        assert slots_f2 == [1, 2, 3]

        # Frame 3: robot rounded corner C; raw detector returns [P4, P5] at indices 0, 1 (with live FSM slots)
        slots_f3 = vdbg._resolve_global_pole_slots(
            [(5.99, -1.09), (6.01, -0.21)],
            (6.25, -1.90, 1.45),
            pdet=dummy_pdet,
            live_pole_slots_map=full_l_poles,
        )
        assert slots_f3 == [4, 5]
    finally:
        vdbg.close()


def test_v3_abi12_short_entry_and_slalom_clean_metrics() -> None:
    from quad_nav.core_bindings import EXPECTED_ABI_VERSION, verify_core_abi

    lib = get_core_lib()
    verify_core_abi(lib)
    assert EXPECTED_ABI_VERSION == 12
    assert int(lib.quad_nav_abi_version()) == 12

    # Short-entry boundary (0.08 < L < 0.08889 m) must not abort/UB via inverted std::clamp bounds
    cfg = _QncPoleSlalomFsmConfig()
    lib.qnc_default_pole_slalom_fsm_config(ctypes.byref(cfg))
    cfg.curve_mode = 1
    cfg.tight_monotone_entry = 1
    cfg.tight_pole_radius_m = 0.404
    cfg.tight_corner_radius_m = 0.415
    cfg.tight_exit_realign_enabled = 0
    fsm = lib.qnc_pole_slalom_fsm_create(ctypes.byref(cfg))
    assert fsm
    try:
        odom = _QncLegOdomState()
        odom.struct_size = ctypes.sizeof(_QncLegOdomState)
        odom.initialized = 1
        odom.health = 1
        odom.confidence = 0.95
        odom.pos_odom[0] = -0.085
        odom.pos_odom[1] = 0.050
        odom.pos_odom[2] = 0.30
        odom.quat_odom_body_wxyz[0] = 1.0
        odom.active_stance_legs = 4

        det = _QncPoleSlalomDetection()
        det.struct_size = ctypes.sizeof(_QncPoleSlalomDetection)
        det.verdict = 1
        det.num_poles = 4
        for i, px in enumerate((0.45, 1.35, 2.25, 3.15)):
            det.pole_centers_bg[2 * i] = px + 0.085
            det.pole_centers_bg[2 * i + 1] = -0.050
            det.pole_radii_m[i] = 0.05
            det.pole_heights_m[i] = 0.25
        det.l_graph_valid = 1
        det.confidence = 0.95

        q_zero = (ctypes.c_double * 12)()
        out = _QncPoleSlalomFsmOutput()
        out.struct_size = ctypes.sizeof(_QncPoleSlalomFsmOutput)
        for k in range(2):
            t_s = 0.02 * (k + 1)
            odom.sim_time_s = t_s
            det.sim_time_s = t_s
            det.is_duplicate_frame = 0
            assert lib.qnc_pole_slalom_fsm_step(
                fsm, t_s, ctypes.byref(odom), 0.0, q_zero, ctypes.byref(det), ctypes.byref(out)
            ) == 0
        assert out.state == 3
        assert math.isfinite(float(out.vx_cmd)) and math.isfinite(float(out.wz_cmd))
    finally:
        lib.qnc_pole_slalom_fsm_destroy(fsm)

    # Check race_60s tightened P2 clearance config & run_full_loop_demo strict metrics
    mod = _load_full_loop_module()
    raw_cfg = yaml.safe_load(COURSE_YAML.read_text(encoding="utf-8"))
    _, race_ov = mod.apply_course_profile(raw_cfg, "race_60s")
    assert float(race_ov["pole_fsm_overrides"]["tight_pole_radius_m"]) >= 0.40

    src = (REPO_ROOT / "scripts" / "run_full_loop_demo.py").read_text(encoding="utf-8")
    assert "goal_hold_ok = False" in src
    assert '"projection_clear": projection_clear' in src
    assert '"acb_within_115mm": acb_within_115mm' in src
    assert "high_wall_base_200hz_contacts" in src


@pytest.mark.parametrize(("profile", "noise", "trial"), [
    ("safe", "ideal", -1),
    ("race_60s", "ideal", 4),  # Transient crest leveling with rear feet still on the ramp
    ("race_60s", "d435i_nominal", 1),  # V3 high-wall belly contact regression
])
def test_full_loop_l_pit_traversal_and_goal_hold(profile: str, noise: str, trial: int) -> None:
    """Exercise the entire approach, physical L turn, four-foot exit and ramp handover."""
    mod = _load_full_loop_module()
    raw_cfg = yaml.safe_load(COURSE_YAML.read_text(encoding="utf-8"))
    res = mod.run_episode(
        raw_cfg,
        policy_path=mod.DEFAULT_POLICY,
        seed=202729,
        trial=trial,
        profile=profile,
        d435i_noise_preset=noise,
        hold_goal_s=10.0,
    )
    assert res["loop_completed"] is True, res["fail_reason"]
    assert res["traversed_passed_count"] == 6
    assert res["bypassed"] == ["seg2_tire_array", "seg3_limit_frame", "seg5_stepping_stones"]
    assert res["segments"][7]["seg_id"] == "seg8_rough_pit"
    assert res["segments"][7]["status"] == "PASSED"
    assert res["segments"][7]["detected"]
    assert res["pit_corner_min_z_m"] is not None
    assert res["pit_trapped"] is False
    assert res["pit_side_200hz_contacts"] == 0
    assert res["pit_exit_feet"]["cleared"] and res["pit_exit_feet"]["in_bounds"]
    assert res["pit_flat_delay_s"] is not None
    assert res["segments"][8]["relocalized"]
    assert res["goal_hold_s"] == 10.0 and res["goal_hold_max_cmd"] == 0.0
    assert res["goal_supported_feet"] == 4
    assert res["in_goal_zone"] is True
    assert res["goal_hold_ok"] is True
    assert res["fell"] is False
    assert res["high_wall_base_contacts"] == 0, f"high_wall 200Hz belly contacts: {res['high_wall_base_contacts']}"
    assert res["bypass_200hz_contacts"] == 0
    assert res["slalom_score"] is not None
    assert res["slalom_score"]["contact_steps"] == 0
    assert res["projection_clear"] is True
