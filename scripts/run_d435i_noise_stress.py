#!/usr/bin/env python3
"""
ROBOCON 四足视觉导航 · 真实非线性 D435i 物理深度噪声全障碍抗噪压测、单因素消融与对比录屏脚本。

严格红线：
- 零修改任何 C++17 核心检测器/FSM/重定位阈值或逻辑、零修改 Robocon2027.xml / policy.onnx；
- 导航侧严格通过 make_sensor_adapter 仅消费白名单 SensorPacket；
- 真值（TruthLogger / PoleContactReplay / foot_snapshot）仅用于离线评分与对比录屏；
- 支持短批可续跑（JSONL 增量落盘），便于配合共享锁分短批运行。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ORT_INTRA_OP_NUM_THREADS", "1")
os.environ.setdefault("ORT_INTER_OP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np

from quad_nav import (
    ActionGateLabel,
    BridgeDetectorConfig,
    CppBridgeDetector,
    CppExtObstacleDetector,
    CppLegOdomEstimator,
    CppMissionManager,
    CppPoleSlalomDetector,
    CppRampStairsDetector,
    DepthFrame,
    EvidenceStatus,
    MissionFailureAttribution,
    MissionStageSpec,
    MissionState,
    ObstacleType,
    ProprioPacket,
    TransitionHint,
    VelocityCmd,
)
from quad_nav.adapters import (
    CauseCode,
    D435iDebugSink,
    D435iNoiseConfig,
    D435iNoiseModel,
    make_sensor_adapter,
)
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.eval.mission_metrics import (
    PoleContactReplay,
    arena_exit_reached,
    arena_feet,
    foot_check,
    foot_snapshot,
)
from quad_nav.relay import DEFAULT_ROUTE, Relay
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import register_terrain_extension
from quad_sim.vision import CameraConfig


def wrap_yaw(yaw: float) -> float:
    return math.atan2(math.sin(yaw), math.cos(yaw))


def stage7_setup(seed: int, trial: int):
    """Exact replica of scripts/run_stage7_demo.py:setup(seed, trial) for paired Stage 7 runs."""
    route = json.loads(DEFAULT_ROUTE.read_text())
    rng = np.random.default_rng([seed, max(trial, 0)])
    dx, dy, yaw, mx, my, angle = rng.uniform(-1.0, 1.0, 6) if trial >= 0 else np.zeros(6)
    for key in ("entry", "exit"):
        x, y, a = route["steps"][1][key]
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        route["steps"][1][key] = [
            6.35 + 0.04 * mx + c * (x - 6.35) - s * (y + 4.0),
            -4.0 + 0.04 * my + s * (x - 6.35) + c * (y + 4.0),
            a + angle,
        ]
    return route, (-4.30 + 0.025 * dx, 2.0 + 0.065 * dy, math.radians(5.0 * yaw))

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
BRIDGE_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
COURSE_YAML = REPO_ROOT / "configs" / "course.yaml"
DEFAULT_OUT_DIR = Path("/tmp/d435i_noise_stress_report")
VIDEO_OUT_DIR = Path("/home/tomato/robocon_sim_videos/experiments")

BASE_SEED = 202707

SCENARIO_IDS = {
    "narrow_bridge": 1,
    "l_piles_slalom": 2,
    "stairs_up": 3,
    "stairs_down": 4,
    "ramp_up": 5,
    "ramp_down": 6,
    "stairs_to_gap": 7,
    "stage7_relay": 8,
}

ALL_CORE_SCENARIOS = list(SCENARIO_IDS.keys())


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _attribute_failure(mout, fell: bool, timed_out: bool) -> str:
    if fell:
        return "gait_fail"
    if mout is not None and mout.failure_attribution != MissionFailureAttribution.NONE:
        return mout.failure_attribution.label
    if timed_out:
        return "trial_limit"
    if mout is not None and not mout.active_target_locked:
        return "vision_fail"
    return "unclassified"


def _git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


# =============================================================================
# 1. Procedural Terrains (stairs_down, ramp_up, negative test terrains)
# =============================================================================

def _register_custom_terrains() -> None:
    def _stairs_down_builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        # Elevated starting deck: world x in [0.55, 1.85] (1.30 m long, 1.20 m wide, top z=0.36 m)
        # Robot spawns at x=1.00, 0.85 m before first descending edge so both steps lie cleanly in camera FOV
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "sd_start_deck",
                "type": "box",
                "pos": f"{ox + 0.20:.4f} {oy:.4f} {oz + 0.18:.4f}",
                "size": "0.6500 0.6000 0.1800",
                "rgba": "0.24 0.58 0.28 1",
                "friction": "0.8 0.1 0.1",
            },
        )
        # Descending step 1 (top z=0.24): world x in [1.85, 2.17]
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "sd_step_1",
                "type": "box",
                "pos": f"{ox + 1.01:.4f} {oy:.4f} {oz + 0.12:.4f}",
                "size": "0.1600 0.4000 0.1200",
                "rgba": "0.22 0.53 0.24 1",
                "friction": "0.8 0.1 0.1",
            },
        )
        # Descending step 2 (top z=0.12): world x in [2.17, 2.49]
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "sd_step_2",
                "type": "box",
                "pos": f"{ox + 1.33:.4f} {oy:.4f} {oz + 0.06:.4f}",
                "size": "0.1600 0.4000 0.0600",
                "rgba": "0.20 0.50 0.22 1",
                "friction": "0.8 0.1 0.1",
            },
        )

    def _ramp_up_builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        gap = 1.20
        L_h = 0.989
        H = 0.36
        ang = math.atan2(H, L_h)
        L_diag = math.hypot(L_h, H)
        cp2, sp2 = math.cos(0.5 * (-ang)), math.sin(0.5 * (-ang))
        quat_s = f"{cp2:.6f} 0.000000 {sp2:.6f} 0.000000"
        # 20 deg ascending ramp: world x in [2.20, 3.189]
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "ru_ramp",
                "type": "box",
                "pos": f"{ox + gap + 0.5 * L_h:.4f} {oy:.4f} {oz + 0.5 * H - 0.015:.4f}",
                "size": f"{0.5 * L_diag:.4f} 0.4000 0.0150",
                "quat": quat_s,
                "rgba": "0.22 0.54 0.24 1",
                "friction": "0.8 0.1 0.1",
            },
        )
        # Elevated landing deck: world x in [3.189, 4.389], top z=0.36
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "ru_landing",
                "type": "box",
                "pos": f"{ox + gap + L_h + 0.60:.4f} {oy:.4f} {oz + 0.5 * H:.4f}",
                "size": "0.6000 0.4400 0.1800",
                "rgba": "0.24 0.58 0.28 1",
                "friction": "0.8 0.1 0.1",
            },
        )

    def _neg_continuous_platform_builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        # Continuous elevated flat platform (no gap!): world x in [0.2, 3.8], top z=0.36
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "neg_cont_deck",
                "type": "box",
                "pos": f"{ox + 1.0:.4f} {oy:.4f} {oz + 0.18:.4f}",
                "size": "1.8000 0.5500 0.1800",
                "rgba": "0.24 0.58 0.28 1",
                "friction": "0.8 0.1 0.1",
            },
        )

    def _neg_straight_poles_builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        # Straight row of 4 poles along +x (NO 90 deg L-corner!)
        for idx in range(4):
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"neg_str_pole_{idx}",
                    "type": "cylinder",
                    "pos": f"{ox + 1.15 + idx * 0.90:.4f} {oy:.4f} {oz + 0.05:.4f}",
                    "size": "0.0500 0.0500",
                    "rgba": "0.18 0.55 0.20 1",
                    "friction": "0.8 0.1 0.1",
                },
            )

    def _neg_moving_distractor_builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        # 6 static L-piles + 1 mocap distractor cylinder near the poles
        for pi in range(4):
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"neg_md_pole_{pi}",
                    "type": "cylinder",
                    "pos": f"{ox + 1.15 + pi * 0.90:.4f} {oy:.4f} {oz + 0.05:.4f}",
                    "size": "0.0500 0.0500",
                    "rgba": "0.18 0.55 0.20 1",
                },
            )
        for pj in (1, 2):
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"neg_md_pole_arm_{pj}",
                    "type": "cylinder",
                    "pos": f"{ox + 1.15 + 3 * 0.90:.4f} {oy + pj * 0.90:.4f} {oz + 0.05:.4f}",
                    "size": "0.0500 0.0500",
                    "rgba": "0.18 0.55 0.20 1",
                },
            )
        mb = ET.SubElement(
            worldbody,
            "body",
            {
                "name": "distractor_body",
                "mocap": "true",
                "pos": f"{ox + 1.60:.4f} {oy - 0.55:.4f} {oz + 0.15:.4f}",
            },
        )
        ET.SubElement(
            mb,
            "geom",
            {
                "name": "distractor_cyl",
                "type": "cylinder",
                "size": "0.0600 0.1500",
                "rgba": "0.85 0.22 0.22 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    register_terrain_extension("d435i_stairs_down", _stairs_down_builder)
    register_terrain_extension("d435i_ramp_up", _ramp_up_builder)
    register_terrain_extension("d435i_neg_cont_platform", _neg_continuous_platform_builder)
    register_terrain_extension("d435i_neg_straight_poles", _neg_straight_poles_builder)
    register_terrain_extension("d435i_neg_moving_distractor", _neg_moving_distractor_builder)


# =============================================================================
# 2. Noise Profile & Ablation Variant Factory
# =============================================================================

def build_noise_config(
    variant: str,
    *,
    scenario_id: int,
    trial_id: int,
    seed: int = BASE_SEED,
    random_nan_prob: float = 0.10,
) -> D435iNoiseConfig:
    v = str(variant).strip()
    common = dict(seed=seed, scenario_id=scenario_id, trial_id=trial_id, backend="opencv")
    if v in ("ideal", "d435i_nominal", "d435i_harsh", "white_gaussian_matched", "white_gaussian_nominal"):
        return D435iNoiseConfig.from_preset(v, **common)
    if v == "random_nan_matched":
        return D435iNoiseConfig.from_preset("random_nan_matched", random_nan_prob=random_nan_prob, **common)

    # Single-factor & interaction variants anchored at d435i_harsh amplitude
    h = D435iNoiseConfig.from_preset("d435i_harsh", **common)
    off_all = replace(
        h,
        preset=v,
        enable_a=False,
        enable_b=False,
        enable_c=False,
        enable_d=False,
        enable_e=False,
        fixed_pitch_err_deg=0.0,
        fixed_roll_err_deg=0.0,
        fixed_scale_bias=0.0,
        pitch_err_range_deg=(0.0, 0.0),
        roll_err_range_deg=(0.0, 0.0),
        scale_bias_range=(0.0, 0.0),
        vib_pitch_amp_deg=0.0,
        vib_roll_amp_deg=0.0,
        delivery_delay_s=0.0,
    )
    if v == "A_only":
        return replace(off_all, enable_a=True)
    if v == "A1_quant_sine":
        return replace(off_all, enable_a=True, a_quant_sine_enabled=True, a_corr_field_enabled=False)
    if v == "A2_corr_grazing":
        return replace(off_all, enable_a=True, a_quant_sine_enabled=False, a_corr_field_enabled=True, a_temporal_corr_enabled=True)
    if v == "A3_spatial_rho0":
        return replace(off_all, enable_a=True, a_quant_sine_enabled=False, a_corr_field_enabled=True, a_temporal_corr_enabled=False)
    if v == "B_only":
        return replace(off_all, enable_b=True)
    if v == "B_occ_only":
        return replace(off_all, enable_b=True, b_left_fov_enabled=False, b_occlusion_enabled=True)
    if v == "B_fov_only":
        return replace(off_all, enable_b=True, b_left_fov_enabled=True, b_occlusion_enabled=False)
    if v == "C_only":
        return replace(off_all, enable_c=True)
    if v == "D_only":
        return replace(off_all, enable_d=True)
    if v == "Ep_pos1.5":
        return replace(off_all, enable_e=True, fixed_pitch_err_deg=1.5)
    if v == "Ep_neg1.5":
        return replace(off_all, enable_e=True, fixed_pitch_err_deg=-1.5)
    if v == "Er_pos1.5":
        return replace(off_all, enable_e=True, fixed_roll_err_deg=1.5)
    if v == "Es_pos2pct":
        return replace(off_all, enable_e=True, fixed_scale_bias=0.02)
    if v == "Et_80ms":
        return replace(off_all, enable_e=True, delivery_delay_s=0.080)
    if v == "Et_120ms":
        return replace(off_all, enable_e=True, delivery_delay_s=0.120)
    if v == "B_plus_D":
        return replace(off_all, enable_b=True, enable_d=True)
    if v == "A_plus_C":
        return replace(off_all, enable_a=True, enable_c=True)
    if v == "C_plus_D":
        return replace(off_all, enable_c=True, enable_d=True)
    if v == "ABCD_no_E":
        return replace(off_all, enable_a=True, enable_b=True, enable_c=True, enable_d=True)

    # Nominal-level single factors (crucial for diagnosing Stage 7 & L-slalom failures under nominal!)
    n = D435iNoiseConfig.from_preset("d435i_nominal", **common)
    off_nom = replace(
        n, preset=v, enable_a=False, enable_b=False, enable_c=False, enable_d=False, enable_e=False, delivery_delay_s=0.0
    )
    if v == "A_nom":
        return replace(off_nom, enable_a=True)
    if v == "B_nom":
        return replace(off_nom, enable_b=True)
    if v == "C_nom":
        return replace(off_nom, enable_c=True)
    if v == "D_nom":
        return replace(off_nom, enable_d=True)
    if v == "Et_20ms":
        return replace(off_nom, enable_e=True, delivery_delay_s=0.020)
    raise ValueError(f"Unknown ablation variant: {variant}")


# =============================================================================
# 3. Paired Spawn Manifest Generator
# =============================================================================

def sample_paired_spawn(scenario: str, trial_id: int) -> dict:
    sid = SCENARIO_IDS[scenario]
    if scenario == "stage7_relay":
        route, spawn = stage7_setup(BASE_SEED, trial_id)
        return {"scenario": scenario, "scenario_id": sid, "trial": trial_id, "spawn": list(spawn), "route": route}

    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, sid, trial_id, 0]))
    if scenario == "narrow_bridge":
        dx = float(rng.uniform(-0.14, 0.18))
        dy = float(rng.uniform(-0.12, 0.12))
        dyaw = math.radians(float(rng.uniform(-9.0, 9.0)))
        spawn = (0.55 + dx, 2.00 + dy, 0.306)
        yaw0 = math.pi + dyaw
    elif scenario == "l_piles_slalom":
        dx = float(rng.uniform(-0.22, 0.18))
        dy = float(rng.uniform(-0.18, 0.18))
        dyaw = math.radians(float(rng.uniform(-10.0, 10.0)))
        spawn = (2.15 + dx, -2.00 + dy, 0.306)
        yaw0 = 0.0 + dyaw
    elif scenario == "stairs_up":
        dx = float(rng.uniform(-0.10, 0.10))
        dy = float(rng.uniform(-0.12, 0.12))
        dyaw = math.radians(float(rng.uniform(-8.0, 8.0)))
        spawn = (-3.45 + dx, -2.00 + dy, 0.306)
        yaw0 = math.pi + dyaw
    elif scenario == "stairs_down":
        dx = float(rng.uniform(-0.05, 0.05))
        dy = float(rng.uniform(-0.05, 0.05))
        dyaw = math.radians(float(rng.uniform(-5.0, 5.0)))
        spawn = (1.00 + dx, 0.00 + dy, 0.666)
        yaw0 = 0.0 + dyaw
    elif scenario == "ramp_up":
        dx = float(rng.uniform(-0.05, 0.05))
        dy = float(rng.uniform(-0.05, 0.05))
        dyaw = math.radians(float(rng.uniform(-5.0, 5.0)))
        spawn = (1.00 + dx, 0.00 + dy, 0.306)
        yaw0 = 0.0 + dyaw
    elif scenario == "ramp_down":
        dx = float(rng.uniform(-0.14, 0.14))
        dy = float(rng.uniform(-0.10, 0.10))
        dyaw = math.radians(float(rng.uniform(-9.0, 9.0)))
        spawn = (-6.20 + dx, -1.96 + dy, 0.666)
        yaw0 = 0.5 * math.pi + dyaw
    elif scenario == "stairs_to_gap":
        dx = float(rng.uniform(-0.10, 0.10))
        dy = float(rng.uniform(-0.12, 0.12))
        dyaw = math.radians(float(rng.uniform(-8.0, 8.0)))
        spawn = (-3.45 + dx, -2.00 + dy, 0.306)
        yaw0 = math.pi + dyaw
    else:
        raise ValueError(scenario)
    return {"scenario": scenario, "scenario_id": sid, "trial": trial_id, "spawn": [*spawn, yaw0]}


# =============================================================================
# 4. Closed-Loop Trial Runners (Paired, Zero Algorithm Change)
# =============================================================================

def _scene_for_scenario(scenario: str) -> str:
    if scenario == "stairs_down":
        return "d435i_stairs_down"
    if scenario == "ramp_up":
        return "d435i_ramp_up"
    return "robocon2027"


def run_closed_loop_trial(
    runner: MuJoCoSim2SimRunner,
    scenario: str,
    profile: str,
    trial_id: int,
    *,
    record_replay_path: Path | None = None,
) -> dict:
    sid = SCENARIO_IDS[scenario]
    entry = sample_paired_spawn(scenario, trial_id)
    noise_cfg = build_noise_config(profile, scenario_id=sid, trial_id=trial_id)
    sink = D435iDebugSink(maxlen=4) if profile != "ideal" else None
    adapter = make_sensor_adapter(runner, noise_cfg, debug_sink=sink, include_rgb_for_vis=False)
    truth = TruthLogger(purpose="evaluation_only")
    odom = CppLegOdomEstimator()

    t_wall0 = time.perf_counter()
    diag_valid_ratios = []
    diag_occ_fracs = []
    diag_hole_fracs = []
    diag_fly_hits = []
    diag_apply_ms = []

    replay_frames = []  # Optional clean sensor stream recording for fixed-trajectory ablation

    try:
        if scenario == "stage7_relay":
            route = entry["route"]
            sx, sy, syaw = entry["spawn"]
            mgr = Relay(route, mode="search")
            adapter.reset(spawn_pos=(sx, sy, 0.306), spawn_quat_wxyz=_yaw_quat(syaw))
            pole_replay = PoleContactReplay(runner, procedural=False)
            cmd = VelocityCmd()
            zero = VelocityCmd()
            clear = handoff = terminal = None
            first_turn = None
            accepted = 0
            fell = False
            unsafe = []
            errors = []
            blocked_ticks = 0
            max_seen = 0
            max_matches = 0
            max_entry_votes = 0
            previous_completed = 0

            for tick in range(9000):
                pkt = adapter.step(cmd)
                if sink is not None and sink.latest is not None and sink.latest.diagnostics is not None:
                    dg = sink.latest.diagnostics
                    if not diag_valid_ratios or dg.exposure_index >= len(diag_valid_ratios):
                        diag_valid_ratios.append(dg.valid_ratio_out)
                        diag_occ_fracs.append(dg.loss_occlusion_frac)
                        diag_hole_fracs.append(dg.loss_connected_hole_frac)
                        diag_fly_hits.append(dg.flying_hits)
                        diag_apply_ms.append(dg.apply_ms)
                pole_replay.record(runner)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                rec = truth.record_from_runner(runner)
                actual = np.array([rec.pos_world_m[0] + 3.5, rec.pos_world_m[1] - 2.0, rec.rpy_rad[2]])
                fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
                if record_replay_path is not None and tick >= 20:
                    replay_frames.append((pkt, ost, rec))
                if tick < 20:
                    continue
                out = mgr.step(pkt, ost)
                cmd = out.cmd
                state = mgr.report()
                est = state["map_body"]
                q = ost.quat_odom_body_wxyz
                raw_yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                errors.append([
                    math.hypot(ost.pos_odom[0] - 0.8 - actual[0], ost.pos_odom[1] - actual[1]),
                    abs(wrap_yaw(raw_yaw - actual[2])),
                    math.hypot(est[0] - actual[0], est[1] - actual[1]),
                    abs(wrap_yaw(est[2] - actual[2])),
                ])
                if state["blocked"]:
                    blocked_ticks += 1
                max_seen = max(max_seen, int(state["seen"]))
                max_matches = max(max_matches, int(state["matches"]))
                max_entry_votes = max(max_entry_votes, int(state["entry_votes"]))
                if not previous_completed <= out.completed_stages <= previous_completed + 1:
                    unsafe.append("progress_jump")
                previous_completed = out.completed_stages
                if state["blocked"] and cmd != zero:
                    unsafe.append("motion_while_blocked")
                if out.completed_stages >= 1 and clear is None:
                    feet = foot_check(foot_snapshot(runner), (-0.5, 2.0, 0.0, 0.2))
                    clear = dict(t=pkt.sim_time_s, feet=feet, actual=actual.tolist(), fell=fell)
                if clear and first_turn is None and abs(cmd.wz) > 0.3:
                    first_turn = dict(
                        t=pkt.sim_time_s,
                        feet=foot_check(foot_snapshot(runner), (-0.5, 2.0, 0.0, 0.2)),
                    )
                if state["phase"] == "WEAVE" and out.active_target_locked:
                    if handoff is None:
                        handoff = dict(
                            t=pkt.sim_time_s,
                            tick=tick + 1,
                            actual=actual.tolist(),
                            estimate=est,
                            fell=fell,
                            entry_error=[actual[0] - 5.76, actual[1] + 4.0, wrap_yaw(actual[2])],
                            votes=state["entry_votes"],
                        )
                    if cmd != zero:
                        accepted += 1
                if out.mission_state in (MissionState.MISSION_COMPLETE, MissionState.SAFETY_HOLD, MissionState.FAILED):
                    terminal = foot_check(foot_snapshot(runner), (6.0, -0.20, math.pi / 2.0, 0.45))
                    break

            if clear and not clear["feet"]["cleared"]:
                unsafe.append("premature_bridge_clear")
            if first_turn and not first_turn["feet"]["cleared"]:
                unsafe.append("turn_before_clear")
            transferred = False
            if handoff:
                dx, dy, da = handoff["entry_error"]
                transferred = bool(
                    clear
                    and clear["t"] < handoff["t"]
                    and not handoff["fell"]
                    and accepted
                    and abs(dx) < 0.11
                    and abs(dy) < 0.10
                    and abs(da) < 0.065
                    and not unsafe
                )
                if not transferred:
                    unsafe.append("incorrect_handoff")
            poles = pole_replay.score(runner, handoff["tick"] - 1 if handoff else tick + 1)
            p = poles["passages"]
            completed = bool(
                transferred
                and out.mission_completed
                and not fell
                and terminal
                and terminal["cleared"]
                and terminal["in_bounds"]
                and p["ordered"]
                and p["alternating"]
                and p["legacy_350mm"]
                and not poles["contact_steps"]
            )
            p95 = np.percentile(errors, 95, axis=0).tolist() if errors else [0.0, 0.0, 0.0, 0.0]
            res = {
                "scenario": scenario,
                "profile": profile,
                "trial": trial_id,
                "passed": bool(completed and poles["projection_clear"]),
                "sequence_completed": completed,
                "transfer_passed": transferred,
                "bridge_cleared": bool(clear is not None and clear["feet"]["cleared"]),
                "locked": bool(handoff is not None),
                "fell": fell,
                "steps": tick + 1,
                "elapsed_s": round(pkt.sim_time_s, 3),
                "final_phase": state["phase"],
                "rejection": "time_limit" if terminal is None else state["reason"],
                "blocked_ticks": blocked_ticks,
                "max_posts_seen": max_seen,
                "max_corner_matches": max_matches,
                "max_entry_votes": max_entry_votes,
                "contact_steps": int(poles["contact_steps"]),
                "projection_clear": bool(poles["projection_clear"]),
                "unsafe": sorted(set(unsafe)),
                "pose_p95_raw_xy_m": round(p95[0], 4),
                "pose_p95_corr_xy_m": round(p95[2], 4),
                "pose_p95_corr_yaw_deg": round(math.degrees(p95[3]), 2),
                "handoff_entry_err": [round(v, 4) for v in handoff["entry_error"]] if handoff else None,
                "sampled_e": _sampled_e_summary(adapter),
                "noise_stats": _noise_stats_summary(diag_valid_ratios, diag_occ_fracs, diag_hole_fracs, diag_fly_hits, diag_apply_ms),
                "wall_s": round(time.perf_counter() - t_wall0, 2),
            }
            mgr.close()
            if record_replay_path is not None:
                _save_replay_npz(record_replay_path, scenario, trial_id, entry, replay_frames)
            return res

        # --- Core Stage 6 Scenarios (1..7) ---
        sx, sy, sz, yaw0 = entry["spawn"]
        pole_centers = None
        req_circles = None
        if scenario == "narrow_bridge":
            spec = MissionStageSpec(ObstacleType.NARROW_BRIDGE, 3.00, 0.40, timeout_s=35.0)
            mgr = CppMissionManager([spec])
            max_steps = 1150
        elif scenario == "l_piles_slalom":
            spec = MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=45.0)
            mgr = CppMissionManager([spec])
            max_steps = 1950
            pole_centers = np.array(
                [[3.3, -2.0], [4.2, -2.0], [5.1, -2.0], [6.0, -2.0], [6.0, -1.1], [6.0, -0.2]],
                dtype=np.float64,
            )
            req_circles = {
                "A": np.array([2.85, -2.0], dtype=np.float64),
                "C": np.array([6.3182, -2.3182], dtype=np.float64),
                "B": np.array([6.0, 0.25], dtype=np.float64),
            }
        elif scenario == "stairs_up":
            spec = MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=False, timeout_s=28.0)
            mgr = CppMissionManager([spec])
            max_steps = 800
        elif scenario == "stairs_down":
            spec = MissionStageSpec(
                ObstacleType.STAIRS, 0.64, 0.80, expect_descending=True, timeout_s=28.0,
                transition_hint=TransitionHint(max_safe_advance_m=0.15),
            )
            mgr = CppMissionManager([spec])
            max_steps = 850
        elif scenario == "ramp_up":
            spec = MissionStageSpec(ObstacleType.RAMP, 1.00, 0.80, expect_descending=False, timeout_s=28.0)
            mgr = CppMissionManager([spec])
            max_steps = 850
        elif scenario == "ramp_down":
            spec = MissionStageSpec(
                ObstacleType.RAMP, 1.00, 0.80, expect_descending=True, timeout_s=25.0,
                transition_hint=TransitionHint(max_safe_advance_m=0.15),
            )
            mgr = CppMissionManager([spec])
            max_steps = 750
        elif scenario == "stairs_to_gap":
            mgr = CppMissionManager.from_course_yaml(COURSE_YAML)
            max_steps = 1800
        else:
            raise ValueError(scenario)

        adapter.reset(spawn_pos=(sx, sy, sz), spawn_quat_wxyz=_yaw_quat(yaw0))
        pole_replay = PoleContactReplay(runner, procedural=False) if pole_centers is not None else None
        cmd = VelocityCmd()
        fell = False
        completed = False
        mout = None
        state_history = []
        bridge_lat_errs = []
        min_pole_dist = 9.9
        min_circle_dist = {"A": 9.9, "C": 9.9, "B": 9.9}

        for k in range(max_steps):
            pkt = adapter.step(VelocityCmd() if k < 20 else cmd)
            if sink is not None and sink.latest is not None and sink.latest.diagnostics is not None:
                dg = sink.latest.diagnostics
                if not diag_valid_ratios or dg.exposure_index >= len(diag_valid_ratios):
                    diag_valid_ratios.append(dg.valid_ratio_out)
                    diag_occ_fracs.append(dg.loss_occlusion_frac)
                    diag_hole_fracs.append(dg.loss_connected_hole_frac)
                    diag_fly_hits.append(dg.flying_hits)
                    diag_apply_ms.append(dg.apply_ms)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(runner)
            fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
            if scenario == "narrow_bridge" and -3.50 <= rec.pos_world_m[0] <= -0.50:
                bridge_lat_errs.append(abs(float(rec.pos_world_m[1]) - 2.00))
            if pole_replay is not None:
                pole_replay.record(runner)
                d_p = float(np.min(np.linalg.norm(pole_centers - rec.pos_world_m[:2], axis=1)))
                min_pole_dist = min(min_pole_dist, d_p)
            if req_circles is not None:
                for ck, cp in req_circles.items():
                    d_c = float(np.linalg.norm(rec.pos_world_m[:2] - cp))
                    min_circle_dist[ck] = min(min_circle_dist[ck], d_c)
            if record_replay_path is not None and k >= 20:
                replay_frames.append((pkt, ost, rec))
            if k < 20:
                continue
            mout = mgr.step(pkt, ost)
            cmd = mout.cmd
            if not state_history or state_history[-1] != mout.mission_state.name:
                state_history.append(mout.mission_state.name)
            if scenario == "stairs_to_gap":
                if mout.mission_state in (
                    MissionState.CAPABILITY_HOLD,
                    MissionState.SAFETY_HOLD,
                    MissionState.FAILED,
                    MissionState.MISSION_COMPLETE,
                ):
                    break
            else:
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    completed = True
                    break
                if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    break

        logs = mgr.get_stage_logs()
        lg0 = logs[0]

        if scenario == "stairs_to_gap":
            req = mgr.get_action_request()
            stopped = (cmd == VelocityCmd())
            passed = bool(
                mout.mission_state == MissionState.CAPABILITY_HOLD
                and stopped
                and not fell
                and "PRE_STAGE_ALIGN" in state_history
                and req.valid
                and req.trigger_ready
                and req.action_gate == ActionGateLabel.ACTION_JUMP
                and req.obstacle_type == ObstacleType.PLATFORM_GAP
                and mout.completed_stages == 1
            )
            near_edge_margin = float(rec.pos_world_m[0] - (-5.44))
            attr = "none" if passed else _attribute_failure(mout, fell, k + 1 == max_steps)
            res = {
                "scenario": scenario,
                "profile": profile,
                "trial": trial_id,
                "passed": passed,
                "locked": bool(lg0.locked and (len(logs) > 1 and logs[1].locked)),
                "stairs_cleared": bool(mout.completed_stages >= 1),
                "capability_hold": bool(mout.mission_state == MissionState.CAPABILITY_HOLD),
                "trigger_ready": bool(req.trigger_ready),
                "action_gate": req.action_gate.name,
                "near_edge_margin_m": round(near_edge_margin, 4),
                "fell": fell,
                "state": mout.mission_state.name,
                "hold_reason": mout.hold_reason.name,
                "attribution": attr,
                "steps": k + 1,
                "lock_dist_m": round(float(lg0.first_lock_dist_m), 3),
                "sampled_e": _sampled_e_summary(adapter),
                "noise_stats": _noise_stats_summary(diag_valid_ratios, diag_occ_fracs, diag_hole_fracs, diag_fly_hits, diag_apply_ms),
                "wall_s": round(time.perf_counter() - t_wall0, 2),
            }
        else:
            if scenario in ("narrow_bridge", "l_piles_slalom", "stairs_up", "ramp_down"):
                eval_key = "stairs" if scenario == "stairs_up" else ("ramp" if scenario == "ramp_down" else scenario)
                exit_reached = arena_exit_reached(eval_key, rec.pos_world_m)
                feet = arena_feet(runner, eval_key)
            elif scenario == "stairs_down":
                x, y, z = rec.pos_world_m
                exit_reached = bool(x >= 2.49 and abs(y) <= 0.40 and z < 0.42)
                feet = foot_check(foot_snapshot(runner), (2.49, 0.0, 0.0, 0.40))
            elif scenario == "ramp_up":
                x, y, z = rec.pos_world_m
                exit_reached = bool(x >= 3.189 and abs(y) <= 0.44 and z > 0.36)
                feet = foot_check(foot_snapshot(runner), (3.189, 0.0, 0.0, 0.44), landing=1.20)
            else:
                raise ValueError(scenario)

            passed = bool(completed and not fell and exit_reached and feet["cleared"] and feet["in_bounds"])
            contacts = pole_replay.score(runner) if pole_replay is not None else None
            if scenario == "l_piles_slalom" and passed:
                passed = bool(passed and all(d <= 0.35 for d in min_circle_dist.values()))
            attr = "none" if passed else _attribute_failure(mout, fell, k + 1 == max_steps and not completed)
            if completed and not fell and not passed:
                attr = "exit_mismatch"
            if contacts is not None:
                p = contacts["passages"]
                if passed and not (p["ordered"] and p["alternating"] and p["legacy_350mm"]):
                    passed, attr = False, "slalom_sequence"
                if contacts["contact_steps"]:
                    passed = False
                    if not fell:
                        attr = "pole_contact"

            res = {
                "scenario": scenario,
                "profile": profile,
                "trial": trial_id,
                "passed": passed,
                "completed": completed,
                "locked": bool(lg0.locked),
                "lock_dist_m": round(float(lg0.first_lock_dist_m), 3),
                "lock_time_s": round(float(lg0.first_lock_time_s), 3),
                "exit_reached": exit_reached,
                "feet_cleared": bool(feet["cleared"] and feet["in_bounds"]),
                "feet_min_past_m": round(float(feet["min_past_m"]), 4),
                "fell": fell,
                "state": mout.mission_state.name,
                "hold_reason": mout.hold_reason.name,
                "attribution": attr,
                "steps": k + 1,
                "final_pos": [round(float(v), 4) for v in rec.pos_world_m],
                "bridge_lat_p95_m": round(float(np.percentile(bridge_lat_errs, 95)), 4) if bridge_lat_errs else None,
                "contact_steps": int(contacts["contact_steps"]) if contacts else None,
                "projection_clear": bool(contacts["projection_clear"]) if contacts else None,
                "circle_dists_m": {ck: round(v, 3) for ck, v in min_circle_dist.items()} if req_circles else None,
                "sampled_e": _sampled_e_summary(adapter),
                "noise_stats": _noise_stats_summary(diag_valid_ratios, diag_occ_fracs, diag_hole_fracs, diag_fly_hits, diag_apply_ms),
                "wall_s": round(time.perf_counter() - t_wall0, 2),
            }

        mgr.close()
        if record_replay_path is not None:
            _save_replay_npz(record_replay_path, scenario, trial_id, entry, replay_frames)
        return res
    finally:
        odom.close()
        adapter.close()


def _sampled_e_summary(adapter) -> dict:
    m = getattr(adapter, "d435i_model", None)
    if m is None:
        return {"pitch_deg": 0.0, "roll_deg": 0.0, "scale": 0.0}
    return {
        "pitch_deg": round(float(m.sampled_pitch_err_deg), 4),
        "roll_deg": round(float(m.sampled_roll_err_deg), 4),
        "scale": round(float(m.sampled_scale_bias), 5),
    }


def _noise_stats_summary(valid_r, occ_f, hole_f, fly_h, apply_ms) -> dict:
    if not valid_r:
        return {}
    return {
        "valid_out_mean": round(float(np.mean(valid_r)), 4),
        "occ_loss_mean": round(float(np.mean(occ_f)), 4),
        "hole_loss_mean": round(float(np.mean(hole_f)), 4),
        "fly_hits_mean": round(float(np.mean(fly_h)), 1),
        "apply_ms_p50": round(float(np.percentile(apply_ms, 50)), 3),
    }


def _save_replay_npz(path: Path, scenario: str, trial_id: int, entry: dict, frames: list) -> None:
    """保存理想轨迹的白名单传感流（25 Hz DepthFrame + 50 Hz IMU/Odom/GT）供离线多因子配对消融回放。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Only keep camera exposure ticks + all 50Hz ticks metadata
    n = len(frames)
    t_s = np.array([p.sim_time_s for p, _, _ in frames], dtype=np.float64)
    imu_quat = np.stack([p.imu.quat_wxyz for p, _, _ in frames], axis=0)
    imu_gyro = np.stack([p.imu.ang_vel_body_rad_s for p, _, _ in frames], axis=0)
    imu_acc = np.stack([p.imu.lin_acc_body_m_s2 for p, _, _ in frames], axis=0)
    imu_grav = np.stack([p.imu.projected_gravity_body for p, _, _ in frames], axis=0)
    gt_pos = np.stack([r.pos_world_m for _, _, r in frames], axis=0)
    gt_rpy = np.stack([r.rpy_rad for _, _, r in frames], axis=0)

    # Depth exposures
    exp_ticks = [i for i, (p, _, _) in enumerate(frames) if p.depth_frame is not None]
    # Subsample up to 160 exposures uniformly if very long (e.g. Stage 7) to keep disk small
    if len(exp_ticks) > 160:
        idx_sub = np.linspace(0, len(exp_ticks) - 1, 160, dtype=int)
        exp_ticks = [exp_ticks[j] for j in idx_sub]
    depths = np.stack([frames[i][0].depth_frame.depth_m for i in exp_ticks], axis=0)
    masks = np.stack([frames[i][0].depth_frame.valid_mask for i in exp_ticks], axis=0)
    exp_t = np.array([frames[i][0].depth_frame.sim_time_s for i in exp_ticks], dtype=np.float64)
    exp_step = np.array([frames[i][0].depth_frame.step_index for i in exp_ticks], dtype=np.int64)
    df0 = frames[exp_ticks[0]][0].depth_frame
    np.savez_compressed(
        path,
        scenario=scenario,
        trial_id=trial_id,
        t_s=t_s,
        imu_quat=imu_quat,
        imu_gyro=imu_gyro,
        imu_acc=imu_acc,
        imu_grav=imu_grav,
        gt_pos=gt_pos,
        gt_rpy=gt_rpy,
        exp_ticks=np.array(exp_ticks, dtype=np.int32),
        exp_t=exp_t,
        exp_step=exp_step,
        depths=depths,
        masks=masks,
        K=df0.K,
        T_BC=df0.T_BC,
        min_depth_m=np.float64(df0.min_depth_m),
        max_depth_m=np.float64(df0.max_depth_m),
    )


# =============================================================================
# 5. Negative Redline Controls (Zero False Lock / Zero False Pass)
# =============================================================================

def run_negatives_suite(out_path: Path, n_trials: int = 6) -> list[dict]:
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    profiles = ["ideal", "d435i_nominal", "d435i_harsh"]
    results: list[dict] = []

    bridge_det = CppBridgeDetector(BridgeDetectorConfig.from_yaml(BRIDGE_YAML))
    pole_det = CppPoleSlalomDetector()
    rs_det = CppRampStairsDetector()
    ext_det = CppExtObstacleDetector()

    def _eval_frames(runner, spawn_pos, yaw, profile, sid, tid, n_frames=20, extra_cfg=None, move_mocap=False):
        ncfg = build_noise_config(profile, scenario_id=sid, trial_id=tid)
        if extra_cfg:
            ncfg = replace(ncfg, **extra_cfg)
        adapter = make_sensor_adapter(runner, ncfg, include_rgb_for_vis=False)
        frames = []
        try:
            adapter.reset(spawn_pos=spawn_pos, spawn_quat_wxyz=_yaw_quat(yaw))
            # Settle 8 ticks, then capture n_frames exposures (2 ticks per exposure)
            for step_i in range(8 + n_frames * 2):
                if move_mocap and runner.model.nmocap > 0:
                    # Move distractor laterally at 0.45 m/s across the scene!
                    t_m = step_i * 0.02
                    runner.data.mocap_pos[0] = np.array([2.60, -0.60 + 0.45 * t_m, 0.15])
                pkt = adapter.step(VelocityCmd())
                if step_i >= 8 and pkt.depth_frame is not None:
                    frames.append(pkt)
        finally:
            adapter.close()
        return frames

    try:
        # 1. Flat ground + connected black holes (weak signal ellipse M=0.8)
        runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat", camera_cfg=cam_cfg, enable_camera=True)
        try:
            for prof in profiles:
                for tid in range(n_trials):
                    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 101, tid]))
                    cx = [0.30, 0.50, 0.70][tid % 3]
                    extra = {"weak_signal_ellipse": (cx, 0.60, 0.16, 0.09, 0.80)} if prof != "ideal" else None
                    pkts = _eval_frames(
                        runner,
                        (float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2)), 0.306),
                        math.radians(float(rng.uniform(-10, 10))),
                        prof, 101, tid, extra_cfg=extra,
                    )
                    fp_bridge = fp_gap = fp_rs = 0
                    for p in pkts:
                        bridge_det.reset()
                        if bridge_det.detect(p.depth_frame, p.imu).verdict == EvidenceStatus.PASS:
                            fp_bridge += 1
                        ext_det.reset()
                        if ext_det.detect(ObstacleType.PLATFORM_GAP, p.depth_frame, p.imu).verdict == EvidenceStatus.PASS:
                            fp_gap += 1
                        rs_det.reset()
                        if rs_det.detect(p.depth_frame, p.imu).verdict == EvidenceStatus.PASS:
                            fp_rs += 1
                    results.append({
                        "category": "neg_flat_connected_holes",
                        "profile": prof,
                        "trial": tid,
                        "n_frames": len(pkts),
                        "false_pass": bool(fp_bridge > 0 or fp_gap > 0 or fp_rs > 0),
                        "fp_frames": {"bridge": fp_bridge, "gap": fp_gap, "ramp_stairs": fp_rs},
                    })
        finally:
            runner.close()

        # 2. Continuous elevated platform (no gap!)
        runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="d435i_neg_cont_platform", camera_cfg=cam_cfg, enable_camera=True)
        try:
            for prof in profiles:
                for tid in range(n_trials):
                    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 102, tid]))
                    pkts = _eval_frames(
                        runner,
                        (1.20 + float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.08, 0.08)), 0.666),
                        math.radians(float(rng.uniform(-6, 6))),
                        prof, 102, tid,
                    )
                    fp_gap = 0
                    for p in pkts:
                        ext_det.reset()
                        if ext_det.detect(ObstacleType.PLATFORM_GAP, p.depth_frame, p.imu).verdict == EvidenceStatus.PASS:
                            fp_gap += 1
                    results.append({
                        "category": "neg_continuous_platform_no_gap",
                        "profile": prof,
                        "trial": tid,
                        "n_frames": len(pkts),
                        "false_pass": bool(fp_gap > 0),
                        "fp_frames": {"gap": fp_gap},
                    })
        finally:
            runner.close()

        # 3 & 6. Robocon2027 negatives: wide platform vs bridge, high_wall & side_holes vs limit_frame
        runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True)
        try:
            for prof in profiles:
                for tid in range(n_trials):
                    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 103, tid]))
                    pkts = _eval_frames(
                        runner,
                        (-5.04 + float(rng.uniform(-0.08, 0.08)), -0.70 + float(rng.uniform(-0.08, 0.08)), 0.306),
                        -0.5 * math.pi + math.radians(float(rng.uniform(-6, 6))),
                        prof, 103, tid,
                    )
                    fp_b = 0
                    for p in pkts:
                        bridge_det.reset()
                        if bridge_det.detect(p.depth_frame, p.imu).verdict == EvidenceStatus.PASS:
                            fp_b += 1
                    results.append({
                        "category": "neg_wide_platform_fake_bridge",
                        "profile": prof,
                        "trial": tid,
                        "n_frames": len(pkts),
                        "false_pass": bool(fp_b > 0),
                        "fp_frames": {"bridge": fp_b},
                    })

                    # High wall vs limit_frame
                    pkts_w = _eval_frames(
                        runner,
                        (0.00 + float(rng.uniform(-0.08, 0.08)), 2.00 + float(rng.uniform(-0.08, 0.08)), 0.306),
                        math.radians(float(rng.uniform(-6, 6))),
                        prof, 106, tid,
                    )
                    fp_lf = 0
                    for p in pkts_w:
                        ext_det.reset()
                        if ext_det.detect(ObstacleType.LIMIT_FRAME, p.depth_frame, p.imu).verdict == EvidenceStatus.PASS:
                            fp_lf += 1
                    results.append({
                        "category": "neg_wall_vs_limit_frame",
                        "profile": prof,
                        "trial": tid,
                        "n_frames": len(pkts_w),
                        "false_pass": bool(fp_lf > 0),
                        "fp_frames": {"limit_frame": fp_lf},
                    })
        finally:
            runner.close()

        # 4. Straight row of 4 poles (no 90 deg L-corner)
        runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="d435i_neg_straight_poles", camera_cfg=cam_cfg, enable_camera=True)
        try:
            for prof in profiles:
                for tid in range(n_trials):
                    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 104, tid]))
                    pkts = _eval_frames(
                        runner,
                        (1.00 + float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.12, 0.12)), 0.306),
                        math.radians(float(rng.uniform(-8, 8))),
                        prof, 104, tid,
                    )
                    fp_corner = 0
                    l_graph_cnt = 0
                    for p in pkts:
                        pole_det.reset()
                        d = pole_det.detect(p.depth_frame, p.imu)
                        if d.corner_detected:
                            fp_corner += 1
                        if d.l_graph_valid:
                            l_graph_cnt += 1
                    results.append({
                        "category": "neg_straight_poles_no_corner",
                        "profile": prof,
                        "trial": tid,
                        "n_frames": len(pkts),
                        "false_pass": bool(fp_corner > 0),
                        "fp_frames": {"corner_detected": fp_corner, "straight_arm_l_graph": l_graph_cnt},
                    })
        finally:
            runner.close()

        # 5. Static poles + moving distractor cylinder (test false extra pole / corner distortion)
        runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="d435i_neg_moving_distractor", camera_cfg=cam_cfg, enable_camera=True)
        try:
            for prof in profiles:
                for tid in range(n_trials):
                    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 105, tid]))
                    pkts = _eval_frames(
                        runner,
                        (1.00 + float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08)), 0.306),
                        math.radians(float(rng.uniform(-6, 6))),
                        prof, 105, tid, n_frames=25, move_mocap=True,
                    )
                    # Check if pole detector locks false distractor or causes >6 poles / bogus corner
                    fp_dist = 0
                    for p in pkts:
                        pole_det.reset()
                        d = pole_det.detect(p.depth_frame, p.imu)
                        # True poles lie at y≈0 or x≈3.85; distractor moves at x≈1.60, y∈[-0.60, +0.40]
                        if d.num_poles > 0:
                            centers = d.pole_centers_bg[: d.num_poles]
                            # Check if any detected pole is near distractor x in [1.2, 2.0] and |y| > 0.25
                            for cx_p, cy_p in centers:
                                if 1.2 <= cx_p <= 2.1 and abs(cy_p) > 0.25:
                                    fp_dist += 1
                                    break
                    results.append({
                        "category": "neg_static_poles_moving_distractor",
                        "profile": prof,
                        "trial": tid,
                        "n_frames": len(pkts),
                        "false_pass": bool(fp_dist >= 3),
                        "fp_frames": {"distractor_as_pole_frames": fp_dist},
                    })
        finally:
            runner.close()
    finally:
        bridge_det.close()
        pole_det.close()
        rs_det.close()
        ext_det.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return results


# =============================================================================
# 6. Fixed-Trajectory Paired Nonlinear vs Linear Single-Factor Ablation
# =============================================================================

ABLATION_VARIANTS = [
    "ideal",
    "white_gaussian_matched",
    "random_nan_matched",
    "A_only",
    "A1_quant_sine",
    "A2_corr_grazing",
    "A3_spatial_rho0",
    "B_only",
    "C_only",
    "D_only",
    "Ep_pos1.5",
    "Ep_neg1.5",
    "Er_pos1.5",
    "Es_pos2pct",
    "Et_80ms",
    "B_plus_D",
    "A_plus_C",
    "C_plus_D",
    "d435i_nominal",
    "d435i_harsh",
]


def run_replay_ablation(traj_dir: Path, out_path: Path) -> list[dict]:
    """在完全相同的理想配对轨迹上对全部单因素与交互变体运行零改动 C++17 检测器消融。"""
    from quad_nav.types import ImuSample, make_readonly_copy

    bridge_det = CppBridgeDetector(BridgeDetectorConfig.from_yaml(BRIDGE_YAML))
    pole_det = CppPoleSlalomDetector()
    rs_det = CppRampStairsDetector()
    ext_det = CppExtObstacleDetector()

    results = []
    traj_files = sorted(traj_dir.glob("*.npz"))
    try:
        for tf in traj_files:
            data = np.load(tf, allow_pickle=False)
            scenario = str(data["scenario"])
            trial_id = int(data["trial_id"])
            sid = SCENARIO_IDS[scenario]
            exp_ticks = data["exp_ticks"]
            exp_t = data["exp_t"]
            exp_step = data["exp_step"]
            depths = data["depths"]
            masks = data["masks"]
            K = data["K"]
            T_BC = data["T_BC"]
            lo = float(data["min_depth_m"])
            hi = float(data["max_depth_m"])
            imu_quat = data["imu_quat"]
            imu_gyro = data["imu_gyro"]
            imu_acc = data["imu_acc"]
            imu_grav = data["imu_grav"]
            t_s = data["t_s"]

            # Precompute harsh B+C dropout rate on this trajectory for exact random_nan_matched calibration!
            h_cfg = build_noise_config("d435i_harsh", scenario_id=sid, trial_id=trial_id)
            h_model = D435iNoiseModel(h_cfg)
            bc_losses = []
            for idx in range(len(exp_ticks)):
                fr = DepthFrame(
                    sim_time_s=float(exp_t[idx]),
                    step_index=int(exp_step[idx]),
                    width=int(depths.shape[2]),
                    height=int(depths.shape[1]),
                    depth_m=make_readonly_copy(depths[idx], np.float32),
                    valid_mask=make_readonly_copy(masks[idx], np.bool_),
                    K=make_readonly_copy(K, np.float64),
                    T_BC=make_readonly_copy(T_BC, np.float64),
                    min_depth_m=lo,
                    max_depth_m=hi,
                )
                _, dg = h_model.apply(fr, return_diagnostics=True)
                bc_losses.append(dg.loss_left_fov_frac + dg.loss_occlusion_frac + dg.loss_connected_hole_frac)
            matched_nan_p = float(np.clip(np.mean(bc_losses), 0.02, 0.35))

            for variant in ABLATION_VARIANTS:
                ncfg = build_noise_config(variant, scenario_id=sid, trial_id=trial_id, random_nan_prob=matched_nan_p)
                model = D435iNoiseModel(ncfg)
                delay_ticks = int(round(ncfg.delivery_delay_s / 0.02))

                pass_cnt = 0
                wrong_type_cnt = 0
                stale_cnt = 0
                n_eval = len(exp_ticks)
                pole_counts = []
                corner_cnt = 0
                bridge_w_errs = []
                rs_ratios = []
                gap_rays = []

                bridge_det.reset()
                pole_det.reset()
                rs_det.reset()
                ext_det.reset()

                for idx in range(n_eval):
                    tk = int(exp_ticks[idx])
                    # Simulate delivery IMU mismatch when delivery_delay_s > 0 (matches mission.py:935-951!)
                    tk_deliv = min(len(t_s) - 1, tk + delay_ticks)
                    if (t_s[tk_deliv] - float(exp_t[idx])) > 0.1001:
                        stale_cnt += 1
                    imu = ImuSample(
                        sim_time_s=float(t_s[tk_deliv]),
                        step_index=int(exp_step[idx] + delay_ticks * 4),
                        ang_vel_body_rad_s=make_readonly_copy(imu_gyro[tk_deliv], np.float64),
                        lin_acc_body_m_s2=make_readonly_copy(imu_acc[tk_deliv], np.float64),
                        quat_wxyz=make_readonly_copy(imu_quat[tk_deliv], np.float64),
                        projected_gravity_body=make_readonly_copy(imu_grav[tk_deliv], np.float64),
                    )
                    fr_clean = DepthFrame(
                        sim_time_s=float(exp_t[idx]),
                        step_index=int(exp_step[idx]),
                        width=int(depths.shape[2]),
                        height=int(depths.shape[1]),
                        depth_m=make_readonly_copy(depths[idx], np.float32),
                        valid_mask=make_readonly_copy(masks[idx], np.bool_),
                        K=make_readonly_copy(K, np.float64),
                        T_BC=make_readonly_copy(T_BC, np.float64),
                        min_depth_m=lo,
                        max_depth_m=hi,
                    )
                    fr_noisy, _ = model.apply(fr_clean, return_diagnostics=False)

                    if scenario == "narrow_bridge":
                        d = bridge_det.detect(fr_noisy, imu)
                        if d.verdict == EvidenceStatus.PASS:
                            pass_cnt += 1
                            bridge_w_errs.append(abs(float(d.width_m) - 0.40))
                    elif scenario == "l_piles_slalom":
                        d = pole_det.detect(fr_noisy, imu)
                        if d.verdict == EvidenceStatus.PASS and d.num_poles >= 2:
                            pass_cnt += 1
                        pole_counts.append(int(d.num_poles))
                        if d.corner_detected:
                            corner_cnt += 1
                    elif scenario in ("ramp_down", "ramp_up", "stairs_up", "stairs_down"):
                        d = rs_det.detect(fr_noisy, imu)
                        exp_type = ObstacleType.RAMP if "ramp" in scenario else ObstacleType.STAIRS
                        exp_desc = "down" in scenario
                        if d.verdict == EvidenceStatus.PASS:
                            if d.detected_type == exp_type and bool(d.is_descending) == exp_desc:
                                pass_cnt += 1
                            else:
                                wrong_type_cnt += 1
                            rs_ratios.append(float(d.holdout_error_ratio))
                    elif scenario == "stairs_to_gap":
                        d = ext_det.detect(ObstacleType.PLATFORM_GAP, fr_noisy, imu)
                        if d.verdict == EvidenceStatus.PASS:
                            pass_cnt += 1
                            gap_rays.append(int(d.positive_ray_count))

                results.append({
                    "scenario": scenario,
                    "trial": trial_id,
                    "variant": variant,
                    "matched_nan_p": round(matched_nan_p, 4),
                    "n_frames": n_eval,
                    "pass_rate": round(pass_cnt / max(1, n_eval), 4),
                    "wrong_type_rate": round(wrong_type_cnt / max(1, n_eval), 4),
                    "stale_rate": round(stale_cnt / max(1, n_eval), 4),
                    "mean_poles": round(float(np.mean(pole_counts)), 2) if pole_counts else None,
                    "corner_rate": round(corner_cnt / max(1, n_eval), 4) if pole_counts else None,
                    "bridge_w_err_p95": round(float(np.percentile(bridge_w_errs, 95)), 4) if bridge_w_errs else None,
                    "rs_ratio_mean": round(float(np.mean(rs_ratios)), 3) if rs_ratios else None,
                    "gap_rays_mean": round(float(np.mean(gap_rays)), 2) if gap_rays else None,
                })
    finally:
        bridge_det.close()
        pole_det.close()
        rs_det.close()
        ext_det.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return results


# =============================================================================
# 7. Synchronized HD H.264 Side-by-Side Comparison Video Renderer
# =============================================================================

_CAUSE_PALETTE_BGR = np.array(
    [
        [38, 44, 52],    # 0: VALID_CLEAN (dark slate)
        [20, 18, 24],    # 1: ORIG_INVALID (near black)
        [235, 200, 40],  # 2: LEFT_FOV_INVALID (cyan)
        [215, 50, 235],  # 3: STEREO_OCCLUSION (magenta)
        [35, 145, 255],  # 4: CONNECTED_HOLE (orange)
        [45, 240, 255],  # 5: FLYING_PIXEL (bright yellow)
        [40, 40, 230],   # 6: RANGE_OR_QUANT_INVALID (red)
    ],
    dtype=np.uint8,
)


def _colorize_depth_bgr(frame: DepthFrame | None, w: int = 320, h: int = 180) -> np.ndarray:
    if frame is None:
        return np.full((h, w, 3), 24, dtype=np.uint8)
    span = max(1e-6, frame.max_depth_m - frame.min_depth_m)
    norm = (frame.depth_m - frame.min_depth_m) / span
    u8 = np.clip(np.nan_to_num(norm, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(255 - u8, cv2.COLORMAP_TURBO)
    bgr[~frame.valid_mask] = (36, 20, 44)
    return cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)


def _colorize_cause_bgr(cause_mask: np.ndarray | None, w: int = 320, h: int = 180) -> np.ndarray:
    if cause_mask is None:
        return np.full((h, w, 3), 24, dtype=np.uint8)
    idx = np.clip(cause_mask, 0, len(_CAUSE_PALETTE_BGR) - 1)
    bgr = _CAUSE_PALETTE_BGR[idx]
    return cv2.resize(bgr, (w, h), interpolation=cv2.INTER_NEAREST)


def _render_3p_bgr(runner: MuJoCoSim2SimRunner, renderer: mujoco.Renderer, robot_pos: np.ndarray, yaw: float) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.array([robot_pos[0], robot_pos[1], max(0.20, robot_pos[2])], dtype=np.float64)
    cam.distance = 2.9
    cam.elevation = -28.0
    cam.azimuth = math.degrees(yaw) - 155.0
    renderer.update_scene(runner.data, camera=cam)
    rgb = renderer.render()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _record_single_episode_frames(scenario: str, profile: str, trial_id: int, max_video_frames: int = 360) -> dict:
    """运行单回合闭环并采样 3D 第三人称图 + 理想/退化深度 + 原因图 + HUD 文本。"""
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    scene_name = _scene_for_scenario(scenario)
    runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene=scene_name, camera_cfg=cam_cfg, enable_camera=True)
    r3p = mujoco.Renderer(runner.model, height=320, width=560)
    sid = SCENARIO_IDS[scenario]
    entry = sample_paired_spawn(scenario, trial_id)
    ncfg = build_noise_config(profile, scenario_id=sid, trial_id=trial_id)
    sink = D435iDebugSink(maxlen=4)
    adapter = make_sensor_adapter(runner, ncfg, debug_sink=sink, include_rgb_for_vis=False)
    truth = TruthLogger(purpose="evaluation_only")
    odom = CppLegOdomEstimator()

    frames_out = []
    last_clean_vis = np.full((180, 320, 3), 24, dtype=np.uint8)
    last_noisy_vis = np.full((180, 320, 3), 24, dtype=np.uint8)
    last_cause_vis = np.full((180, 320, 3), 24, dtype=np.uint8)
    last_diag_str = "clean"

    try:
        if scenario == "stage7_relay":
            mgr = Relay(entry["route"], mode="search")
            sx, sy, syaw = entry["spawn"]
            adapter.reset(spawn_pos=(sx, sy, 0.306), spawn_quat_wxyz=_yaw_quat(syaw))
            max_steps = 4500
            stride = 10
        else:
            sx, sy, sz, syaw = entry["spawn"]
            if scenario == "narrow_bridge":
                mgr = CppMissionManager([MissionStageSpec(ObstacleType.NARROW_BRIDGE, 3.00, 0.40, timeout_s=35.0)])
                max_steps, stride = 1150, 4
            elif scenario == "l_piles_slalom":
                mgr = CppMissionManager([MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=45.0)])
                max_steps, stride = 1950, 6
            elif scenario == "stairs_to_gap":
                mgr = CppMissionManager.from_course_yaml(COURSE_YAML)
                max_steps, stride = 1800, 5
            elif scenario == "ramp_down":
                mgr = CppMissionManager([MissionStageSpec(
                    ObstacleType.RAMP, 1.00, 0.80, expect_descending=True, timeout_s=25.0,
                    transition_hint=TransitionHint(max_safe_advance_m=0.15),
                )])
                max_steps, stride = 750, 3
            else:
                raise ValueError(scenario)
            adapter.reset(spawn_pos=(sx, sy, sz), spawn_quat_wxyz=_yaw_quat(syaw))

        cmd = VelocityCmd()
        fell = False
        final_status = "TIMEOUT"
        pole_replay = PoleContactReplay(runner, procedural=False) if scenario == "l_piles_slalom" else None

        for k in range(max_steps):
            pkt = adapter.step(VelocityCmd() if k < 20 else cmd)
            if pole_replay is not None:
                pole_replay.record(runner)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(runner)
            fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))

            if sink.latest is not None:
                last_clean_vis = _colorize_depth_bgr(sink.latest.clean_frame, 300, 170)
                last_noisy_vis = _colorize_depth_bgr(sink.latest.noisy_frame, 300, 170)
                if sink.latest.diagnostics is not None:
                    dg = sink.latest.diagnostics
                    last_cause_vis = _colorize_cause_bgr(dg.cause_mask, 300, 170)
                    last_diag_str = (
                        f"val={dg.valid_ratio_out*100:.0f}% occ={dg.loss_occlusion_frac*100:.1f}% "
                        f"hole={dg.loss_connected_hole_frac*100:.1f}% fly={dg.flying_hits}"
                    )
            elif pkt.depth_frame is not None:
                last_clean_vis = _colorize_depth_bgr(pkt.depth_frame, 300, 170)
                last_noisy_vis = last_clean_vis

            if k < 20:
                continue
            out = mgr.step(pkt, ost)
            cmd = out.cmd
            st_txt = out.mission_state.name
            if scenario == "stage7_relay":
                rep = mgr.report()
                hud_extra = f"phase={rep['phase']} posts={rep['seen']} L={rep['matches']} blk={int(rep['blocked'])}"
            else:
                hud_extra = f"lock={int(out.active_target_locked)} stg={out.completed_stages} hold={out.hold_reason.name}"

            done = False
            if scenario == "stairs_to_gap":
                if out.mission_state in (MissionState.CAPABILITY_HOLD, MissionState.SAFETY_HOLD, MissionState.FAILED, MissionState.MISSION_COMPLETE):
                    req = mgr.get_action_request()
                    ok = (out.mission_state == MissionState.CAPABILITY_HOLD and not fell and req.trigger_ready and out.completed_stages == 1)
                    final_status = "PASS" if ok else f"FAIL({out.mission_state.name})"
                    done = True
            else:
                if out.mission_state == MissionState.MISSION_COMPLETE:
                    if pole_replay is not None:
                        c_sc = pole_replay.score(runner)
                        final_status = "PASS" if (not fell and not c_sc["contact_steps"] and c_sc["projection_clear"]) else (
                            "FAIL(POLE_CONTACT)" if c_sc["contact_steps"] else "FAIL(PROJ_OVERLAP)"
                        )
                    else:
                        final_status = "PASS" if not fell else "FAIL(FELL)"
                    done = True
                elif out.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    if scenario == "stage7_relay":
                        rep_f = mgr.report()
                        final_status = f"FAIL({rep_f.get('reason') or out.hold_reason.name})"
                    else:
                        final_status = f"FAIL({out.hold_reason.name})"
                    done = True

            if (k % stride == 0 or done) and len(frames_out) < max_video_frames:
                v3p = _render_3p_bgr(runner, r3p, rec.pos_world_m, float(rec.rpy_rad[2]))
                frames_out.append({
                    "t": float(pkt.sim_time_s),
                    "view3p": v3p,
                    "clean_d": last_clean_vis.copy(),
                    "noisy_d": last_noisy_vis.copy(),
                    "cause": last_cause_vis.copy(),
                    "hud1": f"{profile} | t={pkt.sim_time_s:.2f}s | {st_txt}",
                    "hud2": f"{hud_extra} | pos=({rec.pos_world_m[0]:.2f},{rec.pos_world_m[1]:.2f}) | fell={int(fell)}",
                    "diag": last_diag_str,
                })
            if done:
                break

        mgr.close()
        return {"profile": profile, "status": final_status, "fell": fell, "frames": frames_out}
    finally:
        r3p.close()
        odom.close()
        adapter.close()
        runner.close()


def render_comparison_video(scenario: str, trial_id: int, noisy_profile: str = "d435i_harsh") -> Path:
    VIDEO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep_ideal = _record_single_episode_frames(scenario, "ideal", trial_id)
    ep_noisy = _record_single_episode_frames(scenario, noisy_profile, trial_id)

    tag = f"ideal_{ep_ideal['status'].split('(')[0]}_vs_{noisy_profile}_{ep_noisy['status'].split('(')[0]}"
    commit = _git_short_commit()
    out_mp4 = VIDEO_OUT_DIR / f"20261230_{commit}_d435i_noise_{scenario}_{tag}.mp4"

    n_f = max(len(ep_ideal["frames"]), len(ep_noisy["frames"]))
    W, H = 1280, 720
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen(
        [
            ffmpeg, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", "12",
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        for i in range(n_f):
            fi = ep_ideal["frames"][min(i, len(ep_ideal["frames"]) - 1)]
            fn = ep_noisy["frames"][min(i, len(ep_noisy["frames"]) - 1)]

            canvas = np.full((H, W, 3), (20, 22, 26), dtype=np.uint8)
            # Top banner
            cv2.putText(
                canvas,
                f"D435i Physical Depth Noise Stress | Scenario: {scenario} (trial={trial_id}, zero algo change)",
                (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 248), 2, cv2.LINE_AA,
            )
            # Top-Left: Ideal 3D (560x320)
            canvas[44:364, 40:600] = fi["view3p"]
            cv2.rectangle(canvas, (40, 44), (600, 364), (70, 210, 110), 2)
            cv2.putText(canvas, f"IDEAL [{ep_ideal['status']}]  {fi['hud1']}", (44, 388), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 245, 145), 1, cv2.LINE_AA)
            cv2.putText(canvas, fi["hud2"], (44, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 215, 225), 1, cv2.LINE_AA)

            # Top-Right: Noisy 3D (560x320)
            canvas[44:364, 680:1240] = fn["view3p"]
            col_n = (70, 210, 110) if ep_noisy["status"] == "PASS" else (70, 80, 245)
            cv2.rectangle(canvas, (680, 44), (1240, 364), col_n, 2)
            cv2.putText(canvas, f"{noisy_profile.upper()} [{ep_noisy['status']}]  {fn['hud1']}", (684, 388), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, fn["hud2"], (684, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 215, 225), 1, cv2.LINE_AA)

            # Bottom row: 3 depth/cause panels (each 300x170) + Legend box
            canvas[460:630, 40:340] = fn["clean_d"]
            cv2.putText(canvas, "Same-Exposure Ideal Depth (0.28-3.5m)", (42, 452), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1, cv2.LINE_AA)

            canvas[460:630, 370:670] = fn["noisy_d"]
            cv2.putText(canvas, f"Degraded Depth ({noisy_profile})", (372, 452), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 200, 255), 1, cv2.LINE_AA)

            canvas[460:630, 700:1000] = fn["cause"]
            cv2.putText(canvas, "Degradation Cause Mask (Bypass)", (702, 452), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 110), 1, cv2.LINE_AA)
            cv2.putText(canvas, fn["diag"], (702, 654), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

            # Color legend on bottom-right
            legend = [
                ("Left FOV (B)", _CAUSE_PALETTE_BGR[2].tolist()),
                ("Occlusion (B)", _CAUSE_PALETTE_BGR[3].tolist()),
                ("Conn. Hole (C)", _CAUSE_PALETTE_BGR[4].tolist()),
                ("Flying Px (D)", _CAUSE_PALETTE_BGR[5].tolist()),
                ("Range/Q Inv", _CAUSE_PALETTE_BGR[6].tolist()),
                ("Orig Invalid", _CAUSE_PALETTE_BGR[1].tolist()),
            ]
            cv2.putText(canvas, "Cause Legend", (1024, 456), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 245), 1, cv2.LINE_AA)
            for li, (lname, bgr) in enumerate(legend):
                ly = 474 + li * 26
                cv2.rectangle(canvas, (1024, ly), (1044, ly + 16), tuple(int(c) for c in bgr), -1)
                cv2.putText(canvas, lname, (1052, ly + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 225, 235), 1, cv2.LINE_AA)

            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
    finally:
        if proc.poll() is None:
            proc.kill()
    print(f"[VIDEO] Saved {out_mp4} (ideal={ep_ideal['status']}, {noisy_profile}={ep_noisy['status']})", flush=True)
    return out_mp4


# =============================================================================
# 8. CLI Entrypoint (Chunkable for Short Lock Holding!)
# =============================================================================

def main() -> int:
    _register_custom_terrains()
    cv2.setNumThreads(1)

    parser = argparse.ArgumentParser(description="D435i Physical Depth Noise Stress Test & Ablation Runner")
    parser.add_argument("--mode", choices=["closed_loop", "negatives", "ablation_replay", "ablation_closed_loop", "video"], required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--scenario", type=str, default="narrow_bridge")
    parser.add_argument("--profiles", nargs="+", default=["ideal", "d435i_nominal", "d435i_harsh"])
    parser.add_argument("--trial-start", type=int, default=0)
    parser.add_argument("--trial-count", type=int, default=10)
    parser.add_argument("--record-ideal-replay", action="store_true", help="Save ideal trajectory NPZ for fixed-trajectory ablation")
    parser.add_argument("--noisy-profile", type=str, default="d435i_harsh")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = args.out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = args.out_dir / "trajectories"

    if args.mode in ("closed_loop", "ablation_closed_loop"):
        out_file = res_dir / ("closed_loop.jsonl" if args.mode == "closed_loop" else "ablation_closed_loop.jsonl")
        # Load already-completed keys to allow clean resumable chunking
        done_keys = set()
        if out_file.exists():
            for line in out_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                done_keys.add((row["scenario"], row["profile"], int(row["trial"])))

        cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
        scene_name = _scene_for_scenario(args.scenario)
        runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene=scene_name, camera_cfg=cam_cfg, enable_camera=True)
        try:
            with out_file.open("a", encoding="utf-8") as fh:
                for tid in range(args.trial_start, args.trial_start + args.trial_count):
                    for prof in args.profiles:
                        key = (args.scenario, prof, tid)
                        if key in done_keys and not (args.record_ideal_replay and prof == "ideal"):
                            continue
                        rec_path = (
                            traj_dir / f"{args.scenario}_t{tid:02d}.npz"
                            if (args.record_ideal_replay and prof == "ideal")
                            else None
                        )
                        row = run_closed_loop_trial(runner, args.scenario, prof, tid, record_replay_path=rec_path)
                        if key not in done_keys:
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fh.flush()
                            done_keys.add(key)
                        print(
                            f"[{args.mode}] {args.scenario:15s} | {prof:22s} | t={tid:02d} | "
                            f"pass={int(row['passed'])} lock={int(row['locked'])} fell={int(row['fell'])} "
                            f"({row.get('attribution', row.get('rejection', ''))}) [{row['wall_s']:.1f}s]",
                            flush=True,
                        )
        finally:
            runner.close()
        return 0

    if args.mode == "negatives":
        rows = run_negatives_suite(res_dir / "negatives.jsonl", n_trials=args.trial_count)
        fp_total = sum(1 for r in rows if r["false_pass"])
        print(f"[negatives] Completed {len(rows)} trials, total false_pass={fp_total}", flush=True)
        return 0

    if args.mode == "ablation_replay":
        rows = run_replay_ablation(traj_dir, res_dir / "ablation_replay.jsonl")
        print(f"[ablation_replay] Completed {len(rows)} factor evaluations across {len(list(traj_dir.glob('*.npz')))} trajectories", flush=True)
        return 0

    if args.mode == "video":
        render_comparison_video(args.scenario, args.trial_start, noisy_profile=args.noisy_profile)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
