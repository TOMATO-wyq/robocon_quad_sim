#!/usr/bin/env python3
"""
ROBOCON 四足视觉导航 · 阶段 6 全赛道多障碍硬验收、扰动压测与可视化总览一键脚本。

严格白名单 & 零硬编码 PASS（任一硬门槛未达标返回退出码 1；--skip-ros2 诚实标 SKIPPED 绝不伪造 PASS）：
1. 全场地 10 类障碍 TP 巡检 + 4 组经典交叉混淆负例 0 误锁 -> `stage6_all_obstacles_tp.png`；
2. 核心可通行障碍单关 100 次随机位姿独立压测（纯白名单、零真值、失败全计入不剔除）：
   - `narrow_bridge` (100x, 目标 >= 95/100)
   - `l_piles_slalom` (100x, 过 A/C/B 必达圆、零碰桩跌倒, 目标 >= 95/100)
   - `ramp` (100x Robocon2027 真实下坡方向: platform_09 -> 20° 下斜坡 ramp_10, 目标 >= 95/100)
   - `stairs` (100x, 真实通过率与失败归因)
   - `rough_pit` (100x, 含 Robocon2027 0.15m 围壁 L 坑, 真实通过率与失败归因)
3. 从五类可行走地形中无放回抽取三关，随机串跑 100 次，目标 >= 90/100、零漏关、零错序、零跌倒；
   另按 course.yaml 从楼梯起跑验证断口前的停车和动作请求。
4. 分层鲁棒性扰动压测（`PerturbedSensorAdapter` 外部注入 + `MjModel` 摩擦 μ∈[0.45, 1.05]）：
   - 80 ms 视觉延迟（保留曝光戳验 T_OB(t_capture) 插值）
   - 连续突发丢帧
   - 边缘膨胀 + 块状深度空洞（NaN）
   - IMU 陀螺/加计偏置 + 1 拍指令延迟
   - 低摩擦 μ=0.45 与高摩擦 μ=1.05
5. 真值隔离逐字节校验 + C++17 核心共享预处理/多障碍单步耗时基准 + ROS 2 阶段 6 节点回归检查；
6. 产出：`stage6_all_obstacles_tp.png`、`stage6_mission_overview.png`、`stage6_course_run.mp4`、`stage6_metrics.json`。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mujoco
import numpy as np

from quad_nav import (
    ActionGateLabel,
    CppLegOdomEstimator,
    CppMissionManager,
    DepthFrame,
    MissionFailureAttribution,
    MissionStageSpec,
    MissionState,
    ObstacleType,
    ProprioPacket,
    TransitionHint,
    VelocityCmd,
)
from quad_nav.adapters import PerturbationConfig, PerturbedSensorAdapter, SimSensorAdapter
from quad_nav.eval.mission_metrics import (
    PoleContactReplay,
    arena_exit_reached,
    arena_feet,
    course_exit_checks,
    foot_snapshot,
)
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import register_terrain_extension
from quad_sim.vision import CameraConfig
from scripts.inspect_robocon_obstacles import OBSTACLE_TP_SPECS, inspect_all_obstacles

POLICY_ONNX = Path(
    os.environ.get("QUAD_NAV_POLICY_ONNX", str(REPO_ROOT / "inputs" / "policy.onnx"))
).expanduser().resolve()
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
OUT_DIR = REPO_ROOT / "reports" / "stage6_preview"

OPTIONAL_CROSSINGS = {"tire_array", "limit_frame", "stepping_stones"}

ATTRIBUTION_KEYS = [
    "none",
    "vision_fail",
    "odom_drift",
    "tracker_sat",
    "gait_capability_gap",
    "gait_fail",
    "timeout",
    "exit_mismatch",
    "order_error",
    "pole_contact",
    "trial_limit",
    "slalom_sequence",
    "unclassified",
]


def valid_passages(replay):
    p = replay["passages"]
    return p["ordered"] and p["alternating"] and p["legacy_350mm"]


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


# =============================================================================
# 1. Single-stage 100x randomized closed-loop workers (Robocon2027.xml, zero GT!)
# =============================================================================

def _probe_capability_stops() -> dict:
    """Run the real approach with no external action executor or fabricated completion."""
    targets = {
        "high_wall": (0.08, 0.80, ActionGateLabel.ACTION_JUMP),
        "limit_frame": (0.88, 0.88, ActionGateLabel.ACTION_CROUCH),
        "platform_gap": (0.36, 0.80, ActionGateLabel.ACTION_JUMP),
        "stepping_stones": (1.50, 0.80, ActionGateLabel.ACTION_FOOTHOLD),
        "tire_array": (2.20, 1.10, ActionGateLabel.ACTION_FOOTHOLD),
    }
    runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="robocon2027",
                                camera_cfg=CameraConfig.from_yaml(CAMERA_YAML), enable_camera=True)
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    results = {}
    try:
        for name in [*targets, "stairs_to_gap"]:
            route = name == "stairs_to_gap"
            key = "platform_gap" if route else name
            setup = next(s for s in OBSTACLE_TP_SPECS if s["name"] == key)
            length, width, gate = targets[key]
            spec = MissionStageSpec(setup["ext_type"], length, width, capability_enabled=False,
                                    transition_hint=TransitionHint(max_safe_advance_m=0.15))
            mgr = (CppMissionManager.from_course_yaml(REPO_ROOT / "configs/course.yaml")
                   if route else CppMissionManager([spec]))
            odom = CppLegOdomEstimator()
            truth = TruthLogger(purpose="evaluation_only")
            try:
                spawn = (-3.45, -2.00, 0.306) if route else setup["spawn"]
                adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=_yaw_quat(setup["yaw"]))
                cmd = VelocityCmd()
                history = []
                fell = False
                for k in range(1800 if route else 800):
                    pkt = adapter.step(cmd)
                    ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                    rec = truth.record_from_runner(runner)
                    fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
                    if k < 20:
                        continue
                    out = mgr.step(pkt, ost)
                    cmd = out.cmd
                    if not history or history[-1] != out.mission_state.name:
                        history.append(out.mission_state.name)
                    if out.mission_state in (MissionState.CAPABILITY_HOLD, MissionState.SAFETY_HOLD,
                                             MissionState.FAILED, MissionState.MISSION_COMPLETE):
                        break
                request = mgr.get_action_request()
                stopped = cmd == VelocityCmd()
                ready = (out.mission_state == MissionState.CAPABILITY_HOLD and stopped and not fell
                         and "PRE_STAGE_ALIGN" in history and request.valid and request.trigger_ready
                         and request.action_gate == gate and request.obstacle_type == setup["ext_type"]
                         and out.completed_stages == int(route))
                results[name] = dict(states=history, steps=k+1, fell=fell, stopped=stopped,
                                     completed_stages=out.completed_stages, action=request.action_gate.name,
                                     trigger_ready=request.trigger_ready, aligned_stop=ready,
                                     optional_crossing=key in OPTIONAL_CROSSINGS,
                                     crossed=out.completed_stages > int(route),
                                     mission_completed=out.mission_completed,
                                     final_position=rec.pos_world_m.tolist(),
                                     attribution=_attribute_failure(out, fell, k+1 == (1800 if route else 800)))
                print(f"  {name}: {results[name]}", flush=True)
            finally:
                odom.close()
                mgr.close()
    finally:
        adapter.close()
        runner.close()
    return results


def _run_single_stage_chunk(args_tuple: tuple) -> list[dict]:
    obstacle_key, trial_indices, base_seed = args_tuple
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["OMP_NUM_THREADS"] = "1"
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    truth = TruthLogger(purpose="evaluation_only")

    results: list[dict] = []
    try:
        for tid in trial_indices:
            truth.clear()
            rng = np.random.default_rng(base_seed + tid * 97 + int(ObstacleType.from_name(obstacle_key)) * 10000)
            odom = CppLegOdomEstimator()
            if obstacle_key == "narrow_bridge":
                # Clean flat runway on EAST side of platform_04 (x in [-0.50, +1.16], clear of L-pit & high_wall!)
                dx = float(rng.uniform(-0.14, 0.18))
                dy = float(rng.uniform(-0.12, 0.12))
                dyaw = math.radians(float(rng.uniform(-9.0, 9.0)))
                spawn = (0.55 + dx, 2.00 + dy, 0.306)
                yaw0 = math.pi + dyaw
                spec = MissionStageSpec(ObstacleType.NARROW_BRIDGE, 3.00, 0.40, timeout_s=35.0)
                max_steps = 1150
                pole_centers = None
                req_circles = None
            elif obstacle_key == "l_piles_slalom":
                dx = float(rng.uniform(-0.22, 0.18))
                dy = float(rng.uniform(-0.18, 0.18))
                dyaw = math.radians(float(rng.uniform(-10.0, 10.0)))
                spawn = (2.15 + dx, -2.00 + dy, 0.306)
                yaw0 = 0.0 + dyaw
                spec = MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=45.0)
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
            elif obstacle_key == "ramp":
                # Owner-confirmed Robocon2027 real direction: 20 deg DESCENDING ramp_10 from platform_09!
                # Cliff-safe max_safe_advance_m=0.15m on the 0.80x0.80m high platform.
                dx = float(rng.uniform(-0.14, 0.14))
                dy = float(rng.uniform(-0.10, 0.10))
                dyaw = math.radians(float(rng.uniform(-9.0, 9.0)))
                spawn = (-6.20 + dx, -1.96 + dy, 0.666)
                yaw0 = 0.5 * math.pi + dyaw
                spec = MissionStageSpec(
                    ObstacleType.RAMP, 1.00, 0.80, expect_descending=True, timeout_s=25.0,
                    transition_hint=TransitionHint(max_safe_advance_m=0.15),
                )
                max_steps = 750
                pole_centers = None
                req_circles = None
            elif obstacle_key == "stairs":
                # Clean flat runway between tire_array (ends x=-3.045) and stairs_07_00 (starts x=-4.00)
                dx = float(rng.uniform(-0.10, 0.10))
                dy = float(rng.uniform(-0.12, 0.12))
                dyaw = math.radians(float(rng.uniform(-8.0, 8.0)))
                spawn = (-3.45 + dx, -2.00 + dy, 0.306)
                yaw0 = math.pi + dyaw
                spec = MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=False, timeout_s=28.0)
                max_steps = 800
                pole_centers = None
                req_circles = None
            elif obstacle_key == "rough_pit":
                # Clean flat runway between platform_04 (ends x=-3.50, y in [1.80, 2.20], z=0.10)
                # and pit_wall_right_top (starts x=-4.70): center -4.02 gives [-4.20, -3.80],
                # preserving the exact 0.40 m X / +-0.16 m Y / +-8 deg yaw spreads with zero
                # t=0 rear-foot interpenetration into platform_04 (X_rear <= -3.55 < -3.50).
                dx = float(rng.uniform(-0.18, 0.22))
                dy = float(rng.uniform(-0.16, 0.16))
                dyaw = math.radians(float(rng.uniform(-8.0, 8.0)))
                spawn = (-4.02 + dx, 1.95 + dy, 0.306)
                yaw0 = math.pi + dyaw
                spec = MissionStageSpec(
                    ObstacleType.ROUGH_PIT, 1.48, 0.95, arm2_length_m=1.48, l_turn_deg=90.0, timeout_s=35.0
                )
                max_steps = 1250
                pole_centers = None
                req_circles = None
            else:
                raise ValueError(obstacle_key)

            mgr = CppMissionManager([spec])
            adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=_yaw_quat(yaw0))
            cmd = VelocityCmd(0.0, 0.0, 0.0)
            fell = False
            completed = False
            mout = None
            replay = PoleContactReplay(runner, procedural=False) if pole_centers is not None else None
            min_pole_dist = 9.9
            min_circle_dist = {"A": 9.9, "C": 9.9, "B": 9.9}

            for k in range(max_steps):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 20 else cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                rec = truth.record_from_runner(runner)
                fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
                if replay is not None:
                    replay.record(runner)
                    d_p = float(np.min(np.linalg.norm(pole_centers - rec.pos_world_m[:2], axis=1)))
                    min_pole_dist = min(min_pole_dist, d_p)
                if req_circles is not None:
                    for ck, cp in req_circles.items():
                        d_c = float(np.linalg.norm(rec.pos_world_m[:2] - cp))
                        min_circle_dist[ck] = min(min_circle_dist[ck], d_c)
                if k < 20:
                    continue
                mout = mgr.step(pkt, ost)
                cmd = mout.cmd
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    completed = True
                    break
                if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    break

            exit_reached = arena_exit_reached(obstacle_key, rec.pos_world_m)
            feet = arena_feet(runner, obstacle_key)
            post_hold_obs_ticks = 0
            post_hold_fell = False
            if mout is not None and mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                # Post-HOLD 10.0 s (500 x 50 Hz) physical stability audit: zero-velocity command alone
                # does not prove stability; any fall after HOLD MUST be counted in falls!
                zero_cmd = VelocityCmd(0.0, 0.0, 0.0)
                for _ph in range(500):
                    pkt = adapter.step(zero_cmd)
                    ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                    rec = truth.record_from_runner(runner)
                    if replay is not None:
                        replay.record(runner)
                    if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                        post_hold_fell = True
                        fell = True
                    post_hold_obs_ticks += 1
                    _m_post = mgr.step(pkt, ost)
                    assert _m_post.cmd == zero_cmd, f"Non-zero cmd during post-HOLD audit: {_m_post.cmd}"
            passed = bool(completed and not fell and exit_reached and feet["cleared"] and feet["in_bounds"])
            contacts = replay.score(runner) if replay is not None else None
            if obstacle_key == "l_piles_slalom" and passed:
                # Verify all 3 required circles A/C/B were genuinely visited within reasonable body overlap (<= 0.35 m)
                circles_ok = all(d <= 0.35 for d in min_circle_dist.values())
                passed = bool(passed and circles_ok)
            attr = "none" if passed else _attribute_failure(mout, fell, k + 1 == max_steps and not completed)
            if completed and not fell and not passed:
                attr = "exit_mismatch"
            if passed and contacts and not valid_passages(contacts):
                passed, attr = False, "slalom_sequence"
            if contacts and contacts["contact_steps"]:
                passed = False
                if not fell:
                    attr = "pole_contact"
            lg = mgr.get_stage_logs()[0]
            results.append(
                {
                    "trial": int(tid),
                    "passed": passed,
                    "fell": fell,
                    "post_hold_observe_ticks": post_hold_obs_ticks,
                    "post_hold_fell": post_hold_fell,
                    "completed": completed,
                    "exit_reached": exit_reached,
                    "foot_check": feet,
                    "final_position": rec.pos_world_m.tolist(),
                    "spawn": [*spawn, yaw0],
                    "state": mout.mission_state.name,
                    "hold_reason": mout.hold_reason.name,
                    "attribution": attr,
                    "steps": int(k + 1),
                    "lock_dist_m": round(float(lg.first_lock_dist_m), 3),
                    "pole_replay": contacts,
                    "min_pole_dist_m": round(min_pole_dist, 3) if pole_centers is not None else None,
                    "circle_dists_m": {ck: round(v, 3) for ck, v in min_circle_dist.items()} if req_circles else None,
                }
            )
            mgr.close()
            odom.close()
    finally:
        adapter.close()
        runner.close()
    return results


# =============================================================================
# 2. Procedural Multi-Stage Course Generator (Arbitrary Permutation Order!)
# =============================================================================

def _make_course_builder(perm_specs: list[dict], seed: int):
    """Build a watertight multi-stage MuJoCo corridor matching an arbitrary random stage permutation."""
    def _builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        rng = np.random.default_rng(seed)
        ox, oy, oz = origin
        cx, cy, cz, cyaw = ox + 0.0, oy + 0.0, oz + 0.0, 0.0
        gidx = 0

        def _rot(lx: float, ly: float) -> tuple[float, float]:
            c, s = math.cos(cyaw), math.sin(cyaw)
            return cx + c * lx - s * ly, cy + s * lx + c * ly

        def _quat_z_then_y(yaw: float, pitch: float) -> str:
            """Exact quaternion for Rz(yaw) @ Ry(pitch) so pitch is ALWAYS along the travel heading!"""
            cy2, sy2 = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
            cp2, sp2 = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
            qw = cy2 * cp2
            qx = -sy2 * sp2
            qy = cy2 * sp2
            qz = sy2 * cp2
            return f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}"

        def _add_box(lx: float, ly: float, lz: float, sx: float, sy: float, sz: float, rgba: str, yaw_rel: float = 0.0, pitch_rel: float = 0.0):
            nonlocal gidx
            wx, wy = _rot(lx, ly)
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"c6_b_{gidx}",
                    "type": "box",
                    "pos": f"{wx:.4f} {wy:.4f} {cz + lz:.4f}",
                    "size": f"{sx:.4f} {sy:.4f} {sz:.4f}",
                    "quat": _quat_z_then_y(cyaw + yaw_rel, pitch_rel),
                    "rgba": rgba,
                    "friction": "0.8 0.1 0.1",
                },
            )
            gidx += 1

        def _add_cyl(lx: float, ly: float, lz: float, r: float, hh: float, rgba: str):
            nonlocal gidx
            wx, wy = _rot(lx, ly)
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"c6_c_{gidx}",
                    "type": "cylinder",
                    "pos": f"{wx:.4f} {wy:.4f} {cz + lz:.4f}",
                    "size": f"{r:.4f} {hh:.4f}",
                    "rgba": rgba,
                    "friction": "0.8 0.1 0.1",
                },
            )
            gidx += 1

        for sidx, sp in enumerate(perm_specs):
            otype = sp["type"]
            gap = float(sp["gap_m"])
            lat = float(sp["lat_m"])
            dyaw = float(sp["yaw_rad"])

            if otype == "narrow_bridge":
                L = float(sp["length_m"])
                end_x = gap + L * math.cos(dyaw) + 0.55
                is_last = (sidx == len(perm_specs) - 1)
                terrace_len = end_x + (1.40 if is_last else 0.05)
                if cz > 1e-3:
                    # Terrace deck ends cleanly at end_x for intermediate stages, +1.4m landing zone on final stage
                    _add_box(0.5 * terrace_len, lat, -0.5 * cz, 0.5 * terrace_len + 0.05, 1.4, 0.5 * cz, "0.82 0.82 0.80 1")
                _add_box(gap + 0.5 * L, lat, 0.05, 0.5 * L, 0.20, 0.05, "0.20 0.55 0.24 1", yaw_rel=dyaw)
                nx, ny = _rot(end_x, lat + L * math.sin(dyaw))
                cx, cy, cyaw = nx, ny, cyaw + dyaw

            elif otype == "ramp":
                L_h = 0.989
                H = 0.36
                ang = math.atan2(H, L_h)
                L_diag = math.hypot(L_h, H)
                if bool(sp.get("descending", False)) and cz >= H - 0.02:
                    # 20 deg DESCENDING ramp (cz -> cz - H, matching real Robocon2027 ramp_10!)
                    # Support apron fills [cx - 0.10, cx + gap] seamlessly up to ramp top edge at gap
                    _add_box(0.5 * gap - 0.05, lat, -0.5 * cz, 0.5 * gap + 0.05, 0.55, 0.5 * cz, "0.24 0.58 0.28 1", yaw_rel=dyaw)
                    _add_box(gap + 0.5 * L_h, lat, -0.5 * H - 0.015, 0.5 * L_diag, 0.40, 0.015, "0.22 0.54 0.24 1", yaw_rel=dyaw, pitch_rel=+ang)
                    # Lower floor landing pad if still elevated above z=0 (e.g. cz was 0.72 -> 0.36)
                    next_cz = max(0.0, cz - H)
                    if next_cz > 1e-3:
                        _add_box(gap + L_h + 0.40, lat, -H - 0.5 * next_cz, 0.45, 1.0, 0.5 * next_cz, "0.82 0.82 0.80 1")
                    nx, ny = _rot(gap + L_h + 0.70, lat)
                    cx, cy, cz, cyaw = nx, ny, next_cz, cyaw + dyaw
                else:
                    if cz > 1e-3:
                        _add_box(0.5 * (gap + L_h + 0.80), lat, -0.5 * cz, 0.5 * (gap + L_h + 0.80) + 0.05, 1.4, 0.5 * cz, "0.82 0.82 0.80 1")
                    # 20 deg ascending ramp (cz -> cz + H) + landing platform ending cleanly at cx_next
                    _add_box(gap + 0.5 * L_h, lat, 0.5 * H - 0.015, 0.5 * L_diag, 0.40, 0.015, "0.22 0.54 0.24 1", yaw_rel=dyaw, pitch_rel=-ang)
                    _add_box(gap + L_h + 0.45, lat, 0.5 * H, 0.45, 0.44, 0.5 * H, "0.24 0.58 0.28 1", yaw_rel=dyaw)
                    nx, ny = _rot(gap + L_h + 0.80, lat)
                    cx, cy, cz, cyaw = nx, ny, cz + H, cyaw + dyaw

            elif otype == "stairs":
                if cz > 1e-3:
                    _add_box(0.5 * (gap + 0.64 + 0.85), lat, -0.5 * cz, 0.5 * (gap + 0.64 + 0.85) + 0.05, 1.4, 0.5 * cz, "0.82 0.82 0.80 1")
                # 3 steps (rise=0.12m, tread=0.32m, W=0.80m) + landing deck at H=0.36m ending cleanly at cx_next+0.05
                _add_box(gap + 0.16, lat, 0.06, 0.16, 0.40, 0.06, "0.20 0.50 0.22 1", yaw_rel=dyaw)
                _add_box(gap + 0.48, lat, 0.12, 0.16, 0.40, 0.12, "0.22 0.53 0.24 1", yaw_rel=dyaw)
                _add_box(gap + 0.64 + 0.45, lat, 0.18, 0.45, 0.44, 0.18, "0.24 0.58 0.28 1", yaw_rel=dyaw)
                nx, ny = _rot(gap + 0.64 + 0.85, lat)
                cx, cy, cz, cyaw = nx, ny, cz + 0.36, cyaw + dyaw

            elif otype == "rough_pit":
                # Straight rough pit (L=1.40 m, inner W=0.95 m, 0.15 m side walls + 5cm randomized gravel blocks!)
                L = float(sp["length_m"])
                end_x = gap + L + 0.55
                is_last = (sidx == len(perm_specs) - 1)
                terrace_len = end_x + (1.40 if is_last else 0.05)
                if cz > 1e-3:
                    _add_box(0.5 * terrace_len, lat, -0.5 * cz, 0.5 * terrace_len + 0.05, 1.4, 0.5 * cz, "0.82 0.82 0.80 1")
                _add_box(gap + 0.5 * L, lat + 0.49, 0.075, 0.5 * L, 0.0125, 0.075, "0.20 0.50 0.20 1", yaw_rel=dyaw)
                _add_box(gap + 0.5 * L, lat - 0.49, 0.075, 0.5 * L, 0.0125, 0.075, "0.20 0.50 0.20 1", yaw_rel=dyaw)
                nx_tiles = int(L / 0.10)
                ny_tiles = 9
                for ix in range(nx_tiles):
                    for iy in range(ny_tiles):
                        h_top = float(rng.uniform(0.032, 0.072))
                        tx = gap + 0.05 + ix * 0.10
                        ty = lat - 0.40 + iy * 0.10
                        _add_box(tx, ty, 0.5 * h_top, 0.048, 0.048, 0.5 * h_top, "0.58 0.58 0.56 1", yaw_rel=dyaw)
                nx, ny = _rot(end_x, lat)
                cx, cy, cyaw = nx, ny, cyaw + dyaw

            elif otype == "l_piles_slalom":
                # 6 L-piles (d=0.10m, h=0.10m, pitch=0.90m: 4 along +x, 2 along +y from corner P3)
                p0x = gap + 0.45
                if cz > 1e-3:
                    # L-shaped terrace deck covering long arm + short arm (+1.2m landing pad if final stage)
                    is_last = (sidx == len(perm_specs) - 1)
                    arm2_ext = 1.20 if is_last else 0.0
                    _add_box(0.5 * (p0x + 3.40), lat, -0.5 * cz, 0.5 * (p0x + 3.40) + 0.05, 1.15, 0.5 * cz, "0.82 0.82 0.80 1")
                    _add_box(p0x + 2.70, lat + 1.25 + 0.5 * arm2_ext, -0.5 * cz, 0.90, 1.30 + 0.5 * arm2_ext, 0.5 * cz, "0.82 0.82 0.80 1")
                for pi in range(4):
                    _add_cyl(p0x + pi * 0.90, lat, 0.05, 0.05, 0.05, "0.18 0.55 0.20 1")
                for pj in (1, 2):
                    _add_cyl(p0x + 3 * 0.90, lat + pj * 0.90, 0.05, 0.05, 0.05, "0.18 0.55 0.20 1")
                # Exit at Circle B (p0x + 2.70, lat + 2.25) facing +90 deg!
                nx, ny = _rot(p0x + 2.70, lat + 2.55)
                cx, cy, cyaw = nx, ny, cyaw + 0.5 * math.pi

    return _builder


def _build_random_course_plan(rng: np.random.Generator, trial_id: int) -> tuple[list[dict], list[MissionStageSpec]]:
    """Sample an un-tuned random permutation of 3 passable obstacles from the 5 core passable types."""
    # Rotate through diverse 3-stage random permutations covering ALL 5 core passable obstacles!
    pool = ["narrow_bridge", "ramp", "stairs", "rough_pit", "l_piles_slalom"]
    # Pick 3 distinct obstacles in random order (all 60 distinct ordered 3-permutations possible!)
    chosen = rng.choice(pool, size=3, replace=False).tolist()

    perm_specs: list[dict] = []
    stage_specs: list[MissionStageSpec] = []
    cur_elev_z = 0.0
    for idx, otype in enumerate(chosen):
        gap = float(rng.uniform(1.15, 1.45)) if idx == 0 else float(rng.uniform(0.95, 1.30))
        lat = float(rng.uniform(-0.07, 0.07))
        dyaw = math.radians(float(rng.uniform(-3.0, 3.0))) if otype == "narrow_bridge" else 0.0
        if otype == "narrow_bridge":
            L = float(rng.uniform(2.20, 3.00))
            perm_specs.append({"type": otype, "gap_m": gap, "lat_m": lat, "yaw_rad": dyaw, "length_m": L, "span_m": L})
            stage_specs.append(MissionStageSpec(ObstacleType.NARROW_BRIDGE, L, 0.40, timeout_s=35.0))
        elif otype == "ramp":
            desc = (cur_elev_z >= 0.34)
            if desc:
                gap_d = float(rng.uniform(0.50, 0.72))
                perm_specs.append({"type": otype, "gap_m": gap_d, "lat_m": 0.0, "yaw_rad": 0.0, "length_m": 1.00, "span_m": 1.80, "descending": True})
                stage_specs.append(
                    MissionStageSpec(
                        ObstacleType.RAMP, 1.00, 0.80, expect_descending=True, timeout_s=28.0,
                        transition_hint=TransitionHint(max_safe_advance_m=0.15),
                    )
                )
                cur_elev_z = max(0.0, cur_elev_z - 0.36)
            else:
                perm_specs.append({"type": otype, "gap_m": gap, "lat_m": lat, "yaw_rad": 0.0, "length_m": 1.00, "span_m": 2.45, "descending": False})
                stage_specs.append(MissionStageSpec(ObstacleType.RAMP, 1.00, 0.80, expect_descending=False, timeout_s=28.0))
                cur_elev_z += 0.36
        elif otype == "stairs":
            perm_specs.append({"type": otype, "gap_m": gap, "lat_m": lat, "yaw_rad": 0.0, "length_m": 0.64, "span_m": 2.25})
            stage_specs.append(MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, timeout_s=28.0))
            cur_elev_z += 0.36
        elif otype == "rough_pit":
            L = float(rng.uniform(1.30, 1.50))
            perm_specs.append({"type": otype, "gap_m": gap, "lat_m": lat, "yaw_rad": 0.0, "length_m": L, "span_m": L})
            stage_specs.append(MissionStageSpec(ObstacleType.ROUGH_PIT, L, 0.95, arm2_length_m=0.0, l_turn_deg=0.0, timeout_s=32.0))
        elif otype == "l_piles_slalom":
            perm_specs.append({"type": otype, "gap_m": gap, "lat_m": lat, "yaw_rad": 0.0, "length_m": 2.70, "span_m": 4.20})
            stage_specs.append(MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=48.0))
    return perm_specs, stage_specs


def _run_random_course_worker(args_tuple: tuple) -> list[dict]:
    trial_ids, base_seed = args_tuple
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["OMP_NUM_THREADS"] = "1"
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    results: list[dict] = []

    for tid in trial_ids:
        rng = np.random.default_rng(base_seed + tid * 131 + 17)
        perm_specs, stage_specs = _build_random_course_plan(rng, tid)
        scene_key = f"s6_course_t{tid}"
        register_terrain_extension(scene_key, _make_course_builder(perm_specs, base_seed + tid * 37))

        runner = MuJoCoSim2SimRunner(
            onnx_path=POLICY_ONNX, scene=scene_key, camera_cfg=cam_cfg, enable_camera=True
        )
        adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
        odom = CppLegOdomEstimator()
        mgr = CppMissionManager(stage_specs)
        truth = TruthLogger(purpose="evaluation_only")

        try:
            # Origin offset of register_terrain_extension is (1.0, 0.0, 0.0)
            sx = 1.0 + float(rng.uniform(-0.10, 0.10))
            sy = float(rng.uniform(-0.08, 0.08))
            syaw = math.radians(float(rng.uniform(-5.0, 5.0)))
            adapter.reset(spawn_pos=(sx, sy, 0.306), spawn_quat_wxyz=_yaw_quat(syaw))

            cmd = VelocityCmd(0.0, 0.0, 0.0)
            fell = False
            completed = False
            mout = None
            wrong_order = False
            last_stage_idx = 0
            clears = []
            feet = []
            has_poles = any(sp["type"] == "l_piles_slalom" for sp in perm_specs)
            replay = PoleContactReplay(runner, procedural=True) if has_poles else None
            max_steps = 3600

            for k in range(max_steps):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 20 else cmd)
                if replay is not None:
                    replay.record(runner)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                rec = truth.record_from_runner(runner)
                fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
                if k < 20:
                    continue
                mout = mgr.step(pkt, ost)
                cmd = mout.cmd
                if mout.completed_stages != len(clears):
                    if mout.completed_stages != len(clears) + 1:
                        wrong_order = True
                    clears.append(rec.pos_world_m.tolist())
                    feet.append(foot_snapshot(runner))
                if mout.active_stage_index < last_stage_idx or mout.active_stage_index > last_stage_idx + 1:
                    wrong_order = True
                last_stage_idx = max(last_stage_idx, mout.active_stage_index)
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    completed = True
                    break
                if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    break

            post_hold_obs_ticks = 0
            post_hold_fell = False
            if mout is not None and mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                # Post-HOLD 10.0 s (500 x 50 Hz) physical stability audit: keep running real physics
                # with zero velocity after SAFETY_HOLD/FAILED and strictly count any delayed fall!
                zero_cmd = VelocityCmd(0.0, 0.0, 0.0)
                for _ph in range(500):
                    pkt = adapter.step(zero_cmd)
                    if replay is not None:
                        replay.record(runner)
                    ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                    rec = truth.record_from_runner(runner)
                    if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                        post_hold_fell = True
                        fell = True
                    post_hold_obs_ticks += 1
                    _m_post = mgr.step(pkt, ost)
                    assert _m_post.cmd == zero_cmd, f"Non-zero cmd during post-HOLD audit: {_m_post.cmd}"

            logs = mgr.get_stage_logs()
            checks = course_exit_checks(perm_specs, clears, feet)
            wrong_order |= any(
                lg.stage_index != i or lg.obstacle_type != stage_specs[i].obstacle_type or
                (lg.entered and i > 0 and (not logs[i - 1].completed or lg.enter_time_s < logs[i - 1].clear_time_s))
                for i, lg in enumerate(logs))
            # An unfinished course is a failure. A claimed but unverified clear is also a missed stage.
            missed_stage = any(not c["reached"] for c in checks) or any(
                lg.completed and not (lg.entered and lg.locked and lg.enter_time_s <= lg.first_lock_time_s <= lg.clear_time_s)
                for lg in logs)
            if completed:
                missed_stage |= len(clears) != len(stage_specs) or not all(lg.completed for lg in logs)
            passed = bool(completed and not fell and not wrong_order and not missed_stage)
            attr = "none" if passed else _attribute_failure(mout, fell, k + 1 == max_steps and not completed)
            if not fell and (wrong_order or missed_stage):
                attr = "order_error" if wrong_order else "exit_mismatch"
            contacts = None
            if replay is not None:
                pole_log = logs[[sp["type"] for sp in perm_specs].index("l_piles_slalom")]
                contacts = replay.score(
                    runner,
                    round(pole_log.enter_time_s * 50) if pole_log.entered else k + 1,
                    round(pole_log.clear_time_s * 50) if pole_log.completed else None,
                )
            if passed and contacts and not valid_passages(contacts):
                passed, attr = False, "slalom_sequence"
            if contacts and contacts["contact_steps"]:
                passed = False
                if not (fell or wrong_order or missed_stage):
                    attr = "pole_contact"
            results.append(
                {
                    "trial": int(tid),
                    "order": [sp["type"] for sp in perm_specs],
                    "layout": perm_specs,
                    "pole_replay": contacts,
                    "exit_checks": checks,
                    "completed": completed,
                    "passed": passed,
                    "fell": fell,
                    "post_hold_observe_ticks": post_hold_obs_ticks,
                    "post_hold_fell": post_hold_fell,
                    "wrong_order": wrong_order,
                    "missed_stage": missed_stage,
                    "completed_stages": int(mout.completed_stages) if mout else 0,
                    "num_stages": len(stage_specs),
                    "attribution": attr,
                    "failed_stage_type": "l_piles_slalom" if attr == "pole_contact" else next(
                        (check["type"] for check in checks if not check["reached"]),
                        perm_specs[min(mout.active_stage_index, len(perm_specs) - 1)]["type"]
                        if not passed and mout is not None else None),
                    "hold_reason": mout.hold_reason.name,
                    "state": mout.mission_state.name,
                    "steps": int(k + 1),
                    "stage_logs": [
                        {
                            "idx": lg.stage_index,
                            "type": lg.obstacle_type.name,
                            "entered": lg.entered,
                            "locked": lg.locked,
                            "completed": lg.completed,
                            "enter_s": round(lg.enter_time_s, 2),
                            "lock_s": round(lg.first_lock_time_s, 2),
                            "lock_dist_m": round(lg.first_lock_dist_m, 2),
                            "clear_s": round(lg.clear_time_s, 2),
                            "attr": lg.failure_attribution.label,
                        }
                        for lg in logs
                    ],
                }
            )
        finally:
            mgr.close()
            odom.close()
            adapter.close()
            runner.close()
    return results


# =============================================================================
# 3. Layered Perturbation Stress Tests (PerturbedSensorAdapter + MjModel friction)
# =============================================================================

def _run_perturbation_layer(args_tuple: tuple) -> tuple[str, dict]:
    layer_name, pert_cfg, friction_mu, n_trials, base_seed = args_tuple
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["OMP_NUM_THREADS"] = "1"
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    if friction_mu is not None:
        # Inject ground/obstacle sliding friction ONLY on MjModel during perturbation stress test!
        runner.model.geom_friction[:, 0] = float(friction_mu)
    base_adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    truth = TruthLogger(purpose="evaluation_only")

    passed_cnt = 0
    fall_cnt = 0
    hold_cnt = 0
    trial_log = []
    attr_counts = {k: 0 for k in ATTRIBUTION_KEYS}

    try:
        for tid in range(n_trials):
            truth.clear()
            rng = np.random.default_rng(base_seed + tid * 53)
            # Alternate between narrow_bridge and ramp across the trials in each perturbation layer
            is_bridge = (tid % 2 == 0)
            if is_bridge:
                spawn = (0.55 + float(rng.uniform(-0.12, 0.14)), 2.00 + float(rng.uniform(-0.09, 0.09)), 0.306)
                yaw0 = math.pi + math.radians(float(rng.uniform(-6.0, 6.0)))
                spec = MissionStageSpec(ObstacleType.NARROW_BRIDGE, 3.00, 0.40, timeout_s=35.0)
                max_steps = 1150
            else:
                spawn = (-6.20 + float(rng.uniform(-0.10, 0.10)), -1.96 + float(rng.uniform(-0.06, 0.06)), 0.666)
                yaw0 = 0.5 * math.pi + math.radians(float(rng.uniform(-6.0, 6.0)))
                spec = MissionStageSpec(
                    ObstacleType.RAMP, 1.00, 0.80, expect_descending=True, timeout_s=25.0,
                    transition_hint=TransitionHint(max_safe_advance_m=0.15),
                )
                max_steps = 750

            if pert_cfg is not None:
                p_cfg = PerturbationConfig(**{**pert_cfg.__dict__, "seed": base_seed + tid})
                adapter = PerturbedSensorAdapter(base_adapter, p_cfg)
            else:
                adapter = base_adapter

            odom = CppLegOdomEstimator()
            mgr = CppMissionManager([spec])
            adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=_yaw_quat(yaw0))
            cmd = VelocityCmd(0.0, 0.0, 0.0)
            fell = False
            completed = False
            mout = None

            for k in range(max_steps):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 20 else cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                rec = truth.record_from_runner(runner)
                fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
                if k < 20:
                    continue
                mout = mgr.step(pkt, ost)
                cmd = mout.cmd
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    completed = True
                    break
                if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    break

            post_hold_obs_ticks = 0
            post_hold_fell = False
            if mout is not None and mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                zero_cmd = VelocityCmd(0.0, 0.0, 0.0)
                for _ph in range(500):
                    pkt = adapter.step(zero_cmd)
                    ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                    rec = truth.record_from_runner(runner)
                    if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                        post_hold_fell = True
                        fell = True
                    post_hold_obs_ticks += 1
                    _m_post = mgr.step(pkt, ost)
                    assert _m_post.cmd == zero_cmd, f"Non-zero cmd during post-HOLD audit: {_m_post.cmd}"

            stopped = mout.mission_state == MissionState.SAFETY_HOLD and cmd == VelocityCmd() and not fell
            hold_cnt += int(stopped)
            reached = arena_exit_reached("narrow_bridge" if is_bridge else "ramp", rec.pos_world_m)
            ok = bool(completed and not fell and reached)
            if ok:
                passed_cnt += 1
            if fell:
                fall_cnt += 1
            attr = "none" if ok else _attribute_failure(mout, fell, not completed)
            if completed and not fell and not reached:
                attr = "exit_mismatch"
            trial_log.append(dict(trial=tid, passed=ok, safe_hold=stopped, fell=fell,
                                  post_hold_observe_ticks=post_hold_obs_ticks, post_hold_fell=post_hold_fell,
                                  attribution=attr,
                                  completed=completed, exit_reached=reached, final_position=rec.pos_world_m.tolist(),
                                  obstacle="narrow_bridge" if is_bridge else "ramp", steps=k+1,
                                  state=mout.mission_state.name, hold_reason=mout.hold_reason.name))
            attr_counts[attr] = attr_counts.get(attr, 0) + 1
            mgr.close()
            odom.close()
    finally:
        base_adapter.close()
        runner.close()

    return layer_name, {
        "trials": n_trials,
        "passed": passed_cnt,
        "pass_rate": round(passed_cnt / float(n_trials), 4),
        "falls": fall_cnt,
        "safe_holds": hold_cnt,
        "trial_log": trial_log,
        "attributions": attr_counts,
    }


# =============================================================================
# 4. Bit-Exact GT Isolation + C++ Latency Benchmark + Continuous Course Video
# =============================================================================

def _run_truth_isolation_and_latency() -> tuple[dict, dict]:
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    try:
        def _run_once(use_truth: bool) -> tuple[list[bytes], list[float]]:
            adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
            odom = CppLegOdomEstimator()
            mgr = CppMissionManager(
                [MissionStageSpec(ObstacleType.NARROW_BRIDGE, 3.00, 0.40)]
            )
            truth = TruthLogger(purpose="evaluation_only") if use_truth else None
            adapter.reset(spawn_pos=(0.55, 2.00, 0.306), spawn_quat_wxyz=_yaw_quat(math.pi))
            cmd = VelocityCmd(0.0, 0.0, 0.0)
            digests: list[bytes] = []
            lat_us: list[float] = []
            for k in range(250):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 20 else cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                if truth is not None:
                    truth.record_from_runner(runner)
                    truth.shuffle_records_inplace(seed=k + 19)
                if k >= 20:
                    t0 = time.perf_counter()
                    mout = mgr.step(pkt, ost)
                    lat_us.append((time.perf_counter() - t0) * 1e6)
                    cmd = mout.cmd
                    digests.append(mout.digest_bytes())
            mgr.close()
            odom.close()
            adapter.close()
            return digests, lat_us

        d_on, lat_us = _run_once(True)
        d_off, _ = _run_once(False)
        bit_exact = (len(d_on) == len(d_off) > 0 and d_on == d_off)
        arr = np.asarray(lat_us, dtype=np.float64)
        return (
            {"bit_exact": bit_exact, "steps_compared": len(d_on)},
            {
                "samples": int(arr.size),
                "mean_ms": round(float(np.mean(arr) / 1000.0), 3),
                "p95_ms": round(float(np.percentile(arr, 95) / 1000.0), 3),
                "max_ms": round(float(np.max(arr) / 1000.0), 3),
            },
        )
    finally:
        runner.close()


def _record_course_video(video_path: Path) -> dict:
    """Record a compact Bird's-Eye + D435i Depth + HUD continuous autonomous 4-stage course run MP4."""
    perm_specs = [
        {"type": "narrow_bridge", "gap_m": 1.30, "lat_m": 0.03, "yaw_rad": 0.0, "length_m": 2.40, "span_m": 2.40},
        {"type": "stairs", "gap_m": 1.10, "lat_m": 0.0, "yaw_rad": 0.0, "length_m": 0.64, "span_m": 2.25},
        {"type": "ramp", "gap_m": 0.58, "lat_m": 0.0, "yaw_rad": 0.0, "length_m": 1.00, "span_m": 1.80, "descending": True},
        {"type": "l_piles_slalom", "gap_m": 1.15, "lat_m": 0.0, "yaw_rad": 0.0, "length_m": 2.70, "span_m": 4.20},
    ]
    stage_specs = [
        MissionStageSpec(ObstacleType.NARROW_BRIDGE, 2.40, 0.40, timeout_s=35.0),
        MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=False, timeout_s=28.0),
        MissionStageSpec(
            ObstacleType.RAMP, 1.00, 0.80, expect_descending=True, timeout_s=28.0,
            transition_hint=TransitionHint(max_safe_advance_m=0.15),
        ),
        MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=48.0),
    ]
    scene_key = "s6_video_4stage_course"
    register_terrain_extension(scene_key, _make_course_builder(perm_specs, 202706))

    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene=scene_key, camera_cfg=cam_cfg, enable_camera=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    mgr = CppMissionManager(stage_specs)
    truth = TruthLogger(purpose="evaluation_only")
    bird_renderer = mujoco.Renderer(runner.model, height=300, width=440)

    out_w, out_h = 760, 300
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 16.67, (out_w, out_h))

    completed = False
    fell = False
    clears = []
    frames_written = 0
    last_depth_vis = np.full((180, 320, 3), (20, 26, 38), dtype=np.uint8)

    try:
        adapter.reset(spawn_pos=(1.00, 0.03, 0.306), spawn_quat_wxyz=_yaw_quat(0.0))
        cmd = VelocityCmd(0.0, 0.0, 0.0)
        mout = None

        replay = PoleContactReplay(runner, procedural=True)
        for k in range(3800):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 20 else cmd)
            replay.record(runner)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(runner)
            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                fell = True
                break
            if k >= 20:
                mout = mgr.step(pkt, ost)
                cmd = mout.cmd
                if mout.completed_stages > len(clears):
                    clears.append(rec.pos_world_m.tolist())

            if pkt.depth_frame is not None:
                f = pkt.depth_frame
                span = max(1e-6, f.max_depth_m - f.min_depth_m)
                norm_u8 = np.clip(np.nan_to_num((f.depth_m - f.min_depth_m) / span, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
                d_bgr = cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO)
                d_bgr[~f.valid_mask] = np.array([44, 20, 34], dtype=np.uint8)
                last_depth_vis = cv2.resize(d_bgr, (320, 180), interpolation=cv2.INTER_AREA)

            # Render every 3rd tick (16.67 fps real-time, compact size)
            if k % 3 == 0 and mout is not None:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [rec.pos_world_m[0] + 0.55, rec.pos_world_m[1], rec.pos_world_m[2] + 0.10]
                cam.distance = 3.8
                cam.elevation = -42.0
                cam.azimuth = -115.0
                bird_renderer.update_scene(runner.data, camera=cam)
                bird_bgr = cv2.cvtColor(bird_renderer.render(), cv2.COLOR_RGB2BGR)

                right_panel = np.full((300, 320, 3), (24, 18, 15), dtype=np.uint8)
                right_panel[16:196, 0:320] = last_depth_vis
                cv2.putText(right_panel, "D435i First-Person Depth (Whitelist)", (6, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 230, 240), 1, cv2.LINE_AA)

                st_idx = mout.active_stage_index + 1
                st_col = (80, 240, 120) if mout.mission_state == MissionState.MISSION_COMPLETE else (255, 210, 70)
                cv2.putText(right_panel, f"STAGE {st_idx}/{mout.num_stages}: {mout.active_obstacle_type.name}", (8, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.47, st_col, 2, cv2.LINE_AA)
                cv2.putText(right_panel, f"Mission: {mout.mission_state.name} | {mout.active_skill_state.name}", (8, 243), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 240, 245), 1, cv2.LINE_AA)
                cv2.putText(right_panel, f"Cmd: vx={mout.cmd.vx:+.2f} vy={mout.cmd.vy:+.2f} wz={mout.cmd.wz:+.2f}", (8, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (140, 235, 255), 1, cv2.LINE_AA)
                cv2.putText(right_panel, f"Locked={int(mout.active_target_locked)} Done={mout.completed_stages}/{mout.num_stages} t={pkt.sim_time_s:.1f}s", (8, 287), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 220, 200), 1, cv2.LINE_AA)

                frame_bgr = np.concatenate([bird_bgr, right_panel], axis=1)
                writer.write(frame_bgr)
                frames_written += 1

            if mout is not None and mout.mission_state == MissionState.MISSION_COMPLETE:
                completed = True
                break
            if mout is not None and mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                break
        contacts = replay.score(runner)
    finally:
        writer.release()
        bird_renderer.close()
        mgr.close()
        odom.close()
        adapter.close()
        runner.close()

    checks = course_exit_checks(perm_specs, clears)
    return {
        "scope": "Procedural four-stage demonstration, no platform gap",
        "fsm_completed": completed,
        "exit_checks": checks,
        "pole_replay": contacts,
        "completed": (completed and len(checks) == len(perm_specs) and all(c["reached"] for c in checks)
                      and not contacts["contact_steps"]),
        "fell": fell,
        "frames": frames_written,
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2) if video_path.is_file() else 0.0,
    }


def _plot_stage6_overview(
    out_png: Path,
    single_stats: dict,
    course_stats: dict,
    pert_stats: dict,
    latency: dict,
    ros2_status: str,
    overall_label: str,
    tp_report: dict,
    capability: dict,
) -> None:
    fig = plt.figure(figsize=(19.5, 10.5), dpi=145, facecolor="#0f172a")
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.22, left=0.05, right=0.97, top=0.89, bottom=0.07)

    fig.suptitle(
        f"ROBOCON Stage 6 Multi-Obstacle Benchmarks & Robustness Overview [{overall_label}]\n"
        f"Random three-stage courses: {course_stats['passed']}/{course_stats['trials']} ({course_stats['pass_rate']*100:.1f}%) | "
        f"Missed={course_stats['missed_stage_count']} WrongOrder={course_stats['wrong_order_count']} | "
        f"C++ Step Mean={latency['mean_ms']:.3f}ms P95={latency['p95_ms']:.3f}ms | ROS2={ros2_status.upper()}",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.975,
    )

    # Panel 1: Single-stage 100x randomized stress test pass rates
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#1e293b")
    s_keys = ["narrow_bridge", "l_piles_slalom", "ramp", "stairs", "rough_pit"]
    s_rates = [single_stats[k]["pass_rate"] * 100.0 for k in s_keys]
    s_cols = ["#22c55e" if r >= 95.0 else ("#38bdf8" if r >= 80.0 else "#f59e0b") for r in s_rates]
    bars = ax1.bar(np.arange(len(s_keys)), s_rates, color=s_cols, width=0.58)
    ax1.axhline(95.0, color="#ef4444", ls="--", lw=1.8, label="Core Gate (95%)")
    for b, k in zip(bars, s_keys):
        st = single_stats[k]
        ax1.text(
            b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5,
            f"{st['passed']}/{st['trials']}\n(falls={st['falls']})",
            ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold",
        )
    ax1.set_xticks(np.arange(len(s_keys)))
    ax1.set_xticklabels(["Narrow\nBridge", "6x L-Piles\nSlalom", "20 deg\nRamp DOWN", "Stairs\n(0.12m)", "L-Rough\nPit (0.15m)"], color="#e2e8f0", fontsize=9.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Closed-Loop Pass Rate (%)", color="#cbd5e1")
    ax1.set_title("(1) Single obstacles (offline scoring)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax1.tick_params(colors="#cbd5e1")
    ax1.grid(axis="y", color="#334155", ls=":", alpha=0.5)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 2: 100 Random Course Permutations Attribution Matrix
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#1e293b")
    attr_labels = [
        "passed\n(none)", "vision\nfail", "odom\ndrift", "tracker\nsat",
        "cap\ngap", "gait\nfail", "timeout", "exit", "order", "pole",
        "trial\nlimit", "slalom\nseq", "unclass",
    ]
    attr_vals = [course_stats["attributions"].get(k, 0) for k in ATTRIBUTION_KEYS]
    a_cols = [
        "#22c55e", "#f43f5e", "#fb923c", "#facc15",
        "#a855f7", "#ef4444", "#64748b", "#dc2626", "#be123c", "#f97316",
        "#94a3b8", "#e11d48", "#475569",
    ]
    abars = ax2.bar(np.arange(len(ATTRIBUTION_KEYS)), attr_vals, color=a_cols, width=0.62)
    for b, v in zip(abars, attr_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.2, str(v), ha="center", va="bottom", color="#f8fafc", fontsize=9.2, fontweight="bold")
    ax2.set_xticks(np.arange(len(ATTRIBUTION_KEYS)))
    ax2.set_xticklabels(attr_labels, color="#e2e8f0", fontsize=8.5)
    ax2.set_ylim(0, max(108, max(attr_vals) + 12))
    ax2.set_ylabel("Number of three-stage courses", color="#cbd5e1")
    ax2.set_title(
        f"(2) Random three-stage courses (gate >= 90%)",
        color="#f8fafc", fontsize=11, fontweight="bold",
    )
    ax2.tick_params(colors="#cbd5e1")
    ax2.grid(axis="y", color="#334155", ls=":", alpha=0.5)

    # Panel 3: Layered Robustness Perturbation Results
    ax3 = fig.add_subplot(gs[1, 0], facecolor="#1e293b")
    p_keys = list(pert_stats.keys())
    p_rates = [pert_stats[k]["pass_rate"] * 100.0 for k in p_keys]
    p_cols = ["#38bdf8" if k == "baseline" else ("#22c55e" if r >= 80.0 else "#f59e0b") for k, r in zip(p_keys, p_rates)]
    pbars = ax3.bar(np.arange(len(p_keys)), p_rates, color=p_cols, width=0.58)
    for b, k in zip(pbars, p_keys):
        ps = pert_stats[k]
        ax3.text(
            b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5,
            f"{ps['passed']}/{ps['trials']}\n(H={ps['safe_holds']} F={ps['falls']})",
            ha="center", va="bottom", color="#f8fafc", fontsize=7.8, fontweight="bold",
        )
    ax3.set_xticks(np.arange(len(p_keys)))
    ax3.set_xticklabels([k.replace("_", "\n") for k in p_keys], color="#e2e8f0", fontsize=8.0)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Pass Rate (%)", color="#cbd5e1")
    ax3.set_title("(3) Layered Perturbations (PerturbedSensorAdapter + MjModel Friction)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax3.tick_params(colors="#cbd5e1")
    ax3.grid(axis="y", color="#334155", ls=":", alpha=0.5)

    # Panel 4: Capability-Gated Obstacles & Full Scorecard
    ax4 = fig.add_subplot(gs[1, 1], facecolor="#1e293b")
    ax4.axis("off")
    lines = [
        "STAGE 6 BENCHMARKS / NO FULL ARENA CLEARANCE CLAIM",
        "=" * 54,
        f"TP {sum(r['passed'] for r in tp_report['obstacles'])}/{len(tp_report['obstacles'])}  |  "
        f"Negatives rejected {tp_report['rejected_count']}/{len(tp_report['negatives'])}",
        "-" * 54,
        *(f"{key:18} {row['passed']:3}/{row['trials']}   falls={row['falls']}" for key, row in single_stats.items()),
        f"Three-stage courses {course_stats['passed']}/{course_stats['trials']} (falls={course_stats['falls']})",
        "-" * 54,
        "Action handoff checks (stops only, * optional crossing)",
        *(f"{key:18}{'*' if row['optional_crossing'] else ' '}{row['action']:18} {'STOP READY' if row['aligned_stop'] else row['states'][-1]}"
          for key, row in capability.items()),
        "-" * 54,
        f"C++ Shared-Frame Step   : mean={latency['mean_ms']:.3f} ms | P95={latency['p95_ms']:.3f} ms | max={latency['max_ms']:.3f} ms",
        f"ROS 2 mission_manager   : {ros2_status.upper()}",
    ]
    ax4.text(
        0.03, 0.96, "\n".join(lines),
        transform=ax4.transAxes, color="#e2e8f0",
        fontfamily="monospace", fontsize=9.0, va="top", ha="left",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    global POLICY_ONNX
    parser = argparse.ArgumentParser(description="ROBOCON 阶段 6 全赛道硬验收、扰动压测与实景短片脚本")
    parser.add_argument("--seed", type=int, default=202706)
    parser.add_argument("--policy", type=Path, default=POLICY_ONNX, help="指定待评测的底层步态策略 ONNX 路径（一键复测入口）")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--single-trials", type=int, default=100)
    parser.add_argument("--course-trials", type=int, default=100)
    parser.add_argument("--pert-trials", type=int, default=20)
    parser.add_argument("--skip-ros2", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Directory for this run's artifacts")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Never leave a previous PASS at the active metrics path if this run aborts.
    (out_dir / "stage6_metrics.json").write_text(
        '{"mode":"incomplete","stage":6,"all_passed":false}\n', encoding="utf-8"
    )

    if min(args.single_trials, args.course_trials, args.pert_trials, args.workers) <= 0:
        parser.error("Trial counts and workers must be positive")
    POLICY_ONNX = args.policy.expanduser().resolve()
    if not POLICY_ONNX.is_file():
        raise FileNotFoundError(f"策略文件不存在: {POLICY_ONNX}")
    os.environ["QUAD_NAV_POLICY_ONNX"] = str(POLICY_ONNX)

    t_start = time.perf_counter()

    # 1. All-obstacle TP inspection + 4 cross-confusion negatives
    print("=== [1/6] All-Obstacle TP Inspection & 4 Cross-Confusion Negatives ===")
    tp_report = inspect_all_obstacles(out_dir=out_dir, policy=POLICY_ONNX)
    capability = _probe_capability_stops()
    print(f"  TP Obstacles OK={tp_report['all_obstacles_passed']} | Negatives OK={tp_report['all_negatives_rejected']}")

    mp_ctx = multiprocessing.get_context("spawn")
    # 2. Core passable single-stage 100x stress tests (parallelized across CPU workers)
    print(f"=== [2/6] Core Passable Single-Stage {args.single_trials}x Stress Tests ({args.workers} workers) ===", flush=True)
    single_keys = ["narrow_bridge", "l_piles_slalom", "ramp", "stairs", "rough_pit"]
    single_stats: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
        for skey in single_keys:
            t0 = time.perf_counter()
            chunks = np.array_split(np.arange(args.single_trials), args.workers)
            futs = [
                pool.submit(_run_single_stage_chunk, (skey, ch.tolist(), args.seed))
                for ch in chunks if len(ch) > 0
            ]
            trials: list[dict] = []
            for fut in as_completed(futs):
                trials.extend(fut.result())
            trials.sort(key=lambda x: x["trial"])
            passed = sum(1 for t in trials if t["passed"])
            falls = sum(1 for t in trials if t["fell"])
            attrs = {k: 0 for k in ATTRIBUTION_KEYS}
            for t in trials:
                attrs[t["attribution"]] = attrs.get(t["attribution"], 0) + 1
            single_stats[skey] = {
                "trials": len(trials),
                "passed": passed,
                "pass_rate": round(passed / float(len(trials)), 4),
                "falls": falls,
                "attributions": attrs,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "trial_log": trials,
                "failed_trials": [t for t in trials if not t["passed"]],
            }
            print(
                f"  [{skey:15s}] {passed:3d}/{len(trials)} ({single_stats[skey]['pass_rate']*100:5.1f}%) | "
                f"falls={falls} | attrs={ {k:v for k,v in attrs.items() if v>0 and k!='none'} } | "
                f"{single_stats[skey]['elapsed_s']}s",
                flush=True,
            )

    # 3. 100 random multi-stage course permutations
    print(f"=== [3/6] {args.course_trials} Un-Tuned Random Multi-Stage Course Permutations ===", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
        chunks = np.array_split(np.arange(args.course_trials), args.workers)
        futs = [
            pool.submit(_run_random_course_worker, (ch.tolist(), args.seed + 50000))
            for ch in chunks if len(ch) > 0
        ]
        course_trials: list[dict] = []
        for fut in as_completed(futs):
            course_trials.extend(fut.result())
    course_trials.sort(key=lambda x: x["trial"])
    c_passed = sum(1 for t in course_trials if t["passed"])
    c_falls = sum(1 for t in course_trials if t["fell"])
    c_wrong_ord = sum(1 for t in course_trials if t["wrong_order"])
    c_missed = sum(1 for t in course_trials if t["missed_stage"])
    c_attrs = {k: 0 for k in ATTRIBUTION_KEYS}
    for t in course_trials:
        c_attrs[t["attribution"]] = c_attrs.get(t["attribution"], 0) + 1
    course_stats = {
        "trials": len(course_trials),
        "passed": c_passed,
        "pass_rate": round(c_passed / float(len(course_trials)), 4),
        "falls": c_falls,
        "wrong_order_count": c_wrong_ord,
        "missed_stage_count": c_missed,
        "attributions": c_attrs,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "trial_log": course_trials,
        "failed_trials": [t for t in course_trials if not t["passed"]],
    }
    print(
        f"  [Three-stage] {c_passed}/{len(course_trials)} ({course_stats['pass_rate']*100:.1f}%) | "
        f"falls={c_falls} wrong_order={c_wrong_ord} missed={c_missed} | "
        f"attrs={c_attrs} | {course_stats['elapsed_s']}s",
        flush=True,
    )

    # 4. Layered Perturbation Tests
    print(f"=== [4/6] Layered Robustness Perturbation Tests ({args.pert_trials} trials/layer) ===", flush=True)
    pert_defs = [
        ("baseline", None, None),
        ("vision_delay_80ms", PerturbationConfig(vision_delay_s=0.08), None),
        ("burst_drop_3f", PerturbationConfig(burst_drop_prob=0.15, burst_drop_len=3), None),
        ("depth_holes_edge", PerturbationConfig(hole_block_count=6, hole_block_size_px=16, edge_dilation_prob=0.35), None),
        ("imu_bias_cmd_lag", PerturbationConfig(imu_gyro_bias_rad_s=(0.012, -0.010, 0.015), imu_acc_bias_m_s2=(0.10, -0.08, 0.06), cmd_delay_ticks=1), None),
        ("friction_low_045", None, 0.45),
        ("friction_high_105", None, 1.05),
    ]
    pert_stats: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(pert_defs)), mp_context=mp_ctx) as pool:
        futs = [
            pool.submit(_run_perturbation_layer, (name, pcfg, mu, args.pert_trials, args.seed + 90000 + idx * 1000))
            for idx, (name, pcfg, mu) in enumerate(pert_defs)
        ]
        for fut in as_completed(futs):
            lname, lres = fut.result()
            pert_stats[lname] = lres
    # Preserve deterministic key order
    pert_stats = {name: pert_stats[name] for name, _, _ in pert_defs}
    for lname, lres in pert_stats.items():
        print(f"  [{lname:18s}] {lres['passed']:2d}/{lres['trials']} ({lres['pass_rate']*100:5.1f}%) | holds={lres['safe_holds']} falls={lres['falls']}")

    # 5. Truth isolation + C++ latency + Continuous course video
    print("=== [5/6] Truth Isolation, C++ Latency Benchmark & Course Run Video ===")
    truth_iso, latency = _run_truth_isolation_and_latency()
    print(f"  TruthIso bit_exact={truth_iso['bit_exact']} | C++ latency mean={latency['mean_ms']}ms P95={latency['p95_ms']}ms max={latency['max_ms']}ms")
    video_path = out_dir / "stage6_course_run.mp4"
    video_info = _record_course_video(video_path)
    print(f"  Video: completed={video_info['completed']} fell={video_info['fell']} frames={video_info['frames']} size={video_info['size_mb']} MB")

    # 6. ROS 2 Stage 6 check
    ros2_skipped = bool(args.skip_ros2)
    ros2_res = {"status": "skipped", "skipped": True, "passed": None}
    if not ros2_skipped:
        print("=== [6/6] Running ROS 2 Stage 6 Verification ===")
        cmd_ros2 = (
            'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; '
            'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
            'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && '
            '/usr/bin/python3 scripts/verify_ros2_stage6.py'
        )
        p = subprocess.run(["bash", "-c", cmd_ros2], cwd=str(REPO_ROOT), capture_output=True, text=True)
        ok = (p.returncode == 0)
        ros2_res = {
            "status": "passed" if ok else "failed",
            "skipped": False,
            "passed": ok,
            "returncode": p.returncode,
            "stdout_tail": p.stdout.strip().splitlines()[-4:] if p.stdout else [],
            "stderr_tail": p.stderr.strip().splitlines()[-4:] if p.stderr else [],
        }
        print(f"  ROS 2 Stage 6: status={ros2_res['status']}")

    # Real hard gate assertions (ZERO hardcoded PASS!)
    req_95 = int(math.ceil(0.95 * args.single_trials))
    req_90 = int(math.ceil(0.90 * args.course_trials))
    full_sample = args.single_trials >= 100 and args.course_trials >= 100 and args.pert_trials >= 20
    non_ros2_gates = {
        "all_10_obstacles_tp_pass": bool(len(tp_report["obstacles"]) == 10 and tp_report["all_obstacles_passed"]),
        "all_4_cross_confusion_negatives_rejected": (len(tp_report["negatives"]) == 4 and
                                                        tp_report["rejected_count"] == 4),
        "all_requested_trials_present": (all(
            [t["trial"] for t in stats["trial_log"]] == list(range(args.single_trials))
            for stats in single_stats.values()) and
            [t["trial"] for t in course_trials] == list(range(args.course_trials))),
        "narrow_bridge_ge_95pct": single_stats["narrow_bridge"]["passed"] >= req_95 and single_stats["narrow_bridge"]["falls"] == 0,
        "l_piles_slalom_ge_95pct": single_stats["l_piles_slalom"]["passed"] >= req_95 and single_stats["l_piles_slalom"]["falls"] == 0,
        "zero_slalom_contacts": (
            all(t["pole_replay"]["contact_steps"] == 0 for t in single_stats["l_piles_slalom"]["trial_log"])
            and all(t["pole_replay"]["contact_steps"] == 0 for t in course_trials if "l_piles_slalom" in t["order"])
            and video_info["pole_replay"]["contact_steps"] == 0
        ),
        "ramp_ge_95pct": single_stats["ramp"]["passed"] >= req_95 and single_stats["ramp"]["falls"] == 0,
        "stairs_ge_95pct": single_stats["stairs"]["passed"] >= req_95 and single_stats["stairs"]["falls"] == 0,
        "rough_pit_all_trials_scored_no_falls": (single_stats["rough_pit"]["trials"] == args.single_trials
                                                  and not single_stats["rough_pit"]["falls"]),
        "five_capability_stops_and_stairs_to_gap": len(capability) == 6 and all(
            x["aligned_stop"] and not x["crossed"] and x["attribution"] == "gait_capability_gap"
            for x in capability.values()),
        "seven_layers_complete_or_safe_hold": len(pert_stats) == 7 and all(
            layer["passed"] + layer["safe_holds"] == layer["trials"] == args.pert_trials and not layer["falls"]
            for layer in pert_stats.values()),
        "random_three_stage_courses_ge_90pct": (
            course_stats["passed"] >= req_90 and course_stats["falls"] == 0
            and course_stats["wrong_order_count"] == 0
            and course_stats["missed_stage_count"] == 0
        ),
        "truth_isolation_bit_exact": bool(truth_iso["bit_exact"]),
        "course_video_completed": bool(video_info["completed"] and not video_info["fell"] and video_info["size_mb"] > 0.05),
    }
    non_ros2_ok = all(non_ros2_gates.values())
    all_ok = bool(full_sample and non_ros2_ok and (not ros2_skipped) and ros2_res["passed"])
    overall_label = "BENCHMARK PASS / COURSE INCOMPLETE" if all_ok else (
        "DEBUG" if (ros2_skipped or not full_sample) and non_ros2_ok else "BENCHMARK FAILED")

    overview_png = out_dir / "stage6_mission_overview.png"
    _plot_stage6_overview(overview_png, single_stats, course_stats, pert_stats, latency, ros2_res["status"], overall_label, tp_report, capability)

    report = {
        "seed": args.seed,
        "mode": "debug_skip_ros2" if ros2_skipped else ("full_benchmark" if full_sample else "reduced_sample"),
        "policy": str(POLICY_ONNX),
        "policy_sha256": hashlib.sha256(POLICY_ONNX.read_bytes()).hexdigest(),
        "full_sample": full_sample,
        "capability_stops": capability,
        "real_course_completed": capability["stairs_to_gap"]["mission_completed"],
        "optional_crossings": sorted(OPTIONAL_CROSSINGS),
        "required_crossings_not_demonstrated": sorted(
            name for name, row in capability.items() if name != "stairs_to_gap"
            and not row["optional_crossing"] and not row["crossed"]),
        "benchmark_passed": all_ok,
        "scope": "Real single obstacles, gated approaches, and procedural three-stage combinations. "
                 "Procedural rough pits are straight. Ramps may ascend or descend. No external action executor.",
        "rough_pit_scope": "Measured separately, not certified. Timeouts retain their observed cause.",
        "overall_label": overall_label,
        "all_gates_passed": all_ok and capability["stairs_to_gap"]["mission_completed"]
                            and all(row["optional_crossing"] or row["crossed"] for row in capability.values()),
        "non_ros2_gates_passed": non_ros2_ok,
        "gates": {**non_ros2_gates, "ros2_stage6_passed": (None if ros2_skipped else bool(ros2_res["passed"]))},
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "tp_inspection": tp_report,
        "single_stage_stress": single_stats,
        "random_course_permutations": course_stats,
        "layered_perturbations": pert_stats,
        "truth_isolation": truth_iso,
        "cpp_latency": latency,
        "course_video": video_info,
        "ros2_stage6": ros2_res,
        "outputs": {
            "tp_png": str(out_dir / "stage6_all_obstacles_tp.png"),
            "overview_png": str(overview_png),
            "course_mp4": str(video_path),
            "metrics_json": str(out_dir / "stage6_metrics.json"),
        },
    }
    def _sanitize_json(obj):
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, np.floating):
            v = float(obj)
            return v if math.isfinite(v) else None
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json(v) for v in obj]
        return obj

    metrics_path = out_dir / "stage6_metrics.json"
    metrics_path.write_text(
        json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    print("\n================ STAGE 6 BENCHMARK SUMMARY ================")
    for k, v in report["gates"].items():
        tag = "SKIP" if v is None else ("PASS" if v else "FAIL")
        print(f"  [{tag}] {k}")
    print(f"  {overall_label}")
    print(f"  Real course completed: {report['real_course_completed']} | all gates passed: {report['all_gates_passed']}")
    print(f"  Required crossings not demonstrated: {report['required_crossings_not_demonstrated']}")
    print(f"  Optional crossings: {report['optional_crossings']}")
    print(f"  Total Time : {report['elapsed_s']} s")
    print(f"  Metrics    : {metrics_path}")
    return 0 if non_ros2_ok and (ros2_skipped or ros2_res["passed"]) else 1


if __name__ == "__main__":
    sys.exit(main())
