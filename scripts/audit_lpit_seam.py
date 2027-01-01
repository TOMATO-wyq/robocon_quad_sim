#!/usr/bin/env python3
"""
L-Pit Corner Seam Audit, Close-Up Renderer, Leg-Trap Reproducer & Pre/Post Fix Benchmark.

Strict discipline:
- Zero tampering with official rule dimensions, block heights/roughness, friction, or policy.onnx.
- All newly recorded comparison videos overlay REAL VisionDebugProcessor layers (zero GT faking).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import mujoco
import numpy as np

from quad_nav import (
    CppLegOdomEstimator,
    CppMissionManager,
    MissionStageSpec,
    MissionState,
    ObstacleType,
    ProprioPacket,
    VelocityCmd,
)
from quad_nav.adapters import D435iNoiseConfig, SimSensorAdapter, make_sensor_adapter
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.eval.mission_metrics import arena_exit_reached, arena_feet, foot_snapshot
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig
from tools.workbench.vision_debug import VisionDebugProcessor

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
FOOT_GEOM_NAMES = (
    "FL_foot_link_collision",
    "FR_foot_link_collision",
    "RL_foot_link_collision",
    "RR_foot_link_collision",
)
XZ2_FOOT_RADIUS_M = 0.024


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _get_foot_world_positions(runner: MuJoCoSim2SimRunner) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for gname in FOOT_GEOM_NAMES:
        gid = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            out[gname[:2]] = runner.data.geom_xpos[gid].copy()
    return out


def _is_in_pit_interior(x: float, y: float) -> bool:
    return (
        (-6.675 <= x <= -4.725 and 1.475 <= y <= 2.425)
        or (-6.675 <= x <= -5.725 and 0.475 <= y <= 1.475)
    )


def _is_in_corner_seam_band(x: float, y: float) -> bool:
    if not (-6.675 <= x <= -5.65 and 1.42 <= y <= 2.425):
        return False
    d_sep = abs((x + y + 4.25) / math.sqrt(2.0))
    return d_sep <= 0.11


def render_closeups(xml_path: Path, out_dir: Path, tag: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. 1mm heightmap of corner square + seam statistics
    tree = ET.parse(xml_path)
    wb = tree.getroot().find("worldbody")
    assert wb is not None
    res = 0.001
    xs = np.arange(-6.700 + res / 2, -5.600, res)
    ys = np.arange(1.400 + res / 2, 2.450, res)
    XX, YY = np.meshgrid(xs, ys)
    H = np.zeros_like(XX)
    CAT = np.zeros(XX.shape, dtype=np.int8)  # 0=empty, 1=wall, 2=sep, 3=gravel, 4=wood, 5=seam_fill

    for g in wb.findall("geom"):
        name = g.attrib.get("name", "")
        if not (
            name.startswith("pit_")
            or name.startswith("gravel_")
            or name.startswith("wood_")
        ):
            continue
        pos = np.array([float(v) for v in g.attrib.get("pos", "0 0 0").split()])
        size = np.array([float(v) for v in g.attrib.get("size", "0 0 0").split()])
        euler = np.array([float(v) for v in g.attrib.get("euler", "0 0 0").split()])
        if pos[0] - max(size[0], size[1]) > -5.55 or pos[1] + max(size[0], size[1]) < 1.35:
            continue
        ztop = pos[2] + size[2]
        if name.startswith("pit_seam_"):
            cat = 5
        elif name == "pit_separator":
            cat = 2
        elif name.startswith("pit_wall"):
            cat = 1
        elif name.startswith("gravel_"):
            cat = 3
        else:
            cat = 4
        if abs(euler[2]) < 1e-6:
            m = (np.abs(XX - pos[0]) <= size[0]) & (np.abs(YY - pos[1]) <= size[1])
        else:
            c, s = math.cos(-euler[2]), math.sin(-euler[2])
            lx = c * (XX - pos[0]) - s * (YY - pos[1])
            ly = s * (XX - pos[0]) + c * (YY - pos[1])
            m = (np.abs(lx) <= size[0]) & (np.abs(ly) <= size[1])
        upd = m & (ztop > H)
        H[upd] = ztop
        CAT[upd] = cat

    in_corner = (XX >= -6.675) & (XX <= -5.725) & (YY >= 1.475) & (YY <= 2.425)
    empty_corner = in_corner & (CAT == 0)
    dist_mm = cv2.distanceTransform(empty_corner.astype(np.uint8), cv2.DIST_L2, 5) * (res * 1000.0)
    max_cav_dia_mm = float(2.0 * dist_mm.max())
    empty_area_cm2 = float(empty_corner.sum() * res * res * 1e4)
    empty_pct = float(100.0 * empty_corner.sum() / max(1, in_corner.sum()))

    vis = np.zeros((*H.shape, 3), dtype=np.uint8)
    vis[CAT == 0] = (25, 25, 210)     # RED = Z=0 cavity
    vis[CAT == 1] = (40, 130, 40)     # green = pit wall
    vis[CAT == 2] = (30, 220, 220)    # yellow-cyan = separator
    vis[CAT == 3] = (175, 175, 175)   # gray = gravel
    vis[CAT == 4] = (75, 110, 150)    # brown = wood
    vis[CAT == 5] = (220, 165, 65)    # steel-blue = seam filler
    out_pit = ~(
        ((XX >= -6.700) & (XX <= -4.700) & (YY >= 1.450) & (YY <= 2.450))
        | ((XX >= -6.700) & (XX <= -5.700) & (YY >= 0.450) & (YY <= 1.450))
    )
    vis[out_pit] = (28, 28, 28)
    vis = np.ascontiguousarray(np.flipud(vis))
    cv2.putText(
        vis,
        f"{tag.upper()} L-Pit Corner 1mm Map | Empty Z=0: {empty_area_cm2:.1f}cm2 ({empty_pct:.2f}%)",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Max inscribed cavity dia = {max_cav_dia_mm:.1f}mm (XZ2 foot dia = 48.0mm, R=24.0mm)",
        (14, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (120, 240, 255),
        1,
        cv2.LINE_AA,
    )
    map_path = out_dir / f"{tag}_corner_1mm_map.png"
    cv2.imwrite(str(map_path), vis)

    # 2. MuJoCo Top-Down + Oblique close-up renders (IDENTICAL cameras for pre/post comparison!)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=900, width=1200)
    try:
        cam1 = mujoco.MjvCamera()
        cam1.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam1.lookat[:] = [-6.18, 1.93, 0.07]
        cam1.distance = 1.65
        cam1.azimuth = 90.0
        cam1.elevation = -89.9
        renderer.update_scene(data, camera=cam1)
        img1 = np.ascontiguousarray(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
        cv2.rectangle(img1, (0, 0), (1200, 82), (18, 22, 28), -1)
        col_hdr = (80, 90, 255) if "pre" in tag else (90, 235, 130)
        cv2.putText(
            img1,
            f"{tag.upper()} L-Pit Corner (Top-Down) | Empty Z=0: {empty_area_cm2:.1f}cm2 | Max Gap Dia: {max_cav_dia_mm:.1f}mm",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            col_hdr,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img1,
            "Cam: lookat=(-6.18, 1.93, 0.07), dist=1.65m, az=90deg, el=-89.9deg | XZ2 foot dia=48mm",
            (18, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )
        top_path = out_dir / f"{tag}_top_closeup.png"
        cv2.imwrite(str(top_path), img1)

        cam2 = mujoco.MjvCamera()
        cam2.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam2.lookat[:] = [-6.20, 1.95, 0.06]
        cam2.distance = 1.15
        cam2.azimuth = -45.0
        cam2.elevation = -34.0
        renderer.update_scene(data, camera=cam2)
        img2 = np.ascontiguousarray(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
        cv2.rectangle(img2, (0, 0), (1200, 82), (18, 22, 28), -1)
        cv2.putText(
            img2,
            f"{tag.upper()} L-Pit Corner (Oblique Along pit_separator) | Max Gap Dia: {max_cav_dia_mm:.1f}mm",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            col_hdr,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img2,
            "Cam: lookat=(-6.20, 1.95, 0.06), dist=1.15m, az=-45deg, el=-34deg | Gravel/Wood heights 100% unchanged",
            (18, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )
        obl_path = out_dir / f"{tag}_oblique_closeup.png"
        cv2.imwrite(str(obl_path), img2)
    finally:
        renderer.close()

    stats = {
        "tag": tag,
        "xml_path": str(xml_path),
        "corner_empty_area_cm2": round(empty_area_cm2, 2),
        "corner_empty_pct": round(empty_pct, 2),
        "max_inscribed_cavity_dia_mm": round(max_cav_dia_mm, 1),
        "images": [str(map_path), str(top_path), str(obl_path)],
    }
    print(json.dumps(stats, indent=2))
    return stats


def _render_robot_trap_shot(runner: MuJoCoSim2SimRunner, out_path: Path, title: str, subtitle: str) -> None:
    runner.model.vis.global_.offwidth = max(int(runner.model.vis.global_.offwidth), 1280)
    runner.model.vis.global_.offheight = max(int(runner.model.vis.global_.offheight), 960)
    renderer = mujoco.Renderer(runner.model, height=840, width=1200)
    try:
        pos = runner.data.qpos[:3].copy()
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(pos[0]), float(pos[1]), 0.12]
        cam.distance = 1.05
        cam.azimuth = -55.0
        cam.elevation = -28.0
        renderer.update_scene(runner.data, camera=cam)
        img = np.ascontiguousarray(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
        cv2.rectangle(img, (0, 0), (1200, 78), (18, 22, 28), -1)
        cv2.putText(img, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (70, 95, 255), 2, cv2.LINE_AA)
        cv2.putText(img, subtitle, (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 235, 240), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_path), img)
    finally:
        renderer.close()


def run_gait_probe(
    xml_path: Path,
    n_trials: int,
    seed: int,
    vx_cmd: float = 0.45,
    capture_trap_dir: Path | None = None,
    max_trap_shots: int = 2,
) -> dict[str, Any]:
    """
    Pure policy.onnx gait probe (ZERO vision interference):
    Guides the robot along the L-pit centerline:
      Arm 1 (gravel, west -X): (-4.30, 1.95) -> (-6.20, 1.95), yaw = pi
      Corner 90 deg left turn: yaw pi -> -pi/2 around (-6.20, 1.95)
      Arm 2 (wood, south -Y): (-6.20, 1.95) -> (-6.20, 0.05), yaw = -pi/2
    """
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene=xml_path,
        camera_cfg=CameraConfig.from_yaml(CAMERA_YAML),
        enable_camera=False,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    truth = TruthLogger(purpose="evaluation_only")
    trials = []
    trap_shots_saved = 0
    try:
        for tid in range(n_trials):
            rng = np.random.default_rng(seed + tid * 131)
            dx = float(rng.uniform(-0.12, 0.12))
            dy = float(rng.uniform(-0.12, 0.12))
            dyaw = math.radians(float(rng.uniform(-6.0, 6.0)))
            spawn = (-4.25 + dx, 1.95 + dy, 0.306)
            yaw0 = math.pi + dyaw
            adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=_yaw_quat(yaw0))
            truth.clear()

            fell = False
            trapped = False
            trapped_detail = ""
            trap_shot_taken_this_trial = False
            corner_entered = False
            passed = False
            min_foot_z_corner = 9.9
            min_foot_z_any_pit = 9.9
            low_foot_ticks = 0
            corner_low_foot_ticks = 0
            t_done = 0.0

            # Smooth L-centerline waypoints for pure policy tracking (no vision!)
            phase = "arm1"
            for k in range(1100):  # 22 s
                pos = runner.data.qpos[:3].copy()
                yaw = _quat_to_yaw(runner.data.qpos[3:7])
                if k < 20:
                    vx, vy, wz = 0.0, 0.0, 0.0
                else:
                    if phase == "arm1":
                        # Target (-6.20, 1.95) heading pi
                        if pos[0] <= -6.02:
                            phase = "turn"
                        ey = 1.95 - pos[1]
                        eyaw = _wrap(math.pi - yaw)
                        # In body frame (yaw ~ pi): +X_body is -X_world, +Y_body is -Y_world
                        vx = vx_cmd
                        vy = float(np.clip(-1.2 * ey, -0.22, 0.22))
                        wz = float(np.clip(1.6 * eyaw, -0.65, 0.65))
                    elif phase == "turn":
                        # Turn toward -pi/2 while staying near (-6.20, 1.95) and easing south
                        eyaw = _wrap(-0.5 * math.pi - yaw)
                        if abs(eyaw) < math.radians(12.0):
                            phase = "arm2"
                        ex_w = -6.20 - pos[0]
                        ey_w = 1.88 - pos[1]
                        c, s = math.cos(yaw), math.sin(yaw)
                        vx_b = c * ex_w + s * ey_w
                        vy_b = -s * ex_w + c * ey_w
                        vx = float(np.clip(0.22 + 0.6 * vx_b, 0.05, 0.35))
                        vy = float(np.clip(0.8 * vy_b, -0.22, 0.22))
                        wz = float(np.clip(1.8 * eyaw, -0.75, 0.75))
                    else:
                        # Arm 2 south: X=-6.20, Y -> 0.05, heading -pi/2
                        ex = -6.20 - pos[0]
                        eyaw = _wrap(-0.5 * math.pi - yaw)
                        # At yaw = -pi/2: +X_body = -Y_world, +Y_body = +X_world
                        vx = vx_cmd
                        vy = float(np.clip(1.2 * ex, -0.22, 0.22))
                        wz = float(np.clip(1.6 * eyaw, -0.65, 0.65))

                adapter.step_proprio(VelocityCmd(vx, vy, wz))
                rec = truth.record_from_runner(runner)
                t_done = float(runner.data.time)
                feet = _get_foot_world_positions(runner)

                if -6.68 <= pos[0] <= -5.70 and 1.45 <= pos[1] <= 2.45:
                    corner_entered = True

                # Check foot trapping: foot sphere center z < 0.080m (bottom z < 0.056m, >45mm below gravel/wood tops!)
                any_low_pit = False
                any_low_corner = False
                worst_foot = None
                for fn, fpos in feet.items():
                    fx, fy, fz = float(fpos[0]), float(fpos[1]), float(fpos[2])
                    if _is_in_pit_interior(fx, fy):
                        min_foot_z_any_pit = min(min_foot_z_any_pit, fz)
                        if fz < 0.080:
                            any_low_pit = True
                    if _is_in_corner_seam_band(fx, fy):
                        min_foot_z_corner = min(min_foot_z_corner, fz)
                        if fz < 0.085:
                            any_low_corner = True
                            if worst_foot is None or fz < worst_foot[3]:
                                worst_foot = (fn, fx, fy, fz)
                if any_low_pit:
                    low_foot_ticks += 1
                if any_low_corner:
                    corner_low_foot_ticks += 1
                    if corner_low_foot_ticks >= 4:
                        trapped = True
                        if not trapped_detail and worst_foot is not None:
                            trapped_detail = (
                                f"{worst_foot[0]} dropped to z={worst_foot[3]*1000:.1f}mm "
                                f"(bottom={(worst_foot[3]-XZ2_FOOT_RADIUS_M)*1000:.1f}mm) "
                                f"at ({worst_foot[1]:.3f},{worst_foot[2]:.3f}) t={t_done:.2f}s"
                            )
                        if (
                            capture_trap_dir is not None
                            and trap_shots_saved < max_trap_shots
                            and not trap_shot_taken_this_trial
                            and worst_foot is not None
                            and worst_foot[3] < 0.070
                        ):
                            trap_shots_saved += 1
                            trap_shot_taken_this_trial = True
                            shot_p = capture_trap_dir / f"pre_fix_leg_trapped_{trap_shots_saved}.png"
                            _render_robot_trap_shot(
                                runner,
                                shot_p,
                                f"PRE-FIX LEG TRAPPED IN CORNER SEAM (Trial {tid}, t={t_done:.2f}s)",
                                f"{worst_foot[0]} center z={worst_foot[3]*1000:.1f}mm (bottom={(worst_foot[3]-0.024)*1000:.1f}mm) at ({worst_foot[1]:.3f},{worst_foot[2]:.3f})",
                            )

                if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                    fell = True
                    if (
                        capture_trap_dir is not None
                        and trap_shots_saved < max_trap_shots
                        and not trap_shot_taken_this_trial
                        and corner_low_foot_ticks >= 2
                    ):
                        trap_shots_saved += 1
                        trap_shot_taken_this_trial = True
                        shot_p = capture_trap_dir / f"pre_fix_leg_trapped_{trap_shots_saved}.png"
                        _render_robot_trap_shot(
                            runner,
                            shot_p,
                            f"PRE-FIX FALL AFTER CORNER SEAM TRAP (Trial {tid}, t={t_done:.2f}s)",
                            trapped_detail or f"min_corner_foot_z={min_foot_z_corner*1000:.1f}mm",
                        )
                    break

                # Success: cleared south exit wall (y < 0.20, all 4 feet cleared pit_wall_bot y=0.45)
                if pos[1] <= 0.15 and -6.60 <= pos[0] <= -5.80:
                    fcheck = arena_feet(runner, "rough_pit")
                    if fcheck["cleared"] and fcheck["in_bounds"]:
                        passed = True
                        break

            trials.append(
                {
                    "trial": tid,
                    "passed": passed and not fell,
                    "fell": fell,
                    "trapped_in_corner_seam": trapped,
                    "corner_low_foot_ticks": corner_low_foot_ticks,
                    "low_foot_ticks_any_pit": low_foot_ticks,
                    "min_foot_z_corner_mm": round(min_foot_z_corner * 1000.0, 1) if min_foot_z_corner < 5.0 else None,
                    "min_foot_z_pit_mm": round(min_foot_z_any_pit * 1000.0, 1) if min_foot_z_any_pit < 5.0 else None,
                    "trapped_detail": trapped_detail,
                    "elapsed_s": round(t_done, 2),
                    "final_pos": [round(float(v), 3) for v in runner.data.qpos[:3]],
                    "corner_entered": corner_entered,
                }
            )
            print(
                f"  [gait t{tid:02d}] pass={int(passed and not fell)} fell={int(fell)} "
                f"trap={int(trapped)} corner_min_z={trials[-1]['min_foot_z_corner_mm']}mm "
                f"t={t_done:.2f}s end={trials[-1]['final_pos']} {trapped_detail}",
                flush=True,
            )
    finally:
        adapter.close()
        runner.close()

    n_pass = sum(1 for t in trials if t["passed"])
    n_fell = sum(1 for t in trials if t["fell"])
    n_trap = sum(1 for t in trials if t["trapped_in_corner_seam"])
    pass_times = [t["elapsed_s"] for t in trials if t["passed"]]
    summary = {
        "kind": "pure_policy_gait_probe",
        "xml_path": str(xml_path),
        "n_trials": n_trials,
        "vx_cmd": vx_cmd,
        "passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, n_trials), 1),
        "falls": n_fell,
        "corner_seam_traps": n_trap,
        "trap_rate_pct": round(100.0 * n_trap / max(1, n_trials), 1),
        "median_pass_time_s": round(float(np.median(pass_times)), 2) if pass_times else None,
        "trials": trials,
    }
    print("GAIT_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "trials"}))
    return summary


def run_fsm_bench(
    xml_path: Path,
    n_trials: int,
    seed: int = 202706,
    capture_trap_dir: Path | None = None,
    max_trap_shots: int = 2,
    spawn_x_center: float = -4.02,
    noise_preset: str = "ideal",
) -> dict[str, Any]:
    """Full RoughPit vision + C++ RoughPitSkillFSM closed-loop benchmark (exact Stage 6 protocol)."""
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene=xml_path,
        camera_cfg=cam_cfg,
        enable_camera=True,
    )
    truth = TruthLogger(purpose="evaluation_only")
    trials = []
    trap_shots_saved = 0
    t0_penetrations = 0
    try:
        for tid in range(n_trials):
            if noise_preset == "ideal":
                adapter = make_sensor_adapter(runner, None, include_rgb_for_vis=False)
            else:
                ncfg = D435iNoiseConfig.from_preset(
                    noise_preset, seed=seed, scenario_id=9, trial_id=tid
                )
                adapter = make_sensor_adapter(runner, ncfg, include_rgb_for_vis=False)
            rng = np.random.default_rng(seed + tid * 97 + int(ObstacleType.ROUGH_PIT) * 10000)
            dx = float(rng.uniform(-0.18, 0.22))
            dy = float(rng.uniform(-0.16, 0.16))
            dyaw = math.radians(float(rng.uniform(-8.0, 8.0)))
            spawn = (spawn_x_center + dx, 1.95 + dy, 0.306)
            yaw0 = math.pi + dyaw
            spec = MissionStageSpec(
                ObstacleType.ROUGH_PIT,
                1.48,
                0.95,
                arm2_length_m=1.48,
                l_turn_deg=90.0,
                timeout_s=35.0,
            )
            odom = CppLegOdomEstimator()
            mgr = CppMissionManager([spec])
            adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=_yaw_quat(yaw0))
            truth.clear()

            # Audit t=0 obstacle interpenetration (foot/shank vs non-floor geoms)
            t0_obs_pen = False
            for ci in range(int(runner.data.ncon)):
                con = runner.data.contact[ci]
                g1 = mujoco.mj_id2name(runner.model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1)) or ""
                g2 = mujoco.mj_id2name(runner.model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2)) or ""
                if float(con.dist) < -0.005 and "floor" not in g1 and "floor" not in g2:
                    if ("link_collision" in g1 and "link_collision" not in g2) or (
                        "link_collision" in g2 and "link_collision" not in g1
                    ):
                        t0_obs_pen = True
                        break
            if t0_obs_pen:
                t0_penetrations += 1

            cmd = VelocityCmd()
            fell = False
            completed = False
            mout = None
            min_foot_z_corner = 9.9
            corner_low_ticks = 0
            trapped = False
            trapped_detail = ""
            trap_shot_taken = False

            for k in range(1250):
                pkt = adapter.step(VelocityCmd() if k < 20 else cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                rec = truth.record_from_runner(runner)
                fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))

                feet = _get_foot_world_positions(runner)
                worst_foot = None
                for fn, fpos in feet.items():
                    fx, fy, fz = float(fpos[0]), float(fpos[1]), float(fpos[2])
                    if _is_in_corner_seam_band(fx, fy):
                        min_foot_z_corner = min(min_foot_z_corner, fz)
                        if fz < 0.085 and (worst_foot is None or fz < worst_foot[3]):
                            worst_foot = (fn, fx, fy, fz)
                if worst_foot is not None:
                    corner_low_ticks += 1
                    if corner_low_ticks >= 4:
                        trapped = True
                        if not trapped_detail:
                            trapped_detail = (
                                f"{worst_foot[0]} z={worst_foot[3]*1000:.1f}mm "
                                f"at ({worst_foot[1]:.3f},{worst_foot[2]:.3f}) t={pkt.sim_time_s:.2f}s"
                            )
                        if (
                            capture_trap_dir is not None
                            and trap_shots_saved < max_trap_shots
                            and not trap_shot_taken
                            and worst_foot[3] < 0.070
                        ):
                            trap_shots_saved += 1
                            trap_shot_taken = True
                            _render_robot_trap_shot(
                                runner,
                                capture_trap_dir / f"pre_fix_fsm_trapped_{trap_shots_saved}.png",
                                f"PRE-FIX FSM LEG TRAPPED IN CORNER SEAM (Trial {tid}, t={pkt.sim_time_s:.2f}s)",
                                trapped_detail,
                            )

                if k < 20:
                    continue
                mout = mgr.step(pkt, ost)
                cmd = mout.cmd
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    completed = True
                    break
                if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    break

            exit_reached = arena_exit_reached("rough_pit", rec.pos_world_m)
            fcheck = arena_feet(runner, "rough_pit")
            passed = bool(completed and not fell and exit_reached and fcheck["cleared"] and fcheck["in_bounds"])
            st_name = mout.mission_state.name if mout else "NONE"
            hr_name = mout.hold_reason.name if mout else "NONE"
            attr = mout.failure_attribution.label if mout else "none"
            elapsed_s = float(runner.data.time)
            trials.append(
                {
                    "trial": tid,
                    "spawn": [round(float(v), 4) for v in spawn],
                    "yaw0_deg": round(math.degrees(yaw0), 2),
                    "t0_obstacle_penetration": t0_obs_pen,
                    "passed": passed,
                    "fell": fell,
                    "completed": completed,
                    "exit_reached": exit_reached,
                    "feet_cleared": bool(fcheck["cleared"]),
                    "feet_in_bounds": bool(fcheck["in_bounds"]),
                    "state": st_name,
                    "hold_reason": hr_name,
                    "attribution": "none" if passed else ("gait_fail" if fell else attr),
                    "trapped_in_corner_seam": trapped,
                    "corner_low_ticks": corner_low_ticks,
                    "min_foot_z_corner_mm": round(min_foot_z_corner * 1000.0, 1) if min_foot_z_corner < 5.0 else None,
                    "trapped_detail": trapped_detail,
                    "elapsed_s": round(elapsed_s, 2),
                    "final_pos": [round(float(v), 3) for v in rec.pos_world_m],
                }
            )
            print(
                f"  [fsm t{tid:02d}] pass={int(passed)} fell={int(fell)} trap={int(trapped)} pen0={int(t0_obs_pen)} "
                f"st={st_name} hr={hr_name} cminZ={trials[-1]['min_foot_z_corner_mm']}mm "
                f"t={elapsed_s:.2f}s end={trials[-1]['final_pos']}",
                flush=True,
            )
            mgr.close()
            odom.close()
            adapter.close()
    finally:
        runner.close()

    n_pass = sum(1 for t in trials if t["passed"])
    n_fell = sum(1 for t in trials if t["fell"])
    n_trap = sum(1 for t in trials if t["trapped_in_corner_seam"])
    pass_times = [t["elapsed_s"] for t in trials if t["passed"]]
    hold_counts: dict[str, int] = {}
    for t in trials:
        if not t["passed"]:
            key = f"{t['state']}:{t['hold_reason']}"
            if t["fell"]:
                key += "+FELL"
            if t["trapped_in_corner_seam"]:
                key += "+SEAM_TRAP"
            hold_counts[key] = hold_counts.get(key, 0) + 1
    summary = {
        "kind": "rough_pit_vision_fsm",
        "xml_path": str(xml_path),
        "noise_preset": noise_preset,
        "spawn_x_center": spawn_x_center,
        "t0_obstacle_penetrations": t0_penetrations,
        "n_trials": n_trials,
        "passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, n_trials), 1),
        "falls": n_fell,
        "corner_seam_traps": n_trap,
        "trap_rate_pct": round(100.0 * n_trap / max(1, n_trials), 1),
        "median_pass_time_s": round(float(np.median(pass_times)), 2) if pass_times else None,
        "failure_breakdown": hold_counts,
        "trials": trials,
    }
    print("FSM_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "trials"}))
    return summary


def record_vision_debug_video(
    xml_path: Path,
    out_mp4: Path,
    trial_id: int,
    label: str,
    mode: str = "fsm",
    seed: int = 202706,
    vx_cmd: float = 0.45,
    spawn_x_center: float = -4.02,
) -> dict[str, Any]:
    """
    Record H.264 comparison video with REAL VisionDebugProcessor overlay on depth + 3rd-person chase + top-down corner cam!
    """
    import imageio_ffmpeg

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene=xml_path,
        camera_cfg=cam_cfg,
        enable_camera=True,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=True)
    vdbg = VisionDebugProcessor()
    truth = TruthLogger(purpose="evaluation_only")
    odom = CppLegOdomEstimator()

    # Canvas: 1280 x 720 H.264 (yuv420p)
    W, H = 1280, 720
    writer_gen = imageio_ffmpeg.write_frames(
        str(out_mp4),
        (W, H),
        fps=25.0,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "20", "-preset", "fast", "-movflags", "+faststart"],
    )
    writer_gen.send(None)

    def _write_bgr(frame_bgr: np.ndarray) -> None:
        writer_gen.send(np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))

    runner.model.vis.global_.offwidth = max(int(runner.model.vis.global_.offwidth), 1280)
    runner.model.vis.global_.offheight = max(int(runner.model.vis.global_.offheight), 960)
    rend_chase = mujoco.Renderer(runner.model, height=360, width=640)
    rend_corner = mujoco.Renderer(runner.model, height=360, width=640)

    if mode == "fsm":
        rng = np.random.default_rng(seed + trial_id * 97 + int(ObstacleType.ROUGH_PIT) * 10000)
        dx = float(rng.uniform(-0.18, 0.22))
        dy = float(rng.uniform(-0.16, 0.16))
        dyaw = math.radians(float(rng.uniform(-8.0, 8.0)))
        spawn = (spawn_x_center + dx, 1.95 + dy, 0.306)
        yaw0 = math.pi + dyaw
        spec = MissionStageSpec(
            ObstacleType.ROUGH_PIT, 1.48, 0.95, arm2_length_m=1.48, l_turn_deg=90.0, timeout_s=35.0
        )
        mgr = CppMissionManager([spec])
        max_steps = 1250
    else:
        rng = np.random.default_rng(seed + trial_id * 131)
        dx = float(rng.uniform(-0.12, 0.12))
        dy = float(rng.uniform(-0.12, 0.12))
        dyaw = math.radians(float(rng.uniform(-6.0, 6.0)))
        spawn = (-4.25 + dx, 1.95 + dy, 0.306)
        yaw0 = math.pi + dyaw
        mgr = None
        max_steps = 1100

    adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=_yaw_quat(yaw0))
    vdbg.reset()
    truth.clear()

    cmd = VelocityCmd()
    fell = False
    passed = False
    trapped = False
    corner_low_ticks = 0
    min_foot_z_corner = 9.9
    phase = "arm1"
    st_text = "INIT"
    last_depth_overlay = np.zeros((240, 424, 3), dtype=np.uint8)
    foot_z_hist: list[tuple[float, float]] = []

    try:
        for k in range(max_steps):
            pkt = adapter.step(VelocityCmd() if k < 20 else cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(runner)
            pos = runner.data.qpos[:3].copy()
            yaw = _quat_to_yaw(runner.data.qpos[3:7])

            feet = _get_foot_world_positions(runner)
            min_fz_now = min(float(v[2]) for v in feet.values()) if feet else 0.0
            foot_z_hist.append((pkt.sim_time_s, min_fz_now))
            worst_corner = None
            for fn, fpos in feet.items():
                if _is_in_corner_seam_band(float(fpos[0]), float(fpos[1])):
                    min_foot_z_corner = min(min_foot_z_corner, float(fpos[2]))
                    if float(fpos[2]) < 0.085 and (worst_corner is None or float(fpos[2]) < worst_corner[3]):
                        worst_corner = (fn, float(fpos[0]), float(fpos[1]), float(fpos[2]))
            if worst_corner is not None:
                corner_low_ticks += 1
                if corner_low_ticks >= 4:
                    trapped = True

            if k >= 20:
                if mgr is not None:
                    mout = mgr.step(pkt, ost)
                    cmd = mout.cmd
                    st_text = f"{mout.mission_state.name} ({mout.hold_reason.name})"
                    if mout.mission_state == MissionState.MISSION_COMPLETE:
                        fcheck = arena_feet(runner, "rough_pit")
                        passed = bool(
                            not fell
                            and arena_exit_reached("rough_pit", rec.pos_world_m)
                            and fcheck["cleared"]
                            and fcheck["in_bounds"]
                        )
                    elif mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                        pass
                else:
                    if phase == "arm1":
                        if pos[0] <= -6.02:
                            phase = "turn"
                        ey = 1.95 - pos[1]
                        eyaw = _wrap(math.pi - yaw)
                        cmd = VelocityCmd(
                            vx_cmd,
                            float(np.clip(-1.2 * ey, -0.22, 0.22)),
                            float(np.clip(1.6 * eyaw, -0.65, 0.65)),
                        )
                    elif phase == "turn":
                        eyaw = _wrap(-0.5 * math.pi - yaw)
                        if abs(eyaw) < math.radians(12.0):
                            phase = "arm2"
                        ex_w, ey_w = -6.20 - pos[0], 1.88 - pos[1]
                        c, s = math.cos(yaw), math.sin(yaw)
                        cmd = VelocityCmd(
                            float(np.clip(0.22 + 0.6 * (c * ex_w + s * ey_w), 0.05, 0.35)),
                            float(np.clip(0.8 * (-s * ex_w + c * ey_w), -0.22, 0.22)),
                            float(np.clip(1.8 * eyaw, -0.75, 0.75)),
                        )
                    else:
                        ex = -6.20 - pos[0]
                        eyaw = _wrap(-0.5 * math.pi - yaw)
                        cmd = VelocityCmd(
                            vx_cmd,
                            float(np.clip(1.2 * ex, -0.22, 0.22)),
                            float(np.clip(1.6 * eyaw, -0.65, 0.65)),
                        )
                    st_text = f"GAIT_PROBE:{phase}"
                    if pos[1] <= 0.15 and -6.60 <= pos[0] <= -5.80:
                        fcheck = arena_feet(runner, "rough_pit")
                        if fcheck["cleared"] and fcheck["in_bounds"]:
                            passed = True

            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                fell = True

            # Update REAL VisionDebugProcessor on every depth frame (ZERO GT!)
            if pkt.depth_frame is not None:
                oyaw = _quat_to_yaw(np.asarray(ost.quat_odom_body_wxyz))
                vdbg.process_frame(
                    depth_frame=pkt.depth_frame,
                    imu=pkt.imu,
                    odom=ost,
                    odom_map_pose=(float(ost.pos_odom[0]), float(ost.pos_odom[1]), oyaw),
                    mode="skill_rough_pit",
                    preset_id="rough_pit",
                    fsm_state_name=st_text,
                    drop_active=False,
                    nan_active=False,
                    active_obstacle_type=ObstacleType.ROUGH_PIT,
                )
                d = pkt.depth_frame.depth_m
                vm = pkt.depth_frame.valid_mask & np.isfinite(d)
                norm = np.clip((np.nan_to_num(d, nan=3.5) - 0.28) / (3.5 - 0.28), 0.0, 1.0)
                depth_u8 = (255.0 * (1.0 - norm)).astype(np.uint8)
                depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
                depth_bgr[~vm] = (22, 18, 30)
                depth_rgb = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)
                ov_rgb = vdbg.render_overlay(depth_rgb, is_depth=True)
                last_depth_overlay = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR)

            # Write frame every 2 control steps (25 Hz)
            if k % 2 == 0:
                canvas = np.full((H, W, 3), (16, 19, 25), dtype=np.uint8)

                # Top-left: 3rd-person chase cam
                c_chase = mujoco.MjvCamera()
                c_chase.type = mujoco.mjtCamera.mjCAMERA_FREE
                c_chase.lookat[:] = [float(pos[0]), float(pos[1]), 0.16]
                c_chase.distance = 1.65
                c_chase.azimuth = math.degrees(yaw) + 150.0
                c_chase.elevation = -28.0
                rend_chase.update_scene(runner.data, camera=c_chase)
                img_chase = cv2.cvtColor(rend_chase.render(), cv2.COLOR_RGB2BGR)
                canvas[0:360, 0:640] = img_chase
                cv2.rectangle(canvas, (0, 0), (640, 30), (14, 18, 24), -1)
                cv2.putText(canvas, f"{label} | t={pkt.sim_time_s:5.2f}s | {st_text}", (10, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 240, 170) if not fell else (80, 90, 255), 1, cv2.LINE_AA)

                # Top-right: Fixed corner seam zoom cam
                c_cor = mujoco.MjvCamera()
                c_cor.type = mujoco.mjtCamera.mjCAMERA_FREE
                c_cor.lookat[:] = [-6.20, 1.95, 0.08]
                c_cor.distance = 1.35
                c_cor.azimuth = -45.0
                c_cor.elevation = -38.0
                rend_corner.update_scene(runner.data, camera=c_cor)
                img_cor = cv2.cvtColor(rend_corner.render(), cv2.COLOR_RGB2BGR)
                canvas[0:360, 640:1280] = img_cor
                cv2.rectangle(canvas, (640, 0), (1280, 30), (14, 18, 24), -1)
                trap_txt = "SEAM TRAP DETECTED!" if trapped else f"Corner Seam Cam | minZ={min_foot_z_corner*1000:.1f}mm" if min_foot_z_corner < 5.0 else "Corner Seam Cam"
                cv2.putText(canvas, trap_txt, (652, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                            (70, 85, 255) if trapped else (230, 238, 245), 1, cv2.LINE_AA)

                # Bottom-left: REAL VisionDebugProcessor depth overlay (scaled cleanly to 640x360)
                ov_scaled = cv2.resize(last_depth_overlay, (640, 360), interpolation=cv2.INTER_NEAREST)
                canvas[360:720, 0:640] = ov_scaled

                # Bottom-right: Live telemetry + foot Z chart (showing real seam drop vs 100mm pit bed)
                px0, py0 = 656, 386
                vstate = vdbg.get_state_dict()
                lines = [
                    f"MODE: {mode.upper()} | TRIAL: {trial_id} | XML: {xml_path.name}",
                    f"POS: ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f})  YAW: {math.degrees(yaw):+6.1f} deg",
                    f"CMD: vx={cmd.vx:+.2f} vy={cmd.vy:+.2f} wz={cmd.wz:+.2f}",
                    f"VISION: {vstate['detector_name']} [{vstate['status']}] conf={vstate['confidence']:.2f} walls={vstate.get('extra_metrics',{}).get('walls_detected')}",
                    f"FEET Z (mm): " + "  ".join(f"{fn}={fp[2]*1000:4.0f}" for fn, fp in sorted(feet.items())),
                    f"STATUS: {'FELL' if fell else ('PASS' if passed else ('TRAPPED' if trapped else 'RUNNING'))}",
                ]
                for i, line in enumerate(lines):
                    col = (230, 236, 244)
                    if i == 5:
                        col = (80, 90, 255) if (fell or trapped) else ((85, 235, 130) if passed else (250, 210, 80))
                    cv2.putText(canvas, line[:66], (px0, py0 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

                # Mini plot of min(foot_z) over time (reference line at 100mm = gravel bottom top)
                gx0, gy0, gw, gh = 664, 540, 590, 155
                cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (28, 34, 44), -1)
                cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (80, 90, 110), 1)
                # y-axis: 0mm to 200mm
                def _zy(z_m: float) -> int:
                    return int(gy0 + gh - np.clip(z_m / 0.20, 0.0, 1.0) * gh)
                cv2.line(canvas, (gx0, _zy(0.10)), (gx0 + gw, _zy(0.10)), (80, 140, 80), 1)
                cv2.line(canvas, (gx0, _zy(0.08)), (gx0 + gw, _zy(0.08)), (60, 70, 210), 1)
                cv2.putText(canvas, "Min Foot Center Z (mm) | Green=100mm bed, Red=80mm trap", (gx0 + 6, gy0 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 200, 215), 1, cv2.LINE_AA)
                if len(foot_z_hist) >= 2:
                    t_max = max(5.0, foot_z_hist[-1][0])
                    pts_g = [
                        (int(gx0 + (th / t_max) * (gw - 8) + 4), _zy(zh))
                        for th, zh in foot_z_hist[-400:]
                    ]
                    for j in range(1, len(pts_g)):
                        cv2.line(canvas, pts_g[j - 1], pts_g[j], (90, 210, 255), 2, cv2.LINE_AA)

                _write_bgr(canvas)

            done = fell or passed
            if mgr is not None and k >= 20:
                if mout.mission_state in (MissionState.MISSION_COMPLETE, MissionState.SAFETY_HOLD, MissionState.FAILED):
                    done = True
            if done:
                # Hold 15 extra frames of end-state for readability
                for _ in range(15):
                    _write_bgr(canvas)
                break
    finally:
        writer_gen.close()
        rend_chase.close()
        rend_corner.close()
        if mgr is not None:
            mgr.close()
        odom.close()
        vdbg.close()
        adapter.close()
        runner.close()

    res = {
        "video": str(out_mp4),
        "mode": mode,
        "trial_id": trial_id,
        "passed": passed,
        "fell": fell,
        "trapped": trapped,
        "min_foot_z_corner_mm": round(min_foot_z_corner * 1000.0, 1) if min_foot_z_corner < 5.0 else None,
        "final_state": st_text,
    }
    print("VIDEO_RESULT:", json.dumps(res))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("render-closeups")
    p1.add_argument("--xml", type=Path, default=REPO_ROOT / "inputs/Robocon2027.xml")
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--tag", type=str, required=True)

    p2 = sub.add_parser("bench-gait")
    p2.add_argument("--xml", type=Path, default=REPO_ROOT / "inputs/Robocon2027.xml")
    p2.add_argument("--n", type=int, default=10)
    p2.add_argument("--seed", type=int, default=202799)
    p2.add_argument("--vx", type=float, default=0.45)
    p2.add_argument("--trap-dir", type=Path, default=None)
    p2.add_argument("--out-json", type=Path, default=None)

    p3 = sub.add_parser("bench-fsm")
    p3.add_argument("--xml", type=Path, default=REPO_ROOT / "inputs/Robocon2027.xml")
    p3.add_argument("--n", type=int, default=20)
    p3.add_argument("--seed", type=int, default=202706)
    p3.add_argument("--trap-dir", type=Path, default=None)
    p3.add_argument("--out-json", type=Path, default=None)
    p3.add_argument("--spawn-x-center", type=float, default=-4.02)
    p3.add_argument("--noise", type=str, default="ideal", choices=["ideal", "d435i_nominal", "d435i_harsh"])

    p4 = sub.add_parser("record-video")
    p4.add_argument("--xml", type=Path, default=REPO_ROOT / "inputs/Robocon2027.xml")
    p4.add_argument("--out", type=Path, required=True)
    p4.add_argument("--trial", type=int, default=0)
    p4.add_argument("--label", type=str, required=True)
    p4.add_argument("--mode", choices=["fsm", "gait"], default="fsm")
    p4.add_argument("--seed", type=int, default=202706)
    p4.add_argument("--vx", type=float, default=0.45)
    p4.add_argument("--spawn-x-center", type=float, default=-4.02)

    args = parser.parse_args()
    if args.cmd == "render-closeups":
        render_closeups(args.xml, args.out_dir, args.tag)
    elif args.cmd == "bench-gait":
        res = run_gait_probe(args.xml, args.n, args.seed, args.vx, args.trap_dir)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2))
    elif args.cmd == "bench-fsm":
        res = run_fsm_bench(
            args.xml,
            args.n,
            args.seed,
            args.trap_dir,
            spawn_x_center=args.spawn_x_center,
            noise_preset=args.noise,
        )
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2))
    elif args.cmd == "record-video":
        record_vision_debug_video(
            args.xml,
            args.out,
            args.trial,
            args.label,
            args.mode,
            args.seed,
            args.vx,
            spawn_x_center=args.spawn_x_center,
        )


if __name__ == "__main__":
    main()
