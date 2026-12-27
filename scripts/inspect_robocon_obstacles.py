#!/usr/bin/env python3
"""
ROBOCON 2027 全场地 10 类主要障碍物 TP 巡检与交叉混淆负例验证脚本。

功能：
- 支持 `--obstacle <name>` 或 `--all`（默认 `--all`）：依次将 XZ2 传送（TP）到 `inputs/Robocon2027.xml`
  中全部 10 类障碍物前方（仅脚本侧用于布置测试视角，导航检测器严格只接收白名单 DepthFrame + IMU！）；
- 为每个障碍渲染：**上帝俯视实景图 + D435i 第一人称深度拟合叠图 + C++17 几何校验 verdict 与放行/动作门控标签**；
- 强制校验 4 组经典交叉混淆负例零误锁：
  1. 宽方平台 vs 独木桥 -> REJECT；
  2. 台阶 vs 斜坡（联合互斥留出误差比）-> 严判 STAIRS，绝不误锁 RAMP；
  3. 限高框侧面双 0.38m 窄洞 / 实心高墙 vs 限高框 -> REJECT；
  4. 纯 NaN 无回波 vs 高台断口 / 轮胎阵误认梅花桩 -> REJECT；
- 产出高清巡检总览图 `reports/stage6_preview/stage6_all_obstacles_tp.png` 与 JSON 报告。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from quad_nav import (
    ActionGateLabel,
    BridgeDetectorConfig,
    CppBridgeDetector,
    CppExtObstacleDetector,
    CppPoleSlalomDetector,
    CppRampStairsDetector,
    CppRoughPitDetector,
    DepthFrame,
    EvidenceStatus,
    ObstacleType,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig

POLICY_ONNX = Path(
    os.environ.get("QUAD_NAV_POLICY_ONNX", str(REPO_ROOT / "inputs" / "policy.onnx"))
).expanduser().resolve()
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
DETECTOR_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
OUT_DIR = REPO_ROOT / "reports" / "stage6_preview"


def _yaw_to_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _project_bg_to_uv(
    p_bg: np.ndarray,
    R_bg_b: np.ndarray,
    T_bc: np.ndarray,
    K: np.ndarray,
) -> tuple[int, int] | None:
    R_bg_opt = R_bg_b @ T_bc[:3, :3]
    cam_bg = R_bg_b @ T_bc[:3, 3]
    p_opt = R_bg_opt.T @ (np.asarray(p_bg, dtype=np.float64) - cam_bg)
    if p_opt[2] <= 0.05:
        return None
    u = K[0, 0] * (p_opt[0] / p_opt[2]) + K[0, 2]
    v = K[1, 1] * (p_opt[1] / p_opt[2]) + K[1, 2]
    return int(round(u)), int(round(v))


def _render_birds_eye(
    runner: MuJoCoSim2SimRunner,
    renderer: mujoco.Renderer,
    lookat_xyz: tuple[float, float, float],
    distance: float = 3.2,
    azimuth: float = -90.0,
) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(lookat_xyz, dtype=np.float64)
    cam.distance = float(distance)
    cam.elevation = -62.0
    cam.azimuth = float(azimuth)
    renderer.update_scene(runner.data, camera=cam)
    return renderer.render().copy()


def _colorize_depth(frame: DepthFrame) -> np.ndarray:
    span = max(1e-6, frame.max_depth_m - frame.min_depth_m)
    norm = (frame.depth_m - frame.min_depth_m) / span
    norm_u8 = np.clip(np.nan_to_num(norm, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO)
    vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    vis[~frame.valid_mask] = np.array([34, 20, 44], dtype=np.uint8)
    return vis


def _draw_bg_point(vis: np.ndarray, p_bg: np.ndarray, R_bg_b: np.ndarray, frame: DepthFrame, color, r: int = 5, label: str = "") -> None:
    uv = _project_bg_to_uv(p_bg, R_bg_b, frame.T_BC, frame.K)
    if uv is None:
        return
    u, v = uv
    if 0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]:
        cv2.circle(vis, (u, v), r, color, -1, cv2.LINE_AA)
        cv2.circle(vis, (u, v), r + 1, (15, 15, 15), 1, cv2.LINE_AA)
        if label:
            cv2.putText(vis, label, (u + 6, max(14, v - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


# TP inspection specs on inputs/Robocon2027.xml (for visualization/verification spawning ONLY!)
OBSTACLE_TP_SPECS: list[dict] = [
    {
        "name": "narrow_bridge",
        "title": "1. Narrow Bridge (0.40x0.10x3.00m)",
        "spawn": (0.55, 2.00, 0.306),
        "yaw": math.pi,
        "lookat": (-1.30, 2.00, 0.15),
        "dist": 3.8,
        "azim": 90.0,
        "kind": "bridge",
    },
    {
        "name": "l_piles_slalom",
        "title": "2. 6x L-Piles Slalom (d=0.10m, p=0.90m)",
        "spawn": (2.20, -2.00, 0.306),
        "yaw": 0.0,
        "lookat": (4.40, -1.60, 0.10),
        "dist": 4.4,
        "azim": -90.0,
        "kind": "poles",
    },
    {
        "name": "ramp",
        "title": "3. 20 deg Ramp DOWN (from platform_09, H=0.36m)",
        "spawn": (-6.20, -1.96, 0.666),
        "yaw": 0.5 * math.pi,
        "lookat": (-6.20, -1.25, 0.25),
        "dist": 3.4,
        "azim": 180.0,
        "kind": "ramp",
    },
    {
        "name": "stairs",
        "title": "4. Stairs (rise=0.12, tread=0.32, W=0.80m)",
        "spawn": (-3.15, -2.00, 0.306),
        "yaw": math.pi,
        "lookat": (-4.20, -2.00, 0.25),
        "dist": 3.5,
        "azim": 90.0,
        "kind": "stairs",
    },
    {
        "name": "rough_pit",
        "title": "5. L-Rough Pit (Gravel/Wood + 0.15m Walls)",
        "spawn": (-3.80, 1.95, 0.306),
        "yaw": math.pi,
        "lookat": (-5.35, 1.55, 0.12),
        "dist": 4.2,
        "azim": 90.0,
        "kind": "rough_pit",
    },
    {
        "name": "high_wall",
        "title": "6. High Wall (W=0.80, H=0.30, t=0.08m)",
        "spawn": (0.00, 2.00, 0.306),
        "yaw": 0.0,
        "lookat": (0.95, 2.00, 0.20),
        "dist": 3.2,
        "azim": -90.0,
        "kind": "ext",
        "ext_type": ObstacleType.HIGH_WALL,
    },
    {
        "name": "limit_frame",
        "title": "7. Limit Frame (Clear 0.80x0.29m < 0.408m)",
        "spawn": (-0.45, -2.02, 0.306),
        "yaw": 0.0,
        "lookat": (0.65, -2.02, 0.25),
        "dist": 3.2,
        "azim": -90.0,
        "kind": "ext",
        "ext_type": ObstacleType.LIMIT_FRAME,
    },
    {
        "name": "platform_gap",
        "title": "8. Platform Gap (H=0.36m, Net Gap=0.36m)",
        "spawn": (-5.04, -2.00, 0.666),
        "yaw": math.pi,
        "lookat": (-5.65, -2.00, 0.38),
        "dist": 3.2,
        "azim": 90.0,
        "kind": "ext",
        "ext_type": ObstacleType.PLATFORM_GAP,
    },
    {
        "name": "stepping_stones",
        "title": "9. Stepping Stones (2x3 0.20x0.20x0.10m)",
        "spawn": (3.225, 2.00, 0.406),
        "yaw": 0.0,
        "lookat": (4.45, 2.00, 0.15),
        "dist": 3.6,
        "azim": -90.0,
        "kind": "ext",
        "ext_type": ObstacleType.STEPPING_STONES,
    },
    {
        "name": "tire_array",
        "title": "10. Tire Array (2x4 D=0.55, H=0.165m)",
        "spawn": (-0.10, -2.00, 0.306),
        "yaw": math.pi,
        "lookat": (-1.55, -2.00, 0.18),
        "dist": 3.8,
        "azim": 90.0,
        "kind": "ext",
        "ext_type": ObstacleType.TIRE_ARRAY,
    },
]


def _capture_settled_frame(
    adapter: SimSensorAdapter,
    spawn: tuple[float, float, float],
    yaw: float,
    settle_steps: int = 8,
):
    adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=_yaw_to_quat_wxyz(yaw))
    pkt = None
    for k in range(settle_steps):
        pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0), capture_camera_override=(k == settle_steps - 1))
    assert pkt is not None and pkt.depth_frame is not None
    return pkt


def inspect_all_obstacles(
    selected_names: list[str] | None = None,
    out_dir: Path = OUT_DIR,
    policy: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=policy or POLICY_ONNX,
        scene="robocon2027",
        camera_cfg=cam_cfg,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    bird_renderer = mujoco.Renderer(runner.model, height=240, width=320)

    bridge_det = CppBridgeDetector(BridgeDetectorConfig.from_yaml(DETECTOR_YAML))
    pole_det = CppPoleSlalomDetector()
    rs_det = CppRampStairsDetector()
    pit_det = CppRoughPitDetector()
    ext_det = CppExtObstacleDetector()

    specs = OBSTACLE_TP_SPECS
    if selected_names:
        wanted = set(selected_names)
        specs = [s for s in OBSTACLE_TP_SPECS if s["name"] in wanted]
        if not specs:
            raise ValueError(f"未匹配到障碍物名称: {selected_names}")

    results: list[dict] = []
    panel_pairs: list[tuple[dict, np.ndarray, np.ndarray, dict]] = []

    try:
        for sp in specs:
            pkt = _capture_settled_frame(adapter, sp["spawn"], sp["yaw"])
            frame = pkt.depth_frame
            imu = pkt.imu
            bird_rgb = _render_birds_eye(runner, bird_renderer, sp["lookat"], sp["dist"], sp["azim"])
            depth_vis = _colorize_depth(frame)

            info: dict = {"name": sp["name"], "title": sp["title"]}
            kind = sp["kind"]
            if kind == "bridge":
                bridge_det.reset()
                d = bridge_det.detect(frame, imu)
                info["verdict"] = d.verdict.name
                info["action_gate"] = "PASSABLE_WALK"
                info["passed"] = (d.verdict == EvidenceStatus.PASS)
                info["summary"] = f"W={d.width_m:.3f}m H={d.height_m:.3f}m yaw={math.degrees(d.axis_yaw_bg):+.1f}deg"
                if d.verdict == EvidenceStatus.PASS:
                    z_top = float(d.entrance_bg[2])
                    corners = [
                        np.array([d.left_edge_start_bg[0], d.left_edge_start_bg[1], z_top]),
                        np.array([d.left_edge_end_bg[0], d.left_edge_end_bg[1], z_top]),
                        np.array([d.right_edge_end_bg[0], d.right_edge_end_bg[1], z_top]),
                        np.array([d.right_edge_start_bg[0], d.right_edge_start_bg[1], z_top]),
                    ]
                    uvs = [_project_bg_to_uv(c, d.R_bg_b, frame.T_BC, frame.K) for c in corners]
                    if all(p is not None for p in uvs):
                        poly = np.array(uvs, dtype=np.int32)
                        ov = depth_vis.copy()
                        cv2.fillPoly(ov, [poly], (30, 235, 95))
                        depth_vis = cv2.addWeighted(depth_vis, 0.72, ov, 0.28, 0.0)
                        cv2.polylines(depth_vis, [poly], True, (255, 240, 40), 2, cv2.LINE_AA)
            elif kind == "poles":
                pole_det.reset()
                d = pole_det.detect(frame, imu)
                info["verdict"] = d.verdict.name
                info["action_gate"] = d.action_gate.name
                info["passed"] = (d.verdict == EvidenceStatus.PASS and d.num_poles >= 2)
                info["summary"] = (
                    f"poles={d.num_poles} pitch={d.measured_pitch_m:.3f}m "
                    f"up_clr={int(d.upstream_clear_verified)} A/C={int(d.circle_a_valid)}/{int(d.circle_c_valid)}"
                )
                for idx in range(d.num_poles):
                    p = np.array([d.pole_centers_bg[idx, 0], d.pole_centers_bg[idx, 1], d.ground_z_bg + 0.08])
                    _draw_bg_point(depth_vis, p, d.R_bg_b, frame, (50, 255, 100), 6, f"P{idx}")
                if d.circle_a_valid:
                    _draw_bg_point(depth_vis, np.array([d.circle_a_bg[0], d.circle_a_bg[1], d.ground_z_bg + 0.02]), d.R_bg_b, frame, (255, 210, 40), 7, "A")
                if d.circle_c_valid:
                    _draw_bg_point(depth_vis, np.array([d.circle_c_bg[0], d.circle_c_bg[1], d.ground_z_bg + 0.02]), d.R_bg_b, frame, (255, 110, 40), 7, "C")
            elif kind in ("ramp", "stairs"):
                rs_det.reset()
                d = rs_det.detect(frame, imu)
                expected_type = ObstacleType.RAMP if kind == "ramp" else ObstacleType.STAIRS
                info["verdict"] = d.verdict.name
                info["detected_type"] = d.detected_type.name
                info["action_gate"] = d.action_gate.name
                info["passed"] = (d.verdict == EvidenceStatus.PASS and d.detected_type == expected_type)
                if kind == "ramp":
                    info["passed"] = bool(info["passed"] and d.is_descending)
                    info["summary"] = f"RAMP_DOWN slope={d.slope_deg:.1f}deg W={d.width_m:.2f}m ent_x={d.entrance_bg[0]:.2f}m e_r/e_s={d.holdout_error_ratio:.2f}"
                else:
                    info["summary"] = (
                        f"STAIRS n={d.step_count} rise={d.step_rise_m:.3f}m tread={d.step_tread_m:.3f}m "
                        f"ratio={d.holdout_error_ratio:.2f}"
                    )
                _draw_bg_point(depth_vis, d.entrance_bg, d.R_bg_b, frame, (255, 240, 40), 7, "ENT")
            elif kind == "rough_pit":
                pit_det.reset()
                d = pit_det.detect(frame, imu)
                info["verdict"] = d.verdict.name
                info["action_gate"] = d.action_gate.name
                info["passed"] = (d.verdict == EvidenceStatus.PASS)
                info["summary"] = (
                    f"P90-P10={d.roughness_p90_p10_median_m*100:.1f}cm area={d.rough_area_m2:.2f}m2 "
                    f"W={d.inner_width_m:.2f}m walls={int(d.walls_detected)}"
                )
                _draw_bg_point(depth_vis, d.entrance_bg, d.R_bg_b, frame, (50, 255, 140), 7, "PIT")
                _draw_bg_point(depth_vis, np.array([d.rough_center_bg[0], d.rough_center_bg[1], d.ground_z_bg + 0.04]), d.R_bg_b, frame, (255, 210, 40), 6, "CTR")
            else:
                ext_det.reset()
                etype = sp["ext_type"]
                d = ext_det.detect(etype, frame, imu)
                info["verdict"] = d.verdict.name
                info["action_gate"] = d.action_gate.name
                info["passable_now"] = bool(d.passable_with_current_capability)
                info["passed"] = (d.verdict == EvidenceStatus.PASS and not d.passable_with_current_capability)
                info["summary"] = (
                    f"W={d.width_m:.2f}m H={d.height_m:.2f}m gp={d.gap_or_pitch_m:.2f}m "
                    f"rays={d.positive_ray_count} sub={d.num_sub_targets}"
                )
                _draw_bg_point(depth_vis, d.trigger_bg, d.R_bg_b, frame, (255, 90, 90), 7, "TRIG")
                for idx in range(d.num_sub_targets):
                    _draw_bg_point(depth_vis, d.sub_target_centers_bg[idx], d.R_bg_b, frame, (80, 255, 230), 5, f"{idx}")

            results.append(info)
            panel_pairs.append((sp, bird_rgb, depth_vis, info))

        # 4 classic cross-confusion negative checks (MUST ALL BE REJECT / ZERO FALSE LOCK!)
        negatives: dict[str, dict] = {}
        # Neg 1: Wide platform_08 (0.80x0.80m) must NOT be detected as narrow_bridge
        pkt_plat = _capture_settled_frame(adapter, (-5.04, -0.70, 0.306), -0.5 * math.pi)
        bridge_det.reset()
        d_neg_bridge = bridge_det.detect(pkt_plat.depth_frame, pkt_plat.imu)
        negatives["platform_vs_bridge"] = {
            "verdict": d_neg_bridge.verdict.name,
            "rejected": d_neg_bridge.verdict != EvidenceStatus.PASS,
        }

        # Neg 2: Stairs must NOT be detected as Ramp (joint competitive holdout >=30% lower)
        pkt_st = _capture_settled_frame(adapter, (-3.15, -2.00, 0.306), math.pi)
        rs_det.reset()
        d_neg_st = rs_det.detect(pkt_st.depth_frame, pkt_st.imu)
        negatives["stairs_vs_ramp"] = {
            "verdict": d_neg_st.verdict.name,
            "detected_type": d_neg_st.detected_type.name,
            "holdout_ratio": float(d_neg_st.holdout_error_ratio),
            "rejected_as_ramp": d_neg_st.detected_type != ObstacleType.RAMP,
        }

        # Neg 3A: Limit frame side twin 0.38m narrow holes -> REJECT as limit_frame
        pkt_side = _capture_settled_frame(adapter, (1.00, -0.55, 0.306), -0.5 * math.pi)
        ext_det.reset()
        d_neg_side = ext_det.detect(ObstacleType.LIMIT_FRAME, pkt_side.depth_frame, pkt_side.imu)
        # Neg 3B: Solid high_wall -> REJECT as limit_frame
        pkt_wall = _capture_settled_frame(adapter, (0.00, 2.00, 0.306), 0.0)
        ext_det.reset()
        d_neg_wall_as_frame = ext_det.detect(ObstacleType.LIMIT_FRAME, pkt_wall.depth_frame, pkt_wall.imu)
        negatives["side_holes_and_wall_vs_limit_frame"] = {
            "side_verdict": d_neg_side.verdict.name,
            "wall_as_frame_verdict": d_neg_wall_as_frame.verdict.name,
            "rejected": (d_neg_side.verdict != EvidenceStatus.PASS and d_neg_wall_as_frame.verdict != EvidenceStatus.PASS),
        }

        # Neg 4A: All-NaN gap injected on flat platform must NEVER be accepted as platform_gap
        pkt_gap = _capture_settled_frame(adapter, (-5.04, -2.00, 0.666), math.pi)
        nan_depth = np.full_like(pkt_gap.depth_frame.depth_m, np.nan)
        nan_mask = np.zeros_like(pkt_gap.depth_frame.valid_mask)
        nan_frame = DepthFrame(
            sim_time_s=pkt_gap.depth_frame.sim_time_s + 0.04,
            step_index=pkt_gap.depth_frame.step_index + 2,
            width=pkt_gap.depth_frame.width,
            height=pkt_gap.depth_frame.height,
            depth_m=nan_depth,
            valid_mask=nan_mask,
            K=pkt_gap.depth_frame.K,
            T_BC=pkt_gap.depth_frame.T_BC,
            min_depth_m=pkt_gap.depth_frame.min_depth_m,
            max_depth_m=pkt_gap.depth_frame.max_depth_m,
        )
        ext_det.reset()
        d_neg_nan_gap = ext_det.detect(ObstacleType.PLATFORM_GAP, nan_frame, pkt_gap.imu)
        # Neg 4B: Tire array must NOT be misclassified as stepping_stones (group=3 collision cylinders invisible)
        pkt_tire = _capture_settled_frame(adapter, (-0.10, -2.00, 0.306), math.pi)
        ext_det.reset()
        d_neg_tire_stones = ext_det.detect(ObstacleType.STEPPING_STONES, pkt_tire.depth_frame, pkt_tire.imu)
        negatives["nan_vs_gap_and_tires_vs_stones"] = {
            "nan_gap_verdict": d_neg_nan_gap.verdict.name,
            "nan_gap_rays": int(d_neg_nan_gap.positive_ray_count),
            "tires_as_stones_verdict": d_neg_tire_stones.verdict.name,
            "rejected": (d_neg_nan_gap.verdict != EvidenceStatus.PASS and d_neg_tire_stones.verdict != EvidenceStatus.PASS),
        }
    finally:
        bird_renderer.close()
        adapter.close()

    # Compose high-res overview figure: 5 rows x 2 obstacle cards (each card = Bird's-Eye | D435i Depth Fit)
    n_obs = len(panel_pairs)
    ncols = 2 if n_obs > 1 else 1
    nrows = (n_obs + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.5 if ncols == 2 else 9.0, 3.1 * nrows + 1.0), dpi=140)
    fig.patch.set_facecolor("#0f141e")
    if n_obs == 1:
        axes_flat = [axes]
    else:
        axes_flat = np.asarray(axes).ravel().tolist()

    for ax_idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#151c29")
        ax.axis("off")
        if ax_idx >= n_obs:
            continue
        sp, bird_rgb, depth_vis, info = panel_pairs[ax_idx]
        d_rs = cv2.resize(depth_vis, (320, 240), interpolation=cv2.INTER_AREA)
        sep = np.full((240, 6, 3), (30, 38, 54), dtype=np.uint8)
        combo = np.concatenate([bird_rgb, sep, d_rs], axis=1)
        ax.imshow(combo)

        passed = info["passed"]
        gate = info["action_gate"]
        badge_col = "#22c55e" if gate == "PASSABLE_WALK" and passed else (
            "#f59e0b" if passed else "#ef4444"
        )
        title_txt = f"{sp['title']}  |  {info['verdict']} [{gate}]"
        ax.set_title(title_txt, color=badge_col, fontsize=10.5, fontweight="bold", pad=5)
        ax.text(
            0.01, -0.09,
            f"Bird's-Eye (Left) + D435i Depth Fit (Right)  |  {info['summary']}",
            transform=ax.transAxes, color="#cbd5e1", fontsize=8.5, ha="left", va="top",
        )

    rejected_count = sum(bool(v.get("rejected", v.get("rejected_as_ramp", False))) for v in negatives.values())
    neg_ok = rejected_count == len(negatives) == 4
    obs_ok = bool(results) and all(r["passed"] for r in results)
    fig.suptitle(
        f"ROBOCON 2027 All-Obstacle TP Inspection ({sum(r['passed'] for r in results)}/{len(results)} PASS | "
        f"{rejected_count}/{len(negatives)} Cross-Confusion Negatives Rejected: {'OK' if neg_ok else 'FAIL'})",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.965])
    out_png = out_dir / "stage6_all_obstacles_tp.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)

    report = {
        "policy": str(policy or POLICY_ONNX),
        "rejected_count": rejected_count,
        "obstacles": results,
        "negatives": negatives,
        "all_obstacles_passed": obs_ok,
        "all_negatives_rejected": neg_ok,
        "preview_png": str(out_png),
    }
    out_json = out_dir / "stage6_all_obstacles_tp.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    global POLICY_ONNX
    parser = argparse.ArgumentParser(description="ROBOCON 2027 全障碍 TP 巡检与交叉混淆验证")
    parser.add_argument("--obstacle", action="append", default=None, help="指定单个障碍名称，可重复传参")
    parser.add_argument("--all", action="store_true", help="巡检全部 10 类障碍物（默认）")
    parser.add_argument("--policy", type=Path, default=POLICY_ONNX, help="指定底层步态策略 ONNX 路径")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    POLICY_ONNX = args.policy.expanduser().resolve()
    if not POLICY_ONNX.is_file():
        raise FileNotFoundError(f"策略文件不存在: {POLICY_ONNX}")
    os.environ["QUAD_NAV_POLICY_ONNX"] = str(POLICY_ONNX)

    selected = None if (args.all or not args.obstacle) else args.obstacle
    report = inspect_all_obstacles(selected_names=selected, out_dir=args.out_dir)
    for r in report["obstacles"]:
        print(f"  [{ 'PASS' if r['passed'] else 'FAIL' }] {r['name']:16s} | {r['verdict']:8s} | {r['action_gate']:15s} | {r['summary']}")
    print("  Negatives:", json.dumps(report["negatives"], ensure_ascii=False))
    print(f"  Saved overview PNG: {report['preview_png']}")
    if not (report["all_obstacles_passed"] and report["all_negatives_rejected"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
