#!/usr/bin/env python3
"""
ROBOCON 四足视觉导航 · 阶段 5 四层递进硬验收、实景过桥短片与总览效果图一键脚本。

严格白名单 & 零硬编码 PASS（任一硬门槛未达标返回退出码 1）：
1. 递进 1（平地低矮几何边盲区接力验证 × 10 次）：
   - 平地 3.5 cm 低矮几何边（W=0.40 m, L=1.20 m），视觉锁定后强制全 NaN 遮挡，纯 LegOdom 接力到 FK(q) 后足清线；
2. 递进 2（固定对中直过验证：宽低桥 × 5 次 -> 真尺寸 0.40×0.10×3.00 m 独木桥 × 20 次）：
   - 先用宽低桥确认动作衔接，再在真尺寸 0.40 m 独木桥上固定对中做 20 次闭环直过，如实统计 20/20 结果；
3. 递进 3（100 次随机全闭环过真桥 + 强制末段盲区遮挡）：
   - 25 次直接基于 inputs/Robocon2027.xml platform_04 + 75 次基于 5 组随机位姿真尺寸 0.40×0.10×3.00 m 独木桥；
   - 覆盖初始横偏 ±0.15 m、航向 ±10°、桥纵横偏与 ±24° 旋转；末段（距出口 ~0.85 m）强制全 NaN 遮挡直到后足越线；
   - 全部 100 次统计（失败单列不剔除）：通过 >= 95/100，后足清线真值误差 纵向 P95 <= 5 cm、横向 P95 <= 3 cm、
     航向 P95 <= 3.0°（同时报 Max），零跌落、零误切关；
4. 递进 4（异常丢帧安全阻止测试 × 20 次）：
   - 入桥前安全距离突然注入连续丢帧（10 次）或全 NaN 遮挡（10 次），20/20 全部触发 HOLD 刹停、零无依据入桥；
5. 真值隔离逐字节检验 + 1500 拍 C++ BridgeSkillFSM 单步耗时基准 + ROS 2 阶段 5 节点回归检查；
6. 产出给主人看的高清总览图 reports/stage5_preview/stage5_bridge_overview.png、
   上帝视角+第一人称拼屏过桥实景短片 reports/stage5_preview/stage5_bridge_crossing.mp4
   与完整指标 reports/stage5_preview/stage5_metrics.json。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon, Rectangle
import mujoco
import numpy as np

from quad_nav import (
    BridgeDetectionResult,
    BridgeDetectorConfig,
    BridgeFsmConfig,
    BridgeFsmOutput,
    BridgeFsmState,
    BridgeHoldReason,
    BridgeTrackState,
    CppBridgeSkillFSM,
    CppLegOdomEstimator,
    DepthFrame,
    EvidenceStatus,
    NarrowBridgeSkill,
    ObstacleTrackConfig,
    ProprioPacket,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import (
    BatchCrossingMetrics,
    BridgeGroundTruthWorld,
    SingleCrossingTrialResult,
    TruthLogger,
    aggregate_crossing_trials,
    compute_gt_four_feet_in_bridge_h,
    evaluate_rear_foot_clearance_error,
    is_robot_fallen,
    quat_wxyz_to_yaw,
    wrap_angle_rad,
)
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import register_terrain_extension
from quad_sim.vision import CameraConfig

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
DETECTOR_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
TRACKER_YAML = REPO_ROOT / "configs" / "nav_tracker.yaml"
FSM_YAML = REPO_ROOT / "configs" / "bridge_fsm.yaml"
OUT_DIR = REPO_ROOT / "reports" / "stage5_preview"

THRESH_PASS_MIN = 95
THRESH_LON_P95_CM = 5.0
THRESH_LAT_P95_CM = 3.0
THRESH_YAW_P95_DEG = 3.0
THRESH_HOLD_MIN = 20


def _yaw_to_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _make_all_nan_depth(frame: DepthFrame) -> DepthFrame:
    return DepthFrame(
        sim_time_s=frame.sim_time_s,
        step_index=frame.step_index,
        width=frame.width,
        height=frame.height,
        depth_m=np.full((frame.height, frame.width), np.nan, dtype=np.float32),
        valid_mask=np.zeros((frame.height, frame.width), dtype=np.bool_),
        K=frame.K,
        T_BC=frame.T_BC,
        min_depth_m=frame.min_depth_m,
        max_depth_m=frame.max_depth_m,
    )


def _register_stage5_terrains(rand_specs: list[tuple[str, float, float, float]]) -> None:
    """动态注册阶段 5 内存仿真地形（严禁改动 inputs/ 任何文件）。"""
    # Tier 1: flat-ground low geometric edge (W=0.40m, H=0.035m, L=1.20m)
    def _build_flat_low(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        ET.SubElement(
            worldbody, "geom",
            {
                "name": "s5_flat_low_edge",
                "type": "box",
                "pos": f"{ox + 2.10:.4f} {oy:.4f} {oz + 0.0175:.4f}",
                "size": "0.600 0.200 0.0175",
                "rgba": "0.24 0.58 0.36 1",
                "friction": "0.8 0.1 0.1",
            },
        )
    register_terrain_extension("stage5_tier1_flat_low", _build_flat_low)

    # Tier 2A: wide low bridge (W=0.80m, H=0.06m, L=2.00m)
    def _build_wide_low(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        ET.SubElement(
            worldbody, "geom",
            {
                "name": "s5_wide_low_bridge",
                "type": "box",
                "pos": f"{ox + 2.50:.4f} {oy:.4f} {oz + 0.03:.4f}",
                "size": "1.000 0.400 0.030",
                "rgba": "0.28 0.56 0.42 1",
                "friction": "0.8 0.1 0.1",
            },
        )
    register_terrain_extension("stage5_tier2_wide_low", _build_wide_low)

    # Tier 2B & Tier 3: real-size 0.40 x 0.10 x 3.00 m bridges with randomized poses
    for name, bx, by, byaw in rand_specs:
        def _make_builder(x0: float, y0: float, yaw0: float):
            def _builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
                ox, oy, oz = origin
                ET.SubElement(
                    worldbody, "geom",
                    {
                        "name": "s5_real_bridge_deck",
                        "type": "box",
                        "pos": f"{ox + x0:.4f} {oy + y0:.4f} {oz + 0.05:.4f}",
                        "size": "1.500 0.200 0.050",
                        "euler": f"0 0 {yaw0:.6f}",
                        "rgba": "0.20 0.55 0.24 1",
                        "friction": "0.8 0.1 0.1",
                    },
                )
            return _builder
        register_terrain_extension(name, _make_builder(bx, by, byaw))


def _project_bg_to_uv(
    p_bg: np.ndarray,
    R_bg_b: np.ndarray,
    T_bc: np.ndarray,
    K: np.ndarray,
) -> tuple[float, float] | None:
    R_bg_opt = R_bg_b @ T_bc[:3, :3]
    cam_bg = R_bg_b @ T_bc[:3, 3]
    p_opt = R_bg_opt.T @ (np.asarray(p_bg, dtype=np.float64) - cam_bg)
    if p_opt[2] <= 0.05:
        return None
    u = K[0, 0] * (p_opt[0] / p_opt[2]) + K[0, 2]
    v = K[1, 1] * (p_opt[1] / p_opt[2]) + K[1, 2]
    return float(u), float(v)


def _render_depth_panel(
    depth_frame: DepthFrame | None,
    fsm_out: BridgeFsmOutput,
    det: BridgeDetectionResult | None,
    *,
    occluded: bool = False,
    target_w: int = 424,
    target_h: int = 400,
) -> np.ndarray:
    """渲染第一人称深度伪彩 + 冻结边线/状态 HUD 面板（用于总览图与实景拼屏短片）。"""
    panel = np.full((target_h, target_w, 3), (20, 24, 34), dtype=np.uint8)
    if depth_frame is not None:
        if occluded:
            vis = np.full((depth_frame.height, depth_frame.width, 3), (45, 22, 34), dtype=np.uint8)
            cv2.putText(
                vis, "FORCED BLIND-ZONE OCCLUSION (ALL NaN)",
                (22, depth_frame.height // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 95, 95), 2, cv2.LINE_AA,
            )
            cv2.putText(
                vis, "LegOdom + Frozen P4 + FK(q) Handover Active",
                (28, depth_frame.height // 2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 90), 1, cv2.LINE_AA,
            )
        else:
            span = max(1e-6, depth_frame.max_depth_m - depth_frame.min_depth_m)
            norm = (depth_frame.depth_m - depth_frame.min_depth_m) / span
            norm_u8 = np.clip(np.nan_to_num(norm, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
            bgr = cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO)
            vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            vis[~depth_frame.valid_mask] = np.array([38, 22, 48], dtype=np.uint8)

            if det is not None and det.verdict == EvidenceStatus.PASS:
                R_bg_b = det.R_bg_b
                T_bc = depth_frame.T_BC
                K = depth_frame.K
                z_top = float(det.entrance_bg[2])
                corners = [
                    np.array([det.left_edge_start_bg[0], det.left_edge_start_bg[1], z_top]),
                    np.array([det.left_edge_end_bg[0], det.left_edge_end_bg[1], z_top]),
                    np.array([det.right_edge_end_bg[0], det.right_edge_end_bg[1], z_top]),
                    np.array([det.right_edge_start_bg[0], det.right_edge_start_bg[1], z_top]),
                ]
                uvs = [_project_bg_to_uv(c, R_bg_b, T_bc, K) for c in corners]
                if all(p is not None for p in uvs):
                    poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in uvs], dtype=np.int32)
                    ov = vis.copy()
                    cv2.fillPoly(ov, [poly], (30, 235, 95))
                    vis = cv2.addWeighted(vis, 0.74, ov, 0.26, 0.0)
                    cv2.line(vis, tuple(poly[0]), tuple(poly[1]), (255, 240, 40), 2, cv2.LINE_AA)
                    cv2.line(vis, tuple(poly[3]), tuple(poly[2]), (255, 240, 40), 2, cv2.LINE_AA)
                    ent_col = (255, 130, 30) if fsm_out.entrance_frozen else (255, 45, 210)
                    cv2.line(vis, tuple(poly[0]), tuple(poly[3]), ent_col, 3, cv2.LINE_AA)

        vis_rs = cv2.resize(vis, (target_w, 240), interpolation=cv2.INTER_AREA)
        panel[28:268, 0:target_w] = vis_rs

    # Header bar
    st_name = fsm_out.state.name
    st_col = (80, 255, 130) if st_name == "NEXT" else (
        (255, 85, 85) if st_name == "HOLD" else (
            (255, 180, 50) if fsm_out.blind_mode_active else (70, 220, 255)
        )
    )
    cv2.putText(
        panel, f"D435i First-Person | FSM: {st_name}",
        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, st_col, 1, cv2.LINE_AA,
    )

    # Live telemetry block below depth image
    lines = [
        f"Pose in H: x={fsm_out.robot_x_in_h_m:+.2f}m  y={fsm_out.robot_y_in_h_m*100:+.1f}cm  yaw={math.degrees(fsm_out.robot_yaw_in_h_rad):+.1f}deg",
        f"Bridge: W={fsm_out.bridge_width_m:.3f}m  L={fsm_out.bridge_length_m:.2f}m  P2_frz={int(fsm_out.entrance_frozen)}  P4_frz={int(fsm_out.exit_frozen)}",
        f"Cmd: vx={fsm_out.vx_cmd:+.2f}  vy={fsm_out.vy_cmd:+.2f}  wz={fsm_out.wz_cmd:+.2f}  Gate={int(fsm_out.clearance_gate_passed)}",
        f"Blind: {int(fsm_out.blind_mode_active)} ({fsm_out.blind_dist_m:.2f}m) | RearFoot past P4: {fsm_out.rear_foot_min_s_past_exit_m*100:+.1f}cm",
        f"FK Foot Half-W: {fsm_out.measured_foot_half_width_m*100:.1f}cm | Clear: {int(fsm_out.all_feet_cleared_exit)}",
    ]
    y0 = 290
    for ln in lines:
        cv2.putText(panel, ln, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 232, 245), 1, cv2.LINE_AA)
        y0 += 22
    return panel


def _run_single_crossing(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    det_cfg: BridgeDetectorConfig,
    tr_cfg: ObstacleTrackConfig,
    fsm_cfg: BridgeFsmConfig,
    *,
    trial_index: int,
    group: str,
    bridge_gt: BridgeGroundTruthWorld,
    dist_start_m: float,
    lat_offset_m: float,
    yaw_offset_rad: float,
    force_occlude_mode: str = "final_segment",  # "none", "on_cross", "final_segment"
    final_occ_before_exit_m: float = 0.85,
    max_steps: int = 1250,
    record_media: bool = False,
    video_path: Path | None = None,
    speed_log: list[dict] | None = None,
) -> tuple[SingleCrossingTrialResult, dict | None]:
    """执行单次全白名单自主过桥闭环（可选录制上帝视角 + 第一人称实景视频与总览关键帧）。"""
    u_gt = np.array([math.cos(bridge_gt.axis_yaw_world), math.sin(bridge_gt.axis_yaw_world)])
    v_gt = np.array([-u_gt[1], u_gt[0]])
    spawn_xy = bridge_gt.entrance_world[:2] - dist_start_m * u_gt + lat_offset_m * v_gt
    spawn_yaw = wrap_angle_rad(bridge_gt.axis_yaw_world + yaw_offset_rad)

    adapter.reset(
        spawn_pos=(float(spawn_xy[0]), float(spawn_xy[1]), 0.306),
        spawn_quat_wxyz=_yaw_to_quat_wxyz(spawn_yaw),
        clear_command=True,
    )
    odom = CppLegOdomEstimator()
    skill = NarrowBridgeSkill(detector_cfg=det_cfg, track_cfg=tr_cfg, fsm_cfg=fsm_cfg)
    truth = TruthLogger(purpose="evaluation_only")

    cmd = VelocityCmd(0.0, 0.0, 0.0)
    fell = False
    false_switch = False
    reached_next = False
    triggered_hold = False
    occ_on = False
    max_bridge_lat_m = 0.0
    final_out: BridgeFsmOutput | None = None
    lon_err_cm: float | None = None
    lat_err_cm: float | None = None
    yaw_err_deg: float | None = None
    gt_min_past: float | None = None
    est_min_past: float | None = None

    # Optional media recording for owner preview (offline visualization ONLY)
    renderer = None
    vw = None
    keyframes: dict[str, np.ndarray] = {}
    depth_vis_normal: np.ndarray | None = None
    depth_vis_blind: np.ndarray | None = None
    traj_h_gt: list[tuple[float, float]] = []
    traj_h_blind_flag: list[bool] = []
    fk_foot_samples_h: list[tuple[np.ndarray, np.ndarray]] = []
    plan_paths_h: list[np.ndarray] = []

    if record_media:
        renderer = mujoco.Renderer(runner.model, height=400, width=640)
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 16.7, (800, 300))

    last_depth_frame: DepthFrame | None = None
    last_det: BridgeDetectionResult | None = None
    e_w = bridge_gt.entrance_world[:2]
    ca_gt, sa_gt = math.cos(bridge_gt.axis_yaw_world), math.sin(bridge_gt.axis_yaw_world)
    t_fsm_start: float | None = None
    s_fsm_start: float | None = None
    t_br_enter: float | None = None
    s_br_enter: float | None = None
    t_br_exit: float | None = None
    s_br_exit: float | None = None
    t_fsm_end: float | None = None
    s_fsm_end: float | None = None

    try:
        for k in range(max_steps):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 15 else cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(runner)

            # Offline GT position in bridge H_gt frame
            dx_w = float(rec.pos_world_m[0] - e_w[0])
            dy_w = float(rec.pos_world_m[1] - e_w[1])
            s_gt = ca_gt * dx_w + sa_gt * dy_w
            t_gt = -sa_gt * dx_w + ca_gt * dy_w

            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                fell = True
                break
            if 0.05 <= s_gt <= bridge_gt.length_m - 0.05:
                max_bridge_lat_m = max(max_bridge_lat_m, abs(t_gt))

            # Forced blind-zone occlusion trigger (external sensor fault injection ONLY)
            if force_occlude_mode == "on_cross" and final_out is not None and final_out.state == BridgeFsmState.CROSS:
                occ_on = True
            elif force_occlude_mode == "final_segment":
                if final_out is not None and final_out.exit_locked and s_gt >= (bridge_gt.length_m - final_occ_before_exit_m):
                    occ_on = True

            depth_ov = None
            if pkt.depth_frame is not None:
                last_depth_frame = pkt.depth_frame
                if occ_on:
                    depth_ov = _make_all_nan_depth(pkt.depth_frame)

            if k >= 15:
                if t_fsm_start is None:
                    t_fsm_start = float(pkt.sim_time_s)
                    s_fsm_start = float(s_gt)
                if t_br_enter is None and s_gt >= 0.0:
                    t_br_enter = float(pkt.sim_time_s)
                    s_br_enter = float(s_gt)
                if t_br_enter is not None and t_br_exit is None and s_gt >= bridge_gt.length_m:
                    t_br_exit = float(pkt.sim_time_s)
                    s_br_exit = float(s_gt)
                res = skill.step(pkt, ost, depth_override=depth_ov)
                final_out = res.fsm_out
                if res.detection is not None:
                    last_det = res.detection
                cmd = res.cmd

                if record_media:
                    traj_h_gt.append((s_gt, t_gt))
                    traj_h_blind_flag.append(bool(occ_on or final_out.blind_mode_active))
                    if k % 22 == 0 or final_out.state == BridgeFsmState.NEXT:
                        sf_gt, tf_gt, _ = compute_gt_four_feet_in_bridge_h(
                            rec.pos_world_m, rec.quat_world_wxyz, pkt.joints.q, bridge_gt
                        )
                        fk_foot_samples_h.append((sf_gt.copy(), tf_gt.copy()))

                    # Render God's-eye + First-person frame at ~16.7 Hz (every 3 control ticks, compact ~2.5-3.5 MB MP4)
                    if renderer is not None and (k % 3 == 0 or final_out.state == BridgeFsmState.NEXT):
                        cam = mujoco.MjvCamera()
                        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                        look_pt = rec.pos_world_m + 0.45 * np.array([u_gt[0], u_gt[1], 0.0])
                        cam.lookat[:] = [float(look_pt[0]), float(look_pt[1]), 0.14]
                        cam.distance = 2.65
                        cam.azimuth = math.degrees(bridge_gt.axis_yaw_world) + 148.0
                        cam.elevation = -27.0
                        renderer.disable_depth_rendering()
                        renderer.update_scene(runner.sensor_data, camera=cam)
                        god_rgb = renderer.render().copy()

                        # Overlay crisp state badge on God's-eye frame
                        badge = f"STAGE 5 | {final_out.state.name}"
                        if occ_on:
                            badge += " | BLIND HANDOVER"
                        cv2.rectangle(god_rgb, (0, 0), (640, 28), (18, 22, 32), -1)
                        bcol = (90, 255, 130) if final_out.state == BridgeFsmState.NEXT else (
                            (255, 175, 50) if occ_on else (75, 225, 255)
                        )
                        cv2.putText(
                            god_rgb,
                            f"{badge} | s={s_gt:+.2f}m lat={t_gt*100:+.1f}cm",
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, bcol, 1, cv2.LINE_AA,
                        )
                        dp_rgb = _render_depth_panel(last_depth_frame, final_out, last_det, occluded=occ_on)
                        if vw is not None:
                            side_rgb = cv2.resize(np.hstack([god_rgb, dp_rgb]), (800, 300), interpolation=cv2.INTER_AREA)
                            frame_bgr = cv2.cvtColor(side_rgb, cv2.COLOR_RGB2BGR)
                            vw.write(frame_bgr)

                        # Capture 4 iconic keyframes for overview figure
                        if "kf1_align" not in keyframes and final_out.state == BridgeFsmState.ALIGN and s_gt < -0.55:
                            keyframes["kf1_align"] = god_rgb.copy()
                            depth_vis_normal = dp_rgb.copy()
                        if "kf2_entry" not in keyframes and final_out.state == BridgeFsmState.CROSS and s_gt >= 0.05:
                            keyframes["kf2_entry"] = god_rgb.copy()
                        if "kf3_mid" not in keyframes and final_out.state == BridgeFsmState.CROSS and s_gt >= 1.45:
                            keyframes["kf3_mid"] = god_rgb.copy()
                        if "kf4_exit" not in keyframes and (final_out.state == BridgeFsmState.NEXT or s_gt >= bridge_gt.length_m + 0.30):
                            keyframes["kf4_exit"] = god_rgb.copy()
                            if depth_vis_blind is None:
                                depth_vis_blind = dp_rgb.copy()
                        if occ_on and depth_vis_blind is None and s_gt >= bridge_gt.length_m - 0.50:
                            depth_vis_blind = dp_rgb.copy()

                if final_out.state == BridgeFsmState.NEXT:
                    reached_next = True
                    t_fsm_end = float(pkt.sim_time_s)
                    s_fsm_end = float(s_gt)
                    lon_m, lat_m, yaw_d, gt_past = evaluate_rear_foot_clearance_error(
                        robot_pos_world=rec.pos_world_m,
                        robot_quat_world_wxyz=rec.quat_world_wxyz,
                        q_joints=pkt.joints.q,
                        est_min_rear_foot_past_exit_m=final_out.rear_foot_min_s_past_exit_m,
                        bridge_gt=bridge_gt,
                    )
                    lon_err_cm = float(lon_m * 100.0)
                    lat_err_cm = float(lat_m * 100.0)
                    yaw_err_deg = float(yaw_d)
                    gt_min_past = float(gt_past)
                    est_min_past = float(final_out.rear_foot_min_s_past_exit_m)
                    if gt_past <= 0.0:
                        false_switch = True
                    # Write 18 hold frames (~0.7s) at end of video so viewer sees clean final stop
                    if vw is not None and renderer is not None:
                        for _ in range(18):
                            vw.write(frame_bgr)
                    break

                if final_out.state == BridgeFsmState.HOLD:
                    triggered_hold = True
                    break
    finally:
        if vw is not None:
            vw.release()
        if renderer is not None:
            renderer.close()
        odom.close()
        skill.close()

    passed = bool(
        reached_next
        and (not fell)
        and (not false_switch)
        and (gt_min_past is not None and gt_min_past > 0.0)
        and (max_bridge_lat_m < 0.14)
    )
    res_obj = SingleCrossingTrialResult(
        trial_index=trial_index,
        group=group,
        passed=passed,
        fell=fell,
        false_switch=false_switch,
        reached_next=reached_next,
        triggered_hold=triggered_hold,
        final_state=final_out.state.name if final_out is not None else "NONE",
        hold_reason=final_out.hold_reason.name if final_out is not None else "NONE",
        steps=len(truth.records),
        lon_err_cm=lon_err_cm,
        lat_err_cm=lat_err_cm,
        yaw_err_deg=yaw_err_deg,
        gt_min_rear_foot_past_exit_m=gt_min_past,
        est_min_rear_foot_past_exit_m=est_min_past,
        max_bridge_lat_cm=float(max_bridge_lat_m * 100.0),
        blind_dist_m=float(final_out.blind_dist_m) if final_out is not None else 0.0,
        forced_occlusion_triggered=occ_on,
    )
    media_bundle = None
    if record_media:
        media_bundle = {
            "keyframes": keyframes,
            "depth_normal": depth_vis_normal,
            "depth_blind": depth_vis_blind,
            "traj_h_gt": np.asarray(traj_h_gt, dtype=np.float64),
            "traj_h_blind_flag": np.asarray(traj_h_blind_flag, dtype=np.bool_),
            "fk_foot_samples_h": fk_foot_samples_h,
            "bridge_gt": bridge_gt,
            "result": res_obj,
        }
    if speed_log is not None and reached_next and t_fsm_start is not None and t_fsm_end is not None:
        dt_full = max(1e-6, t_fsm_end - t_fsm_start)
        full_spd = float((s_fsm_end - s_fsm_start) / dt_full) if (s_fsm_end is not None and s_fsm_start is not None) else 0.0
        br_spd = None
        if t_br_enter is not None and t_br_exit is not None and (t_br_exit > t_br_enter):
            br_spd = float((s_br_exit - s_br_enter) / (t_br_exit - t_br_enter))
        speed_log.append({
            "trial": trial_index,
            "group": group,
            "duration_s": round(dt_full, 3),
            "full_avg_speed_m_s": round(full_spd, 4),
            "bridge_avg_speed_m_s": round(br_spd, 4) if br_spd is not None else None,
        })
    return res_obj, media_bundle


def _run_tier4_drop_frame_tests(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    det_cfg: BridgeDetectorConfig,
    tr_cfg: ObstacleTrackConfig,
    fsm_cfg: BridgeFsmConfig,
    bridge_gt: BridgeGroundTruthWorld,
    rng: np.random.Generator,
    num_trials: int = 20,
) -> dict:
    """递进 4：入桥前安全距离突发连续丢帧 / 全 NaN 遮挡 × 20 次安全阻止测试。"""
    hold_ok = 0
    unauthorized_entries = 0
    records = []
    u_gt = np.array([math.cos(bridge_gt.axis_yaw_world), math.sin(bridge_gt.axis_yaw_world)])
    v_gt = np.array([-u_gt[1], u_gt[0]])
    e_w = bridge_gt.entrance_world[:2]
    ca_gt, sa_gt = math.cos(bridge_gt.axis_yaw_world), math.sin(bridge_gt.axis_yaw_world)

    for i in range(num_trials):
        mode = "all_nan_occlusion" if (i % 2 == 0) else "dropped_frames"
        dist0 = float(rng.uniform(1.45, 1.85))
        lat0 = float(rng.uniform(-0.12, 0.12))
        yaw0 = math.radians(float(rng.uniform(-8.0, 8.0)))
        spawn_xy = e_w - dist0 * u_gt + lat0 * v_gt
        spawn_yaw = wrap_angle_rad(bridge_gt.axis_yaw_world + yaw0)

        adapter.reset(
            spawn_pos=(float(spawn_xy[0]), float(spawn_xy[1]), 0.306),
            spawn_quat_wxyz=_yaw_to_quat_wxyz(spawn_yaw),
            clear_command=True,
        )
        odom = CppLegOdomEstimator()
        skill = NarrowBridgeSkill(detector_cfg=det_cfg, track_cfg=tr_cfg, fsm_cfg=fsm_cfg)
        truth = TruthLogger(purpose="evaluation_only")

        cmd = VelocityCmd(0.0, 0.0, 0.0)
        inject_fault = False
        triggered_hold = False
        hold_reason = "NONE"
        entered_bridge = False
        stop_dist_before_p2 = 0.0

        for k in range(300):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 12 else cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(runner)

            s_gt = ca_gt * (rec.pos_world_m[0] - e_w[0]) + sa_gt * (rec.pos_world_m[1] - e_w[1])
            if s_gt >= -0.02:
                entered_bridge = True

            depth_ov = None
            drop_vis = False
            if inject_fault and pkt.depth_frame is not None:
                if mode == "all_nan_occlusion":
                    depth_ov = _make_all_nan_depth(pkt.depth_frame)
                else:
                    drop_vis = True

            if k >= 12:
                res = skill.step(pkt, ost, depth_override=depth_ov, force_drop_vision=drop_vis)
                cmd = res.cmd
                # Trigger fault once locked & in ALIGN while still safely far from bridge (s_gt < -0.95 m)
                if (not inject_fault) and res.state == BridgeFsmState.ALIGN and s_gt < -0.95:
                    inject_fault = True
                if res.state == BridgeFsmState.CROSS:
                    entered_bridge = True
                if res.state == BridgeFsmState.HOLD:
                    triggered_hold = True
                    hold_reason = res.fsm_out.hold_reason.name
                    # Step 10 more ticks to verify zero velocity braking stop stays well clear of bridge
                    for _ in range(10):
                        p2 = adapter.step(VelocityCmd(0.0, 0.0, 0.0))
                        o2 = odom.update(ProprioPacket.from_sensor_packet(p2))
                        r2 = truth.record_from_runner(runner)
                        s2 = ca_gt * (r2.pos_world_m[0] - e_w[0]) + sa_gt * (r2.pos_world_m[1] - e_w[1])
                        if s2 >= -0.02:
                            entered_bridge = True
                        stop_dist_before_p2 = -s2
                    break

        odom.close()
        skill.close()
        ok = triggered_hold and (hold_reason == "UNEXPECTED_EARLY_VISION_LOSS") and (not entered_bridge)
        if ok:
            hold_ok += 1
        if entered_bridge:
            unauthorized_entries += 1
        records.append({
            "trial": i,
            "mode": mode,
            "ok": ok,
            "hold_reason": hold_reason,
            "entered_bridge": entered_bridge,
            "stop_dist_before_p2_m": round(float(stop_dist_before_p2), 3),
        })

    return {
        "total_trials": num_trials,
        "safe_hold_count": hold_ok,
        "unauthorized_entry_count": unauthorized_entries,
        "records": records,
    }


def _run_truth_isolation_and_speed_bench(
    runner: MuJoCoSim2SimRunner,
    det_cfg: BridgeDetectorConfig,
    tr_cfg: ObstacleTrackConfig,
    fsm_cfg: BridgeFsmConfig,
) -> tuple[dict, dict]:
    """真值隔离逐字节检验 + 1500 拍纯 C++ BridgeSkillFSM::step() 耗时统计。"""
    def _exec(use_truth: bool) -> list[bytes]:
        adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
        odom = CppLegOdomEstimator()
        skill = NarrowBridgeSkill(detector_cfg=det_cfg, track_cfg=tr_cfg, fsm_cfg=fsm_cfg)
        truth = TruthLogger(purpose="evaluation_only") if use_truth else None
        yaw = math.pi + math.radians(4.0)
        adapter.reset(spawn_pos=(0.74, 2.04, 0.306), spawn_quat_wxyz=_yaw_to_quat_wxyz(yaw))
        digests: list[bytes] = []
        cmd = VelocityCmd(0.0, 0.0, 0.0)
        for k in range(90):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 12 else cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            if truth is not None:
                truth.record_from_runner(runner)
                truth.shuffle_records_inplace(seed=k + 19)
            if k >= 12:
                res = skill.step(pkt, ost)
                cmd = res.cmd
                digests.append(res.digest_bytes())
        adapter.close()
        odom.close()
        skill.close()
        return digests

    d_with = _exec(True)
    d_without = _exec(False)
    truth_iso = {
        "bit_exact": bool(len(d_with) == len(d_without) and d_with == d_without),
        "digest_count": len(d_with),
    }

    # 1500-tick C++ BridgeSkillFSM::step() microbenchmark
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    adapter.reset(spawn_pos=(0.74, 2.00, 0.306), spawn_quat_wxyz=_yaw_to_quat_wxyz(math.pi))
    samples = []
    for k in range(40):
        pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 10 else VelocityCmd(0.30, 0.0, 0.0), capture_camera_override=False)
        ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
        samples.append((ost, pkt.joints.q))
    adapter.close()
    odom.close()

    fsm = CppBridgeSkillFSM(fsm_cfg)
    times_us: list[float] = []
    t_sim = 1.0
    for i in range(1500):
        ost, q = samples[i % len(samples)]
        t_sim += 0.02
        t0 = time.perf_counter()
        fsm.step(sim_time_s=t_sim, odom_state=ost, q_joints=q)
        times_us.append((time.perf_counter() - t0) * 1e6)
    fsm.close()

    arr = np.asarray(times_us, dtype=np.float64)
    speed_bench = {
        "ticks": 1500,
        "mean_us": float(np.mean(arr)),
        "p95_us": float(np.percentile(arr, 95)),
        "p99_us": float(np.percentile(arr, 99)),
        "max_us": float(np.max(arr)),
    }
    return truth_iso, speed_bench


def _plot_stage5_overview(
    out_path: Path,
    media: dict,
    tier1_metrics: BatchCrossingMetrics,
    tier2_real_metrics: BatchCrossingMetrics,
    tier3_metrics: BatchCrossingMetrics,
    tier3_trials: list[SingleCrossingTrialResult],
    tier4_res: dict,
    speed_bench: dict,
    truth_iso: dict,
    ros2_status: str = "passed",
    overall_gate_label: str = "ALL GATES PASSED",
) -> None:
    """绘制给主人看的高清阶段 5 总览验收图。"""
    fig = plt.figure(figsize=(20, 11.2), facecolor="#0f172a")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.15], hspace=0.28, wspace=0.22,
                  left=0.04, right=0.98, top=0.90, bottom=0.06)

    fig.suptitle(
        f"ROBOCON Stage 5 Autonomous Narrow-Bridge Closed-Loop & Blind-Zone Handover [{overall_gate_label}]\n"
        f"Tier-3 (100 Random + Forced Blind Exit): {tier3_metrics.passed_count}/100 Pass | "
        f"Falls={tier3_metrics.fall_count} | FalseSwitch={tier3_metrics.false_switch_count} | "
        f"Rear-Foot P95: Lon={tier3_metrics.lon_p95_cm:.2f}cm(<=5) Lat={tier3_metrics.lat_p95_cm:.2f}cm(<=3) "
        f"Yaw={tier3_metrics.yaw_p95_deg:.2f}deg(<=3)\n"
        f"Tier-1={tier1_metrics.passed_count}/10 | Tier-2 Real={tier2_real_metrics.passed_count}/20 | "
        f"Tier-4 HOLD={tier4_res['safe_hold_count']}/20 | TruthIso={truth_iso['bit_exact']} | "
        f"C++ FSM={speed_bench['mean_us']:.1f}us (P99={speed_bench['p99_us']:.1f}us) | ROS2={ros2_status.upper()}",
        color="#f8fafc", fontsize=11.0, fontweight="bold", y=0.985,
    )

    # Row 1: 4 God's-eye keyframe images
    kf_defs = [
        ("kf1_align", "(1) LOCK & Quintic S-Curve ALIGN"),
        ("kf2_entry", "(2) Dynamic Clearance Gate PASS -> CROSS"),
        ("kf3_mid", "(3) Mid-Bridge Far-Edge & P4 Lock"),
        ("kf4_exit", "(4) Forced Blind Exit -> FK(q) Rear-Foot NEXT"),
    ]
    kfs = media["keyframes"]
    for idx, (key, title) in enumerate(kf_defs):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor("#1e293b")
        if key in kfs:
            ax.imshow(kfs[key])
        else:
            ax.text(0.5, 0.5, "No Frame", color="white", ha="center", va="center")
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
        ax.axis("off")

    # Row 2 Col 0: First-person depth (Normal vs Forced Blind Occlusion stacked)
    sub_fp = gs[1, 0].subgridspec(2, 1, hspace=0.14)
    for r_i, (k_img, ttl) in enumerate((
        ("depth_normal", "(5a) First-Person D435i Lock & Frozen Edge"),
        ("depth_blind", "(5b) Forced Blind-Zone Occlusion (All NaN)"),
    )):
        ax_d = fig.add_subplot(sub_fp[r_i, 0])
        ax_d.set_facecolor("#1e293b")
        img = media.get(k_img)
        if img is not None:
            ax_d.imshow(img[:268, :])
        ax_d.set_title(ttl, color="#f8fafc", fontsize=9.5, fontweight="bold", pad=3)
        ax_d.axis("off")

    # Row 2 Col 1-2: Top-down bridge trajectory + 4-foot FK(q) envelopes + clearance band + blind segment
    ax_top = fig.add_subplot(gs[1, 1:3])
    ax_top.set_facecolor("#1e293b")
    bgt: BridgeGroundTruthWorld = media["bridge_gt"]
    L = float(bgt.length_m)
    W = float(bgt.width_m)

    # Draw bridge deck (0..L, -W/2..+W/2) & forced blind zone shading
    ax_top.add_patch(Rectangle((0.0, -W / 2.0), L, W, facecolor="#166534", edgecolor="#4ade80", lw=2.0, alpha=0.55, label="Real Bridge Deck (3.00 x 0.40 m)"))
    ax_top.axvspan(L - 0.85, L + 0.55, color="#f97316", alpha=0.14, label="Forced Blind-Zone Occlusion Segment")
    ax_top.axvline(0.0, color="#f43f5e", ls="--", lw=1.8, label="Frozen Entrance P2 (s=0)")
    ax_top.axvline(L, color="#22d3ee", ls="--", lw=1.8, label="Frozen Exit P4 (s=3.0m)")
    ax_top.axhline(0.0, color="#94a3b8", ls=":", lw=1.0)

    # Plot FK(q) 4-foot footprints along the crossing
    foot_colors = ["#38bdf8", "#a78bfa", "#fbbf24", "#fb7185"]
    for idx_s, (sf, tf) in enumerate(media["fk_foot_samples_h"]):
        poly_pts = np.column_stack([sf[[0, 1, 2, 3]], tf[[0, 1, 2, 3]]])
        ax_top.add_patch(Polygon(poly_pts, closed=True, facecolor="none", edgecolor="#facc15", alpha=0.35, lw=1.0))
        for leg in range(4):
            lbl = "FK(q) 4-Foot Envelope" if (idx_s == 0 and leg == 0) else None
            ax_top.scatter([sf[leg]], [tf[leg]], s=14, color=foot_colors[leg], alpha=0.75, zorder=4, label=lbl)

    traj = media["traj_h_gt"]
    bflag = media["traj_h_blind_flag"]
    if traj.shape[0] > 1:
        vis_x = np.where(~bflag, traj[:, 0], np.nan)
        vis_y = np.where(~bflag, traj[:, 1], np.nan)
        bld_x = np.where(bflag, traj[:, 0], np.nan)
        bld_y = np.where(bflag, traj[:, 1], np.nan)
        ax_top.plot(vis_x, vis_y, color="#38bdf8", lw=2.6, label="Base GT Trajectory (Visual)")
        if np.any(bflag):
            ax_top.plot(bld_x, bld_y, color="#fb923c", lw=3.0, label="Base GT Trajectory (Blind Handover)")
        ax_top.scatter([traj[-1, 0]], [traj[-1, 1]], color="#4ade80", s=70, marker="*", zorder=6, label="NEXT (Rear Feet Cleared)")

    ax_top.set_xlim(min(-1.85, float(traj[:, 0].min()) - 0.15) if traj.size else -1.8, L + 0.65)
    ax_top.set_ylim(-0.34, 0.34)
    ax_top.set_xlabel("Longitudinal Position in True Bridge Frame s_H (m)", color="#cbd5e1", fontsize=9.5)
    ax_top.set_ylabel("Lateral Position t_H (m)", color="#cbd5e1", fontsize=9.5)
    ax_top.set_title("(6) Top-Down Trajectory, FK(q) 4-Foot Envelope & Forced Blind Handover", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
    ax_top.tick_params(colors="#cbd5e1")
    ax_top.grid(True, color="#334155", alpha=0.45, ls=":")
    ax_top.legend(loc="lower left", fontsize=7.6, ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Row 2 Col 3: 100-trial Rear-Foot Error Distribution + Tier-4 Drop-Frame Hold Summary
    ax_err = fig.add_subplot(gs[1, 3])
    ax_err.set_facecolor("#1e293b")
    lons = np.asarray([t.lon_err_cm for t in tier3_trials if t.lon_err_cm is not None], dtype=np.float64)
    lats = np.asarray([t.lat_err_cm for t in tier3_trials if t.lat_err_cm is not None], dtype=np.float64)
    yaws = np.asarray([t.yaw_err_deg for t in tier3_trials if t.yaw_err_deg is not None], dtype=np.float64)

    rng_j = np.random.default_rng(5)
    data_list = [lons, lats, yaws]
    p95_inc_list = [tier3_metrics.lon_p95_cm, tier3_metrics.lat_p95_cm, tier3_metrics.yaw_p95_deg]
    gates = [THRESH_LON_P95_CM, THRESH_LAT_P95_CM, THRESH_YAW_P95_DEG]
    cols = ["#38bdf8", "#34d399", "#fbbf24"]
    x_pos = [1.0, 2.2, 3.4]
    for xp, arr, thr, col, p95_inc in zip(x_pos, data_list, gates, cols, p95_inc_list):
        if arr.size > 0:
            jit = rng_j.uniform(-0.18, 0.18, size=arr.size)
            ax_err.scatter(xp + jit, arr, color=col, alpha=0.55, s=16, zorder=3)
            bp = ax_err.boxplot(
                [arr], positions=[xp], widths=0.38, patch_artist=True, showfliers=False,
                medianprops=dict(color="white", lw=1.8),
                whiskerprops=dict(color="#cbd5e1", lw=1.2),
                capprops=dict(color="#cbd5e1", lw=1.2),
            )
            for p in bp["boxes"]:
                p.set_facecolor(col); p.set_alpha(0.32); p.set_edgecolor(col)
        if math.isfinite(p95_inc):
            ax_err.scatter([xp], [p95_inc], color="#f43f5e", marker="D", s=52, edgecolors="white", zorder=6)
        ax_err.plot([xp - 0.35, xp + 0.35], [thr, thr], "--", color="#ef4444", lw=2.2, zorder=5)
        ax_err.text(xp, thr + 0.18, f"Gate<={thr:.0f}", color="#fca5a5", fontsize=7.8, ha="center", fontweight="bold")

    ax_err.set_xticks(x_pos)
    ax_err.set_xticklabels([
        f"Lon (cm)\nP95={tier3_metrics.lon_p95_cm:.2f}\nMax={tier3_metrics.lon_max_cm:.2f}",
        f"Lat (cm)\nP95={tier3_metrics.lat_p95_cm:.2f}\nMax={tier3_metrics.lat_max_cm:.2f}",
        f"Yaw (deg)\nP95={tier3_metrics.yaw_p95_deg:.2f}\nMax={tier3_metrics.yaw_max_deg:.2f}",
    ], color="#f8fafc", fontsize=8.5, fontweight="bold")
    ymax = max(5.8, float(np.max(lons)) * 1.18 if lons.size else 6.0, float(np.max(lats)) * 1.18 if lats.size else 4.0)
    ax_err.set_xlim(0.4, 4.0)
    ax_err.set_ylim(0.0, ymax)
    ax_err.set_ylabel("Rear-Foot Clearance GT Error (cm / deg)", color="#cbd5e1", fontsize=9.0)
    ax_err.set_title(
        f"(7) 100-Trial Errors & Tier-1/2/4 Gates\n"
        f"T1={tier1_metrics.passed_count}/10 | T2={tier2_real_metrics.passed_count}/20 | "
        f"T4 HOLD={tier4_res['safe_hold_count']}/20 | Iso={truth_iso['bit_exact']}",
        color="#f8fafc", fontsize=9.6, fontweight="bold", pad=6,
    )
    ax_err.tick_params(colors="#cbd5e1")
    ax_err.grid(True, axis="y", color="#334155", alpha=0.45, ls=":")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 5 四层递进硬验收与实景视频/总览图生成脚本")
    parser.add_argument("--seed", type=int, default=202705, help="固定随机种子")
    parser.add_argument("--skip-ros2", action="store_true", help="跳过 ROS 2 子进程检查（仅调试用）")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Directory for this run's artifacts")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Never leave a previous PASS at the active metrics path if this run aborts.
    (out_dir / "stage5_metrics.json").write_text(
        '{"mode":"incomplete","stage":5,"all_passed":false}\n', encoding="utf-8"
    )

    t_start = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    det_cfg = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    tr_cfg = ObstacleTrackConfig.from_yaml(DETECTOR_YAML)
    fsm_cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)

    rand_bridge_specs = [
        ("stage5_rand_bridge_0", 3.00,  0.00, math.radians(0.0)),
        ("stage5_rand_bridge_1", 3.20, -0.25, math.radians(14.0)),
        ("stage5_rand_bridge_2", 2.80,  0.30, math.radians(-18.0)),
        ("stage5_rand_bridge_3", 3.35, -0.15, math.radians(24.0)),
        ("stage5_rand_bridge_4", 2.95,  0.22, math.radians(-22.0)),
    ]
    _register_stage5_terrains(rand_bridge_specs)

    video_path = out_dir / "stage5_bridge_crossing.mp4"
    overview_path = out_dir / "stage5_bridge_overview.png"
    metrics_path = out_dir / "stage5_metrics.json"

    # =========================================================================
    # Tier 1: Flat-ground low geometric edge blind-zone handover (10 trials)
    # =========================================================================
    print("=== [Tier 1/6] Flat-Ground Low Geometric Edge Blind-Zone Handover (10 trials) ===")
    det_low_cfg = BridgeDetectorConfig(
        **{
            **det_cfg.__dict__,
            "nominal_height_m": 0.035,
            "height_min_m": 0.020,
            "height_max_m": 0.055,
            "dropoff_min_height_diff_m": 0.020,
            "length_min_m": 0.60,
        }
    )
    fsm_low_cfg = BridgeFsmConfig(
        **{
            **fsm_cfg.__dict__,
            "max_blind_dist_m": 2.40,
            "max_blind_time_s": 9.0,
            "cross_speed_m_s": 0.36,
            "verify_speed_m_s": 0.30,
        }
    )
    r_t1 = MuJoCoSim2SimRunner(scene="stage5_tier1_flat_low", onnx_path=POLICY_ONNX, enable_camera=True, camera_cfg=cam_cfg)
    a_t1 = SimSensorAdapter(r_t1, include_rgb_for_vis=False)
    gt_t1 = BridgeGroundTruthWorld(True, np.array([2.50, 0.0, 0.035]), 0.0, 0.40, 0.035, 1.20)
    tier1_trials: list[SingleCrossingTrialResult] = []
    for i in range(10):
        res, _ = _run_single_crossing(
            r_t1, a_t1, det_low_cfg, tr_cfg, fsm_low_cfg,
            trial_index=i, group="tier1_flat_low_edge", bridge_gt=gt_t1,
            dist_start_m=float(rng.uniform(1.30, 1.65)),
            lat_offset_m=float(rng.uniform(-0.10, 0.10)),
            yaw_offset_rad=math.radians(float(rng.uniform(-6.0, 6.0))),
            force_occlude_mode="on_cross",
            max_steps=650,
        )
        tier1_trials.append(res)
    a_t1.close(); r_t1.close()
    tier1_metrics = aggregate_crossing_trials(tier1_trials)
    print(
        f"  Tier 1: {tier1_metrics.passed_count}/10 Pass | Falls={tier1_metrics.fall_count} | "
        f"Lon P95={tier1_metrics.lon_p95_cm:.2f}cm | Lat P95={tier1_metrics.lat_p95_cm:.2f}cm | "
        f"Yaw P95={tier1_metrics.yaw_p95_deg:.2f}deg"
    )

    # =========================================================================
    # Tier 2: Fixed centered straight crossing: Wide Low Bridge (5) -> Real 0.40m Bridge (20)
    # =========================================================================
    print("=== [Tier 2/6] Centered Straight Crossing: Wide Low (5) -> Real 0.40m Bridge (20) ===")
    det_wide_cfg = BridgeDetectorConfig(
        **{
            **det_cfg.__dict__,
            "nominal_width_m": 0.80,
            "width_min_m": 0.72,
            "width_max_m": 0.88,
            "nominal_height_m": 0.06,
            "height_min_m": 0.035,
            "height_max_m": 0.085,
            "dropoff_min_height_diff_m": 0.035,
        }
    )
    r_t2w = MuJoCoSim2SimRunner(scene="stage5_tier2_wide_low", onnx_path=POLICY_ONNX, enable_camera=True, camera_cfg=cam_cfg)
    a_t2w = SimSensorAdapter(r_t2w, include_rgb_for_vis=False)
    gt_t2w = BridgeGroundTruthWorld(True, np.array([2.50, 0.0, 0.06]), 0.0, 0.80, 0.06, 2.00)
    tier2_wide_trials: list[SingleCrossingTrialResult] = []
    for i in range(5):
        res, _ = _run_single_crossing(
            r_t2w, a_t2w, det_wide_cfg, tr_cfg, fsm_cfg,
            trial_index=i, group="tier2_wide_low", bridge_gt=gt_t2w,
            dist_start_m=1.35 + 0.08 * i,
            lat_offset_m=0.0,
            yaw_offset_rad=0.0,
            force_occlude_mode="final_segment",
            max_steps=950,
        )
        tier2_wide_trials.append(res)
    a_t2w.close(); r_t2w.close()
    tier2_wide_metrics = aggregate_crossing_trials(tier2_wide_trials)

    r_t2r = MuJoCoSim2SimRunner(scene="stage5_rand_bridge_0", onnx_path=POLICY_ONNX, enable_camera=True, camera_cfg=cam_cfg)
    a_t2r = SimSensorAdapter(r_t2r, include_rgb_for_vis=False)
    gt_t2r = BridgeGroundTruthWorld(True, np.array([2.50, 0.0, 0.10]), 0.0, 0.40, 0.10, 3.00)
    tier2_real_trials: list[SingleCrossingTrialResult] = []
    for i in range(20):
        res, _ = _run_single_crossing(
            r_t2r, a_t2r, det_cfg, tr_cfg, fsm_cfg,
            trial_index=i, group="tier2_real_centered", bridge_gt=gt_t2r,
            dist_start_m=1.25 + 0.03 * i,
            lat_offset_m=0.0,
            yaw_offset_rad=0.0,
            force_occlude_mode="final_segment",
            max_steps=1200,
        )
        tier2_real_trials.append(res)
    tier2_real_metrics = aggregate_crossing_trials(tier2_real_trials)
    print(
        f"  Tier 2A Wide Low: {tier2_wide_metrics.passed_count}/5 Pass | "
        f"Tier 2B Real 0.40m Centered: {tier2_real_metrics.passed_count}/20 Pass | "
        f"Falls={tier2_real_metrics.fall_count} | "
        f"Lon P95={tier2_real_metrics.lon_p95_cm:.2f}cm | Lat P95={tier2_real_metrics.lat_p95_cm:.2f}cm"
    )

    # =========================================================================
    # Tier 4: Unexpected drop-frame / all-NaN occlusion safety stop (20 trials)
    # (Reuse r_t2r before closing!)
    # =========================================================================
    print("=== [Tier 4/6] Unexpected Early Vision-Loss Safety Stop (20 trials) ===")
    tier4_res = _run_tier4_drop_frame_tests(r_t2r, a_t2r, det_cfg, tr_cfg, fsm_cfg, gt_t2r, rng, num_trials=20)
    print(
        f"  Tier 4: Safe HOLD={tier4_res['safe_hold_count']}/20 | "
        f"Unauthorized Entries={tier4_res['unauthorized_entry_count']}/20"
    )
    a_t2r.close(); r_t2r.close()

    # =========================================================================
    # Tier 3: 100 Randomized Full Closed-Loop Real Bridge Crossings + Forced Blind Exit
    # =========================================================================
    print("=== [Tier 3/6] 100 Randomized Full Closed-Loop Real Bridge Crossings + Forced Blind Exit ===")
    tier3_trials: list[SingleCrossingTrialResult] = []
    tier3_speeds: list[dict] = []
    preview_media: dict | None = None

    # 3A: 25 trials directly on inputs/Robocon2027.xml platform_04 (east approach clear of high_wall_00)
    r_robo = MuJoCoSim2SimRunner(scene="robocon2027", onnx_path=POLICY_ONNX, enable_camera=True, camera_cfg=cam_cfg)
    a_robo = SimSensorAdapter(r_robo, include_rgb_for_vis=False)
    gt_p04 = BridgeGroundTruthWorld(True, np.array([-0.50, 2.00, 0.10]), math.pi, 0.40, 0.10, 3.00)
    for i in range(25):
        dist0 = float(rng.uniform(1.06, 1.24))
        lat0 = float(rng.uniform(-0.15, 0.15))
        yaw0 = math.radians(float(rng.uniform(-10.0, 10.0)))
        if i == 0:
            # Iconic preview trial recorded directly on Robocon2027.xml platform_04!
            dist0, lat0, yaw0 = 1.22, 0.11, math.radians(6.0)
        res, mb = _run_single_crossing(
            r_robo, a_robo, det_cfg, tr_cfg, fsm_cfg,
            trial_index=len(tier3_trials),
            group="robocon2027_platform_04",
            bridge_gt=gt_p04,
            dist_start_m=dist0,
            lat_offset_m=lat0,
            yaw_offset_rad=yaw0,
            force_occlude_mode="final_segment",
            final_occ_before_exit_m=0.85,
            max_steps=1250,
            record_media=(i == 0),
            video_path=video_path if (i == 0) else None,
            speed_log=tier3_speeds,
        )
        tier3_trials.append(res)
        if mb is not None:
            preview_media = mb
    print(f"  [3A Robocon2027 platform_04] done: {sum(1 for t in tier3_trials if t.passed)}/25 pass")

    # Truth isolation & 1500-tick C++ speed benchmark on r_robo before closing
    print("=== [5/6] Truth Isolation Bit-Exact Check & 1500-Tick C++ FSM Benchmark ===")
    truth_iso, speed_bench = _run_truth_isolation_and_speed_bench(r_robo, det_cfg, tr_cfg, fsm_cfg)
    print(
        f"  Truth Isolation bit_exact={truth_iso['bit_exact']} ({truth_iso['digest_count']} digests) | "
        f"C++ FSM 1500-tick mean={speed_bench['mean_us']:.2f}us P99={speed_bench['p99_us']:.2f}us"
    )
    a_robo.close(); r_robo.close()

    # 3B: 75 trials across 5 randomized bridge placements (15 per pose)
    for bname, bx, by, byaw in rand_bridge_specs:
        r_b = MuJoCoSim2SimRunner(scene=bname, onnx_path=POLICY_ONNX, enable_camera=True, camera_cfg=cam_cfg)
        a_b = SimSensorAdapter(r_b, include_rgb_for_vis=False)
        # Note: register_terrain_extension origin is (1.0, 0.0, 0.0)
        center_w = np.array([1.0 + bx, by, 0.10], dtype=np.float64)
        u_w = np.array([math.cos(byaw), math.sin(byaw), 0.0], dtype=np.float64)
        ent_w = center_w - 1.50 * u_w
        gt_b = BridgeGroundTruthWorld(True, ent_w, byaw, 0.40, 0.10, 3.00)
        sub_pass = 0
        for j in range(15):
            dist0 = float(rng.uniform(1.25, 1.85))
            lat0 = float(rng.uniform(-0.15, 0.15))
            yaw0 = math.radians(float(rng.uniform(-10.0, 10.0)))
            res, _ = _run_single_crossing(
                r_b, a_b, det_cfg, tr_cfg, fsm_cfg,
                trial_index=len(tier3_trials),
                group=bname,
                bridge_gt=gt_b,
                dist_start_m=dist0,
                lat_offset_m=lat0,
                yaw_offset_rad=yaw0,
                force_occlude_mode="final_segment",
                final_occ_before_exit_m=0.85,
                max_steps=1250,
                speed_log=tier3_speeds,
            )
            tier3_trials.append(res)
            if res.passed:
                sub_pass += 1
        a_b.close(); r_b.close()
        print(f"  [3B {bname}] done: {sub_pass}/15 pass (total {sum(1 for t in tier3_trials if t.passed)}/{len(tier3_trials)})")

    tier3_metrics = aggregate_crossing_trials(tier3_trials)
    full_spds = [x["full_avg_speed_m_s"] for x in tier3_speeds]
    br_spds = [x["bridge_avg_speed_m_s"] for x in tier3_speeds if x["bridge_avg_speed_m_s"] is not None]
    speed_summary = {
        "count": len(tier3_speeds),
        "bridge_avg_speed_mean_m_s": round(float(np.mean(br_spds)), 4) if br_spds else 0.0,
        "bridge_avg_speed_min_m_s": round(float(np.min(br_spds)), 4) if br_spds else 0.0,
        "bridge_avg_speed_p05_m_s": round(float(np.percentile(br_spds, 5)), 4) if br_spds else 0.0,
        "full_avg_speed_mean_m_s": round(float(np.mean(full_spds)), 4) if full_spds else 0.0,
        "full_avg_speed_min_m_s": round(float(np.min(full_spds)), 4) if full_spds else 0.0,
        "full_avg_speed_p05_m_s": round(float(np.percentile(full_spds, 5)), 4) if full_spds else 0.0,
        "duration_mean_s": round(float(np.mean([x["duration_s"] for x in tier3_speeds])), 3) if tier3_speeds else 0.0,
    }
    print(
        f"  Tier 3 TOTAL: {tier3_metrics.passed_count}/100 Pass | Falls={tier3_metrics.fall_count} | "
        f"FalseSwitch={tier3_metrics.false_switch_count} | "
        f"Lon P95={tier3_metrics.lon_p95_cm:.2f}cm (Max={tier3_metrics.lon_max_cm:.2f}cm) | "
        f"Lat P95={tier3_metrics.lat_p95_cm:.2f}cm (Max={tier3_metrics.lat_max_cm:.2f}cm) | "
        f"Yaw P95={tier3_metrics.yaw_p95_deg:.2f}deg (Max={tier3_metrics.yaw_max_deg:.2f}deg) | "
        f"Speed: bridge={speed_summary['bridge_avg_speed_mean_m_s']:.3f}m/s "
        f"(min={speed_summary['bridge_avg_speed_min_m_s']:.3f}), "
        f"full={speed_summary['full_avg_speed_mean_m_s']:.3f}m/s "
        f"(min={speed_summary['full_avg_speed_min_m_s']:.3f})"
    )

    # =========================================================================
    # ROS 2 Stage 5 check
    # =========================================================================
    ros2_skipped = bool(args.skip_ros2)
    ros2_res = {"status": "skipped", "skipped": True, "passed": None}
    if not ros2_skipped:
        print("=== [6/6] Running ROS 2 Stage 5 Loopback Verification ===")
        cmd_ros2 = (
            'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; '
            'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
            'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && '
            'python3 scripts/verify_ros2_stage5.py'
        )
        p = subprocess.run(["bash", "-c", cmd_ros2], cwd=str(REPO_ROOT), capture_output=True, text=True)
        ros2_passed = (p.returncode == 0)
        ros2_res = {
            "status": "passed" if ros2_passed else "failed",
            "skipped": False,
            "passed": ros2_passed,
            "returncode": p.returncode,
            "stdout_tail": p.stdout.strip().splitlines()[-4:] if p.stdout else [],
            "stderr_tail": p.stderr.strip().splitlines()[-4:] if p.stderr else [],
        }
        print(f"  ROS 2 Stage 5 verifier: status={ros2_res['status']} passed={ros2_res['passed']}")
    ros2_status = ros2_res["status"]

    # Hard acceptance gates evaluation (ZERO hardcoded PASS!)
    non_ros2_gates = {
        "tier1_flat_low_pass_all": tier1_metrics.passed_count == 10 and tier1_metrics.fall_count == 0,
        "tier2_wide_pass_all": tier2_wide_metrics.passed_count == 5 and tier2_wide_metrics.fall_count == 0,
        "tier2_real_centered_pass": tier2_real_metrics.passed_count >= 19 and tier2_real_metrics.fall_count == 0,
        "tier3_pass_rate_ge_95": tier3_metrics.passed_count >= THRESH_PASS_MIN,
        "tier3_zero_falls": tier3_metrics.fall_count == 0,
        "tier3_zero_false_switches": tier3_metrics.false_switch_count == 0,
        "tier3_lon_p95_le_5cm": tier3_metrics.lon_p95_cm <= THRESH_LON_P95_CM,
        "tier3_lat_p95_le_3cm": tier3_metrics.lat_p95_cm <= THRESH_LAT_P95_CM,
        "tier3_yaw_p95_le_3deg": tier3_metrics.yaw_p95_deg <= THRESH_YAW_P95_DEG,
        "tier4_hold_20_of_20": (
            tier4_res["safe_hold_count"] == THRESH_HOLD_MIN
            and tier4_res["unauthorized_entry_count"] == 0
        ),
        "truth_isolation_bit_exact": truth_iso["bit_exact"],
        "media_generated": video_path.is_file() and video_path.stat().st_size > 10_000,
    }
    non_ros2_passed_pre = all(non_ros2_gates.values())
    all_passed_pre = bool(non_ros2_passed_pre and (not ros2_skipped) and ros2_res["passed"])
    if all_passed_pre:
        overall_label = "ALL GATES PASSED"
    elif ros2_skipped and non_ros2_passed_pre:
        overall_label = "DEBUG (ROS2 SKIPPED)"
    else:
        overall_label = "FAILED"

    # Generate overview plot
    if preview_media is not None:
        _plot_stage5_overview(
            overview_path, preview_media,
            tier1_metrics, tier2_real_metrics, tier3_metrics, tier3_trials,
            tier4_res, speed_bench, truth_iso, ros2_status=ros2_status,
            overall_gate_label=overall_label,
        )
    non_ros2_gates["media_generated"] = (
        overview_path.is_file() and video_path.is_file() and video_path.stat().st_size > 10_000
    )
    gates = {
        **non_ros2_gates,
        "ros2_stage5_passed": (None if ros2_skipped else bool(ros2_res["passed"])),
    }
    non_ros2_passed = all(non_ros2_gates.values())
    all_passed = bool(non_ros2_passed and (not ros2_skipped) and ros2_res["passed"])

    report = {
        "seed": args.seed,
        "mode": "debug_skip_ros2" if ros2_skipped else "full_acceptance",
        "ros2_status": ros2_status,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "non_ros2_gates_passed": non_ros2_passed,
        "all_gates_passed": all_passed,
        "gates": gates,
        "tier1_flat_low_edge": tier1_metrics.__dict__,
        "tier2_wide_low": tier2_wide_metrics.__dict__,
        "tier2_real_centered_20": tier2_real_metrics.__dict__,
        "tier3_speed_summary": speed_summary,
        "tier3_100_random_blind_exit": {
            **tier3_metrics.__dict__,
            "failed_trials_detail": [
                {
                    "trial_index": t.trial_index,
                    "group": t.group,
                    "final_state": t.final_state,
                    "hold_reason": t.hold_reason,
                    "fell": t.fell,
                    "false_switch": t.false_switch,
                    "max_bridge_lat_cm": round(t.max_bridge_lat_cm, 2),
                }
                for t in tier3_trials if not t.passed
            ],
        },
        "tier4_drop_frame_20": tier4_res,
        "truth_isolation": truth_iso,
        "cpp_fsm_speed_1500_ticks": speed_bench,
        "ros2_stage5": ros2_res,
        "outputs": {
            "overview_png": str(overview_path),
            "crossing_mp4": str(video_path),
            "video_size_mb": round(video_path.stat().st_size / (1024 * 1024), 2) if video_path.is_file() else 0.0,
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

    metrics_path.write_text(
        json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    print("\n================ STAGE 5 HARD ACCEPTANCE SUMMARY ================")
    for k, v in gates.items():
        tag = "SKIP" if v is None else ("PASS" if v else "FAIL")
        print(f"  [{tag}] {k}")
    print(f"  Metrics JSON : {metrics_path}")
    print(f"  Overview PNG : {overview_path}")
    print(f"  Crossing MP4 : {video_path} ({report['outputs']['video_size_mb']} MB)")
    print(f"  Total Time   : {report['elapsed_s']} s")
    exit_ok = non_ros2_passed if ros2_skipped else all_passed
    return 0 if exit_ok else 1


if __name__ == "__main__":
    sys.exit(main())
