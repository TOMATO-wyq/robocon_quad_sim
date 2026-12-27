#!/usr/bin/env python3
"""
ROBOCON 四足视觉导航 · 阶段 4 一键硬验收基准与多视角可视化总览生成脚本。

功能（全实测、零硬编码 PASS，任一硬门槛未达标返回退出码 1）：
1. 正例 100 段独立随机靠近（仅使用白名单 DepthFrame + 阶段 2 LegOdom，由 policy.onnx 真实行走靠近）：
   - 25 段直接基于 inputs/Robocon2027.xml platform_04（随机横偏 ±0.15m、航向 ±10°）
   - 75 段基于随机桥位姿（纵横偏移 + ±25° 旋转）的 platform_04 同尺寸 3.00×0.40×0.10 m 独木桥，覆盖 0.9~2.5 m 靠近区间
   - 硬门槛：0.9~2.5 m 内锁定 >= 95/100；入口纵向误差 P95 <= 4 cm、横向误差 P95 <= 2 cm、轴向误差 P95 <= 2.0°（全部统计不剔除）
2. 挡住远端/未见出口专项测试：验证成功锁点且 length_known == False（绝不虚构出口或 P3/P4）；
3. 负例 100 段零误锁（4 组 × 25 段：空场与视锥裁窄平地、0.80 m 方平台 platform_02/03/08、L 坑粗糙碎石/木块、全 NaN/近距遮挡）：
   - 硬门槛：0 / 100 误锁；
4. 真值隔离逐字节检验（开启并打乱 TruthLogger vs 关闭真值逐字节一致）+ 450 帧 C++ 完整检测+校验+锁点耗时统计；
5. 实测调用 ROS 2 Humble 阶段 4 节点回归脚本 scripts/verify_ros2_stage4.py；
6. 输出含上帝视角的高清总览图 reports/stage4_preview/stage4_bridge_overview.png 与完整指标 reports/stage4_preview/stage4_metrics.json。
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
import mujoco
import numpy as np

from quad_nav import (
    BridgeDetectionResult,
    BridgeDetectorConfig,
    BridgeTrackState,
    CppBridgeDetector,
    CppLegOdomEstimator,
    CppObstacleTrackBank,
    DepthFrame,
    EvidenceStatus,
    ObstacleTrackConfig,
    ProprioPacket,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import (
    BridgeGroundTruthWorld,
    SingleBridgeTrialResult,
    TruthLogger,
    aggregate_positive_trials,
    compute_bridge_gt_in_bg,
    evaluate_bridge_lock_error,
    quat_wxyz_to_yaw,
    wrap_angle_rad,
)
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import register_terrain_extension
from quad_sim.vision import CameraConfig

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
DETECTOR_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
OUT_DIR = REPO_ROOT / "reports" / "stage4_preview"

THRESH_LOCK_MIN = 95
THRESH_LON_P95_CM = 4.0
THRESH_LAT_P95_CM = 2.0
THRESH_YAW_P95_DEG = 2.0
THRESH_NEG_MAX = 0


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def _register_stage4_custom_terrains(bridge_poses: list[tuple[str, float, float, float]]) -> None:
    """动态注册内存中的随机独木桥位姿与远端遮挡桥扩展（绝不修改 inputs/ 任何文件）。"""
    for name, bx, by, byaw in bridge_poses:
        def _make_builder(x0: float, y0: float, yaw0: float):
            def _builder(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
                ox, oy, oz = origin
                ET.SubElement(
                    worldbody,
                    "geom",
                    {
                        "name": "rand_bridge_deck",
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

    # Exit-occluded short bridge: 1.40 m bridge with a vertical occlusion screen at s = 0.95 m blocking the exit
    def _build_exit_occluded(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "occ_bridge_deck",
                "type": "box",
                "pos": f"{ox + 1.70:.4f} {oy:.4f} {oz + 0.05:.4f}",
                "size": "0.700 0.200 0.050",
                "rgba": "0.20 0.55 0.24 1",
                "friction": "0.8 0.1 0.1",
            },
        )
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "occ_far_blocker",
                "type": "box",
                "pos": f"{ox + 1.98:.4f} {oy:.4f} {oz + 0.35:.4f}",
                "size": "0.040 0.650 0.350",
                "rgba": "0.65 0.35 0.22 1",
                "friction": "0.8 0.1 0.1",
            },
        )
    register_terrain_extension("stage4_exit_occluded_bridge", _build_exit_occluded)

    # Close occlusion wall (for negative Group 4)
    def _build_close_wall(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "close_occ_wall",
                "type": "box",
                "pos": f"{ox + 0.55:.4f} {oy:.4f} {oz + 0.35:.4f}",
                "size": "0.040 1.200 0.350",
                "rgba": "0.55 0.45 0.40 1",
            },
        )
    register_terrain_extension("stage4_close_wall", _build_close_wall)


def _render_gods_eye_rgb(
    runner: MuJoCoSim2SimRunner,
    *,
    lookat: tuple[float, float, float],
    distance: float = 3.2,
    azimuth: float = 152.0,
    elevation: float = -30.0,
    width: int = 640,
    height: int = 400,
) -> np.ndarray:
    """使用 MuJoCo 独立自由相机渲染第三人称上帝视角 RGB 图像（仅用于离线可视化预览）。"""
    renderer = mujoco.Renderer(runner.model, height=height, width=width)
    try:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = float(distance)
        cam.azimuth = float(azimuth)
        cam.elevation = float(elevation)
        renderer.disable_depth_rendering()
        renderer.update_scene(runner.sensor_data, camera=cam)
        return renderer.render().copy()
    finally:
        renderer.close()


def _project_bg_point_to_uv(
    p_bg: np.ndarray,
    R_bg_b: np.ndarray,
    T_bc: np.ndarray,
    K: np.ndarray,
) -> tuple[float, float] | None:
    """将重力对齐机体系 B_g 中的 3D 点投影到 D435i 图像像素 (u, v)。"""
    R_bg_opt = R_bg_b @ T_bc[:3, :3]
    cam_bg = R_bg_b @ T_bc[:3, 3]
    p_opt = R_bg_opt.T @ (np.asarray(p_bg, dtype=np.float64) - cam_bg)
    if p_opt[2] <= 0.05:
        return None
    u = K[0, 0] * (p_opt[0] / p_opt[2]) + K[0, 2]
    v = K[1, 1] * (p_opt[1] / p_opt[2]) + K[1, 2]
    return float(u), float(v)


def _colorize_depth_with_overlay(
    depth_frame: DepthFrame,
    det: BridgeDetectionResult | None,
    track: BridgeTrackState | None,
) -> np.ndarray:
    """生成第一人称 D435i 深度伪彩叠图：内点高亮、左右平行边、入口横边、中心轴与 P1/P2 锚点。"""
    span = max(1e-6, depth_frame.max_depth_m - depth_frame.min_depth_m)
    norm = (depth_frame.depth_m - depth_frame.min_depth_m) / span
    norm_u8 = np.clip(np.nan_to_num(norm, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO)
    vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    vis[~depth_frame.valid_mask] = np.array([42, 24, 52], dtype=np.uint8)

    if det is not None and det.verdict == EvidenceStatus.PASS:
        R_bg_b = det.R_bg_b
        T_bc = depth_frame.T_BC
        K = depth_frame.K
        z_top = float(det.entrance_bg[2])

        # Highlight top-surface inlier polygon semi-transparently
        corners_bg = [
            np.array([det.left_edge_start_bg[0], det.left_edge_start_bg[1], z_top]),
            np.array([det.left_edge_end_bg[0], det.left_edge_end_bg[1], z_top]),
            np.array([det.right_edge_end_bg[0], det.right_edge_end_bg[1], z_top]),
            np.array([det.right_edge_start_bg[0], det.right_edge_start_bg[1], z_top]),
        ]
        uvs = [_project_bg_point_to_uv(c, R_bg_b, T_bc, K) for c in corners_bg]
        if all(p is not None for p in uvs):
            poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in uvs], dtype=np.int32)
            overlay = vis.copy()
            cv2.fillPoly(overlay, [poly], (30, 235, 90))
            vis = cv2.addWeighted(vis, 0.72, overlay, 0.28, 0.0)
            # Left & right parallel edges (bright yellow)
            cv2.line(vis, tuple(poly[0]), tuple(poly[1]), (255, 240, 40), 2, cv2.LINE_AA)
            cv2.line(vis, tuple(poly[3]), tuple(poly[2]), (255, 240, 40), 2, cv2.LINE_AA)
            # Entrance transverse edge (thick magenta)
            cv2.line(vis, tuple(poly[0]), tuple(poly[3]), (255, 40, 210), 3, cv2.LINE_AA)

        # Centerline & P1/P2 anchors
        e_bg = det.entrance_bg
        u_vec = np.array([math.cos(det.axis_yaw_bg), math.sin(det.axis_yaw_bg), 0.0])
        c_end_bg = e_bg + min(1.5, max(0.6, det.covisible_length_m)) * u_vec
        uv_e = _project_bg_point_to_uv(e_bg, R_bg_b, T_bc, K)
        uv_ce = _project_bg_point_to_uv(c_end_bg, R_bg_b, T_bc, K)
        if uv_e is not None and uv_ce is not None:
            cv2.arrowedLine(
                vis,
                (int(round(uv_e[0])), int(round(uv_e[1]))),
                (int(round(uv_ce[0])), int(round(uv_ce[1]))),
                (0, 240, 255), 2, cv2.LINE_AA, tipLength=0.12,
            )
        if track is not None and track.anchors.p2_valid:
            for lbl, pt_bg, col in (
                ("P1", track.anchors.p1_bg, (255, 165, 0)),
                ("P2", track.anchors.p2_bg, (255, 50, 50)),
            ):
                uv_a = _project_bg_point_to_uv(pt_bg, R_bg_b, T_bc, K)
                if uv_a is not None and 0 <= uv_a[0] < depth_frame.width and 0 <= uv_a[1] < depth_frame.height:
                    pt_i = (int(round(uv_a[0])), int(round(uv_a[1])))
                    cv2.circle(vis, pt_i, 5, col, -1, cv2.LINE_AA)
                    cv2.circle(vis, pt_i, 5, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(vis, lbl, (pt_i[0] + 6, pt_i[1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        state_str = track.state.name if track is not None else "PASS"
        votes_str = f"{track.consistent_votes}/{track.window_count}" if track is not None else "1/1"
        len_str = f"{det.length_m:.2f}m" if (det.length_known and det.length_m is not None) else "UNKNOWN"
        hud = f"{state_str} ({votes_str}) | W={det.width_m:.3f}m H={det.height_m:.3f}m L={len_str}"
        cv2.rectangle(vis, (0, 0), (depth_frame.width, 22), (18, 22, 30), -1)
        cv2.putText(vis, hud, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 255, 140), 1, cv2.LINE_AA)
    return vis


def _run_positive_trial(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    det: CppBridgeDetector,
    bank: CppObstacleTrackBank,
    odom: CppLegOdomEstimator,
    *,
    trial_index: int,
    group: str,
    bridge_gt: BridgeGroundTruthWorld,
    dist_start_m: float,
    lat_offset_m: float,
    yaw_offset_rad: float,
    walk_vx_m_s: float,
    max_steps: int = 95,
    capture_vis_bundle: bool = False,
) -> tuple[SingleBridgeTrialResult, dict | None]:
    """执行单段正例白名单靠近试验（仅吃 DepthFrame + Stage 2 LegOdom）。"""
    u_gt = np.array([math.cos(bridge_gt.axis_yaw_world), math.sin(bridge_gt.axis_yaw_world)])
    v_gt = np.array([-u_gt[1], u_gt[0]])
    spawn_xy = bridge_gt.entrance_world[:2] - dist_start_m * u_gt + lat_offset_m * v_gt
    spawn_yaw = wrap_angle_rad(bridge_gt.axis_yaw_world + yaw_offset_rad)

    adapter.reset(
        spawn_pos=(float(spawn_xy[0]), float(spawn_xy[1]), 0.306),
        spawn_quat_wxyz=_yaw_to_quat_wxyz(spawn_yaw),
        clear_command=True,
    )
    det.reset()
    bank.reset()
    odom.reset()
    truth = TruthLogger(purpose="evaluation_only")

    locked_res: SingleBridgeTrialResult | None = None
    vis_bundle: dict | None = None
    depth_frames = 0
    max_votes = 0

    odom_traj = []
    frame_dets_odom = []
    tr0 = None
    ost0 = None
    saw_first_lock = False

    for k in range(max_steps):
        # Start walking immediately so robot genuinely approaches the bridge in motion
        # (never locking during an artificial standing warmup!).
        cmd = VelocityCmd(walk_vx_m_s, 0.0, 0.0)
        pkt = adapter.step(cmd)
        ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
        tr = truth.record_from_runner(runner)
        if k == 0:
            tr0 = tr
            ost0 = ost
        odom_traj.append(ost.pos_odom[:2].copy())

        # Begin perception once robot has accelerated into walking motion (k >= 10, t >= 0.20s)
        if pkt.depth_frame is not None and k >= 10:
            depth_frames += 1
            d = det.detect(pkt.depth_frame, pkt.imu)
            tk = bank.update(d, ost)
            max_votes = max(max_votes, tk.consistent_votes)

            if capture_vis_bundle and d.verdict == EvidenceStatus.PASS:
                # Transform single-frame detection into odom for convergence plot
                from quad_nav.eval import quat_wxyz_to_rotmat
                R_ob = quat_wxyz_to_rotmat(ost.quat_odom_body_wxyz)
                e_o = ost.pos_odom + R_ob @ (d.R_bg_b.T @ d.entrance_bg)
                u_o = R_ob @ (d.R_bg_b.T @ np.array([math.cos(d.axis_yaw_bg), math.sin(d.axis_yaw_bg), 0.0]))
                frame_dets_odom.append({
                    "t": pkt.sim_time_s,
                    "e_odom": e_o.copy(),
                    "yaw_odom": math.atan2(float(u_o[1]), float(u_o[0])),
                    "locked": tk.is_locked,
                })

            if tk.is_locked and not saw_first_lock:
                saw_first_lock = True
                lon_m, lat_m, yaw_deg, true_dist = evaluate_bridge_lock_error(
                    est_entrance_bg=tk.entrance_bg_pred,
                    est_axis_yaw_bg=tk.axis_yaw_bg_pred,
                    robot_pos_world=tr.pos_world_m,
                    robot_quat_world_wxyz=tr.quat_world_wxyz,
                    bridge_gt=bridge_gt,
                )
                in_window = (0.90 <= true_dist <= 2.50)
                if in_window:
                    locked_res = SingleBridgeTrialResult(
                        trial_index=trial_index,
                        group=group,
                        is_positive=True,
                        locked=True,
                        lock_time_s=float(pkt.sim_time_s),
                        lock_dist_m=float(true_dist),
                        lon_err_cm=float(lon_m * 100.0),
                        lat_err_cm=float(lat_m * 100.0),
                        yaw_err_deg=float(yaw_deg),
                        width_err_cm=float(abs(tk.width_m - bridge_gt.width_m) * 100.0),
                        height_err_cm=float(abs(tk.height_m - bridge_gt.height_m) * 100.0),
                        length_known_at_lock=bool(tk.length_known),
                        false_pass_frames=0,
                        total_depth_frames=depth_frames,
                        max_votes_seen=max_votes,
                    )
                    if capture_vis_bundle:
                        # Capture third-person God's-eye & first-person depth at the EXACT lock instant!
                        mid_look = 0.50 * tr.pos_world_m + 0.50 * bridge_gt.entrance_world
                        mid_look[2] = 0.10
                        az_deg = math.degrees(bridge_gt.axis_yaw_world) + 160.0
                        god_rgb = _render_gods_eye_rgb(
                            runner,
                            lookat=(float(mid_look[0]), float(mid_look[1]), float(mid_look[2])),
                            distance=3.05,
                            azimuth=az_deg,
                            elevation=-29.0,
                        )
                        depth_ov = _colorize_depth_with_overlay(pkt.depth_frame, d, tk)
                        gt_e_bg, gt_yaw_bg = compute_bridge_gt_in_bg(
                            tr.pos_world_m, tr.quat_world_wxyz, bridge_gt
                        )
                        from quad_nav.eval import quat_wxyz_to_rotmat
                        R_ob = quat_wxyz_to_rotmat(ost.quat_odom_body_wxyz)
                        gt_e_o = ost.pos_odom + R_ob @ (d.R_bg_b.T @ gt_e_bg)
                        gt_u_o = R_ob @ (d.R_bg_b.T @ np.array([math.cos(gt_yaw_bg), math.sin(gt_yaw_bg), 0.0]))
                        gt_yaw_o = math.atan2(float(gt_u_o[1]), float(gt_u_o[0]))
                        vis_bundle = {
                            "god_rgb": god_rgb,
                            "depth_overlay": depth_ov,
                            "odom_traj": np.asarray(odom_traj),
                            "frame_dets_odom": list(frame_dets_odom),
                            "locked_track": tk,
                            "gt_e_odom": gt_e_o,
                            "gt_yaw_odom": gt_yaw_o,
                            "bridge_gt": bridge_gt,
                            "lock_result": locked_res,
                        }
                break
        # Stop early if robot got too close (< 0.85 m) to avoid stepping onto the bridge during Stage 4 test
        gt_e_now, _ = compute_bridge_gt_in_bg(tr.pos_world_m, tr.quat_world_wxyz, bridge_gt)
        if gt_e_now[0] < 0.85 and locked_res is None:
            break

    if locked_res is None:
        locked_res = SingleBridgeTrialResult(
            trial_index=trial_index,
            group=group,
            is_positive=True,
            locked=False,
            lock_time_s=None,
            lock_dist_m=None,
            lon_err_cm=None,
            lat_err_cm=None,
            yaw_err_deg=None,
            width_err_cm=None,
            height_err_cm=None,
            length_known_at_lock=False,
            false_pass_frames=0,
            total_depth_frames=depth_frames,
            max_votes_seen=max_votes,
        )
    return locked_res, vis_bundle


def _run_negative_trial(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    det: CppBridgeDetector,
    bank: CppObstacleTrackBank,
    odom: CppLegOdomEstimator,
    *,
    trial_index: int,
    group: str,
    spawn_pos: tuple[float, float, float],
    spawn_yaw: float,
    walk_vx: float = 0.25,
    steps: int = 36,
    frame_transform=None,
    capture_snap: bool = False,
) -> tuple[SingleBridgeTrialResult, dict | None]:
    """执行单段负例抗误锁试验（允许自定义退化深度帧变换如全 NaN 或视锥裁切）。"""
    adapter.reset(
        spawn_pos=spawn_pos,
        spawn_quat_wxyz=_yaw_to_quat_wxyz(spawn_yaw),
        clear_command=True,
    )
    det.reset()
    bank.reset()
    odom.reset()

    locked = False
    false_pass = 0
    depth_frames = 0
    max_votes = 0
    snap = None

    for k in range(steps):
        cmd = VelocityCmd(0.0, 0.0, 0.0) if k < 10 else VelocityCmd(walk_vx, 0.0, 0.0)
        pkt = adapter.step(cmd)
        ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
        if pkt.depth_frame is not None:
            depth_frames += 1
            df = frame_transform(pkt.depth_frame) if frame_transform is not None else pkt.depth_frame
            d = det.detect(df, pkt.imu)
            if d.verdict == EvidenceStatus.PASS:
                false_pass += 1
            tk = bank.update(d, ost)
            max_votes = max(max_votes, tk.consistent_votes)
            if tk.is_locked:
                locked = True
            if capture_snap and k >= 14 and snap is None:
                snap = {
                    "group": group,
                    "depth_vis": _colorize_depth_with_overlay(df, None, None),
                    "reason": d.reject_reason.name,
                    "verdict": d.verdict.name,
                }

    res = SingleBridgeTrialResult(
        trial_index=trial_index,
        group=group,
        is_positive=False,
        locked=locked,
        lock_time_s=None,
        lock_dist_m=None,
        lon_err_cm=None,
        lat_err_cm=None,
        yaw_err_deg=None,
        width_err_cm=None,
        height_err_cm=None,
        length_known_at_lock=False,
        false_pass_frames=false_pass,
        total_depth_frames=depth_frames,
        max_votes_seen=max_votes,
    )
    return res, snap


def _run_truth_isolation_check(
    runner: MuJoCoSim2SimRunner,
    det_cfg: BridgeDetectorConfig,
    tr_cfg: ObstacleTrackConfig,
) -> dict:
    """真值隔离红线检验：开启并每拍打乱 TruthLogger vs 关闭真值，白名单流、检测与锁点输出逐字节一致。"""
    def _exec(use_truth: bool) -> list[bytes]:
        adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
        det = CppBridgeDetector(det_cfg)
        bank = CppObstacleTrackBank(tr_cfg)
        odom = CppLegOdomEstimator()
        truth = TruthLogger(purpose="evaluation_only") if use_truth else None
        yaw = math.pi + math.radians(4.0)
        adapter.reset(spawn_pos=(0.72, 2.04, 0.306), spawn_quat_wxyz=_yaw_to_quat_wxyz(yaw))
        digests: list[bytes] = []
        for k in range(40):
            cmd = VelocityCmd(0.0, 0.0, 0.0) if k < 12 else VelocityCmd(0.26, 0.0, 0.0)
            pkt = adapter.step(cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            if truth is not None:
                truth.record_from_runner(runner)
                truth.shuffle_records_inplace(seed=k + 17)
            digests.append(pkt.digest_bytes())
            digests.append(ost.digest_bytes())
            if pkt.depth_frame is not None:
                d = det.detect(pkt.depth_frame, pkt.imu)
                tk = bank.update(d, ost)
                digests.append(d.digest_bytes())
                digests.append(tk.digest_bytes())
        adapter.close(); det.close(); bank.close(); odom.close()
        return digests

    d_with = _exec(True)
    d_without = _exec(False)
    bit_exact = (len(d_with) == len(d_without)) and all(a == b for a, b in zip(d_with, d_without))
    return {"bit_exact": bool(bit_exact), "digest_count": len(d_with)}


def _run_speed_benchmark(
    runner: MuJoCoSim2SimRunner,
    det_cfg: BridgeDetectorConfig,
    tr_cfg: ObstacleTrackConfig,
    num_frames: int = 450,
) -> dict:
    """采集真实 D435i 424x240 独木桥靠近帧并连续压测 450 帧 C++ 检测+校验+锁点耗时。"""
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    yaw = math.pi + math.radians(3.0)
    adapter.reset(spawn_pos=(0.78, 2.02, 0.306), spawn_quat_wxyz=_yaw_to_quat_wxyz(yaw))
    samples = []
    for k in range(40):
        pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 10 else VelocityCmd(0.24, 0.0, 0.0))
        ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
        if pkt.depth_frame is not None:
            samples.append((pkt.depth_frame, pkt.imu, ost))
    adapter.close(); odom.close()

    from dataclasses import replace as dc_replace
    det = CppBridgeDetector(det_cfg)
    bank = CppObstacleTrackBank(tr_cfg)
    times_ms: list[float] = []
    # Warm-up 10 frames with exact synchronized timestamps
    t_cur = 1.0
    for i in range(10):
        df0, imu0, ost0 = samples[i % len(samples)]
        t_cur += 0.04
        df_w = DepthFrame(
            sim_time_s=t_cur, step_index=i, width=df0.width, height=df0.height,
            depth_m=df0.depth_m, valid_mask=df0.valid_mask, K=df0.K, T_BC=df0.T_BC,
            min_depth_m=df0.min_depth_m, max_depth_m=df0.max_depth_m,
        )
        ost_w = dc_replace(ost0, sim_time_s=t_cur)
        d = det.detect(df_w, imu0)
        bank.update(d, ost_w)

    det.reset(); bank.reset()
    t_cur = 10.0
    for i in range(num_frames):
        df0, imu0, ost0 = samples[i % len(samples)]
        t_cur += 0.04
        df_i = DepthFrame(
            sim_time_s=t_cur, step_index=i, width=df0.width, height=df0.height,
            depth_m=df0.depth_m, valid_mask=df0.valid_mask, K=df0.K, T_BC=df0.T_BC,
            min_depth_m=df0.min_depth_m, max_depth_m=df0.max_depth_m,
        )
        ost_i = dc_replace(ost0, sim_time_s=t_cur)
        t0 = time.perf_counter()
        d = det.detect(df_i, imu0)
        bank.update(d, ost_i)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    det.close(); bank.close()

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "num_frames": num_frames,
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _run_ros2_verifier() -> dict:
    """在独立干净系统 ROS 2 Humble 环境下运行 scripts/verify_ros2_stage4.py。"""
    cmd = (
        'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; '
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
        'set +u; source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash; set -u; '
        'python3 scripts/verify_ros2_stage4.py'
    )
    t0 = time.perf_counter()
    proc = subprocess.run(["bash", "-c", cmd], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60)
    dt = time.perf_counter() - t0
    return {
        "passed": proc.returncode == 0,
        "returncode": int(proc.returncode),
        "duration_s": float(dt),
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _generate_overview_figure(
    *,
    out_path: Path,
    vis_bundle: dict,
    pos_trials: list[SingleBridgeTrialResult],
    pos_metrics,
    neg_trials: list[SingleBridgeTrialResult],
    neg_snaps: list[dict],
    speed_stats: dict,
    exit_occ_ok: bool,
    ros2_status: str,
) -> None:
    """绘制主人专属 5 视角高清验收总览图（含第三人称上帝视角 + 第一人称叠图 + odom 收敛 + 100 正例误差 + 4 组负例拼图）。"""
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(20, 12.2), dpi=150, facecolor="#0f172a")
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.08, 1.0], width_ratios=[1.15, 1.15, 1.10],
                  hspace=0.28, wspace=0.22, left=0.04, right=0.98, top=0.91, bottom=0.06)

    # Title banner
    fig.suptitle(
        "ROBOCON Stage 4: C++17 Unified Geometry Verification & Narrow Bridge Detection Overview",
        color="#f8fafc", fontsize=17, fontweight="bold", y=0.972,
    )
    subtitle = (
        f"Pos Lock: {pos_metrics.locked_in_window_count}/{pos_metrics.total_trials} (>=95) | "
        f"Lon P95={pos_metrics.lon_p95_cm:.2f}cm (<=4) | Lat P95={pos_metrics.lat_p95_cm:.2f}cm (<=2) | "
        f"Yaw P95={pos_metrics.yaw_p95_deg:.2f}deg (<=2.0) | "
        f"Neg False Locks: {sum(1 for t in neg_trials if t.locked)}/{len(neg_trials)} (0) | "
        f"C++: {speed_stats['mean_ms']:.2f}ms (P99 {speed_stats['p99_ms']:.2f}ms) | "
        f"ExitOccluded: {'PASS' if exit_occ_ok else 'FAIL'} | ROS2: {ros2_status.upper()}"
    )
    fig.text(0.5, 0.936, subtitle, ha="center", color="#38bdf8", fontsize=10.5, fontweight="bold")

    # Panel 1: Third-Person God's-Eye View (MuJoCo RGB)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(vis_bundle["god_rgb"])
    lr = vis_bundle["lock_result"]
    ax1.set_title(
        f"(1) Third-Person God's-Eye View @ Lock (d={lr.lock_dist_m:.2f}m)\n"
        f"Robocon2027 platform_04 (0.40m W x 0.10m H x 3.00m L)",
        color="#f8fafc", fontsize=11, fontweight="bold", pad=8,
    )
    ax1.axis("off")

    # Panel 2: D435i First-Person Depth Overlay
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(vis_bundle["depth_overlay"])
    ax2.set_title(
        "(2) D435i First-Person Depth + Fitted Inliers / Parallel Edges / Entrance\n"
        "Green=Top Plane, Yellow=L/R Edges, Magenta=Entrance, Orange/Red=P1/P2",
        color="#f8fafc", fontsize=11, fontweight="bold", pad=8,
    )
    ax2.axis("off")

    # Panel 3: Top-Down odom Convergence & P1-P4 Anchors
    ax3 = fig.add_subplot(gs[0, 2], facecolor="#1e293b")
    traj = vis_bundle["odom_traj"]
    tk: BridgeTrackState = vis_bundle["locked_track"]
    gt_e = vis_bundle["gt_e_odom"]
    gt_yaw = vis_bundle["gt_yaw_odom"]
    bgt: BridgeGroundTruthWorld = vis_bundle["bridge_gt"]

    def _bridge_rect(ex, ey, yaw, w, length):
        ca, sa = math.cos(yaw), math.sin(yaw)
        nx, ny = -sa, ca
        hw = 0.5 * w
        pts = np.array([
            [ex + hw * nx, ey + hw * ny],
            [ex + length * ca + hw * nx, ey + length * sa + hw * ny],
            [ex + length * ca - hw * nx, ey + length * sa - hw * ny],
            [ex - hw * nx, ey - hw * ny],
            [ex + hw * nx, ey + hw * ny],
        ])
        return pts

    gt_poly = _bridge_rect(gt_e[0], gt_e[1], gt_yaw, bgt.width_m, 2.0)
    est_poly = _bridge_rect(tk.entrance_odom[0], tk.entrance_odom[1], tk.axis_yaw_odom, tk.width_m, 2.0)

    ax3.plot(traj[:, 0], traj[:, 1], "-", color="#38bdf8", lw=2.2, label="LegOdom traj")
    ax3.scatter(traj[-1, 0], traj[-1, 1], color="#38bdf8", s=65, marker=">", zorder=6, label="Robot @ lock")
    ax3.plot(gt_poly[:, 0], gt_poly[:, 1], "--", color="#f8fafc", lw=1.6, alpha=0.8, label="GT bridge (2m shown)")
    ax3.plot(est_poly[:, 0], est_poly[:, 1], "-", color="#22c55e", lw=2.4, label="Locked bridge (odom)")

    dets_xy = np.array([d["e_odom"][:2] for d in vis_bundle["frame_dets_odom"]])
    if dets_xy.size > 0:
        ax3.scatter(dets_xy[:, 0], dets_xy[:, 1], c="#facc15", s=26, alpha=0.85, zorder=5, label="Per-frame P2 votes")

    if tk.anchors.p1_valid:
        ax3.scatter(tk.anchors.p1_odom[0], tk.anchors.p1_odom[1], c="#fb923c", s=95, marker="D", edgecolors="white", zorder=7, label="P1=(-a,0)")
    if tk.anchors.p2_valid:
        ax3.scatter(tk.anchors.p2_odom[0], tk.anchors.p2_odom[1], c="#ef4444", s=110, marker="o", edgecolors="white", zorder=8, label="P2=(0,0) Entry")

    ax3.annotate(
        f"Lock Err: lon={lr.lon_err_cm:.2f}cm, lat={lr.lat_err_cm:.2f}cm, yaw={lr.yaw_err_deg:.2f}deg\n"
        f"P3/P4: NOT FABRICATED (length_known={tk.length_known})",
        xy=(tk.entrance_odom[0], tk.entrance_odom[1]),
        xytext=(0.03, 0.04), textcoords="axes fraction",
        color="#fde047", fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#334155", alpha=0.9),
    )
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.set_xlabel("odom X (m)", color="#cbd5e1")
    ax3.set_ylabel("odom Y (m)", color="#cbd5e1")
    ax3.set_title("(3) Top-Down odom Multi-Frame Convergence & H-Anchors", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    ax3.tick_params(colors="#cbd5e1")
    ax3.grid(True, color="#334155", alpha=0.5, ls=":")
    ax3.legend(loc="upper right", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 4: 100 Positive Trials Error Distribution (Lon / Lat / Yaw with red thresholds)
    ax4 = fig.add_subplot(gs[1, 0:2], facecolor="#1e293b")
    locked_pos = [t for t in pos_trials if t.locked and t.lon_err_cm is not None]
    lons = np.array([t.lon_err_cm for t in locked_pos], dtype=np.float64)
    lats = np.array([t.lat_err_cm for t in locked_pos], dtype=np.float64)
    yaws = np.array([t.yaw_err_deg for t in locked_pos], dtype=np.float64)

    positions = [1.0, 2.2, 3.4]
    data_list = [lons, lats, yaws]
    thresh_list = [THRESH_LON_P95_CM, THRESH_LAT_P95_CM, THRESH_YAW_P95_DEG]
    labels = [
        f"Longitudinal (cm)\nP95={pos_metrics.lon_p95_cm:.2f} / Max={pos_metrics.lon_max_cm:.2f}",
        f"Lateral (cm)\nP95={pos_metrics.lat_p95_cm:.2f} / Max={pos_metrics.lat_max_cm:.2f}",
        f"Axis Yaw (deg)\nP95={pos_metrics.yaw_p95_deg:.2f} / Max={pos_metrics.yaw_max_deg:.2f}",
    ]
    colors = ["#38bdf8", "#34d399", "#fbbf24"]

    p95_list = [pos_metrics.lon_p95_cm, pos_metrics.lat_p95_cm, pos_metrics.yaw_p95_deg]
    rng_j = np.random.default_rng(7)
    for pos_x, vals, thr, col, p95_inc in zip(positions, data_list, thresh_list, colors, p95_list):
        if vals.size > 0:
            jitter = rng_j.uniform(-0.18, 0.18, size=vals.size)
            ax4.scatter(pos_x + jitter, vals, color=col, alpha=0.55, s=22, zorder=3)
            bp = ax4.boxplot(
                [vals], positions=[pos_x], widths=0.38, patch_artist=True, showfliers=False,
                medianprops=dict(color="#ffffff", lw=2.0),
                whiskerprops=dict(color="#cbd5e1", lw=1.3),
                capprops=dict(color="#cbd5e1", lw=1.3),
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(col)
                patch.set_alpha(0.35)
                patch.set_edgecolor(col)
        # Red P95 gate line per metric
        ax4.plot([pos_x - 0.36, pos_x + 0.36], [thr, thr], "--", color="#ef4444", lw=2.4, zorder=5)
        ax4.text(pos_x + 0.38, thr, f"Gate <= {thr:.1f}", color="#f87171", fontsize=8.5, va="center", fontweight="bold")
        if math.isfinite(p95_inc):
            ax4.scatter([pos_x], [p95_inc], color="#f43f5e", marker="D", s=55, edgecolors="white", zorder=6)

    ax4.set_xticks(positions)
    ax4.set_xticklabels(labels, color="#f8fafc", fontsize=10, fontweight="bold")
    ax4.set_xlim(0.3, 4.35)
    y_candidates = [4.6]
    if lons.size > 0:
        y_candidates.append(float(np.max(lons)) * 1.18)
    if yaws.size > 0:
        y_candidates.append(float(np.max(yaws)) * 1.18)
    ax4.set_ylim(0.0, max(y_candidates))
    ax4.set_ylabel("Absolute Error @ Lock (cm / deg)", color="#cbd5e1", fontsize=10)
    ax4.set_title(
        f"(4) 100 Independent Positive Approach Trials Error Distribution "
        f"(Locked: {pos_metrics.locked_in_window_count}/{pos_metrics.total_trials}, Red Dashed = P95 Hard Gates, Diamond = P95)",
        color="#f8fafc", fontsize=11, fontweight="bold", pad=8,
    )
    ax4.tick_params(colors="#cbd5e1")
    ax4.grid(True, axis="y", color="#334155", alpha=0.5, ls=":")

    # Panel 5: 4-Group Negative Zero-False-Lock Comparison Collage (2x2 subgrid inside gs[1, 2])
    sub_gs = gs[1, 2].subgridspec(2, 2, wspace=0.06, hspace=0.22)
    group_counts = {}
    for t in neg_trials:
        g = t.group
        group_counts.setdefault(g, [0, 0])
        group_counts[g][1] += 1
        if t.locked:
            group_counts[g][0] += 1

    for idx, snap in enumerate(neg_snaps[:4]):
        r, c = divmod(idx, 2)
        ax_n = fig.add_subplot(sub_gs[r, c])
        ax_n.imshow(snap["depth_vis"])
        g = snap["group"]
        fl, tot = group_counts.get(g, [0, 25])
        ax_n.set_title(
            f"{g}: {fl}/{tot} Lock\n({snap['reason']})",
            color="#4ade80" if fl == 0 else "#f87171",
            fontsize=8.2, fontweight="bold", pad=3,
        )
        ax_n.axis("off")

    fig.text(
        0.815, 0.455,
        f"(5) 4-Group Negative Distractors ({sum(1 for t in neg_trials if t.locked)}/{len(neg_trials)} False Locks)",
        ha="center", color="#f8fafc", fontsize=11, fontweight="bold",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 独木桥检测与多帧锁点硬验收脚本")
    parser.add_argument("--seed", type=int, default=202704, help="随机种子")
    parser.add_argument("--skip-ros2", action="store_true", help="跳过 ROS 2 子进程检查（仅调试用）")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Directory for this run's artifacts")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Never leave a previous PASS at the active metrics path if this run aborts.
    (out_dir / "stage4_metrics.json").write_text(
        '{"mode":"incomplete","stage":4,"all_passed":false}\n', encoding="utf-8"
    )

    t_start = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    det_cfg = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    tr_cfg = ObstacleTrackConfig.from_yaml(DETECTOR_YAML)

    # 5 randomized bridge placements (center_x, center_y, yaw_rad) on flat arena
    rand_bridge_specs = [
        ("stage4_rand_bridge_0", 2.40,  0.15, math.radians(0.0)),
        ("stage4_rand_bridge_1", 2.80, -0.30, math.radians(14.0)),
        ("stage4_rand_bridge_2", 2.20,  0.35, math.radians(-18.0)),
        ("stage4_rand_bridge_3", 3.10, -0.10, math.radians(24.0)),
        ("stage4_rand_bridge_4", 2.60,  0.20, math.radians(-22.0)),
    ]
    _register_stage4_custom_terrains(rand_bridge_specs)

    det = CppBridgeDetector(det_cfg)
    bank = CppObstacleTrackBank(tr_cfg)
    odom = CppLegOdomEstimator()

    pos_trials: list[SingleBridgeTrialResult] = []
    vis_bundle: dict | None = None

    print("=== [1/6] Positive 100 Independent Random Approaches (Robocon2027 platform_04 + Randomized Bridges) ===")
    # 1A: 25 trials directly on Robocon2027.xml platform_04 (clear east approach before high_wall_00)
    robo_runner = MuJoCoSim2SimRunner(
        scene="robocon2027",
        onnx_path=POLICY_ONNX,
        enable_camera=True,
        camera_cfg=cam_cfg,
    )
    robo_adapter = SimSensorAdapter(robo_runner, include_rgb_for_vis=False)
    gt_p04_east = BridgeGroundTruthWorld(
        FOR_EVALUATION_ONLY=True,
        entrance_world=np.array([-0.50, 2.00, 0.10], dtype=np.float64),
        axis_yaw_world=math.pi,
        width_m=0.40,
        height_m=0.10,
        length_m=3.00,
    )
    for i in range(25):
        # Clear of high_wall_00 (x=1.16) so rear legs never touch the wall behind the robot
        dist_start = float(rng.uniform(1.04, 1.24))
        lat_off = float(rng.uniform(-0.15, 0.15))
        yaw_off = math.radians(float(rng.uniform(-10.0, 10.0)))
        if i == 0:
            # Representative preview trial for owner's God's-eye + First-person overview
            dist_start, lat_off, yaw_off = 1.24, 0.08, math.radians(5.0)
        res, vb = _run_positive_trial(
            robo_runner, robo_adapter, det, bank, odom,
            trial_index=len(pos_trials),
            group="robocon2027_platform_04",
            bridge_gt=gt_p04_east,
            dist_start_m=dist_start,
            lat_offset_m=lat_off,
            yaw_offset_rad=yaw_off,
            walk_vx_m_s=0.26,
            max_steps=60,
            capture_vis_bundle=(i == 0),
        )
        pos_trials.append(res)
        if vb is not None:
            vis_bundle = vb

    # 1B: 75 trials across 5 randomized bridge poses (15 per pose) covering full 0.9 ~ 2.5 m window
    for bname, bx, by, byaw in rand_bridge_specs:
        r_bridge = MuJoCoSim2SimRunner(
            scene=bname,
            onnx_path=POLICY_ONNX,
            enable_camera=True,
            camera_cfg=cam_cfg,
        )
        a_bridge = SimSensorAdapter(r_bridge, include_rgb_for_vis=False)
        # SceneComposer attaches terrain extension at origin (1.0, 0.0, 0.0)
        cx_w = 1.0 + bx
        cy_w = by
        ent_w = np.array([
            cx_w - 1.50 * math.cos(byaw),
            cy_w - 1.50 * math.sin(byaw),
            0.10,
        ], dtype=np.float64)
        gt_rand = BridgeGroundTruthWorld(
            FOR_EVALUATION_ONLY=True,
            entrance_world=ent_w,
            axis_yaw_world=byaw,
            width_m=0.40,
            height_m=0.10,
            length_m=3.00,
        )
        for _ in range(15):
            # Spawn within 1.35..2.48 m so true first is_locked frame strictly falls within [0.90, 2.50] m in motion
            dist_start = float(rng.uniform(1.35, 2.48))
            lat_off = float(rng.uniform(-0.15, 0.15))
            yaw_off = math.radians(float(rng.uniform(-10.0, 10.0)))
            res, _ = _run_positive_trial(
                r_bridge, a_bridge, det, bank, odom,
                trial_index=len(pos_trials),
                group=bname,
                bridge_gt=gt_rand,
                dist_start_m=dist_start,
                lat_offset_m=lat_off,
                yaw_offset_rad=yaw_off,
                walk_vx_m_s=0.34,
                max_steps=120,
                capture_vis_bundle=False,
            )
            pos_trials.append(res)
        a_bridge.close()
        r_bridge.close()

    pos_metrics = aggregate_positive_trials(pos_trials)
    print(
        f"  Positive Locked: {pos_metrics.locked_in_window_count}/{pos_metrics.total_trials} "
        f"({pos_metrics.lock_rate*100:.1f}%) | "
        f"Lon P95={pos_metrics.lon_p95_cm:.2f}cm (Max={pos_metrics.lon_max_cm:.2f}cm) | "
        f"Lat P95={pos_metrics.lat_p95_cm:.2f}cm (Max={pos_metrics.lat_max_cm:.2f}cm) | "
        f"Yaw P95={pos_metrics.yaw_p95_deg:.2f}deg (Max={pos_metrics.yaw_max_deg:.2f}deg)"
    )

    print("=== [2/6] Exit-Occluded / Unseen-Exit Dedicated Check (length_known MUST be False) ===")
    occ_runner = MuJoCoSim2SimRunner(
        scene="stage4_exit_occluded_bridge",
        onnx_path=POLICY_ONNX,
        enable_camera=True,
        camera_cfg=cam_cfg,
    )
    occ_adapter = SimSensorAdapter(occ_runner, include_rgb_for_vis=False)
    gt_occ = BridgeGroundTruthWorld(
        FOR_EVALUATION_ONLY=True,
        entrance_world=np.array([1.0 + 1.00, 0.0, 0.10], dtype=np.float64),
        axis_yaw_world=0.0,
        width_m=0.40,
        height_m=0.10,
        length_m=1.40,
    )
    occ_res, _ = _run_positive_trial(
        occ_runner, occ_adapter, det, bank, odom,
        trial_index=0,
        group="exit_occluded",
        bridge_gt=gt_occ,
        dist_start_m=1.45,
        lat_offset_m=0.04,
        yaw_offset_rad=math.radians(-3.0),
        walk_vx_m_s=0.25,
        max_steps=60,
    )
    occ_adapter.close()
    occ_runner.close()
    all_long_length_unknown = all(not t.length_known_at_lock for t in pos_trials if t.locked)
    exit_occluded_passed = bool(occ_res.locked and (not occ_res.length_known_at_lock) and all_long_length_unknown)
    print(
        f"  Exit-Occluded: locked={occ_res.locked}, length_known={occ_res.length_known_at_lock}, "
        f"all_3m_unseen_unknown={all_long_length_unknown} -> {'PASS' if exit_occluded_passed else 'FAIL'}"
    )

    print("=== [3/6] Negative 100 Independent Trials Across 4 Distractor Groups (Target: 0/100 False Locks) ===")
    neg_trials: list[SingleBridgeTrialResult] = []
    neg_snaps: list[dict] = []

    # Group 1 (25): Empty flat ground & frustum-clipped flat ground
    flat_runner = MuJoCoSim2SimRunner(
        scene="flat",
        onnx_path=POLICY_ONNX,
        enable_camera=True,
        camera_cfg=cam_cfg,
    )
    flat_adapter = SimSensorAdapter(flat_runner, include_rgb_for_vis=False)
    for i in range(25):
        def _frustum_crop(df: DepthFrame, idx_i: int = i) -> DepthFrame:
            if idx_i < 13:
                return df
            # Oblique frustum-narrowed strip (left/right masked out to NaN, leaving only a 0.40m strip!)
            d_mod = df.depth_m.copy()
            m_mod = df.valid_mask.copy()
            w = df.width
            cut = int(w * 0.34)
            d_mod[:, :cut] = np.nan
            d_mod[:, w - cut:] = np.nan
            m_mod[:, :cut] = False
            m_mod[:, w - cut:] = False
            d_mod.flags.writeable = False
            m_mod.flags.writeable = False
            return DepthFrame(
                sim_time_s=df.sim_time_s, step_index=df.step_index, width=df.width, height=df.height,
                depth_m=d_mod, valid_mask=m_mod, K=df.K, T_BC=df.T_BC,
                min_depth_m=df.min_depth_m, max_depth_m=df.max_depth_m,
            )
        res, sn = _run_negative_trial(
            flat_runner, flat_adapter, det, bank, odom,
            trial_index=len(neg_trials),
            group="G1_Flat_Frustum",
            spawn_pos=(float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0)), 0.306),
            spawn_yaw=float(rng.uniform(-math.pi, math.pi)),
            walk_vx=0.28,
            steps=32,
            frame_transform=_frustum_crop,
            capture_snap=(i == 15),
        )
        neg_trials.append(res)
        if sn is not None:
            neg_snaps.append(sn)
    flat_adapter.close()
    flat_runner.close()

    # Group 2 (25): 0.80m square platforms in Robocon2027.xml (platform_02, platform_03, platform_08)
    plat_targets = [
        # (target_x, target_y, approach_yaw_center, dist_range)
        (3.225, 2.0, 0.0, (1.25, 1.85)),          # platform_03 from west
        (3.225, 2.0, -math.pi / 2.0, (1.20, 2.0)),# platform_03 from north
        (5.925, 2.0, math.pi / 2.0, (1.20, 2.1)), # platform_02 from south
        (-5.04, -2.0, math.pi / 2.0, (1.20, 1.8)),# platform_08 from south (h=0.36m)
    ]
    for i in range(25):
        tx, ty, ayaw, dr = plat_targets[i % len(plat_targets)]
        dist = float(rng.uniform(dr[0], dr[1]))
        # Include large lateral offsets (±0.35m) & oblique yaw (±25 deg) to test FOV-clipped half-platforms!
        lat = float(rng.uniform(-0.35, 0.35))
        yoff = math.radians(float(rng.uniform(-25.0, 25.0)))
        u_a = np.array([math.cos(ayaw), math.sin(ayaw)])
        v_a = np.array([-u_a[1], u_a[0]])
        sp_xy = np.array([tx, ty]) - dist * u_a + lat * v_a
        res, sn = _run_negative_trial(
            robo_runner, robo_adapter, det, bank, odom,
            trial_index=len(neg_trials),
            group="G2_0.8m_Platform",
            spawn_pos=(float(sp_xy[0]), float(sp_xy[1]), 0.306),
            spawn_yaw=wrap_angle_rad(ayaw + yoff),
            walk_vx=0.22,
            steps=32,
            capture_snap=(i == 0),
        )
        neg_trials.append(res)
        if sn is not None:
            neg_snaps.append(sn)

    # Group 3 (25): L-pit rough gravel & wood blocks in Robocon2027.xml
    pit_views = [
        (-4.15, 2.05, math.pi),        # looking into gravel pit from east
        (-4.20, 1.65, math.pi + 0.25), # oblique gravel + separator
        (-4.70, 0.80, math.pi),        # looking into wood pit from east
        (-5.10, -0.35, math.pi / 2.0), # looking into wood pit from south
    ]
    for i in range(25):
        px0, py0, pyaw = pit_views[i % len(pit_views)]
        res, sn = _run_negative_trial(
            robo_runner, robo_adapter, det, bank, odom,
            trial_index=len(neg_trials),
            group="G3_LPit_Rough",
            spawn_pos=(px0 + float(rng.uniform(-0.18, 0.18)), py0 + float(rng.uniform(-0.18, 0.18)), 0.306),
            spawn_yaw=wrap_angle_rad(pyaw + math.radians(float(rng.uniform(-18.0, 18.0)))),
            walk_vx=0.12,
            steps=32,
            capture_snap=(i == 0),
        )
        neg_trials.append(res)
        if sn is not None:
            neg_snaps.append(sn)

    # Group 4 (25): All-NaN / no-return (13) + close occlusion wall (12)
    wall_runner = MuJoCoSim2SimRunner(
        scene="stage4_close_wall",
        onnx_path=POLICY_ONNX,
        enable_camera=True,
        camera_cfg=cam_cfg,
    )
    wall_adapter = SimSensorAdapter(wall_runner, include_rgb_for_vis=False)
    for i in range(25):
        if i < 13:
            def _make_all_nan(df: DepthFrame) -> DepthFrame:
                d_nan = np.full_like(df.depth_m, np.nan)
                m_zero = np.zeros_like(df.valid_mask)
                d_nan.flags.writeable = False
                m_zero.flags.writeable = False
                return DepthFrame(
                    sim_time_s=df.sim_time_s, step_index=df.step_index, width=df.width, height=df.height,
                    depth_m=d_nan, valid_mask=m_zero, K=df.K, T_BC=df.T_BC,
                    min_depth_m=df.min_depth_m, max_depth_m=df.max_depth_m,
                )
            res, sn = _run_negative_trial(
                wall_runner, wall_adapter, det, bank, odom,
                trial_index=len(neg_trials),
                group="G4_NaN_Occlusion",
                spawn_pos=(0.0, 0.0, 0.306),
                spawn_yaw=0.0,
                walk_vx=0.0,
                steps=28,
                frame_transform=_make_all_nan,
                capture_snap=(i == 0),
            )
        else:
            # Standing directly facing close vertical occlusion wall at 0.25..0.55 m
            x_sp = float(rng.uniform(0.95, 1.25))  # wall is at x = 1.55 m
            res, sn = _run_negative_trial(
                wall_runner, wall_adapter, det, bank, odom,
                trial_index=len(neg_trials),
                group="G4_NaN_Occlusion",
                spawn_pos=(x_sp, float(rng.uniform(-0.25, 0.25)), 0.306),
                spawn_yaw=math.radians(float(rng.uniform(-12.0, 12.0))),
                walk_vx=0.0,
                steps=28,
                capture_snap=False,
            )
        neg_trials.append(res)
        if sn is not None:
            neg_snaps.append(sn)
    wall_adapter.close()
    wall_runner.close()

    neg_false_locks = sum(1 for t in neg_trials if t.locked)
    neg_by_group = {}
    for t in neg_trials:
        neg_by_group.setdefault(t.group, {"trials": 0, "false_locks": 0, "false_pass_frames": 0})
        neg_by_group[t.group]["trials"] += 1
        neg_by_group[t.group]["false_locks"] += (1 if t.locked else 0)
        neg_by_group[t.group]["false_pass_frames"] += t.false_pass_frames
    print(f"  Negative False Locks: {neg_false_locks}/{len(neg_trials)} | breakdown={neg_by_group}")

    print("=== [4/6] Truth-Isolation Byte-Exact Check & 450-Frame C++ Speed Benchmark ===")
    truth_iso = _run_truth_isolation_check(robo_runner, det_cfg, tr_cfg)
    speed_stats = _run_speed_benchmark(robo_runner, det_cfg, tr_cfg, num_frames=450)
    print(f"  Truth isolation bit-exact: {truth_iso['bit_exact']} ({truth_iso['digest_count']} digests)")
    print(
        f"  C++ 450-frame full pipeline: mean={speed_stats['mean_ms']:.3f} ms, "
        f"P95={speed_stats['p95_ms']:.3f} ms, P99={speed_stats['p99_ms']:.3f} ms, max={speed_stats['max_ms']:.3f} ms"
    )

    robo_adapter.close()
    robo_runner.close()
    det.close()
    bank.close()
    odom.close()

    print("=== [5/6] ROS 2 Humble bridge_detector_node Subprocess Verification ===")
    ros2_skipped = bool(args.skip_ros2)
    if ros2_skipped:
        ros2_res = {"status": "skipped", "passed": None, "skipped": True, "returncode": None, "duration_s": 0.0, "stdout": "skipped", "stderr": ""}
    else:
        ros2_res = _run_ros2_verifier()
        ros2_res["skipped"] = False
        ros2_res["status"] = "passed" if ros2_res["passed"] else "failed"
    ros2_status = ros2_res["status"]
    print(f"  ROS 2 Stage 4 status={ros2_status} passed={ros2_res['passed']} ({ros2_res['duration_s']:.2f}s) | {ros2_res['stdout']}")

    print("=== [6/6] Rendering High-Res 5-Panel Overview & Writing Metrics JSON ===")
    img_path = out_dir / "stage4_bridge_overview.png"
    json_path = out_dir / "stage4_metrics.json"

    assert vis_bundle is not None, "可视化代表试验未能锁定，无法渲染总览图！"
    _generate_overview_figure(
        out_path=img_path,
        vis_bundle=vis_bundle,
        pos_trials=pos_trials,
        pos_metrics=pos_metrics,
        neg_trials=neg_trials,
        neg_snaps=neg_snaps,
        speed_stats=speed_stats,
        exit_occ_ok=exit_occluded_passed,
        ros2_status=ros2_status,
    )

    non_ros2_gates = {
        "pos_lock_rate_ge_95_of_100": pos_metrics.locked_in_window_count >= THRESH_LOCK_MIN,
        "pos_lon_p95_le_4cm": pos_metrics.lon_p95_cm <= THRESH_LON_P95_CM,
        "pos_lat_p95_le_2cm": pos_metrics.lat_p95_cm <= THRESH_LAT_P95_CM,
        "pos_yaw_p95_le_2deg": pos_metrics.yaw_p95_deg <= THRESH_YAW_P95_DEG,
        "exit_occluded_length_unknown": exit_occluded_passed,
        "neg_false_locks_eq_0_of_100": neg_false_locks <= THRESH_NEG_MAX,
        "truth_isolation_bit_exact": truth_iso["bit_exact"],
        "cpp_mean_lt_5ms": speed_stats["mean_ms"] < 5.0,
    }
    gates = {
        **non_ros2_gates,
        "ros2_stage4_passed": (None if ros2_skipped else bool(ros2_res["passed"])),
    }
    non_ros2_passed = all(non_ros2_gates.values())
    all_passed = bool(non_ros2_passed and (not ros2_skipped) and ros2_res["passed"])

    report = {
        "mode": "debug_skip_ros2" if ros2_skipped else "full_acceptance",
        "ros2_status": ros2_status,
        "non_ros2_passed": non_ros2_passed,
        "all_passed": all_passed,
        "total_runtime_s": float(time.perf_counter() - t_start),
        "gates": gates,
        "positive_100": {
            "total_trials": pos_metrics.total_trials,
            "locked_in_window_count": pos_metrics.locked_in_window_count,
            "lock_rate": pos_metrics.lock_rate,
            "lon_p95_cm": pos_metrics.lon_p95_cm,
            "lon_max_cm": pos_metrics.lon_max_cm,
            "lon_mean_cm": pos_metrics.lon_mean_cm,
            "lat_p95_cm": pos_metrics.lat_p95_cm,
            "lat_max_cm": pos_metrics.lat_max_cm,
            "lat_mean_cm": pos_metrics.lat_mean_cm,
            "yaw_p95_deg": pos_metrics.yaw_p95_deg,
            "yaw_max_deg": pos_metrics.yaw_max_deg,
            "yaw_mean_deg": pos_metrics.yaw_mean_deg,
            "width_p95_cm": pos_metrics.width_p95_cm,
            "height_p95_cm": pos_metrics.height_p95_cm,
        },
        "exit_occluded": {
            "locked": occ_res.locked,
            "length_known_at_lock": occ_res.length_known_at_lock,
            "all_3m_unseen_length_unknown": all_long_length_unknown,
            "passed": exit_occluded_passed,
        },
        "negative_100": {
            "total_trials": len(neg_trials),
            "false_locks": neg_false_locks,
            "by_group": neg_by_group,
        },
        "truth_isolation": truth_iso,
        "cpp_speed_450_frames": speed_stats,
        "ros2_stage4": ros2_res,
        "preview_image": os.path.relpath(img_path, REPO_ROOT),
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

    json_path.write_text(
        json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    print("\n=== STAGE 4 HARD ACCEPTANCE SUMMARY ===")
    for k, ok in gates.items():
        tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print(f"  [{tag}] {k}")
    print(f"Preview image: {img_path}")
    print(f"Metrics JSON : {json_path}")

    exit_ok = non_ros2_passed if ros2_skipped else all_passed
    return 0 if exit_ok else 1


if __name__ == "__main__":
    sys.exit(main())
