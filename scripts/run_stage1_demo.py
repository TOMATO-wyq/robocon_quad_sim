#!/usr/bin/env python3
"""
ROBOCON 四足视觉导航 · 阶段 1 一键验收基准与可视化总览生成脚本。

功能：
1. 在 flat 场景运行 18 秒（900 控制拍 / 450 深度帧）闭环同步测试 + 全部 450 帧 C++17 vs NumPy
   （ROI 模式与 1 cm 体素模式全量逐帧点数一致与 < 1e-5 m 等价校验 + 性能基准）；
2. 测量理想平地与倾斜垂直墙反投影几何精度 (P95 / Max mm) 与近障盲区 (3/6/27 cm 0 泄漏, 30 cm 测距)；
3. 运行两轮独立闭环真值隔离检验（开启并打乱 TruthLogger vs 关闭真值）验证逐字节一致；
4. 实测调用 ROS 2 Humble 回归验证脚本 scripts/verify_ros2_stage1.py（无硬编码 PASS）；
5. 在 Robocon2027 赛场采集白名单 RGB-D + IMU 数据，生成给主人直观验收的高清总览图
   reports/stage1_preview/stage1_overview.png，并导出可供 ROS 2 Humble / RViz2 回放的白名单包
   reports/stage1_preview/stage1_ros2_sample.npz 与指标报告 reports/stage1_preview/stage1_metrics.json。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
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
    CANONICAL_JOINT_NAMES,
    DepthFrame,
    PointCloudConfig,
    VelocityCmd,
    compute_gravity_alignment_rotation,
    project_depth_cpp,
    project_depth_numpy_ref,
    strip_yaw_from_quat_wxyz,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import TruthLogger
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig, CameraExtrinsics, ForwardDepthCamera

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
OUT_DIR = REPO_ROOT / "reports" / "stage1_preview"


def _euler_zyx_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ],
        dtype=np.float64,
    )


def _colorize_depth_turbo(depth_m: np.ndarray, valid_mask: np.ndarray, min_d: float, max_d: float) -> np.ndarray:
    span = max(1e-6, max_d - min_d)
    norm = (depth_m - min_d) / span
    norm_u8 = np.clip(np.nan_to_num(norm, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~valid_mask] = np.array([38, 22, 48], dtype=np.uint8)
    return rgb


def run_18s_benchmark_and_flat_accuracy(cam_cfg: CameraConfig) -> dict:
    runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat", camera_cfg=cam_cfg, enable_gt_evaluation=True)
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    truth_logger = TruthLogger(purpose="evaluation_only")
    try:
        frames_450: list[tuple[DepthFrame, np.ndarray]] = []
        flat_err_list = []
        standing_z_list = []
        prev_t = -1.0
        sync_ok = True

        for step in range(900):
            if step < 150:
                cmd = VelocityCmd(0.0, 0.0, 0.0)
            elif step < 450:
                cmd = VelocityCmd(0.40, 0.0, 0.0)
            elif step < 750:
                cmd = VelocityCmd(0.25, 0.12, 0.25)
            else:
                cmd = VelocityCmd(0.0, 0.0, 0.0)

            pkt = adapter.step(cmd)
            truth = truth_logger.record_from_runner(runner)
            if not (
                pkt.sim_time_s > prev_t
                and pkt.imu.sim_time_s == pkt.sim_time_s
                and pkt.joints.sim_time_s == pkt.sim_time_s
                and pkt.joints.joint_names == CANONICAL_JOINT_NAMES
            ):
                sync_ok = False
            prev_t = pkt.sim_time_s

            expect_depth = ((step + 1) % 2 == 0)
            if expect_depth != (pkt.depth_frame is not None):
                sync_ok = False

            if pkt.depth_frame is not None:
                frames_450.append((pkt.depth_frame, pkt.imu.quat_wxyz))
                if step >= 30:
                    res = project_depth_cpp(pkt.depth_frame, pkt.imu.quat_wxyz, compute_base_link=False, compute_base_gravity=True)
                    pts_bg = res.points_base_gravity
                    assert pts_bg is not None
                    if step < 150:
                        standing_z_list.append(float(np.median(pts_bg[:, 2])))
                    flat_err_list.append(np.abs(pts_bg[:, 2] + truth.pos_world_m[2]) * 1000.0)

        sync_ok = sync_ok and (len(frames_450) == 450)

        cfg_roi = PointCloudConfig(
            min_depth_m=0.28,
            max_depth_m=3.50,
            stride=1,
            enable_roi_crop=True,
            roi_min=(-0.5, -2.5, -1.0),
            roi_max=(3.5, 2.5, 1.5),
            enable_self_mask=False,
            enable_voxel_downsample=False,
        )
        cfg_vox = PointCloudConfig(
            min_depth_m=0.28,
            max_depth_m=3.50,
            stride=1,
            enable_roi_crop=True,
            roi_min=(-0.5, -2.5, -1.0),
            roi_max=(3.5, 2.5, 1.5),
            enable_self_mask=True,
            enable_voxel_downsample=True,
            voxel_size_m=0.01,
        )

        # Warmup
        for df, q in frames_450[:10]:
            project_depth_cpp(df, q, cfg_roi, compute_base_link=False, compute_base_gravity=True)
            project_depth_numpy_ref(df, q, cfg_roi, compute_base_link=False, compute_base_gravity=True)
            project_depth_cpp(df, q, cfg_vox, compute_base_link=False, compute_base_gravity=True)
            project_depth_numpy_ref(df, q, cfg_vox, compute_base_link=False, compute_base_gravity=True)

        cpp_roi_ms = []
        np_roi_ms = []
        cpp_vox_ms = []
        np_vox_ms = []
        max_roi_diff = 0.0
        max_vox_diff = 0.0
        roi_count_mismatches = 0
        vox_count_mismatches = 0

        # Check ALL 450 frames in BOTH ROI mode and 1 cm voxel mode
        for df, q in frames_450:
            t0 = time.perf_counter()
            r_cpp = project_depth_cpp(df, q, cfg_roi, compute_base_link=False, compute_base_gravity=True)
            cpp_roi_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            r_np = project_depth_numpy_ref(df, q, cfg_roi, compute_base_link=False, compute_base_gravity=True)
            np_roi_ms.append((time.perf_counter() - t1) * 1000.0)

            assert r_cpp.points_base_gravity is not None and r_np.points_base_gravity is not None
            if r_cpp.points_base_gravity.shape != r_np.points_base_gravity.shape:
                roi_count_mismatches += 1
            elif r_cpp.points_base_gravity.shape[0] > 0:
                max_roi_diff = max(max_roi_diff, float(np.max(np.abs(r_cpp.points_base_gravity - r_np.points_base_gravity))))

            t2 = time.perf_counter()
            v_cpp = project_depth_cpp(df, q, cfg_vox, compute_base_link=False, compute_base_gravity=True)
            cpp_vox_ms.append((time.perf_counter() - t2) * 1000.0)

            t3 = time.perf_counter()
            v_np = project_depth_numpy_ref(df, q, cfg_vox, compute_base_link=False, compute_base_gravity=True)
            np_vox_ms.append((time.perf_counter() - t3) * 1000.0)

            assert v_cpp.points_base_gravity is not None and v_np.points_base_gravity is not None
            if v_cpp.points_base_gravity.shape != v_np.points_base_gravity.shape:
                vox_count_mismatches += 1
            elif v_cpp.points_base_gravity.shape[0] > 0:
                max_vox_diff = max(max_vox_diff, float(np.max(np.abs(v_cpp.points_base_gravity - v_np.points_base_gravity))))

        all_flat_err = np.concatenate(flat_err_list)
        stand_df, stand_q = frames_450[40]
        stand_res = project_depth_cpp(stand_df, stand_q, compute_base_link=True, compute_base_gravity=True)

        flat_p95 = float(np.percentile(all_flat_err, 95))
        flat_max = float(np.max(all_flat_err))
        equiv_ok = (
            roi_count_mismatches == 0
            and vox_count_mismatches == 0
            and max_roi_diff < 1e-5
            and max_vox_diff < 1e-5
        )

        return {
            "sync_18s_pass": bool(sync_ok),
            "sim_duration_s": round(prev_t, 4),
            "control_steps": 900,
            "depth_frames": len(frames_450),
            "standing_ground_z_bg_m": float(np.mean(standing_z_list)),
            "flat_err_p95_mm": flat_p95,
            "flat_err_max_mm": flat_max,
            "flat_accuracy_pass": bool(flat_p95 <= 5.0 and flat_max <= 5.0),
            "cpp_roi_mean_ms": float(np.mean(cpp_roi_ms)),
            "cpp_roi_p99_ms": float(np.percentile(cpp_roi_ms, 99)),
            "numpy_roi_mean_ms": float(np.mean(np_roi_ms)),
            "numpy_roi_p99_ms": float(np.percentile(np_roi_ms, 99)),
            "speedup_roi": float(np.mean(np_roi_ms) / max(1e-9, np.mean(cpp_roi_ms))),
            "cpp_voxel1cm_mean_ms": float(np.mean(cpp_vox_ms)),
            "cpp_voxel1cm_p99_ms": float(np.percentile(cpp_vox_ms, 99)),
            "numpy_voxel1cm_mean_ms": float(np.mean(np_vox_ms)),
            "numpy_voxel1cm_p99_ms": float(np.percentile(np_vox_ms, 99)),
            "speedup_voxel1cm": float(np.mean(np_vox_ms) / max(1e-9, np.mean(cpp_vox_ms))),
            "roi_count_mismatches": roi_count_mismatches,
            "voxel1cm_count_mismatches": vox_count_mismatches,
            "max_cpp_vs_numpy_roi_diff_m": max_roi_diff,
            "max_cpp_vs_numpy_voxel1cm_diff_m": max_vox_diff,
            "cpp_vs_numpy_equiv_pass": bool(equiv_ok),
            "stand_pts_bg": stand_res.points_base_gravity,
            "stand_T_BC": stand_df.T_BC,
            "stand_quat": stand_q,
        }
    finally:
        adapter.close()
        runner.close()


def run_wall_and_blind_zone_checks(cam_cfg: CameraConfig) -> dict:
    # Vertical wall check (with roll, pitch, yaw)
    wall_x = 1.40
    half_t = 0.01
    robot_yaw = math.radians(33.0)
    q_wb = _euler_zyx_to_quat_wxyz(math.radians(6.0), math.radians(-7.5), robot_yaw)
    wx = math.cos(robot_yaw) * (wall_x + half_t)
    wy = math.sin(robot_yaw) * (wall_x + half_t)
    wq = _euler_zyx_to_quat_wxyz(0.0, 0.0, robot_yaw)
    xml_wall = f"""
    <mujoco model="demo_wall">
      <statistic center="0 0 0.5" extent="6.0"/>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <body name="base_link" pos="0 0 0.303" quat="{q_wb[0]:.8f} {q_wb[1]:.8f} {q_wb[2]:.8f} {q_wb[3]:.8f}">
          <camera name="front_depth_cam" pos="0.28 0 0.105" fovy="58"/>
        </body>
        <geom name="wall" type="box" pos="{wx:.6f} {wy:.6f} 0.5"
              quat="{wq[0]:.8f} {wq[1]:.8f} {wq[2]:.8f} {wq[3]:.8f}" size="{half_t} 2.5 2.0"/>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml_wall)
    d = mujoco.MjData(m)
    cam = ForwardDepthCamera(m, cam_cfg)
    try:
        mujoco.mj_forward(m, d)
        rf = cam.capture(d, step_index=1)
        df = DepthFrame(0.02, 1, rf.intrinsics.width, rf.intrinsics.height, rf.depth_m, rf.valid_mask, rf.intrinsics.K, rf.T_body_optical, cam_cfg.min_depth_m, cam_cfg.max_depth_m)
        q_tilt = strip_yaw_from_quat_wxyz(q_wb)
        res = project_depth_cpp(df, q_tilt, compute_base_link=False, compute_base_gravity=True)
        assert res.points_base_gravity is not None
        # 严格校验倾斜机身下垂直墙在 base_gravity 中的 X 坐标误差（无伪偏航）
        wall_err = np.abs(res.points_base_gravity[:, 0] - wall_x) * 1000.0
        wall_p95_mm = float(np.percentile(wall_err, 95))
        wall_max_mm = float(np.max(wall_err))
    finally:
        cam.close()

    # Blind-zone checks
    blind_results = {}
    for dist_m in (0.03, 0.06, 0.27, 0.30):
        ht = 0.002 if dist_m < 0.28 else 0.005
        xml_b = f"""
        <mujoco model="demo_blind">
          <statistic center="0 0 0.5" extent="14.0"/>
          <worldbody>
            <light pos="0 0 3" dir="0 0 -1"/>
            <body name="base_link" pos="0 0 0.5">
              <camera name="front_depth_cam" pos="0 0 0" fovy="58"/>
            </body>
            <geom name="blocker" type="box" pos="{dist_m + ht:.6f} 0 0.5" size="{ht} 0.6 0.6"/>
            <geom name="back_wall" type="box" pos="1.01 0 0.5" size="0.01 2.0 2.0"/>
          </worldbody>
        </mujoco>
        """
        mb = mujoco.MjModel.from_xml_string(xml_b)
        db = mujoco.MjData(mb)
        cfg_b = CameraConfig(extrinsics=CameraExtrinsics(mount_pos_body_m=(0.0, 0.0, 0.0), pitch_down_deg=0.0))
        cb = ForwardDepthCamera(mb, cfg_b)
        try:
            mujoco.mj_forward(mb, db)
            rf = cb.capture(db, step_index=1)
            df = DepthFrame(0.02, 1, rf.intrinsics.width, rf.intrinsics.height, rf.depth_m, rf.valid_mask, rf.intrinsics.K, rf.T_body_optical, cfg_b.min_depth_m, cfg_b.max_depth_m)
            res = project_depth_cpp(df, np.array([1.0, 0.0, 0.0, 0.0]), compute_base_link=False, compute_base_gravity=True)
            pts = res.points_base_gravity
            assert pts is not None
            entry = {"num_points": int(pts.shape[0])}
            if pts.shape[0] > 0:
                entry["mean_dist_m"] = float(np.mean(pts[:, 0]))
                entry["max_err_mm"] = float(np.max(np.abs(pts[:, 0] - dist_m)) * 1000.0)
            blind_results[f"{int(round(dist_m * 100))}cm"] = entry
        finally:
            cb.close()

    blind_zero_leak_pass = (
        blind_results["3cm"]["num_points"] == 0
        and blind_results["6cm"]["num_points"] == 0
        and blind_results["27cm"]["num_points"] == 0
    )
    target_30cm_pass = (
        blind_results["30cm"]["num_points"] > 50000
        and blind_results["30cm"].get("max_err_mm", 999.0) <= 5.0
    )
    return {
        "wall_err_p95_mm": wall_p95_mm,
        "wall_err_max_mm": wall_max_mm,
        "wall_accuracy_pass": bool(wall_p95_mm <= 5.0 and wall_max_mm <= 5.0),
        "blind_zone": blind_results,
        "blind_zero_leak_pass": bool(blind_zero_leak_pass),
        "target_30cm_pass": bool(target_30cm_pass),
    }


def _demo_feedback_policy(prev_pkt, step_idx: int) -> VelocityCmd:
    if prev_pkt is None or step_idx < 10:
        return VelocityCmd(0.0, 0.0, 0.0)
    wz_gyro = float(prev_pkt.imu.ang_vel_body_rad_s[2])
    thigh_avg = float(np.mean(prev_pkt.joints.q[1::3]))
    vx = 0.30 if step_idx < 40 else 0.18
    vy = max(-0.20, min(0.20, 0.06 * math.sin(0.15 * step_idx + thigh_avg)))
    wz = max(-0.40, min(0.40, 0.18 * math.cos(0.10 * step_idx) - 0.12 * wz_gyro))
    return VelocityCmd(vx, vy, wz)


def run_truth_isolation_check() -> dict:
    """实际运行两轮独立闭环（开启并打乱 TruthLogger vs 关闭真值）校验逐字节一致。"""
    cam_cfg = CameraConfig(width=160, height=120, fps=25.0)
    n_steps = 60

    def _run_one(with_truth: bool) -> tuple[list[bytes], list[bytes]]:
        runner = MuJoCoSim2SimRunner(
            onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_gt_evaluation=with_truth
        )
        adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
        truth = TruthLogger(purpose="evaluation_only") if with_truth else None
        digests, cmd_bytes = [], []
        try:
            prev_pkt = None
            for i in range(n_steps):
                cmd = _demo_feedback_policy(prev_pkt, i)
                cmd_bytes.append(cmd.to_bytes())
                prev_pkt = adapter.step(cmd)
                digests.append(prev_pkt.digest_bytes())
                if truth is not None:
                    truth.record_from_runner(runner)
                    if i % 10 == 0 and len(truth.records) > 2:
                        truth.shuffle_records_inplace(seed=i + 17)
        finally:
            adapter.close()
            runner.close()
        return digests, cmd_bytes

    dig_a, cmd_a = _run_one(True)
    dig_b, cmd_b = _run_one(False)
    passed = (dig_a == dig_b) and (cmd_a == cmd_b) and (len(set(cmd_a)) > 10)
    return {
        "steps": n_steps,
        "unique_commands": len(set(cmd_a)),
        "packet_bit_exact": dig_a == dig_b,
        "command_bit_exact": cmd_a == cmd_b,
        "pass": bool(passed),
    }


def run_ros2_verification(skip_ros2: bool) -> dict:
    """实测运行 ROS 2 Humble 回归验证脚本（绝不硬编码 PASS）。"""
    if skip_ros2:
        return {"status": "SKIP", "pass": False, "detail": "Skipped via --skip-ros2"}
    verify_script = REPO_ROOT / "scripts" / "verify_ros2_stage1.py"
    install_setup = REPO_ROOT / "ros2_ws" / "install" / "setup.bash"
    if not Path("/opt/ros/humble/setup.bash").is_file() or not install_setup.is_file():
        return {"status": "SKIP", "pass": False, "detail": "ROS 2 Humble or quad_nav_ros2 install not found"}

    cmd = (
        'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; '
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
        f'source /opt/ros/humble/setup.bash && source "{install_setup}" && python3 "{verify_script}"'
    )
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
    ok = (proc.returncode == 0)
    out_line = (proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr.strip())
    return {
        "status": "PASS" if ok else "FAIL",
        "pass": bool(ok),
        "returncode": int(proc.returncode),
        "detail": out_line,
    }


def capture_robocon2027_preview_and_ros2_bag(cam_cfg: CameraConfig) -> dict:
    """在 Robocon2027 赛场采集 50 帧白名单数据，产出预览帧与 ROS 2 回放包。"""
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene="robocon2027",
        camera_cfg=cam_cfg,
        spawn_pos=(0.0, 0.0, 0.306),
        enable_gt_evaluation=False,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=True)
    try:
        ts_list, depth_list, rgb_list, quat_list, ang_list, acc_list = [], [], [], [], [], []
        K_saved = None
        best_frame = None
        best_pts_bg = None
        best_quat = None

        for step in range(100):
            cmd = VelocityCmd(0.0, 0.0, 0.0) if step < 20 else VelocityCmd(0.45, 0.0, 0.0)
            pkt = adapter.step(cmd)
            if pkt.depth_frame is not None:
                df = pkt.depth_frame
                ts_list.append(pkt.sim_time_s)
                depth_list.append(df.depth_m.copy())
                if df.rgb is not None:
                    rgb_list.append(df.rgb.copy())
                quat_list.append(pkt.imu.quat_wxyz.copy())
                ang_list.append(pkt.imu.ang_vel_body_rad_s.copy())
                acc_list.append(pkt.imu.lin_acc_body_m_s2.copy())
                K_saved = df.K.copy()
                if step == 99:
                    cfg_vis = PointCloudConfig(
                        min_depth_m=0.28,
                        max_depth_m=3.50,
                        enable_roi_crop=True,
                        roi_min=(-0.2, -2.5, -0.6),
                        roi_max=(3.6, 2.5, 1.5),
                        enable_voxel_downsample=True,
                        voxel_size_m=0.01,
                    )
                    res = project_depth_cpp(df, pkt.imu.quat_wxyz, cfg_vis, compute_base_link=False, compute_base_gravity=True)
                    best_frame = df
                    best_pts_bg = res.points_base_gravity
                    best_quat = pkt.imu.quat_wxyz

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        npz_path = OUT_DIR / "stage1_ros2_sample.npz"
        np.savez_compressed(
            npz_path,
            timestamps=np.asarray(ts_list, dtype=np.float64),
            depth_m=np.stack(depth_list, axis=0),
            rgb=np.stack(rgb_list, axis=0),
            K=K_saved,
            imu_quat_wxyz=np.stack(quat_list, axis=0),
            imu_ang_vel=np.stack(ang_list, axis=0),
            imu_lin_acc=np.stack(acc_list, axis=0),
        )
        return {
            "npz_path": str(npz_path),
            "frame": best_frame,
            "pts_bg": best_pts_bg,
            "quat": best_quat,
        }
    finally:
        adapter.close()
        runner.close()


def _tag(passed: bool) -> str:
    return "[PASS]" if passed else "[FAIL]"


def render_overview_figure(bench: dict, geom: dict, iso: dict, ros2: dict, arena: dict, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK SC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(18, 10.5), dpi=160, facecolor="#141820")
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.15], width_ratios=[1.1, 1.1, 1.15], hspace=0.26, wspace=0.20)

    fg = "#e8edf5"
    panel_bg = "#1c222d"
    grid_col = "#323b4c"

    fig.suptitle(
        "ROBOCON Quadruped Visual Nav - Stage 1 Acceptance Overview (C++17 Core + ROS 2 Humble + D435i Whitelist)",
        color=fg,
        fontsize=15,
        fontweight="bold",
        y=0.975,
    )

    frame: DepthFrame = arena["frame"]
    depth_vis = _colorize_depth_turbo(frame.depth_m, frame.valid_mask, frame.min_depth_m, frame.max_depth_m)

    # Panel 1: D435i RGB (Robocon2027)
    ax1 = fig.add_subplot(gs[0, 0], facecolor=panel_bg)
    ax1.imshow(frame.rgb)
    ax1.set_title(
        f"1. D435i RGB Input (Robocon2027, {frame.width}x{frame.height}, t={frame.sim_time_s:.2f}s)",
        color=fg, fontsize=10.5, pad=8,
    )
    ax1.axis("off")

    # Panel 2: D435i Metric Depth
    ax2 = fig.add_subplot(gs[0, 1], facecolor=panel_bg)
    ax2.imshow(depth_vis)
    valid_pct = float(frame.valid_mask.mean()) * 100.0
    ax2.set_title(
        f"2. Metric Depth [0.28, 3.50] m (valid={valid_pct:.1f}%, blind/NaN=purple)",
        color=fg, fontsize=10.5, pad=8,
    )
    ax2.axis("off")

    # Panel 3: C++17 vs NumPy Benchmark (ALL 450 frames verified)
    ax3 = fig.add_subplot(gs[0, 2], facecolor=panel_bg)
    labels = ["C++17\n(Proj+T_BC+Bg+ROI)", "C++17\n(+SelfMask+1cm Vox)", "NumPy/Py\n(Proj+T_BC+Bg+ROI)"]
    means = [bench["cpp_roi_mean_ms"], bench["cpp_voxel1cm_mean_ms"], bench["numpy_roi_mean_ms"]]
    p99s = [bench["cpp_roi_p99_ms"], bench["cpp_voxel1cm_p99_ms"], bench["numpy_roi_p99_ms"]]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax3.bar(x - w / 2, means, width=w, color=["#2dd4bf", "#38bdf8", "#f97316"], label="Mean (ms)")
    b2 = ax3.bar(x + w / 2, p99s, width=w, color=["#14b8a6", "#0284c7", "#ea580c"], alpha=0.72, label="P99 (ms)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", color=fg, fontsize=8.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, color=fg, fontsize=8.5)
    ax3.set_ylabel("Latency per 424x240 frame (ms)", color=fg, fontsize=9.5)
    max_diff_all = max(bench["max_cpp_vs_numpy_roi_diff_m"], bench["max_cpp_vs_numpy_voxel1cm_diff_m"])
    ax3.set_title(
        f"3. 450-Frame Benchmark ({bench['speedup_roi']:.1f}x ROI, max_diff={max_diff_all:.1e}m)",
        color=fg, fontsize=10.0, pad=8,
    )
    ax3.set_ylim(0, max(p99s) * 1.28)
    ax3.tick_params(colors=fg)
    ax3.grid(axis="y", color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax3.spines.values():
        sp.set_color(grid_col)
    ax3.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=8.5, loc="upper left")

    # Panel 4: Side-view (X-Z in base_gravity) Ground Landing & Optical Ray Check
    ax4 = fig.add_subplot(gs[1, 0:1], facecolor=panel_bg)
    pts_stand = bench["stand_pts_bg"]
    sub = pts_stand[::8]
    ax4.scatter(sub[:, 0], sub[:, 2], s=2.2, c="#38bdf8", alpha=0.55, label="Flat Ground PC (base_gravity)")
    z_med = bench["standing_ground_z_bg_m"]
    ax4.axhline(z_med, color="#22c55e", linestyle="--", linewidth=1.4, label=f"Ground Plane z = {z_med:.3f} m")
    cam_pos = np.array([0.2800, 0.1050])
    ray_dir = np.array([math.cos(math.radians(-20.0)), math.sin(math.radians(-20.0))])
    t_hit = (z_med - cam_pos[1]) / ray_dir[1]
    hit_pt = cam_pos + t_hit * ray_dir
    ax4.plot([0.0, cam_pos[0]], [0.0, cam_pos[1]], color="#facc15", linewidth=2.0)
    ax4.scatter([0.0], [0.0], s=60, c="#facc15", marker="s", zorder=5, label="base_link (0, 0)")
    ax4.scatter([cam_pos[0]], [cam_pos[1]], s=65, c="#fb7185", marker="^", zorder=6, label="D435i (0.280, +0.105)")
    ax4.plot([cam_pos[0], hit_pt[0]], [cam_pos[1], hit_pt[1]], color="#fb7185", linestyle="-.", linewidth=1.6, label=f"Center Ray (-20 deg -> x={hit_pt[0]:.2f}m)")
    ax4.set_xlim(-0.15, 3.6)
    ax4.set_ylim(-0.50, 0.35)
    ax4.set_xlabel("X_bg forward (m)", color=fg, fontsize=9.5)
    ax4.set_ylabel("Z_bg up (m)", color=fg, fontsize=9.5)
    ax4.set_title(
        f"4. Side-View Landing Check (Flat P95={bench['flat_err_p95_mm']:.2f}mm, Max={bench['flat_err_max_mm']:.2f}mm)",
        color=fg, fontsize=10.2, pad=8,
    )
    ax4.tick_params(colors=fg)
    ax4.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax4.spines.values():
        sp.set_color(grid_col)
    ax4.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.8, loc="upper right")

    # Panel 5: Top-down (X-Y in base_gravity) Robocon2027 Arena Point Cloud
    ax5 = fig.add_subplot(gs[1, 1], facecolor=panel_bg)
    pts_arena = arena["pts_bg"]
    sc = ax5.scatter(
        pts_arena[:, 0],
        pts_arena[:, 1],
        c=pts_arena[:, 2],
        cmap="turbo",
        vmin=-0.35,
        vmax=0.65,
        s=2.5,
        alpha=0.85,
    )
    ax5.scatter([0.0], [0.0], s=70, c="#facc15", marker=">", zorder=6, label="Robot base_gravity")
    ax5.scatter([0.28], [0.0], s=55, c="#fb7185", marker="^", zorder=6, label="D435i")
    ax5.set_aspect("equal", adjustable="box")
    ax5.set_xlim(-0.2, 3.6)
    ax5.set_ylim(-2.2, 2.2)
    ax5.set_xlabel("X_bg forward (m)", color=fg, fontsize=9.5)
    ax5.set_ylabel("Y_bg left (m)", color=fg, fontsize=9.5)
    ax5.set_title(
        f"5. Top-Down Robocon2027 Point Cloud (1cm Voxel, {pts_arena.shape[0]} pts)",
        color=fg, fontsize=10.2, pad=8,
    )
    ax5.tick_params(colors=fg)
    ax5.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax5.spines.values():
        sp.set_color(grid_col)
    cbar = fig.colorbar(sc, ax=ax5, fraction=0.045, pad=0.03)
    cbar.set_label("Z_bg height (m)", color=fg, fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color=fg)
    plt.setp(cbar.ax.get_yticklabels(), color=fg, fontsize=8)
    ax5.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=8.0, loc="upper left")

    # Panel 6: Stage 1 Hard Acceptance Gate Scorecard (ALL dynamically computed, zero hardcoded PASS)
    ax6 = fig.add_subplot(gs[1, 2], facecolor=panel_bg)
    ax6.axis("off")
    bz = geom["blind_zone"]
    ros2_tag = f"[{ros2['status']}]"
    perf_pass = bench["cpp_roi_mean_ms"] < bench["numpy_roi_mean_ms"]
    all_pass = (
        bench["sync_18s_pass"]
        and bench["flat_accuracy_pass"]
        and geom["wall_accuracy_pass"]
        and geom["blind_zero_leak_pass"]
        and geom["target_30cm_pass"]
        and iso["pass"]
        and bench["cpp_vs_numpy_equiv_pass"]
        and perf_pass
        and ros2["pass"]
    )
    border_col = "#2dd4bf" if all_pass else "#f59e0b"
    summary_lines = [
        "STAGE 1 ACCEPTANCE SCORECARD (MEASURED)",
        "-" * 44,
        f"{_tag(bench['sync_18s_pass'])} 18s Closed-Loop Sync : {bench['control_steps']} ctrl / {bench['depth_frames']} depth",
        f"{_tag(bench['flat_accuracy_pass'])} Flat Ground Accuracy : P95={bench['flat_err_p95_mm']:.3f} | Max={bench['flat_err_max_mm']:.3f} mm",
        f"       Standing Ground z_bg : {bench['standing_ground_z_bg_m']:.4f} m (~ -0.303 m)",
        f"{_tag(geom['wall_accuracy_pass'])} Vertical Wall (Tilt) : P95={geom['wall_err_p95_mm']:.3f} | Max={geom['wall_err_max_mm']:.3f} mm",
        f"{_tag(geom['blind_zero_leak_pass'])} Near Blind Zone Leak : 3cm={bz['3cm']['num_points']} | 6cm={bz['6cm']['num_points']} | 27cm={bz['27cm']['num_points']}",
        f"{_tag(geom['target_30cm_pass'])} 30cm Target Validity : {bz['30cm']['num_points']} pts (mean={bz['30cm']['mean_dist_m']:.4f}m)",
        f"{_tag(iso['pass'])} Truth Isolation      : {iso['steps']}-step closed-loop bit-exact",
        f"{_tag(bench['cpp_vs_numpy_equiv_pass'])} 450-Frame Equiv      : ROI={bench['max_cpp_vs_numpy_roi_diff_m']:.1e} | Vox={bench['max_cpp_vs_numpy_voxel1cm_diff_m']:.1e}m",
        f"       Count Mismatches     : ROI={bench['roi_count_mismatches']} | 1cmVox={bench['voxel1cm_count_mismatches']} / 450",
        f"{_tag(perf_pass)} C++17 Performance    : {bench['cpp_roi_mean_ms']:.2f}ms mean / {bench['cpp_roi_p99_ms']:.2f}ms P99",
        f"       Speedup vs NumPy     : {bench['speedup_roi']:.1f}x ROI | {bench['speedup_voxel1cm']:.1f}x 1cmVox",
        f"       C++ w/ 1cm Voxel     : {bench['cpp_voxel1cm_mean_ms']:.2f}ms mean / {bench['cpp_voxel1cm_p99_ms']:.2f}ms P99",
        f"{ros2_tag} ROS 2 Humble C++     : verify_ros2_stage1.py ({ros2['status']})",
    ]
    ax6.text(
        0.02, 0.94, "\n".join(summary_lines),
        transform=ax6.transAxes,
        va="top", ha="left",
        family="monospace",
        fontsize=8.4,
        color=fg,
        linespacing=1.48,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#10151d", edgecolor=border_col, linewidth=1.2),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 benchmarks, checks, and preview rendering.")
    parser.add_argument("--skip-ros2", action="store_true", help="Skip ROS 2 Humble verification subprocess")
    args = parser.parse_args()

    cam_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")
    print("[1/6] Running 18s (900 ctrl / 450 depth) sync & ALL-450-frame C++ vs NumPy benchmark (ROI + 1cm Voxel)...")
    bench = run_18s_benchmark_and_flat_accuracy(cam_cfg)
    print(
        f"      Flat err P95={bench['flat_err_p95_mm']:.3f}mm Max={bench['flat_err_max_mm']:.3f}mm | "
        f"z_bg={bench['standing_ground_z_bg_m']:.4f}m | "
        f"ROI C++={bench['cpp_roi_mean_ms']:.3f}ms vs NumPy={bench['numpy_roi_mean_ms']:.3f}ms ({bench['speedup_roi']:.1f}x) | "
        f"1cmVox C++={bench['cpp_voxel1cm_mean_ms']:.3f}ms vs NumPy={bench['numpy_voxel1cm_mean_ms']:.3f}ms ({bench['speedup_voxel1cm']:.1f}x) | "
        f"mismatches(ROI={bench['roi_count_mismatches']}, Vox={bench['voxel1cm_count_mismatches']}) | "
        f"max_diff(ROI={bench['max_cpp_vs_numpy_roi_diff_m']:.2e}m, Vox={bench['max_cpp_vs_numpy_voxel1cm_diff_m']:.2e}m)"
    )

    print("[2/6] Running tilted vertical wall & near-obstacle blind zone checks...")
    geom = run_wall_and_blind_zone_checks(cam_cfg)
    print(
        f"      Wall err P95={geom['wall_err_p95_mm']:.3f}mm Max={geom['wall_err_max_mm']:.3f}mm | "
        f"Blind zone leaks: 3cm={geom['blind_zone']['3cm']['num_points']}, "
        f"6cm={geom['blind_zone']['6cm']['num_points']}, 27cm={geom['blind_zone']['27cm']['num_points']} | "
        f"30cm={geom['blind_zone']['30cm']['num_points']} pts"
    )

    print("[3/6] Running independent closed-loop truth isolation check...")
    iso = run_truth_isolation_check()
    print(f"      Truth isolation pass={iso['pass']} (unique_cmds={iso['unique_commands']}, steps={iso['steps']})")

    print("[4/6] Running ROS 2 Humble regression verification...")
    ros2 = run_ros2_verification(args.skip_ros2)
    print(f"      ROS 2 status={ros2['status']} | {ros2['detail']}")

    print("[5/6] Capturing Robocon2027 arena preview & ROS 2 replay bag...")
    arena = capture_robocon2027_preview_and_ros2_bag(cam_cfg)

    print("[6/6] Rendering Stage 1 overview visualization...")
    overview_path = OUT_DIR / "stage1_overview.png"
    render_overview_figure(bench, geom, iso, ros2, arena, overview_path)

    metrics = {
        "stage": 1,
        "checks": {
            "sync_18s_pass": bench["sync_18s_pass"],
            "flat_accuracy_pass": bench["flat_accuracy_pass"],
            "wall_accuracy_pass": geom["wall_accuracy_pass"],
            "blind_zero_leak_pass": geom["blind_zero_leak_pass"],
            "target_30cm_pass": geom["target_30cm_pass"],
            "truth_isolation_pass": iso["pass"],
            "cpp_vs_numpy_equiv_pass": bench["cpp_vs_numpy_equiv_pass"],
            "ros2_status": ros2["status"],
            "ros2_pass": ros2["pass"],
        },
        "sim_18s": {
            "duration_s": bench["sim_duration_s"],
            "control_steps": bench["control_steps"],
            "depth_frames": bench["depth_frames"],
            "standing_ground_z_bg_m": bench["standing_ground_z_bg_m"],
            "flat_err_p95_mm": bench["flat_err_p95_mm"],
            "flat_err_max_mm": bench["flat_err_max_mm"],
        },
        "vertical_wall": {
            "wall_err_p95_mm": geom["wall_err_p95_mm"],
            "wall_err_max_mm": geom["wall_err_max_mm"],
        },
        "blind_zone": geom["blind_zone"],
        "truth_isolation": iso,
        "ros2_verification": ros2,
        "benchmark_450_frames": {
            "cpp_roi_mean_ms": bench["cpp_roi_mean_ms"],
            "cpp_roi_p99_ms": bench["cpp_roi_p99_ms"],
            "numpy_roi_mean_ms": bench["numpy_roi_mean_ms"],
            "numpy_roi_p99_ms": bench["numpy_roi_p99_ms"],
            "speedup_roi": bench["speedup_roi"],
            "cpp_voxel1cm_mean_ms": bench["cpp_voxel1cm_mean_ms"],
            "cpp_voxel1cm_p99_ms": bench["cpp_voxel1cm_p99_ms"],
            "numpy_voxel1cm_mean_ms": bench["numpy_voxel1cm_mean_ms"],
            "numpy_voxel1cm_p99_ms": bench["numpy_voxel1cm_p99_ms"],
            "speedup_voxel1cm": bench["speedup_voxel1cm"],
            "roi_count_mismatches": bench["roi_count_mismatches"],
            "voxel1cm_count_mismatches": bench["voxel1cm_count_mismatches"],
            "max_cpp_vs_numpy_roi_diff_m": bench["max_cpp_vs_numpy_roi_diff_m"],
            "max_cpp_vs_numpy_voxel1cm_diff_m": bench["max_cpp_vs_numpy_voxel1cm_diff_m"],
        },
        "artifacts": {
            "overview_png": str(overview_path),
            "ros2_sample_npz": arena["npz_path"],
        },
    }
    metrics_path = OUT_DIR / "stage1_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved overview: {overview_path}")
    print(f"[DONE] Saved metrics : {metrics_path}")
    print(f"[DONE] Saved ROS2 bag: {arena['npz_path']}")

    perf_pass = bench["cpp_roi_mean_ms"] < bench["numpy_roi_mean_ms"]
    ros2_required_ok = ros2["pass"] if not args.skip_ros2 else True
    all_pass = (
        bench["sync_18s_pass"]
        and bench["flat_accuracy_pass"]
        and geom["wall_accuracy_pass"]
        and geom["blind_zero_leak_pass"]
        and geom["target_30cm_pass"]
        and iso["pass"]
        and bench["cpp_vs_numpy_equiv_pass"]
        and perf_pass
        and ros2_required_ok
    )
    if not all_pass:
        print(f"[FAIL] One or more Stage 1 acceptance gates failed: {metrics['checks']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
