#!/usr/bin/env python3
"""
ROBOCON 四足视觉导航 · 阶段 3 一键硬验收基准与可视化总览生成脚本。

功能（全实测、零硬编码 PASS，任一硬门槛未达标返回退出码 1）：
1. 各向运动离线标定（前进、后退、左右横移、左右转向、低速死区、侧漂偏置与制动距离）；
2. 2.0 m 直线真实闭环 × 30 次（仅使用阶段 2 LegOdom + 阶段 3 PathTracker 驱动 policy.onnx，
   离线真值按每次运行起点对齐打分，全部 30 次纳入统计不得剔除）：
   - 横向误差 P95 <= 3 cm、航向误差 P95 <= 3.0°、终点位置误差 P95 <= 5 cm、零跌倒 (30/30)；
3. ±0.20 m 五次多项式 S 弯真实闭环 × 30 次（左移 +0.20 m 15 次 + 右移 -0.20 m 15 次，前进 2.0 m，
   保持车身朝向正前方）：
   - 横向误差 P95 <= 3 cm、航向误差 P95 <= 3.0°、终点位置误差 P95 <= 5 cm、零跌倒 (30/30)；
4. 真值隔离逐字节检验（开并打乱 TruthLogger vs 关真值，命令流与估计轨迹逐字节一致）+
   安全保护检验（低置信度/超时/倾角/NaN 零速急停）+ 1500 拍 C++ 控制器单步均值与 P99 耗时；
5. 实测调用 ROS 2 Humble 阶段 3 跟踪节点回归验证脚本 scripts/verify_ros2_stage3.py；
6. 输出高清总览图 reports/stage3_preview/stage3_tracking_overview.png 与完整指标
   reports/stage3_preview/stage3_metrics.json。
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from quad_nav import (
    CppLegOdomEstimator,
    CppPathTracker,
    LegOdomHealth,
    LegOdomState,
    PathTrackerConfig,
    QuinticSCurveConfig,
    TrackerStatus,
    VelocityCmd,
    compute_quintic_scurve_peak_vy,
    generate_quintic_scurve_path,
    generate_straight_path,
    generate_straight_path_from_heading,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import (
    SingleRunTrackingResult,
    TruthLogger,
    aggregate_batch_tracking,
    align_gt_2d_to_odom_start,
    evaluate_gt_against_path2d,
    quat_wxyz_to_yaw,
    wrap_angle_rad,
)
from quad_sim.runner import MuJoCoSim2SimRunner

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
TRACKER_YAML = REPO_ROOT / "configs" / "nav_tracker.yaml"
OUT_DIR = REPO_ROOT / "reports" / "stage3_preview"

THRESH_LAT_CM = 3.0
THRESH_HEAD_DEG = 3.0
THRESH_END_CM = 5.0


def run_motion_calibration(runner: MuJoCoSim2SimRunner, adapter: SimSensorAdapter) -> dict:
    """标定 xz2 + policy.onnx 各向稳态速度响应、侧漂偏置、死区与刹停制动距离。"""
    specs = [
        ("fwd_0.15", "vx", VelocityCmd(0.15, 0.0, 0.0)),
        ("fwd_0.30", "vx", VelocityCmd(0.30, 0.0, 0.0)),
        ("fwd_0.40", "vx", VelocityCmd(0.40, 0.0, 0.0)),
        ("fwd_0.50", "vx", VelocityCmd(0.50, 0.0, 0.0)),
        ("bwd_0.25", "vx", VelocityCmd(-0.25, 0.0, 0.0)),
        ("bwd_0.40", "vx", VelocityCmd(-0.40, 0.0, 0.0)),
        ("latL_0.25", "vy", VelocityCmd(0.0, 0.25, 0.0)),
        ("latR_0.25", "vy", VelocityCmd(0.0, -0.25, 0.0)),
        ("latL_0.35", "vy", VelocityCmd(0.0, 0.35, 0.0)),
        ("latR_0.35", "vy", VelocityCmd(0.0, -0.35, 0.0)),
        ("yawL_0.30", "wz", VelocityCmd(0.0, 0.0, 0.30)),
        ("yawR_0.30", "wz", VelocityCmd(0.0, 0.0, -0.30)),
        ("yawL_0.50", "wz", VelocityCmd(0.0, 0.0, 0.50)),
        ("yawR_0.50", "wz", VelocityCmd(0.0, 0.0, -0.50)),
        ("deadband_0.09", "vx", VelocityCmd(0.09, 0.0, 0.0)),
    ]
    truth = TruthLogger(purpose="evaluation_only")
    items = []
    for name, axis, cmd in specs:
        adapter.reset()
        truth.clear()
        settle_n, move_n, brake_n = 30, 150, 50
        vs, ws, ps = [], [], []
        for k in range(settle_n + move_n + brake_n):
            c = cmd if (settle_n <= k < settle_n + move_n) else VelocityCmd(0.0, 0.0, 0.0)
            adapter.step_proprio(c)
            tr = truth.record_from_runner(runner)
            vs.append(tr.lin_vel_body_m_s.copy())
            ws.append(tr.ang_vel_body_rad_s.copy())
            ps.append(tr.pos_world_m.copy())
        vs_a = np.asarray(vs)
        ws_a = np.asarray(ws)
        ps_a = np.asarray(ps)
        s0 = settle_n + move_n // 2
        s1 = settle_n + move_n
        ss_v = np.mean(vs_a[s0:s1], axis=0)
        ss_w = np.mean(ws_a[s0:s1], axis=0)
        brake_cm = float(np.linalg.norm(ps_a[-1, :2] - ps_a[s1 - 1, :2])) * 100.0
        items.append({
            "name": name,
            "axis": axis,
            "cmd_vx": cmd.vx,
            "cmd_vy": cmd.vy,
            "cmd_wz": cmd.wz,
            "ss_vx": float(ss_v[0]),
            "ss_vy": float(ss_v[1]),
            "ss_wz": float(ss_w[2]),
            "brake_dist_cm": brake_cm,
        })
    return {
        "stand_vel_threshold_norm": 0.10,
        "cases": items,
    }


def _run_one_closed_loop(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    odom: CppLegOdomEstimator,
    tracker: CppPathTracker,
    *,
    mode: str,
    run_index: int,
    lateral_offset_m: float,
    rng: np.random.Generator,
    capture_trace: bool = False,
) -> tuple[SingleRunTrackingResult, dict | None]:
    spawn_yaw = float(rng.uniform(-math.pi, math.pi))
    spawn_x = float(rng.uniform(-0.20, 0.20))
    spawn_y = float(rng.uniform(-0.20, 0.20))
    q_spawn = [math.cos(0.5 * spawn_yaw), 0.0, 0.0, math.sin(0.5 * spawn_yaw)]
    adapter.reset(spawn_pos=(spawn_x, spawn_y, 0.306), spawn_quat_wxyz=q_spawn, clear_command=True)
    odom.reset()
    tracker.reset()
    truth = TruthLogger(purpose="evaluation_only")

    settle_steps = int(rng.integers(25, 56))
    st = None
    tr0 = None
    for _ in range(settle_steps):
        pkt = adapter.step_proprio(VelocityCmd(0.0, 0.0, 0.0))
        tr0 = truth.record_from_runner(runner)
        st = odom.update(pkt)
    assert st is not None and tr0 is not None

    p_est0 = st.pos_odom[:2].copy()
    yaw_est0 = quat_wxyz_to_yaw(st.quat_odom_body_wxyz)
    p_gt0 = tr0.pos_world_m[:2].copy()
    yaw_gt0 = quat_wxyz_to_yaw(tr0.quat_world_wxyz)

    init_lat_pert = float(rng.uniform(-0.008, 0.008))
    init_yaw_pert = math.radians(float(rng.uniform(-1.0, 1.0)))
    frame_yaw = wrap_angle_rad(yaw_est0 + init_yaw_pert)
    start_x = float(p_est0[0] - init_lat_pert * math.sin(frame_yaw))
    start_y = float(p_est0[1] + init_lat_pert * math.cos(frame_yaw))

    if mode == "straight":
        path = generate_straight_path_from_heading((start_x, start_y), frame_yaw, 2.0, ds_m=0.02)
    else:
        path = generate_quintic_scurve_path(QuinticSCurveConfig(
            start_x=start_x,
            start_y=start_y,
            longitudinal_length_m=2.0,
            lateral_offset_m=lateral_offset_m,
            frame_yaw_rad=frame_yaw,
            ds_m=0.02,
            nominal_vx_m_s=0.38,
            max_lateral_vel_m_s=0.30,
            keep_heading_aligned_to_frame=True,
        ))
    tracker.set_path(path)

    gt_pos_w, gt_quat_w, est_pos_o, est_yaw_o = [], [], [], []
    cmd_hist, sat_hist, t_hist, cte_est_hist, head_est_hist = [], [], [], [], []
    fell = False
    reached_step: int | None = None
    t_rel = 0.0
    for step in range(520):
        out = tracker.track(st, path, 0.02)
        pkt = adapter.step_proprio(out.cmd)
        tr = truth.record_from_runner(runner)
        st = odom.update(pkt)

        gt_pos_w.append(tr.pos_world_m.copy())
        gt_quat_w.append(tr.quat_world_wxyz.copy())
        est_pos_o.append(st.pos_odom[:2].copy())
        est_yaw_o.append(quat_wxyz_to_yaw(st.quat_odom_body_wxyz))
        if capture_trace:
            t_hist.append(t_rel)
            cmd_hist.append((out.vx_cmd, out.vy_cmd, out.wz_cmd))
            sat_hist.append(out.saturated)
            cte_est_hist.append(abs(out.cross_track_error_m) * 100.0)
            head_est_hist.append(abs(math.degrees(out.heading_error_rad)))
        t_rel += 0.02

        if tr.pos_world_m[2] < 0.16 or abs(tr.rpy_rad[0]) > 0.785 or abs(tr.rpy_rad[1]) > 0.785:
            fell = True
            break
        if out.reached:
            if reached_step is None:
                reached_step = step
            elif step - reached_step >= 35:
                break

    gt_pos_o, gt_yaw_o = align_gt_2d_to_odom_start(
        gt_pos_world=np.asarray(gt_pos_w),
        gt_quat_wxyz=np.asarray(gt_quat_w),
        p_gt0_xy=p_gt0,
        yaw_gt0=yaw_gt0,
        p_est0_xy=p_est0,
        yaw_est0=yaw_est0,
    )
    est_pos_arr = np.asarray(est_pos_o)
    est_yaw_arr = np.asarray(est_yaw_o)
    lat_errs_m, head_errs_deg, endpoint_err_m = evaluate_gt_against_path2d(path, gt_pos_o, gt_yaw_o)
    est_end_err = float(np.linalg.norm(est_pos_arr[-1] - path.xy[-1]))
    odom_drift = float(np.linalg.norm(est_pos_arr[-1] - gt_pos_o[-1]))

    res = SingleRunTrackingResult(
        run_index=run_index,
        mode=mode,
        lateral_offset_m=lateral_offset_m,
        reached=(reached_step is not None) and (not fell),
        fell=fell,
        steps=len(gt_pos_o),
        gt_pos_o=gt_pos_o,
        gt_yaw_o=gt_yaw_o,
        est_pos_o=est_pos_arr,
        est_yaw_o=est_yaw_arr,
        lat_errs_m=lat_errs_m,
        head_errs_deg=head_errs_deg,
        endpoint_err_m=endpoint_err_m,
        est_endpoint_err_m=est_end_err,
        odom_end_drift_m=odom_drift,
        lat_p95_cm=float(np.percentile(lat_errs_m * 100.0, 95)),
        lat_max_cm=float(np.max(lat_errs_m * 100.0)),
        head_p95_deg=float(np.percentile(head_errs_deg, 95)),
        head_max_deg=float(np.max(head_errs_deg)),
    )

    trace = None
    if capture_trace:
        # Express trace in corridor local frame (start_x, start_y, frame_yaw) for clean top-down plotting
        cf, sf = math.cos(-frame_yaw), math.sin(-frame_yaw)
        R_loc = np.array([[cf, -sf], [sf, cf]], dtype=np.float64)
        orig = np.array([start_x, start_y], dtype=np.float64)
        trace = {
            "ref_local": (path.xy - orig) @ R_loc.T,
            "est_local": (est_pos_arr - orig) @ R_loc.T,
            "gt_local": (gt_pos_o - orig) @ R_loc.T,
            "t_s": np.asarray(t_hist, dtype=np.float64),
            "cmds": np.asarray(cmd_hist, dtype=np.float64),
            "saturated": np.asarray(sat_hist, dtype=np.bool_),
            "lat_gt_cm": lat_errs_m * 100.0,
            "lat_est_cm": np.asarray(cte_est_hist, dtype=np.float64),
            "head_gt_deg": head_errs_deg,
            "head_est_deg": np.asarray(head_est_hist, dtype=np.float64),
        }
    return res, trace


def run_batch_30(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    cfg: PathTrackerConfig,
    *,
    mode: str,
    seed: int,
) -> dict:
    odom = CppLegOdomEstimator()
    tracker = CppPathTracker(cfg)
    rng = np.random.default_rng(seed)
    runs: list[SingleRunTrackingResult] = []
    sample_traces: dict[str, dict] = {}
    try:
        for i in range(30):
            lat_off = 0.0 if mode == "straight" else (+0.20 if i < 15 else -0.20)
            want_trace = (i == 0) or (mode == "scurve" and i == 15)
            res, tr = _run_one_closed_loop(
                runner, adapter, odom, tracker,
                mode=mode, run_index=i, lateral_offset_m=lat_off, rng=rng, capture_trace=want_trace,
            )
            runs.append(res)
            if tr is not None:
                key = "straight" if mode == "straight" else ("left" if lat_off > 0 else "right")
                sample_traces[key] = tr
    finally:
        tracker.close()
        odom.close()

    m = aggregate_batch_tracking(mode, runs)
    passed = bool(
        m.fall_count == 0
        and m.reached_count == 30
        and m.lat_p95_cm <= THRESH_LAT_CM
        and m.head_p95_deg <= THRESH_HEAD_DEG
        and m.endpoint_p95_cm <= THRESH_END_CM
    )
    return {
        "pass": passed,
        "metrics": m,
        "traces": sample_traces,
        "summary": {
            "mode": mode,
            "num_runs": m.num_runs,
            "reached_count": m.reached_count,
            "fall_count": m.fall_count,
            "lat_p95_cm": m.lat_p95_cm,
            "lat_max_cm": m.lat_max_cm,
            "lat_mean_cm": m.lat_mean_cm,
            "head_p95_deg": m.head_p95_deg,
            "head_max_deg": m.head_max_deg,
            "head_mean_deg": m.head_mean_deg,
            "endpoint_p95_cm": m.endpoint_p95_cm,
            "endpoint_max_cm": m.endpoint_max_cm,
            "endpoint_mean_cm": m.endpoint_mean_cm,
            "odom_end_drift_mean_cm": float(np.mean([r.odom_end_drift_m * 100.0 for r in runs])),
            "est_endpoint_mean_cm": float(np.mean([r.est_endpoint_err_m * 100.0 for r in runs])),
        },
    }


def run_isolation_safety_and_latency(cfg: PathTrackerConfig) -> dict:
    # 1. Bit-exact truth isolation
    def _one(with_truth: bool) -> tuple[list[bytes], list[bytes]]:
        r = MuJoCoSim2SimRunner(
            onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=with_truth
        )
        a = SimSensorAdapter(r, include_rgb_for_vis=False)
        o = CppLegOdomEstimator()
        tr_ctrl = CppPathTracker(cfg)
        tl = TruthLogger(purpose="evaluation_only") if with_truth else None
        cb, ob = [], []
        try:
            st = None
            for _ in range(25):
                st = o.update(a.step_proprio(VelocityCmd(0.0, 0.0, 0.0)))
                if tl is not None:
                    tl.record_from_runner(r)
            assert st is not None
            path = generate_quintic_scurve_path(QuinticSCurveConfig(
                start_x=float(st.pos_odom[0]),
                start_y=float(st.pos_odom[1]),
                longitudinal_length_m=2.0,
                lateral_offset_m=0.20,
                frame_yaw_rad=quat_wxyz_to_yaw(st.quat_odom_body_wxyz),
                ds_m=0.02,
            ))
            tr_ctrl.set_path(path)
            for k in range(150):
                out = tr_ctrl.track(st, path, 0.02)
                cb.append(out.cmd.to_bytes())
                st = o.update(a.step_proprio(out.cmd))
                ob.append(st.digest_bytes())
                if tl is not None:
                    tl.record_from_runner(r)
                    if k % 15 == 0 and len(tl.records) > 2:
                        tl.shuffle_records_inplace(seed=k + 123)
        finally:
            tr_ctrl.close()
            o.close()
            a.close()
            r.close()
        return cb, ob

    ca, oa = _one(True)
    cb, ob = _one(False)
    iso_pass = bool(ca == cb and oa == ob)

    # 2. Safety stops + 1500-step C++ latency
    tracker = CppPathTracker(cfg)
    path = generate_quintic_scurve_path(QuinticSCurveConfig(longitudinal_length_m=2.0, lateral_offset_m=0.20))
    tracker.set_path(path)
    try:
        def _mk(x=0.2, conf=0.95, health=LegOdomHealth.HEALTHY, roll=0.0):
            return LegOdomState(
                sim_time_s=0.1, initialized=True, health=health, confidence=conf,
                pos_odom=np.array([x, 0.0, 0.0]),
                quat_odom_body_wxyz=np.array([math.cos(0.5 * roll), math.sin(0.5 * roll), 0.0, 0.0]),
                vel_odom=np.array([0.2, 0.0, 0.0]), vel_body=np.array([0.2, 0.0, 0.0]),
                ang_vel_body=np.zeros(3), gyro_bias=np.zeros(3), acc_bias=np.zeros(3),
                pose_cov_6x6=np.eye(6) * 1e-4, twist_cov_6x6=np.eye(6) * 1e-4,
                stance_prob=np.ones(4), active_stance_legs=4, zupt_active=False,
            )

        s_low = tracker.track(_mk(conf=0.10), path, 0.02)
        s_to = tracker.track(_mk(), path, 0.02, odom_age_s=0.20)
        s_nan = tracker.track(_mk(x=float("nan")), path, 0.02)
        s_tilt = tracker.track(_mk(roll=0.55), path, 0.02)
        safety_pass = bool(
            (s_low.vx_cmd, s_low.vy_cmd, s_low.wz_cmd) == (0.0, 0.0, 0.0)
            and s_low.tracker_status == TrackerStatus.SAFETY_STOP_LOW_CONFIDENCE
            and (s_to.vx_cmd, s_to.vy_cmd, s_to.wz_cmd) == (0.0, 0.0, 0.0)
            and s_to.tracker_status == TrackerStatus.SAFETY_STOP_TIMEOUT
            and (s_nan.vx_cmd, s_nan.vy_cmd, s_nan.wz_cmd) == (0.0, 0.0, 0.0)
            and s_nan.tracker_status == TrackerStatus.SAFETY_STOP_INVALID_INPUT
            and (s_tilt.vx_cmd, s_tilt.vy_cmd, s_tilt.wz_cmd) == (0.0, 0.0, 0.0)
            and s_tilt.tracker_status == TrackerStatus.SAFETY_STOP_TILT
        )

        lat_us = []
        for k in range(1500):
            if k % 100 == 0:
                tracker.reset()
            st = _mk(x=1.8 * ((k % 100) / 100.0))
            t0 = time.perf_counter()
            tracker.track(st, path, 0.02)
            lat_us.append((time.perf_counter() - t0) * 1e6)
        mean_us = float(np.mean(lat_us))
        p99_us = float(np.percentile(lat_us, 99))
    finally:
        tracker.close()

    return {
        "truth_isolation_pass": iso_pass,
        "safety_protection_pass": safety_pass,
        "cpp_latency_1500_steps": {
            "mean_us": mean_us,
            "p99_us": p99_us,
            "pass": bool(mean_us < 500.0 and p99_us < 500.0),
        },
    }


def run_ros2_verification(skip_ros2: bool) -> dict:
    if skip_ros2:
        return {"status": "skipped", "pass": None, "detail": "Skipped via --skip-ros2"}
    script = REPO_ROOT / "scripts" / "verify_ros2_stage3.py"
    install_setup = REPO_ROOT / "ros2_ws" / "install" / "setup.bash"
    if not Path("/opt/ros/humble/setup.bash").is_file() or not install_setup.is_file():
        return {"status": "NOT_BUILT", "pass": False, "detail": "ROS 2 Humble or quad_nav_ros2 install not found"}
    cmd = (
        'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; '
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
        f'source /opt/ros/humble/setup.bash && source "{install_setup}" && python3 "{script}"'
    )
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=40)
    ok = proc.returncode == 0
    detail = (proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr.strip())
    return {"status": "PASS" if ok else "FAIL", "pass": bool(ok), "returncode": int(proc.returncode), "detail": detail}


def _tag(ok: bool) -> str:
    return "[PASS]" if ok else "[FAIL]"


def render_overview_figure(
    calib: dict,
    straight_res: dict,
    scurve_res: dict,
    iso_safe: dict,
    ros2: dict,
    out_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK SC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(21, 12), dpi=160, facecolor="#141820")
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[1.15, 1.15, 1.15], hspace=0.30, wspace=0.23)

    fg = "#e8edf5"
    panel_bg = "#1c222d"
    grid_col = "#323b4c"

    fig.suptitle(
        "ROBOCON Quadruped Visual Nav - Stage 3 C++17 Path Generation & 50 Hz Omnidirectional Tracking Acceptance Overview",
        color=fg, fontsize=14.2, fontweight="bold", y=0.975,
    )

    # Panel 1: Top-down XY trajectories (Ref vs LegOdom Est vs Start-Aligned Offline GT)
    ax1 = fig.add_subplot(gs[0, 0], facecolor=panel_bg)
    tr_st = straight_res["traces"]["straight"]
    tr_sl = scurve_res["traces"]["left"]
    tr_sr = scurve_res["traces"]["right"]

    for lbl, tr, col_ref, col_est, col_gt in (
        ("Straight", tr_st, "#94a3b8", "#38bdf8", "#facc15"),
        ("S-Left (+0.20m)", tr_sl, "#cbd5e1", "#2dd4bf", "#f472b6"),
        ("S-Right (-0.20m)", tr_sr, "#cbd5e1", "#a78bfa", "#fb923c"),
    ):
        ax1.plot(tr["ref_local"][:, 0], tr["ref_local"][:, 1], color=col_ref, linestyle=":", linewidth=1.8, label=f"{lbl} Ref")
        ax1.plot(tr["est_local"][:, 0], tr["est_local"][:, 1], color=col_est, linestyle="-", linewidth=1.8, alpha=0.9, label=f"{lbl} Odom")
        ax1.plot(tr["gt_local"][:, 0], tr["gt_local"][:, 1], color=col_gt, linestyle="--", linewidth=1.9, label=f"{lbl} GT")
    ax1.scatter([0.0], [0.0], c="#ffffff", s=45, zorder=6)
    ax1.set_xlabel("Corridor X (m)", color=fg, fontsize=9.5)
    ax1.set_ylabel("Corridor Y (m)", color=fg, fontsize=9.5)
    ax1.set_ylim(-0.32, 0.32)
    ax1.set_title("1. Top-Down Trajectories: Ref vs LegOdom vs Start-Aligned GT", color=fg, fontsize=10.2, pad=8)
    ax1.tick_params(colors=fg)
    ax1.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax1.spines.values():
        sp.set_color(grid_col)
    ax1.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=6.7, ncol=3, loc="lower left")

    # Panel 2: 30-Run Straight & 30-Run S-Curve Error Distributions (P95 / Max vs Red Gates)
    ax2 = fig.add_subplot(gs[0, 1], facecolor=panel_bg)
    ms = straight_res["summary"]
    mc = scurve_res["summary"]
    cats = ["Lat (cm)\n[Gate<=3]", "Head (deg)\n[Gate<=3]", "End (cm)\n[Gate<=5]"]
    x = np.arange(len(cats))
    w = 0.19
    st_p95 = [ms["lat_p95_cm"], ms["head_p95_deg"], ms["endpoint_p95_cm"]]
    st_max = [ms["lat_max_cm"], ms["head_max_deg"], ms["endpoint_max_cm"]]
    sc_p95 = [mc["lat_p95_cm"], mc["head_p95_deg"], mc["endpoint_p95_cm"]]
    sc_max = [mc["lat_max_cm"], mc["head_max_deg"], mc["endpoint_max_cm"]]

    b1 = ax2.bar(x - 1.5 * w, st_p95, width=w, color="#38bdf8", label="Straight 30x P95")
    ax2.bar(x - 0.5 * w, st_max, width=w, color="#0284c7", alpha=0.70, label="Straight 30x Max")
    b3 = ax2.bar(x + 0.5 * w, sc_p95, width=w, color="#2dd4bf", label="S-Curve 30x P95")
    ax2.bar(x + 1.5 * w, sc_max, width=w, color="#0d9488", alpha=0.70, label="S-Curve 30x Max")
    for idx, gate in enumerate((THRESH_LAT_CM, THRESH_HEAD_DEG, THRESH_END_CM)):
        ax2.plot([idx - 0.42, idx + 0.42], [gate, gate], color="#f43f5e", linestyle="--", linewidth=2.0,
                 label="Hard Gate (P95)" if idx == 0 else None)
    for bars in (b1, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", color=fg, fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, color=fg, fontsize=8.8)
    ax2.set_ylabel("Offline Start-Aligned GT Error", color=fg, fontsize=9.5)
    ax2.set_ylim(0, max(5.8, max(st_max + sc_max) * 1.22))
    ax2.set_title("2. 30+30 Closed-Loop GT Error Distribution (Zero Dropped Runs)", color=fg, fontsize=10.2, pad=8)
    ax2.tick_params(colors=fg)
    ax2.grid(axis="y", color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax2.spines.values():
        sp.set_color(grid_col)
    ax2.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.4, ncol=2, loc="upper left")

    # Panel 3: Control Commands vx / vy / wz & Saturation Curve on S-Curve
    ax3 = fig.add_subplot(gs[0, 2], facecolor=panel_bg)
    t_s = tr_sl["t_s"]
    cmds = tr_sl["cmds"]
    sat = tr_sl["saturated"]
    ax3.plot(t_s, cmds[:, 0], color="#38bdf8", linewidth=2.0, label="vx_cmd (m/s)")
    ax3.plot(t_s, cmds[:, 1], color="#2dd4bf", linewidth=2.0, label="vy_cmd (m/s)")
    ax3.plot(t_s, cmds[:, 2], color="#facc15", linewidth=1.8, label="wz_cmd (rad/s)")
    if np.any(sat):
        ax3.scatter(t_s[sat], cmds[sat, 0], color="#f43f5e", s=16, zorder=5, label="Rate/Vel Saturated")
    ax3.axhline(0.0, color="#64748b", linewidth=0.8)
    ax3.set_xlabel("Time (s)", color=fg, fontsize=9.5)
    ax3.set_ylabel("Body Velocity Command", color=fg, fontsize=9.5)
    ax3.set_title("3. S-Curve (+0.20m) 50 Hz Omnidirectional Control & Saturation", color=fg, fontsize=10.2, pad=8)
    ax3.tick_params(colors=fg)
    ax3.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax3.spines.values():
        sp.set_color(grid_col)
    ax3.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.8, loc="upper right")

    # Panel 4: Multi-Direction Velocity Calibration & Braking Distance (xz2 + policy.onnx)
    ax4 = fig.add_subplot(gs[1, 0], facecolor=panel_bg)
    cases = calib["cases"]
    cal_names = ["fwd_0.15", "fwd_0.30", "fwd_0.40", "fwd_0.50", "bwd_0.40", "latL_0.25", "latR_0.25", "yawL_0.50", "yawR_0.50"]
    c_map = {c["name"]: c for c in cases}
    sel = [c_map[n] for n in cal_names if n in c_map]
    cx = np.arange(len(sel))
    cmd_vals = [abs(c["cmd_vx"]) if c["axis"] == "vx" else (abs(c["cmd_vy"]) if c["axis"] == "vy" else abs(c["cmd_wz"])) for c in sel]
    ss_vals = [abs(c["ss_vx"]) if c["axis"] == "vx" else (abs(c["ss_vy"]) if c["axis"] == "vy" else abs(c["ss_wz"])) for c in sel]
    brk_cm = [c["brake_dist_cm"] for c in sel]
    ax4.bar(cx - 0.18, cmd_vals, width=0.34, color="#64748b", label="|Cmd|")
    ax4.bar(cx + 0.18, ss_vals, width=0.34, color="#38bdf8", label="|Measured SS|")
    ax4_r = ax4.twinx()
    ax4_r.plot(cx, brk_cm, color="#fb923c", marker="o", linewidth=1.8, markersize=5, label="Brake Dist (cm)")
    ax4_r.set_ylabel("Braking Distance (cm)", color="#fb923c", fontsize=9.0)
    ax4_r.tick_params(colors="#fb923c", labelsize=8)
    ax4_r.set_ylim(0, max(7.0, max(brk_cm) * 1.35))
    ax4.set_xticks(cx)
    ax4.set_xticklabels([c["name"].replace("_", "\n") for c in sel], color=fg, fontsize=7.0)
    ax4.set_ylabel("Speed (m/s or rad/s)", color=fg, fontsize=9.2)
    ax4.set_title("4. XZ2 policy.onnx Multi-Axis Calibration & Braking Distance", color=fg, fontsize=10.2, pad=8)
    ax4.tick_params(colors=fg)
    ax4.grid(axis="y", color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax4.spines.values():
        sp.set_color(grid_col)
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.4, loc="upper left")

    # Panel 5: S-Curve Time-Series Lateral & Heading Error (Est vs GT)
    ax5 = fig.add_subplot(gs[1, 1], facecolor=panel_bg)
    ax5.plot(t_s, tr_sl["lat_est_cm"], color="#2dd4bf", linewidth=1.8, label="Lateral Err (Odom, cm)")
    ax5.plot(t_s, tr_sl["lat_gt_cm"], color="#f472b6", linestyle="--", linewidth=2.0, label="Lateral Err (GT, cm)")
    ax5.plot(t_s, tr_sl["head_gt_deg"], color="#facc15", linewidth=1.8, label="Heading Err (GT, deg)")
    ax5.axhline(THRESH_LAT_CM, color="#f43f5e", linestyle="--", linewidth=1.5, label="Gate (3.0 cm / 3.0 deg)")
    ax5.set_xlabel("Time (s)", color=fg, fontsize=9.5)
    ax5.set_ylabel("Error (cm / deg)", color=fg, fontsize=9.5)
    ax5.set_ylim(0, max(3.8, float(np.max(tr_sl["lat_gt_cm"])) * 1.35))
    ax5.set_title("5. S-Curve (+0.20m) Closed-Loop Error Profile (Odom vs GT)", color=fg, fontsize=10.2, pad=8)
    ax5.tick_params(colors=fg)
    ax5.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax5.spines.values():
        sp.set_color(grid_col)
    ax5.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.8, loc="upper right")

    # Panel 6: Complete Measured Stage 3 Acceptance Scorecard
    ax6 = fig.add_subplot(gs[1, 2], facecolor=panel_bg)
    ax6.axis("off")
    lat_info = iso_safe["cpp_latency_1500_steps"]
    ros2_skipped = (ros2.get("status", "").lower() in ("skip", "skipped"))
    all_pass = (
        straight_res["pass"]
        and scurve_res["pass"]
        and iso_safe["truth_isolation_pass"]
        and iso_safe["safety_protection_pass"]
        and lat_info["pass"]
        and bool(ros2["pass"])
        and (not ros2_skipped)
    )
    border_col = "#2dd4bf" if all_pass else "#f59e0b"
    if all_pass:
        overall_text = "OVERALL STAGE 3 GATE: ALL PASSED"
    elif ros2_skipped:
        overall_text = "OVERALL STAGE 3 GATE: DEBUG MODE (ROS2 SKIPPED)"
    else:
        overall_text = "OVERALL STAGE 3 GATE: FAILED"
    lines = [
        "STAGE 3 ACCEPTANCE SCORECARD (MEASURED)",
        "-" * 48,
        f"{_tag(straight_res['pass'])} Straight 2.0m x30 : {ms['reached_count']}/30 | Falls={ms['fall_count']}",
        f"       Lat P95/Max : {ms['lat_p95_cm']:.2f} / {ms['lat_max_cm']:.2f} cm (<= 3.0)",
        f"       Head P95/Max: {ms['head_p95_deg']:.2f} / {ms['head_max_deg']:.2f} deg (<= 3.0)",
        f"       End P95/Max : {ms['endpoint_p95_cm']:.2f} / {ms['endpoint_max_cm']:.2f} cm (<= 5.0)",
        f"{_tag(scurve_res['pass'])} S-Curve +-0.20m x30: {mc['reached_count']}/30 | Falls={mc['fall_count']}",
        f"       Lat P95/Max : {mc['lat_p95_cm']:.2f} / {mc['lat_max_cm']:.2f} cm (<= 3.0)",
        f"       Head P95/Max: {mc['head_p95_deg']:.2f} / {mc['head_max_deg']:.2f} deg (<= 3.0)",
        f"       End P95/Max : {mc['endpoint_p95_cm']:.2f} / {mc['endpoint_max_cm']:.2f} cm (<= 5.0)",
        f"{_tag(iso_safe['truth_isolation_pass'])} Truth Isolation   : 150-step cmd+odom bit-exact",
        f"{_tag(iso_safe['safety_protection_pass'])} Safety E-Stop     : low-conf/timeout/tilt/NaN=0",
        f"{_tag(lat_info['pass'])} C++17 Latency     : mean={lat_info['mean_us']:.1f}us | P99={lat_info['p99_us']:.1f}us",
        f"[{ros2['status']}] ROS 2 Humble C++  : verify_ros2_stage3.py ({ros2['status']})",
        "-" * 48,
        overall_text,
    ]
    ax6.text(
        0.02, 0.96, "\n".join(lines),
        transform=ax6.transAxes, va="top", ha="left",
        family="monospace", fontsize=8.2, color=fg, linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#10151d", edgecolor=border_col, linewidth=1.3),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3 tracking acceptance gates and render preview.")
    parser.add_argument("--skip-ros2", action="store_true", help="Skip ROS 2 Humble verification subprocess")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Directory for this run's artifacts")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Never leave a previous PASS at the active metrics path if this run aborts.
    (out_dir / "stage3_metrics.json").write_text(
        '{"mode":"incomplete","stage":3,"all_passed":false}\n', encoding="utf-8"
    )

    cfg = PathTrackerConfig.from_yaml(TRACKER_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    try:
        print("[1/5] Running XZ2 + policy.onnx multi-direction calibration & braking distance probe...")
        calib = run_motion_calibration(runner, adapter)
        for c in calib["cases"]:
            print(
                f"      {c['name']:14s} | cmd=({c['cmd_vx']:+.2f},{c['cmd_vy']:+.2f},{c['cmd_wz']:+.2f}) -> "
                f"ss=({c['ss_vx']:+.3f},{c['ss_vy']:+.3f},{c['ss_wz']:+.3f}) | brake={c['brake_dist_cm']:.2f}cm"
            )

        print("[2/5] Running 2.0 m Straight closed-loop benchmark x 30 runs (LegOdom only, start-aligned GT)...")
        straight_res = run_batch_30(runner, adapter, cfg, mode="straight", seed=20270301)
        ms = straight_res["summary"]
        print(
            f"      Straight 30x: reached={ms['reached_count']}/30 fell={ms['fall_count']} | "
            f"lat P95={ms['lat_p95_cm']:.2f}cm (Max {ms['lat_max_cm']:.2f}cm) | "
            f"head P95={ms['head_p95_deg']:.2f}deg (Max {ms['head_max_deg']:.2f}deg) | "
            f"end P95={ms['endpoint_p95_cm']:.2f}cm (Max {ms['endpoint_max_cm']:.2f}cm) | pass={straight_res['pass']}"
        )

        print("[3/5] Running +-0.20 m Quintic S-Curve closed-loop benchmark x 30 runs (15L+15R, LegOdom only)...")
        scurve_res = run_batch_30(runner, adapter, cfg, mode="scurve", seed=20270302)
        mc = scurve_res["summary"]
        print(
            f"      S-Curve  30x: reached={mc['reached_count']}/30 fell={mc['fall_count']} | "
            f"lat P95={mc['lat_p95_cm']:.2f}cm (Max {mc['lat_max_cm']:.2f}cm) | "
            f"head P95={mc['head_p95_deg']:.2f}deg (Max {mc['head_max_deg']:.2f}deg) | "
            f"end P95={mc['endpoint_p95_cm']:.2f}cm (Max {mc['endpoint_max_cm']:.2f}cm) | pass={scurve_res['pass']}"
        )
    finally:
        adapter.close()
        runner.close()

    print("[4/5] Running truth isolation, safety stop, 1500-step C++ latency & ROS 2 Humble verification...")
    iso_safe = run_isolation_safety_and_latency(cfg)
    ros2 = run_ros2_verification(args.skip_ros2)
    lat_info = iso_safe["cpp_latency_1500_steps"]
    print(
        f"      Truth isolation={iso_safe['truth_isolation_pass']} | Safety={iso_safe['safety_protection_pass']} | "
        f"C++ 1500-step mean={lat_info['mean_us']:.1f}us P99={lat_info['p99_us']:.1f}us | "
        f"ROS 2={ros2['status']} ({ros2['detail']})"
    )

    ros2_skipped = bool(args.skip_ros2)
    if ros2_skipped:
        ros2["status"] = "skipped"
        ros2["pass"] = None

    print("[5/5] Exporting Stage 3 overview PNG and metrics JSON...")
    overview_path = out_dir / "stage3_tracking_overview.png"
    render_overview_figure(calib, straight_res, scurve_res, iso_safe, ros2, overview_path)

    non_ros2_pass = bool(
        straight_res["pass"]
        and scurve_res["pass"]
        and iso_safe["truth_isolation_pass"]
        and iso_safe["safety_protection_pass"]
        and lat_info["pass"]
    )
    all_pass = bool(non_ros2_pass and (not ros2_skipped) and ros2["pass"])

    metrics = {
        "stage": 3,
        "mode": "debug_skip_ros2" if ros2_skipped else "full_acceptance",
        "all_passed": all_pass,
        "non_ros2_passed": non_ros2_pass,
        "checks": {
            "straight_30x_pass": straight_res["pass"],
            "scurve_30x_pass": scurve_res["pass"],
            "truth_isolation_pass": iso_safe["truth_isolation_pass"],
            "safety_protection_pass": iso_safe["safety_protection_pass"],
            "cpp_speed_pass": lat_info["pass"],
            "ros2_status": "skipped" if ros2_skipped else ("passed" if ros2["pass"] else "failed"),
            "ros2_pass": None if ros2_skipped else bool(ros2["pass"]),
        },
        "thresholds": {
            "lat_p95_cm": THRESH_LAT_CM,
            "head_p95_deg": THRESH_HEAD_DEG,
            "endpoint_p95_cm": THRESH_END_CM,
            "fall_count": 0,
        },
        "calibration": calib,
        "straight_2m_30x": straight_res["summary"],
        "scurve_pm020m_30x": scurve_res["summary"],
        "quintic_scurve_peak_vy_m_s": compute_quintic_scurve_peak_vy(2.0, 0.20, cfg.cruise_speed_m_s),
        "truth_isolation_pass": iso_safe["truth_isolation_pass"],
        "safety_protection_pass": iso_safe["safety_protection_pass"],
        "cpp_latency_1500_steps": lat_info,
        "ros2_verification": ros2,
        "artifacts": {
            "overview_png": str(overview_path),
            "tracker_config_yaml": str(TRACKER_YAML),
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

    metrics_path = out_dir / "stage3_metrics.json"
    metrics_path.write_text(
        json.dumps(_sanitize_json(metrics), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"[DONE] Saved overview: {overview_path}")
    print(f"[DONE] Saved metrics : {metrics_path}")

    exit_ok = non_ros2_pass if ros2_skipped else all_pass
    if not exit_ok:
        print(f"[FAIL] One or more Stage 3 acceptance gates failed: {metrics['checks']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
