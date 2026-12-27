#!/usr/bin/env python3
"""
ROBOCON 四足视觉导航 · 阶段 2 一键硬验收基准与可视化总览生成脚本。

功能（全实测、零硬编码 PASS，任一硬门槛未达标返回退出码 1）：
1. 平地静立 30 s（1500 拍）漂移测试（门槛 <= 2 cm）+ 1500 拍 C++ 单步均值与 P99 耗时统计；
2. 4 类真实 policy.onnx 闭环运动（前行 vx、横移 vy、带转弯前行 vx+wz、斜走 vx+vy），每类 >= 100 滑窗，
   严格按窗口起点相对位姿对齐评分（严禁全程 Umeyama/拟合）：
   - 0.41 m 盲区窗口：相对平移 P95 <= 2 cm、相对航向 P95 <= 1.5°；
   - 0.90 m 窗口：相对平移 P95 <= 4 cm、相对航向 P95 <= 2.0°；
3. 悬空/失支撑降置信度实测（confidence 显著下降、协方差明显放大、health 退化）；
4. 动态闭环真值隔离逐字节检验（开并反复打乱 TruthLogger vs 关真值）；
5. 实测调用 ROS 2 Humble 回归验证脚本 scripts/verify_ros2_stage2.py；
6. 输出给主人直观查看的高清总览图 reports/stage2_preview/stage2_odom_overview.png、
   完整指标 reports/stage2_preview/stage2_metrics.json 及可供 RViz2 回放的白名单包
   reports/stage2_preview/stage2_ros2_sample.npz。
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
    CANONICAL_JOINT_NAMES,
    CppLegOdomEstimator,
    LegOdomHealth,
    ProprioPacket,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import (
    TruthLogger,
    align_trajectory_to_start,
    evaluate_relative_windows,
)
from quad_sim.runner import MuJoCoSim2SimRunner

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
OUT_DIR = REPO_ROOT / "reports" / "stage2_preview"

THRESH_STAND_CM = 2.0
THRESH_41_TRANS_CM = 2.0
THRESH_41_YAW_DEG = 1.5
THRESH_90_TRANS_CM = 4.0
THRESH_90_YAW_DEG = 2.0


def run_standing_30s_and_latency(runner: MuJoCoSim2SimRunner, adapter: SimSensorAdapter) -> dict:
    adapter.reset()
    truth = TruthLogger(purpose="evaluation_only")
    odom = CppLegOdomEstimator()
    try:
        t_arr, est_pos, est_q, gt_pos, gt_q, lat_us = [], [], [], [], [], []
        for _ in range(1500):
            pkt = adapter.step_proprio(VelocityCmd(0.0, 0.0, 0.0))
            tr = truth.record_from_runner(runner)
            t0 = time.perf_counter()
            st = odom.update(pkt)
            lat_us.append((time.perf_counter() - t0) * 1e6)
            t_arr.append(pkt.sim_time_s)
            est_pos.append(st.pos_odom.copy())
            est_q.append(st.quat_odom_body_wxyz.copy())
            gt_pos.append(tr.pos_world_m.copy())
            gt_q.append(tr.quat_world_wxyz.copy())

        ep = np.asarray(est_pos)
        eq = np.asarray(est_q)
        gp = np.asarray(gt_pos)
        gq = np.asarray(gt_q)
        est_aligned = align_trajectory_to_start(ep, eq, gp, gq, 0)
        drift_cm = np.linalg.norm(est_aligned - gp, axis=1) * 100.0
        final_cm = float(drift_cm[-1])
        max_cm = float(np.max(drift_cm))
        mean_us = float(np.mean(lat_us))
        p99_us = float(np.percentile(lat_us, 99))
        return {
            "pass": bool(final_cm <= THRESH_STAND_CM and max_cm <= THRESH_STAND_CM),
            "steps": 1500,
            "duration_s": float(t_arr[-1]),
            "final_drift_cm": final_cm,
            "max_drift_cm": max_cm,
            "cpp_step_mean_us": mean_us,
            "cpp_step_p99_us": p99_us,
            "t_s": np.asarray(t_arr),
            "drift_cm_series": drift_cm,
        }
    finally:
        odom.close()


def run_four_motions(runner: MuJoCoSim2SimRunner, adapter: SimSensorAdapter) -> dict:
    specs = [
        ("fwd", "Forward (vx=0.50)", VelocityCmd(0.50, 0.00, 0.00)),
        ("lat", "Lateral (vy=0.35)", VelocityCmd(0.00, 0.35, 0.00)),
        ("turn", "Turn+Fwd (vx=0.45, wz=0.40)", VelocityCmd(0.45, 0.00, 0.40)),
        ("diag", "Diagonal (vx=0.40, vy=0.25)", VelocityCmd(0.40, 0.25, 0.00)),
    ]
    truth = TruthLogger(purpose="evaluation_only")
    odom = CppLegOdomEstimator()
    results = {}
    all_pass = True
    ros2_bag_data = None
    try:
        for key, label, cmd in specs:
            adapter.reset()
            truth.clear()
            odom.reset()
            t_list, ep, eq, ev, gp, gq, gv, stance_list = [], [], [], [], [], [], [], []
            gyro_list, acc_list, q_list, dq_list = [], [], [], []

            for k in range(650):
                c = VelocityCmd(0.0, 0.0, 0.0) if k < 50 else cmd
                pkt = adapter.step_proprio(c)
                tr = truth.record_from_runner(runner)
                st = odom.update(pkt)
                t_list.append(pkt.sim_time_s)
                ep.append(st.pos_odom.copy())
                eq.append(st.quat_odom_body_wxyz.copy())
                ev.append(st.vel_body.copy())
                gp.append(tr.pos_world_m.copy())
                gq.append(tr.quat_world_wxyz.copy())
                gv.append(tr.lin_vel_body_m_s.copy())
                stance_list.append(st.stance_prob.copy())
                if key == "turn":
                    gyro_list.append(pkt.gyro_body.copy())
                    acc_list.append(pkt.acc_body.copy())
                    q_list.append(pkt.q.copy())
                    dq_list.append(pkt.dq.copy())

            ep_a, eq_a = np.asarray(ep), np.asarray(eq)
            gp_a, gq_a = np.asarray(gp), np.asarray(gq)
            m41 = evaluate_relative_windows(
                est_pos=ep_a, est_quat_wxyz=eq_a, gt_pos=gp_a, gt_quat_wxyz=gq_a,
                window_length_m=0.41, start_idx=60,
            )
            m90 = evaluate_relative_windows(
                est_pos=ep_a, est_quat_wxyz=eq_a, gt_pos=gp_a, gt_quat_wxyz=gq_a,
                window_length_m=0.90, start_idx=60,
            )

            ok = (
                m41.num_windows >= 100
                and m90.num_windows >= 100
                and m41.trans_err_3d_p95_m * 100.0 <= THRESH_41_TRANS_CM
                and m41.yaw_err_p95_deg <= THRESH_41_YAW_DEG
                and m90.trans_err_3d_p95_m * 100.0 <= THRESH_90_TRANS_CM
                and m90.yaw_err_p95_deg <= THRESH_90_YAW_DEG
            )
            all_pass = all_pass and ok

            est_aligned = align_trajectory_to_start(ep_a, eq_a, gp_a, gq_a, align_idx=50)
            results[key] = {
                "label": label,
                "pass": bool(ok),
                "w41": {
                    "num_windows": m41.num_windows,
                    "trans_3d_p95_cm": m41.trans_err_3d_p95_m * 100.0,
                    "trans_3d_max_cm": m41.trans_err_3d_max_m * 100.0,
                    "trans_2d_p95_cm": m41.trans_err_2d_p95_m * 100.0,
                    "yaw_p95_deg": m41.yaw_err_p95_deg,
                    "yaw_max_deg": m41.yaw_err_max_deg,
                },
                "w90": {
                    "num_windows": m90.num_windows,
                    "trans_3d_p95_cm": m90.trans_err_3d_p95_m * 100.0,
                    "trans_3d_max_cm": m90.trans_err_3d_max_m * 100.0,
                    "trans_2d_p95_cm": m90.trans_err_2d_p95_m * 100.0,
                    "yaw_p95_deg": m90.yaw_err_p95_deg,
                    "yaw_max_deg": m90.yaw_err_max_deg,
                },
                "t_s": np.asarray(t_list),
                "gt_pos": gp_a,
                "est_aligned": est_aligned,
                "vel_body_est": np.asarray(ev),
                "vel_body_gt": np.asarray(gv),
                "stance_prob": np.asarray(stance_list),
            }
            if key == "turn":
                ros2_bag_data = {
                    "timestamps": np.asarray(t_list, dtype=np.float64),
                    "imu_ang_vel": np.asarray(gyro_list, dtype=np.float64),
                    "imu_lin_acc": np.asarray(acc_list, dtype=np.float64),
                    "joint_q": np.asarray(q_list, dtype=np.float64),
                    "joint_dq": np.asarray(dq_list, dtype=np.float64),
                    "joint_names": np.asarray(CANONICAL_JOINT_NAMES),
                }
    finally:
        odom.close()
    return {"pass": bool(all_pass), "motions": results, "ros2_bag_data": ros2_bag_data}


def run_airborne_check(runner: MuJoCoSim2SimRunner, adapter: SimSensorAdapter) -> dict:
    adapter.reset()
    odom = CppLegOdomEstimator()
    try:
        st_g = None
        for _ in range(50):
            st_g = odom.update(adapter.step_proprio(VelocityCmd(0.0, 0.0, 0.0)))
        assert st_g is not None
        cov_ground = float(np.trace(st_g.pose_cov_6x6[:3, :3]))
        conf_ground = float(st_g.confidence)

        adapter.reset(spawn_pos=(0.0, 0.0, 2.0), clear_command=True)
        t_off = st_g.sim_time_s
        min_conf = 1.0
        max_cov = 0.0
        saw_degraded = False
        for _ in range(25):
            raw = adapter.step_proprio(VelocityCmd(0.0, 0.0, 0.0))
            st_a = odom.update(ProprioPacket(
                sim_time_s=t_off + raw.sim_time_s,
                gyro_body=raw.gyro_body,
                acc_body=raw.acc_body,
                q=raw.q,
                dq=raw.dq,
            ))
            min_conf = min(min_conf, float(st_a.confidence))
            max_cov = max(max_cov, float(np.trace(st_a.pose_cov_6x6[:3, :3])))
            if st_a.health in (LegOdomHealth.AIRBORNE, LegOdomHealth.DEGRADED):
                saw_degraded = True

        cov_ratio = max_cov / max(1e-12, cov_ground)
        passed = bool(saw_degraded and min_conf < conf_ground * 0.35 and cov_ratio > 5.0)
        return {
            "pass": passed,
            "ground_confidence": conf_ground,
            "airborne_min_confidence": min_conf,
            "ground_pos_cov_trace": cov_ground,
            "airborne_max_pos_cov_trace": max_cov,
            "cov_inflation_ratio": cov_ratio,
            "saw_airborne_or_degraded_health": saw_degraded,
        }
    finally:
        odom.close()


def run_truth_isolation_check() -> dict:
    def _one(with_truth: bool) -> list[bytes]:
        r = MuJoCoSim2SimRunner(
            onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=with_truth
        )
        a = SimSensorAdapter(r, include_rgb_for_vis=False)
        o = CppLegOdomEstimator()
        t = TruthLogger(purpose="evaluation_only") if with_truth else None
        digs = []
        try:
            for k in range(100):
                cmd = VelocityCmd(0.0, 0.0, 0.0) if k < 20 else VelocityCmd(0.4, 0.15, 0.3)
                pkt = a.step_proprio(cmd)
                st = o.update(pkt)
                digs.append(st.digest_bytes())
                if t is not None:
                    t.record_from_runner(r)
                    if k % 10 == 0 and len(t.records) > 2:
                        t.shuffle_records_inplace(seed=k + 31)
        finally:
            o.close()
            a.close()
            r.close()
        return digs

    da = _one(True)
    db = _one(False)
    return {"pass": bool(da == db), "steps": 100, "bit_exact": bool(da == db)}


def run_ros2_verification(skip_ros2: bool) -> dict:
    if skip_ros2:
        return {"status": "skipped", "pass": None, "detail": "Skipped via --skip-ros2"}
    script = REPO_ROOT / "scripts" / "verify_ros2_stage2.py"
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


def _tag(passed: bool) -> str:
    return "[PASS]" if passed else "[FAIL]"


def render_overview_figure(
    stand: dict,
    motions_res: dict,
    airborne: dict,
    iso: dict,
    ros2: dict,
    out_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK SC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(20, 11.5), dpi=160, facecolor="#141820")
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[1.15, 1.15, 1.15], hspace=0.28, wspace=0.22)

    fg = "#e8edf5"
    panel_bg = "#1c222d"
    grid_col = "#323b4c"

    fig.suptitle(
        "ROBOCON Quadruped Visual Nav - Stage 2 Proprioceptive Leg Odometry Acceptance Overview (C++17 + Eigen ES-EKF + ROS 2 Humble)",
        color=fg, fontsize=14.5, fontweight="bold", y=0.975,
    )

    motions = motions_res["motions"]
    keys = ["fwd", "lat", "turn", "diag"]
    colors = {"fwd": "#38bdf8", "lat": "#f472b6", "turn": "#2dd4bf", "diag": "#facc15"}

    # Panel 1: 4 Motion Trajectories (XY top-down, aligned ONLY at start_idx=50)
    ax1 = fig.add_subplot(gs[0, 0], facecolor=panel_bg)
    for k in keys:
        m = motions[k]
        gp = m["gt_pos"][50:] - m["gt_pos"][50]
        ep = m["est_aligned"][50:] - m["gt_pos"][50]
        ax1.plot(gp[:, 0], gp[:, 1], color=colors[k], linestyle="--", linewidth=1.6, alpha=0.85, label=f"{k} GT")
        ax1.plot(ep[:, 0], ep[:, 1], color=colors[k], linestyle="-", linewidth=2.2, label=f"{k} Est")
    ax1.scatter([0.0], [0.0], c="#ffffff", s=45, zorder=6, marker="o")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_xlabel("X (m)", color=fg, fontsize=9.5)
    ax1.set_ylabel("Y (m)", color=fg, fontsize=9.5)
    ax1.set_title("1. 4-Motion Trajectories (Start-Aligned Only, No Global Fit)", color=fg, fontsize=10.5, pad=8)
    ax1.tick_params(colors=fg)
    ax1.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax1.spines.values():
        sp.set_color(grid_col)
    ax1.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.6, ncol=2, loc="best")

    # Panel 2: 0.41m & 0.90m Relative Translation Error P95 & Max with Red Thresholds
    ax2 = fig.add_subplot(gs[0, 1], facecolor=panel_bg)
    x = np.arange(len(keys))
    w = 0.20
    p95_41 = [motions[k]["w41"]["trans_3d_p95_cm"] for k in keys]
    max_41 = [motions[k]["w41"]["trans_3d_max_cm"] for k in keys]
    p95_90 = [motions[k]["w90"]["trans_3d_p95_cm"] for k in keys]
    max_90 = [motions[k]["w90"]["trans_3d_max_cm"] for k in keys]
    b1 = ax2.bar(x - 1.5 * w, p95_41, width=w, color="#2dd4bf", label="0.41m P95")
    b2 = ax2.bar(x - 0.5 * w, max_41, width=w, color="#0d9488", alpha=0.75, label="0.41m Max")
    b3 = ax2.bar(x + 0.5 * w, p95_90, width=w, color="#38bdf8", label="0.90m P95")
    b4 = ax2.bar(x + 1.5 * w, max_90, width=w, color="#0284c7", alpha=0.75, label="0.90m Max")
    ax2.axhline(THRESH_41_TRANS_CM, color="#f43f5e", linestyle="--", linewidth=1.6, label="0.41m Gate (2.0 cm)")
    ax2.axhline(THRESH_90_TRANS_CM, color="#fb923c", linestyle="-.", linewidth=1.6, label="0.90m Gate (4.0 cm)")
    for bars in (b1, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", color=fg, fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([k.upper() for k in keys], color=fg, fontsize=9.0)
    ax2.set_ylabel("3D Relative Translation Error (cm)", color=fg, fontsize=9.5)
    ax2.set_ylim(0, max(5.0, max(max_90) * 1.25))
    ax2.set_title("2. Sliding-Window 3D Translation Error (P95 / Max vs Gate)", color=fg, fontsize=10.5, pad=8)
    ax2.tick_params(colors=fg)
    ax2.grid(axis="y", color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax2.spines.values():
        sp.set_color(grid_col)
    ax2.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.4, ncol=2, loc="upper right")

    # Panel 3: 0.41m & 0.90m Relative Yaw Error P95 & Max with Red Thresholds
    ax3 = fig.add_subplot(gs[0, 2], facecolor=panel_bg)
    yp95_41 = [motions[k]["w41"]["yaw_p95_deg"] for k in keys]
    ymax_41 = [motions[k]["w41"]["yaw_max_deg"] for k in keys]
    yp95_90 = [motions[k]["w90"]["yaw_p95_deg"] for k in keys]
    ymax_90 = [motions[k]["w90"]["yaw_max_deg"] for k in keys]
    yb1 = ax3.bar(x - 1.5 * w, yp95_41, width=w, color="#a78bfa", label="0.41m P95")
    ax3.bar(x - 0.5 * w, ymax_41, width=w, color="#7c3aed", alpha=0.75, label="0.41m Max")
    yb3 = ax3.bar(x + 0.5 * w, yp95_90, width=w, color="#facc15", label="0.90m P95")
    ax3.bar(x + 1.5 * w, ymax_90, width=w, color="#ca8a04", alpha=0.75, label="0.90m Max")
    ax3.axhline(THRESH_41_YAW_DEG, color="#f43f5e", linestyle="--", linewidth=1.6, label="0.41m Gate (1.5 deg)")
    ax3.axhline(THRESH_90_YAW_DEG, color="#fb923c", linestyle="-.", linewidth=1.6, label="0.90m Gate (2.0 deg)")
    for bars in (yb1, yb3):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", color=fg, fontsize=7.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([k.upper() for k in keys], color=fg, fontsize=9.0)
    ax3.set_ylabel("Relative Heading Error (deg)", color=fg, fontsize=9.5)
    ax3.set_ylim(0, 2.35)
    ax3.set_title("3. Sliding-Window Heading Error (P95 / Max vs Gate)", color=fg, fontsize=10.5, pad=8)
    ax3.tick_params(colors=fg)
    ax3.grid(axis="y", color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax3.spines.values():
        sp.set_color(grid_col)
    ax3.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.4, ncol=2, loc="upper right")

    # Panel 4: 30s Flat Standing Drift Curve (1500 steps)
    ax4 = fig.add_subplot(gs[1, 0], facecolor=panel_bg)
    ax4.plot(stand["t_s"], stand["drift_cm_series"], color="#2dd4bf", linewidth=2.0, label="3D Position Drift (cm)")
    ax4.axhline(THRESH_STAND_CM, color="#f43f5e", linestyle="--", linewidth=1.6, label=f"Gate ({THRESH_STAND_CM:.1f} cm)")
    ax4.set_xlabel("Simulation Time (s)", color=fg, fontsize=9.5)
    ax4.set_ylabel("Drift (cm)", color=fg, fontsize=9.5)
    ax4.set_ylim(0, max(2.4, stand["max_drift_cm"] * 1.4))
    ax4.set_title(
        f"4. 30s Flat Standing Drift (Final={stand['final_drift_cm']:.3f}cm, Max={stand['max_drift_cm']:.3f}cm)",
        color=fg, fontsize=10.2, pad=8,
    )
    ax4.tick_params(colors=fg)
    ax4.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax4.spines.values():
        sp.set_color(grid_col)
    ax4.legend(facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=8.5, loc="upper right")

    # Panel 5: Stance Leg Probabilities & Body Velocity Estimation (Diagonal walk 2.0s window)
    ax5 = fig.add_subplot(gs[1, 1], facecolor=panel_bg)
    m_diag = motions["diag"]
    s0, s1 = 150, 270  # 2.4s window
    t_sub = m_diag["t_s"][s0:s1]
    ax5.plot(t_sub, m_diag["vel_body_gt"][s0:s1, 0], color="#38bdf8", linestyle="--", linewidth=1.4, label="vx GT")
    ax5.plot(t_sub, m_diag["vel_body_est"][s0:s1, 0], color="#38bdf8", linewidth=2.0, label="vx Est")
    ax5.plot(t_sub, m_diag["vel_body_gt"][s0:s1, 1], color="#facc15", linestyle="--", linewidth=1.4, label="vy GT")
    ax5.plot(t_sub, m_diag["vel_body_est"][s0:s1, 1], color="#facc15", linewidth=2.0, label="vy Est")
    ax5_r = ax5.twinx()
    leg_cols = ["#4ade80", "#fb7185", "#c084fc", "#fb923c"]
    for li, lname in enumerate(("FL", "FR", "RR", "RL")):
        ax5_r.plot(t_sub, m_diag["stance_prob"][s0:s1, li], color=leg_cols[li], linewidth=1.0, alpha=0.75, label=f"{lname} p")
    ax5_r.set_ylim(-0.05, 1.35)
    ax5_r.set_ylabel("Stance Prob (whitelist)", color="#cbd5e1", fontsize=8.8)
    ax5_r.tick_params(colors="#cbd5e1", labelsize=8)
    ax5.set_xlabel("Time (s)", color=fg, fontsize=9.5)
    ax5.set_ylabel("Body Velocity (m/s)", color=fg, fontsize=9.5)
    ax5.set_title("5. Diagonal Walk: Est vs GT Body Velocity & Whitelist Stance Prob", color=fg, fontsize=10.0, pad=8)
    ax5.tick_params(colors=fg)
    ax5.grid(color=grid_col, linestyle="--", alpha=0.6)
    for sp in ax5.spines.values():
        sp.set_color(grid_col)
    h1, l1 = ax5.get_legend_handles_labels()
    h2, l2 = ax5_r.get_legend_handles_labels()
    ax5.legend(h1 + h2, l1 + l2, facecolor=panel_bg, edgecolor=grid_col, labelcolor=fg, fontsize=7.0, ncol=4, loc="upper right")

    # Panel 6: Measured Stage 2 Hard Acceptance Scorecard
    ax6 = fig.add_subplot(gs[1, 2], facecolor=panel_bg)
    ax6.axis("off")
    cpp_speed_pass = bool(stand["cpp_step_mean_us"] < 500.0)
    ros2_skipped = (ros2.get("status", "").lower() in ("skip", "skipped"))
    all_pass = (
        stand["pass"]
        and motions_res["pass"]
        and airborne["pass"]
        and iso["pass"]
        and cpp_speed_pass
        and bool(ros2["pass"])
        and (not ros2_skipped)
    )
    border_col = "#2dd4bf" if all_pass else "#f59e0b"
    if all_pass:
        overall_text = "OVERALL STAGE 2 GATE: ALL PASSED"
    elif ros2_skipped:
        overall_text = "OVERALL STAGE 2 GATE: DEBUG MODE (ROS2 SKIPPED)"
    else:
        overall_text = "OVERALL STAGE 2 GATE: FAILED"
    lines = [
        "STAGE 2 ACCEPTANCE SCORECARD (MEASURED)",
        "-" * 46,
        f"{_tag(stand['pass'])} 30s Stand Drift : {stand['final_drift_cm']:.3f}cm (Max {stand['max_drift_cm']:.3f}cm <= 2.0)",
        f"{_tag(motions['fwd']['pass'])} FWD  0.41/0.90m : {motions['fwd']['w41']['trans_3d_p95_cm']:.2f}/{motions['fwd']['w90']['trans_3d_p95_cm']:.2f}cm | {motions['fwd']['w41']['yaw_p95_deg']:.2f}/{motions['fwd']['w90']['yaw_p95_deg']:.2f}deg",
        f"{_tag(motions['lat']['pass'])} LAT  0.41/0.90m : {motions['lat']['w41']['trans_3d_p95_cm']:.2f}/{motions['lat']['w90']['trans_3d_p95_cm']:.2f}cm | {motions['lat']['w41']['yaw_p95_deg']:.2f}/{motions['lat']['w90']['yaw_p95_deg']:.2f}deg",
        f"{_tag(motions['turn']['pass'])} TURN 0.41/0.90m : {motions['turn']['w41']['trans_3d_p95_cm']:.2f}/{motions['turn']['w90']['trans_3d_p95_cm']:.2f}cm | {motions['turn']['w41']['yaw_p95_deg']:.2f}/{motions['turn']['w90']['yaw_p95_deg']:.2f}deg",
        f"{_tag(motions['diag']['pass'])} DIAG 0.41/0.90m : {motions['diag']['w41']['trans_3d_p95_cm']:.2f}/{motions['diag']['w90']['trans_3d_p95_cm']:.2f}cm | {motions['diag']['w41']['yaw_p95_deg']:.2f}/{motions['diag']['w90']['yaw_p95_deg']:.2f}deg",
        f"{_tag(airborne['pass'])} Airborne Protect: conf {airborne['ground_confidence']:.2f}->{airborne['airborne_min_confidence']:.2f} | cov x{airborne['cov_inflation_ratio']:.0f}",
        f"{_tag(iso['pass'])} Truth Isolation : {iso['steps']}-step closed-loop bit-exact",
        f"{_tag(cpp_speed_pass)} C++17 Latency   : mean={stand['cpp_step_mean_us']:.1f}us | P99={stand['cpp_step_p99_us']:.1f}us",
        f"[{ros2['status']}] ROS 2 Humble C++: verify_ros2_stage2.py ({ros2['status']})",
        "-" * 46,
        overall_text,
    ]
    ax6.text(
        0.02, 0.95, "\n".join(lines),
        transform=ax6.transAxes, va="top", ha="left",
        family="monospace", fontsize=8.3, color=fg, linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#10151d", edgecolor=border_col, linewidth=1.3),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2 leg odometry acceptance gates and render preview.")
    parser.add_argument("--skip-ros2", action="store_true", help="Skip ROS 2 Humble verification subprocess")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Directory for this run's artifacts")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Never leave a previous PASS at the active metrics path if this run aborts.
    (out_dir / "stage2_metrics.json").write_text(
        '{"mode":"incomplete","stage":2,"all_passed":false}\n', encoding="utf-8"
    )

    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    try:
        print("[1/5] Running 30s (1500-step) flat standing drift & C++ latency benchmark...")
        stand = run_standing_30s_and_latency(runner, adapter)
        print(
            f"      Stand 30s drift: final={stand['final_drift_cm']:.3f}cm max={stand['max_drift_cm']:.3f}cm | "
            f"C++ step: mean={stand['cpp_step_mean_us']:.1f}us P99={stand['cpp_step_p99_us']:.1f}us"
        )

        print("[2/5] Running 4 closed-loop motions (fwd/lat/turn/diag, >=100 windows each)...")
        motions_res = run_four_motions(runner, adapter)
        for k, m in motions_res["motions"].items():
            w41, w90 = m["w41"], m["w90"]
            print(
                f"      [{k:4s}] 0.41m(n={w41['num_windows']}): P95={w41['trans_3d_p95_cm']:.2f}cm (Max {w41['trans_3d_max_cm']:.2f}cm) "
                f"yaw={w41['yaw_p95_deg']:.3f}deg | "
                f"0.90m(n={w90['num_windows']}): P95={w90['trans_3d_p95_cm']:.2f}cm (Max {w90['trans_3d_max_cm']:.2f}cm) "
                f"yaw={w90['yaw_p95_deg']:.3f}deg | pass={m['pass']}"
            )

        print("[3/5] Running airborne / loss-of-support degradation test...")
        airborne = run_airborne_check(runner, adapter)
        print(
            f"      Airborne: conf {airborne['ground_confidence']:.3f} -> {airborne['airborne_min_confidence']:.3f} | "
            f"cov x{airborne['cov_inflation_ratio']:.1f} | pass={airborne['pass']}"
        )
    finally:
        adapter.close()
        runner.close()

    print("[4/5] Running independent closed-loop truth isolation & ROS 2 Humble verification...")
    iso = run_truth_isolation_check()
    ros2 = run_ros2_verification(args.skip_ros2)
    print(f"      Truth isolation pass={iso['pass']} | ROS 2 status={ros2['status']} ({ros2['detail']})")

    print("[5/5] Exporting ROS 2 sample npz, metrics JSON, and overview PNG...")
    npz_path = out_dir / "stage2_ros2_sample.npz"
    if motions_res["ros2_bag_data"] is not None:
        np.savez_compressed(npz_path, **motions_res["ros2_bag_data"])

    ros2_skipped = bool(args.skip_ros2)
    if ros2_skipped:
        ros2["status"] = "skipped"
        ros2["pass"] = None

    overview_path = out_dir / "stage2_odom_overview.png"
    render_overview_figure(stand, motions_res, airborne, iso, ros2, overview_path)

    cpp_speed_pass = bool(stand["cpp_step_mean_us"] < 500.0)
    non_ros2_pass = bool(
        stand["pass"]
        and motions_res["pass"]
        and airborne["pass"]
        and iso["pass"]
        and cpp_speed_pass
    )
    all_pass = bool(non_ros2_pass and (not ros2_skipped) and ros2["pass"])

    metrics = {
        "stage": 2,
        "mode": "debug_skip_ros2" if ros2_skipped else "full_acceptance",
        "all_passed": all_pass,
        "non_ros2_passed": non_ros2_pass,
        "checks": {
            "standing_30s_pass": stand["pass"],
            "four_motions_pass": motions_res["pass"],
            "airborne_degradation_pass": airborne["pass"],
            "truth_isolation_pass": iso["pass"],
            "cpp_speed_pass": cpp_speed_pass,
            "ros2_status": "skipped" if ros2_skipped else ("passed" if ros2["pass"] else "failed"),
            "ros2_pass": None if ros2_skipped else bool(ros2["pass"]),
        },
        "standing_30s": {
            "steps": stand["steps"],
            "duration_s": stand["duration_s"],
            "final_drift_cm": stand["final_drift_cm"],
            "max_drift_cm": stand["max_drift_cm"],
            "threshold_cm": THRESH_STAND_CM,
        },
        "cpp_latency_1500_steps": {
            "mean_us": stand["cpp_step_mean_us"],
            "p99_us": stand["cpp_step_p99_us"],
        },
        "motions": {
            k: {
                "label": m["label"],
                "pass": m["pass"],
                "window_0_41m": m["w41"],
                "window_0_90m": m["w90"],
            }
            for k, m in motions_res["motions"].items()
        },
        "airborne_degradation": airborne,
        "truth_isolation": iso,
        "ros2_verification": ros2,
        "artifacts": {
            "overview_png": str(overview_path),
            "ros2_sample_npz": str(npz_path),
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

    metrics_path = out_dir / "stage2_metrics.json"
    metrics_path.write_text(
        json.dumps(_sanitize_json(metrics), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"[DONE] Saved overview: {overview_path}")
    print(f"[DONE] Saved metrics : {metrics_path}")
    print(f"[DONE] Saved ROS2 bag: {npz_path}")

    exit_ok = non_ros2_pass if ros2_skipped else all_pass
    if not exit_ok:
        print(f"[FAIL] One or more Stage 2 acceptance gates failed: {metrics['checks']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
