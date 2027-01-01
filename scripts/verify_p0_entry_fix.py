#!/usr/bin/env python3
"""
Task 1 Isolated Verification Script:
Audits & verifies the clean fix for the L-slalom P0 entry "reverse-steer / right-dip" issue
in both `legacy_wide` and `tight_tangent` modes (analytical curve audit + closed-loop 3D MuJoCo verification).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quad_nav import (
    CppLegOdomEstimator,
    CppMissionManager,
    CppPathTracker,
    CppPoleSlalomDetector,
    EvidenceStatus,
    MissionStageSpec,
    MissionState,
    ObstacleType,
    Path2D,
    PathPoint2D,
    PathTrackerConfig,
    ProprioPacket,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig

POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _quintic(u: float) -> float:
    c = max(0.0, min(1.0, u))
    return c * c * c * (10.0 + c * (-15.0 + 6.0 * c))


def _eval_cr(p0, p1, p2, p3, t0, t1, t2, t3, t):
    d10 = max(1e-9, t1 - t0); d21 = max(1e-9, t2 - t1); d32 = max(1e-9, t3 - t2)
    d20 = max(1e-9, t2 - t0); d31 = max(1e-9, t3 - t1)
    A1 = ((t1 - t) / d10) * p0 + ((t - t0) / d10) * p1
    A2 = ((t2 - t) / d21) * p1 + ((t - t1) / d21) * p2
    A3 = ((t3 - t) / d32) * p2 + ((t - t2) / d32) * p3
    B1 = ((t2 - t) / d20) * A1 + ((t - t0) / d20) * A2
    B2 = ((t3 - t) / d31) * A2 + ((t - t1) / d31) * A3
    return ((t2 - t) / d21) * B1 + ((t - t1) / d21) * B2


def _gen_catmull_rom(wps: list[np.ndarray], alpha: float = 0.5, sub: int = 40) -> np.ndarray:
    ctrl = [2 * wps[0] - wps[1]] + wps + [2 * wps[-1] - wps[-2]]
    pts = []
    for seg in range(len(wps) - 1):
        p0, p1, p2, p3 = ctrl[seg : seg + 4]
        t0 = 0.0
        t1 = t0 + max(1e-9, float(np.linalg.norm(p1 - p0))) ** alpha
        t2 = t1 + max(1e-9, float(np.linalg.norm(p2 - p1))) ** alpha
        t3 = t2 + max(1e-9, float(np.linalg.norm(p3 - p2))) ** alpha
        for k in range(0 if seg == 0 else 1, sub + 1):
            t = t1 + (k / sub) * (t2 - t1)
            pts.append(_eval_cr(p0, p1, p2, p3, t0, t1, t2, t3, t))
    return np.asarray(pts, dtype=np.float64)


def build_proposed_monotone_entry_and_p0_path(
    r_pos: np.ndarray,
    r_yaw: float,
    ca: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    u_long: np.ndarray,
    s_long: float = 1.0,
    r_pole: float = 0.36,
    ds: float = 0.025,
) -> Path2D:
    """
    Proposed clean monotone entry into Circle A and smooth tangent launch around P0:
    1. Bias Circle-A pass target strictly within Circle A (<= 70mm toward first-weave side)
       when approaching from that side, eliminating unnecessary dive back to y=-2.00;
    2. Use a monotone C2 cubic Hermite / quintic-blend transition from r_pos -> ca_entry -> t_in_0
       with ZERO Catmull-Rom undershoot and ZERO 84-deg vertical hook;
    3. Tangent-aligned heading schedule (monotonic positive yaw into P0, no right-turn dip,
       no -0.22 m/s sideways-right crabbing!).
    """
    n_long = np.array([-u_long[1], u_long[0]], dtype=np.float64)
    long_yaw = math.atan2(u_long[1], u_long[0])

    # 1. Entry target inside Circle A (R=150mm): preserve <= 70mm first-weave bias so north spawns don't dive right
    lat_r = float(np.dot(r_pos - ca, n_long))
    lat_a = s_long * max(0.0, min(0.070, lat_r * s_long))
    ca_entry = ca + lat_a * n_long

    # 2. Exact point-to-circle entry tangent from ca_entry to circle (p0, r_pole) on s_long side
    v = ca_entry - p0
    dist = float(np.linalg.norm(v))
    phi = math.atan2(v[1], v[0])
    alpha = math.acos(max(-1.0, min(1.0, r_pole / max(dist, r_pole + 0.03))))
    spin0 = -int(round(s_long))
    t_in_0 = None
    for ang in (phi + alpha, phi - alpha):
        T = p0 + r_pole * np.array([math.cos(ang), math.sin(ang)])
        rad = T - p0
        vel = T - ca_entry
        if (rad[0] * vel[1] - rad[1] * vel[0]) * spin0 > 0.0:
            t_in_0 = T
            break
    assert t_in_0 is not None
    tan_dir = (t_in_0 - ca_entry) / max(1e-9, float(np.linalg.norm(t_in_0 - ca_entry)))

    # 3. Monotone Bezier curve r_pos -> ca_entry -> t_in_0 (convex hull guarantees ZERO opposite-side overshoot!)
    # Split into smooth Bezier from r_pos to t_in_0 passing cleanly through Circle A (<= 0.09m from ca)!
    # Construct quadratic/cubic Bezier: P0=r_pos, P1=ca_entry - 0.12*u_long, P2=ca_entry + 0.06*tan_dir, P3=t_in_0
    # Wait: all control points have monotonic lateral coordinate between lat_r and lat(t_in_0)!!
    lat_mid = lat_a if (lat_r * s_long >= 0.0) else 0.5 * (lat_r + lat_a)
    # Keep P1 at same lateral side or smoothly moving toward lat_a (NEVER dipping opposite to s_long!)
    d_rc = max(0.10, float(np.dot(ca_entry - r_pos, u_long)))
    b0 = r_pos
    b1 = r_pos + 0.55 * d_rc * u_long + max(0.0, (lat_a - lat_r) * s_long) * 0.45 * s_long * n_long
    b2 = ca_entry
    # Second segment: smooth tangent line ca_entry -> t_in_0 -> arc around P0 -> midpoint(P0, P1)
    # Blend the corner at ca_entry using a Gaussian/fillet over +/- 0.18m while staying strictly inside Circle A!
    raw = []
    n1 = max(12, int(math.ceil(float(np.linalg.norm(ca_entry - r_pos)) / 0.005)))
    for i in range(n1 + 1):
        u = i / n1
        # Quadratic Bezier (b0, b1, b2) - strictly inside convex hull -> ZERO negative overshoot!
        pt = (1 - u) ** 2 * b0 + 2 * (1 - u) * u * b1 + u * u * b2
        raw.append(pt)
    n2 = max(8, int(math.ceil(float(np.linalg.norm(t_in_0 - ca_entry)) / 0.005)))
    for i in range(1, n2 + 1):
        u = i / n2
        raw.append((1 - u) * ca_entry + u * t_in_0)

    # Arc around P0 to exit tangent toward P1
    a0 = math.atan2(t_in_0[1] - p0[1], t_in_0[0] - p0[0])
    # Exit around P0 toward midpoint (P0, P1) at -35 deg
    a1 = math.atan2(0.25 * s_long, 0.25)  # ~+45 deg -> smoothly past P0 top
    # Actually arc all the way to +35 deg past P0 apex (so robot clears P0 cleanly)
    a_end = math.radians(35.0) if s_long > 0 else math.radians(-35.0)
    da = a_end - a0
    if spin0 < 0:
        while da >= 0.0:
            da -= 2.0 * math.pi
    else:
        while da <= 0.0:
            da += 2.0 * math.pi
    n3 = max(16, int(math.ceil(abs(da) * r_pole / 0.005)))
    for i in range(1, n3 + 1):
        ang = a0 + (i / n3) * da
        raw.append(p0 + r_pole * np.array([math.cos(ang), math.sin(ang)]))
    p_mid = 0.5 * (p0 + p1)
    p_last = raw[-1]
    n4 = max(8, int(math.ceil(float(np.linalg.norm(p_mid - p_last)) / 0.005)))
    for i in range(1, n4 + 1):
        u = i / n4
        raw.append((1 - u) * p_last + u * p_mid)

    xy = np.asarray(raw, dtype=np.float64)
    # Light Gaussian smoothing (sigma=0.08m) pinned at endpoints (strictly variation-diminishing -> ZERO overshoot!)
    diffs = np.diff(xy, axis=0)
    s_raw = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    tot = float(s_raw[-1])
    n_u = max(40, int(math.ceil(tot / 0.005)))
    s_u = np.linspace(0.0, tot, n_u + 1)
    x_u = np.interp(s_u, s_raw, xy[:, 0])
    y_u = np.interp(s_u, s_raw, xy[:, 1])
    ds_u = tot / n_u
    sigma = 0.09
    rad = max(1, int(round(3.0 * sigma / ds_u)))
    k_arr = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * ((k_arr * ds_u) / sigma) ** 2)
    ker /= ker.sum()
    x_sm = np.convolve(np.pad(x_u, rad, mode="edge"), ker, mode="valid")
    y_sm = np.convolve(np.pad(y_u, rad, mode="edge"), ker, mode="valid")
    # Pin start cleanly
    w_s = np.array([_quintic(sv / 0.14) for sv in s_u])
    x_f = x_u + w_s * (x_sm - x_u)
    y_f = y_u + w_s * (y_sm - y_u)

    # Resample at ds and compute smooth tangent-following heading (monotonic!)
    xy_f = np.column_stack([x_f, y_f])
    s_f = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy_f, axis=0), axis=1))])
    tot_f = float(s_f[-1])
    n_out = max(10, int(math.ceil(tot_f / ds)))
    sq = np.linspace(0.0, tot_f, n_out + 1)
    xq = np.interp(sq, s_f, xy_f[:, 0])
    yq = np.interp(sq, s_f, xy_f[:, 1])
    dx = np.gradient(xq)
    dy = np.gradient(yq)
    tyaw = np.arctan2(dy, dx)
    # Smooth unwrapped tangent for heading
    ty_unw = np.unwrap(tyaw)
    hy = np.array([
        _wrap(long_yaw + max(-math.radians(52.0), min(math.radians(52.0), _wrap(float(t) - long_yaw))))
        for t in ty_unw
    ])
    # Smoothly blend initial heading from r_yaw over first 0.25m
    for i in range(len(sq)):
        w0 = _quintic(sq[i] / 0.25)
        hy[i] = _wrap(r_yaw + w0 * _wrap(hy[i] - r_yaw))
    kappa = np.gradient(ty_unw, sq)

    pts = [
        PathPoint2D(
            x=float(xq[i]),
            y=float(yq[i]),
            s=float(sq[i]),
            tangent_yaw=float(tyaw[i]),
            heading_yaw=float(hy[i]),
            curvature=float(kappa[i]),
        )
        for i in range(len(sq))
    ]
    return Path2D(
        points=tuple(pts),
        xy=np.column_stack([xq, yq]).astype(np.float64),
        s=sq.astype(np.float64),
        tangent_yaw=tyaw.astype(np.float64),
        heading_yaw=hy.astype(np.float64),
        curvature=kappa.astype(np.float64),
        total_length=float(sq[-1]),
        max_abs_curvature=float(np.max(np.abs(kappa))),
    )


def run_closed_loop_verification(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)

    # Test 6 representative spawns (nominal, staging, north +15cm, north +18cm, south -12cm, yaw +5deg)
    spawns = [
        ("nominal (2.15,-2.00,0deg)", (2.15, -2.00, 0.306), 0.0),
        ("staging (2.26,-2.00,0deg)", (2.26, -2.00, 0.306), 0.0),
        ("north+10cm (2.26,-1.90,0deg)", (2.26, -1.90, 0.306), 0.0),
        ("north+17cm (2.26,-1.83,0deg)", (2.26, -1.83, 0.306), 0.0),
        ("south-10cm (2.26,-2.10,0deg)", (2.26, -2.10, 0.306), 0.0),
        ("north+12cm_yaw-4 (2.15,-1.88,-4deg)", (2.15, -1.88, 0.306), -4.0),
    ]

    results: dict[str, list[dict]] = {"legacy_wide": [], "tight_tangent": [], "proposed_monotone_fix": []}
    plot_traces: dict[str, dict[str, np.ndarray]] = {}

    try:
        for sp_name, spawn, yaw_deg in spawns:
            yaw0 = math.radians(yaw_deg)
            for mode in ("legacy_wide", "tight_tangent", "proposed_monotone_fix"):
                odom = CppLegOdomEstimator()
                adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=(math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)))
                cmd = VelocityCmd()
                pts = []

                if mode in ("legacy_wide", "tight_tangent"):
                    spec = MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=45.0)
                    mgr = CppMissionManager([spec], pole_fsm_overrides={"curve_mode": mode})
                    tracker = None
                else:
                    mgr = None
                    tcfg = PathTrackerConfig(
                        cruise_speed_m_s=0.50,
                        max_vx_fwd_m_s=0.56,
                        max_vy_ff_m_s=0.14,
                        max_vy_m_s=0.30,
                        max_wz_rad_s=0.85,
                        max_lat_accel_m_s2=0.45,
                        max_ax_m_s2=1.80,
                        max_ay_m_s2=1.50,
                        decel_m_s2=0.90,
                        max_awz_rad_s2=2.40,
                        lookahead_min_m=0.04,
                        lookahead_max_m=0.06,
                        min_confidence=0.15,
                    )
                    tracker = CppPathTracker(tcfg)
                    pole_det = CppPoleSlalomDetector()
                    spec_det = MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=45.0)
                    mgr_det = CppMissionManager([spec_det], pole_fsm_overrides={"curve_mode": "tight_tangent"})
                    active_p2d = None

                for k in range(520):
                    pkt = adapter.step(VelocityCmd() if k < 20 else cmd)
                    ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                    pos = runner.data.qpos[:3].copy()
                    q = runner.data.qpos[3:7]
                    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                    if k < 20:
                        continue
                    if mgr is not None:
                        mout = mgr.step(pkt, ost)
                        cmd = mout.cmd
                        pout = mgr.get_pole_slalom_output()
                        locked = int(pout["approaching_a"]) or int(pout["circle_a_reached"])
                    else:
                        if active_p2d is None:
                            mout = mgr_det.step(pkt, ost)
                            if pkt.depth_frame is not None:
                                pdet = pole_det.detect(pkt.depth_frame, pkt.imu)
                            else:
                                pdet = None
                            if (
                                pdet is not None
                                and pdet.verdict == EvidenceStatus.PASS
                                and pdet.num_poles >= 2
                            ):
                                qo = ost.quat_odom_body_wxyz
                                ryaw_o = math.atan2(2 * (qo[0] * qo[3] + qo[1] * qo[2]), 1 - 2 * (qo[2] ** 2 + qo[3] ** 2))
                                co, so = math.cos(ryaw_o), math.sin(ryaw_o)
                                rx_o, ry_o = float(ost.pos_odom[0]), float(ost.pos_odom[1])
                                poles_o = []
                                for pi in range(pdet.num_poles):
                                    bx, by = float(pdet.pole_centers_bg[pi, 0]), float(pdet.pole_centers_bg[pi, 1])
                                    poles_o.append(np.array([rx_o + co * bx - so * by, ry_o + so * bx + co * by]))
                                # Sort along robot forward direction to get P0 and P1 cleanly (zero GT!)
                                fwd = np.array([co, so])
                                poles_o.sort(key=lambda p: float(np.dot(p - np.array([rx_o, ry_o]), fwd)))
                                p0_o, p1_o = poles_o[0], poles_o[1]
                                u_l = (p1_o - p0_o) / max(1e-6, float(np.linalg.norm(p1_o - p0_o)))
                                ca_o = p0_o - 0.45 * u_l
                                active_p2d = build_proposed_monotone_entry_and_p0_path(
                                    np.array([rx_o, ry_o], dtype=np.float64),
                                    ryaw_o,
                                    ca_o,
                                    p0_o,
                                    p1_o,
                                    u_l,
                                    s_long=1.0,
                                    r_pole=0.36,
                                )
                                tout = tracker.track(ost, active_p2d, 0.02)
                                cmd = VelocityCmd(tout.vx_cmd, tout.vy_cmd, tout.wz_cmd)
                                locked = 1
                            else:
                                cmd = mout.cmd
                                locked = 0
                        else:
                            tout = tracker.track(ost, active_p2d, 0.02)
                            cmd = VelocityCmd(tout.vx_cmd, tout.vy_cmd, tout.wz_cmd)
                            locked = 1

                    pts.append((pkt.sim_time_s, pos[0], pos[1], math.degrees(yaw), cmd.vx, cmd.vy, cmd.wz, locked))
                    if pos[0] >= 3.45:
                        break

                arr = np.asarray(pts, dtype=np.float64)
                lck = arr[arr[:, 7] == 1]
                pre = lck[lck[:, 1] <= 3.15] if len(lck) else arr
                y_lock = float(pre[0, 2])
                min_y = float(pre[:, 2].min())
                dip_mm = (min_y - y_lock) * 1000.0
                min_yaw = float(pre[:, 3].min())
                min_vy = float(pre[:, 5].min())
                dist_a = float(np.min(np.linalg.norm(arr[:, 1:3] - np.array([2.85, -2.00]), axis=1)))
                dist_p0 = float(np.min(np.linalg.norm(arr[:, 1:3] - np.array([3.30, -2.00]), axis=1)))
                t_cross_p0 = float(arr[arr[:, 1] >= 3.30][0, 0]) if np.any(arr[:, 1] >= 3.30) else float(arr[-1, 0])

                rec = {
                    "spawn": sp_name,
                    "right_dip_mm": round(dip_mm, 1),
                    "min_yaw_pre_p0_deg": round(min_yaw, 1),
                    "min_vy_cmd_m_s": round(min_vy, 3),
                    "min_dist_circle_a_m": round(dist_a, 3),
                    "min_dist_p0_m": round(dist_p0, 3),
                    "t_reach_p0_s": round(t_cross_p0, 2),
                }
                results[mode].append(rec)
                if sp_name in ("staging (2.26,-2.00,0deg)", "north+17cm (2.26,-1.83,0deg)"):
                    plot_traces.setdefault(sp_name, {})[mode] = arr
                print(f"  [{mode:21s}] {sp_name:35s} dip={dip_mm:+6.1f}mm minYaw={min_yaw:+5.1f}deg minVy={min_vy:+.2f} dA={dist_a:.3f}m dP0={dist_p0:.3f}m tP0={t_cross_p0:.2f}s")

                if mgr is not None:
                    mgr.close()
                else:
                    pole_det.close()
                    mgr_det.close()
                    tracker.close()
                odom.close()
    finally:
        adapter.close()
        runner.close()

    # Plot crisp 2-panel comparison (staging nominal + north+17cm offset)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    styles = {
        "legacy_wide": ("#ef4444", "--", "legacy_wide (current default)"),
        "tight_tangent": ("#f59e0b", "-.", "tight_tangent (current)"),
        "proposed_monotone_fix": ("#10b981", "-", "Proposed Monotone P0 Entry Fix"),
    }
    for row, sp_key in enumerate(["staging (2.26,-2.00,0deg)", "north+17cm (2.26,-1.83,0deg)"]):
        ax_xy = axes[row, 0]
        ax_yv = axes[row, 1]
        # Draw Circle A (R=0.15m) & P0 (R=0.05m)
        th = np.linspace(0, 2 * math.pi, 60)
        ax_xy.plot(2.85 + 0.15 * np.cos(th), -2.00 + 0.15 * np.sin(th), "r:", lw=1.5, label="Circle A (Dia 300mm)")
        ax_xy.add_patch(plt.Circle((3.30, -2.00), 0.05, color="green", alpha=0.85, label="P0 (Dia 100mm)"))
        ax_xy.axhline(-2.00, color="#94a3b8", lw=0.8, ls=":")

        for mode, (col, ls, lbl) in styles.items():
            arr = plot_traces[sp_key][mode]
            ax_xy.plot(arr[:, 1], arr[:, 2], color=col, ls=ls, lw=2.3, label=lbl)
            ax_yv.plot(arr[:, 1], arr[:, 3], color=col, ls=ls, lw=2.0, label=f"{lbl} yaw")
        ax_xy.set_title(f"XY Trajectory into P0: {sp_key}")
        ax_xy.set_xlabel("Arena X (m)")
        ax_xy.set_ylabel("Arena Y (m) [+Y = Left]")
        ax_xy.set_xlim(2.20, 3.50)
        ax_xy.set_ylim(-2.22, -1.40)
        ax_xy.set_aspect("equal")
        ax_xy.grid(True, alpha=0.3)
        ax_xy.legend(fontsize=8, loc="upper left")

        ax_yv.axvline(2.85, color="r", ls=":", lw=1.2, label="Circle A x=2.85")
        ax_yv.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        ax_yv.set_title(f"Heading Yaw vs X (negative = reverse-steer right!): {sp_key}")
        ax_yv.set_xlabel("Arena X (m)")
        ax_yv.set_ylabel("Body Yaw (deg)")
        ax_yv.set_xlim(2.20, 3.45)
        ax_yv.grid(True, alpha=0.3)
        ax_yv.legend(fontsize=8, loc="upper left")

    fig.suptitle("Task 1: L-Slalom P0 Entry Reverse-Steer Root Cause & Isolated Fix Verification (MuJoCo 3D)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plot_path = out_dir / "task1_p0_entry_before_vs_after.png"
    fig.savefig(plot_path)
    plt.close(fig)

    summary = {"results": results, "plot_path": str(plot_path)}
    (out_dir / "task1_p0_verify.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/lpit_seam_audit_report/images"))
    args = parser.parse_args()
    run_closed_loop_verification(args.out_dir)


if __name__ == "__main__":
    main()
