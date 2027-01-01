#!/usr/bin/env python3
"""
ROBOCON 2027 全场地 9 段临时闭环串联运行器与多视角高清录像脚本（阶段 7 隔离集成）。

严格遵循阶段 7 拍板红线：
1. 全程无 TP、无 AprilTag、无帧间 VO、无外墙定位依赖；
2. 控制器严格零真值隔离（仅消费 SensorPacket + 50 Hz C++ LegOdomState）；
3. 单关闯关（下台阶 / L 绕桩 / 独木桥 / 砖木 L 坑 / 20° 上斜坡）内彻底关闭通用避障，由 C++17 专用技能 FSM 全权控制；
4. 跨关转场与可配置 Bypass 仅绕行 YAML 中声明的先验静态禁入盒；
5. 绕行段严格标注 BYPASSED 并记录原因（gait_capability_gap），绝不混入实际越障通关数。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import mujoco
import numpy as np
import yaml

from quad_nav import (
    ArenaObstacleRelocalizer,
    BridgeDetectorConfig,
    BridgeFsmState,
    CppBridgeDetector,
    CppExtObstacleDetector,
    CppLegOdomEstimator,
    DepthFrame,
    CppMissionManager,
    CppPoleSlalomDetector,
    CppRampStairsDetector,
    CppRoughPitDetector,
    EvidenceStatus,
    LegOdomHealth,
    LegOdomState,
    MissionStageSpec,
    MissionState,
    ObstacleRelocConfig,
    ObstacleType,
    Pose2D,
    ProprioPacket,
    RelocDofMode,
    SensorPacket,
    TransitionHint,
    VelocityCmd,
)
from quad_nav.adapters import D435iNoiseConfig, SimSensorAdapter, make_sensor_adapter
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.eval.mission_metrics import PoleContactReplay, arena_feet, foot_snapshot, in_pit_corner_seam_band
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig


DEFAULT_COURSE_YAML = REPO_ROOT / "configs" / "course_full_loop_temp.yaml"
DEFAULT_POLICY = REPO_ROOT / "inputs" / "policy.onnx"
DEFAULT_CAMERA = REPO_ROOT / "configs" / "camera_d435i.yaml"
VALID_FULL_LOOP_PROFILES = ("safe", "race_60s")


def _deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def apply_course_profile(
    cfg: dict[str, Any],
    profile: str = "safe",
    extra_mission_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a deep-copied course config & merged mission_overrides for 'safe' or 'race_60s'."""
    prof_key = str(profile or "safe").strip().lower()
    if prof_key not in VALID_FULL_LOOP_PROFILES:
        raise ValueError(f"Unsupported full-loop profile: {profile} (expected {VALID_FULL_LOOP_PROFILES})")
    import copy
    eff = copy.deepcopy(cfg)
    profiles = eff.get("profiles") or {}
    p_spec = profiles.get(prof_key) or {}
    eff["active_profile"] = prof_key
    if p_spec.get("odom_policy"):
        eff["odom_policy"] = _deep_merge_dict(eff.get("odom_policy") or {}, p_spec["odom_policy"])
    st_ovs = p_spec.get("stage_overrides") or {}
    for st in eff.get("stages", []):
        sid = str(st.get("id", ""))
        if sid in st_ovs and isinstance(st_ovs[sid], dict):
            st.update(_deep_merge_dict(st, st_ovs[sid]))
    m_ov = copy.deepcopy(p_spec.get("mission_overrides") or {})
    if extra_mission_overrides:
        m_ov = _deep_merge_dict(m_ov, extra_mission_overrides)
    return eff, m_ov


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quat_to_yaw(q: Sequence[float] | np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_tilt(q: Sequence[float] | np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return math.pi
    gz = 1.0 - 2.0 * ((x / n) ** 2 + (y / n) ** 2)
    return math.acos(max(-1.0, min(1.0, gz)))


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def odom_pose2d(ost: LegOdomState) -> Pose2D:
    return Pose2D(float(ost.pos_odom[0]), float(ost.pos_odom[1]), quat_to_yaw(ost.quat_odom_body_wxyz))


def box_dist_and_normal(box: list[float], x: float, y: float) -> tuple[float, float, float]:
    xmin, ymin, xmax, ymax = box
    cx = max(xmin, min(xmax, x))
    cy = max(ymin, min(ymax, y))
    dx, dy = x - cx, y - cy
    d = math.hypot(dx, dy)
    if d > 1e-6:
        return d, dx / d, dy / d
    return 0.0, 0.0, 1.0


def box_dist(box: list[float], x: float, y: float) -> float:
    return box_dist_and_normal(box, x, y)[0]


def box_overlaps(box: list[float], x: float, y: float, r: float) -> bool:
    return box_dist(box, x, y) <= r


def _fillet_polyline(pts: Sequence[tuple[float, float]], radius: float = 0.45, arc_pts: int = 10) -> np.ndarray:
    P = [np.array([float(p[0]), float(p[1])], dtype=float) for p in pts]
    out: list[np.ndarray] = [P[0]]
    for i in range(1, len(P) - 1):
        p_prev, p_cur, p_next = P[i - 1], P[i], P[i + 1]
        v1 = p_prev - p_cur
        v2 = p_next - p_cur
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        u1, u2 = v1 / l1, v2 / l2
        dot = max(-0.999, min(0.999, float(np.dot(u1, u2))))
        theta = math.acos(dot)
        if theta > math.pi - 0.08:
            out.append(p_cur)
            continue
        tan_half = math.tan(0.5 * theta)
        d_cut = min(radius / max(tan_half, 1e-4), 0.45 * l1, 0.45 * l2)
        r_eff = d_cut * tan_half
        t1 = p_cur + d_cut * u1
        t2 = p_cur + d_cut * u2
        bis = u1 + u2
        bn = float(np.linalg.norm(bis))
        if bn < 1e-4:
            out.append(p_cur)
            continue
        bis /= bn
        center = p_cur + (r_eff / max(math.sin(0.5 * theta), 1e-4)) * bis
        a1 = math.atan2(t1[1] - center[1], t1[0] - center[0])
        a2 = math.atan2(t2[1] - center[1], t2[0] - center[0])
        da = wrap(a2 - a1)
        for k in range(arc_pts + 1):
            ang = a1 + da * (k / arc_pts)
            out.append(center + r_eff * np.array([math.cos(ang), math.sin(ang)]))
    out.append(P[-1])
    return np.asarray(out, dtype=float)


def _resample_uniform(xy: np.ndarray, ds: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    diffs = np.diff(xy, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], lens > 1e-5])
    xy = xy[keep]
    if len(xy) < 2:
        return np.array([xy[0], xy[0]], dtype=float), np.zeros(2)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    tot = float(s[-1])
    n = max(4, int(math.ceil(tot / ds)) + 1)
    sq = np.linspace(0.0, tot, n)
    out = np.column_stack([np.interp(sq, s, xy[:, 0]), np.interp(sq, s, xy[:, 1])])
    return out, sq


def _gaussian_smooth_pinned(xy: np.ndarray, ds: float = 0.025, sigma_m: float = 0.16) -> np.ndarray:
    rad = max(1, int(math.ceil(3.0 * sigma_m / ds)))
    k = np.arange(-rad, rad + 1, dtype=float)
    w = np.exp(-0.5 * ((k * ds) / sigma_m) ** 2)
    w /= w.sum()
    sx = np.convolve(np.pad(xy[:, 0], rad, mode="edge"), w, mode="valid")
    sy = np.convolve(np.pad(xy[:, 1], rad, mode="edge"), w, mode="valid")
    sm = np.column_stack([sx, sy])
    # Smooth cosine boundary taper so endpoints remain pinned WITHOUT creating a kink!
    n = len(xy)
    taper_len = max(3, min(n // 4, int(round(1.6 * sigma_m / ds))))
    alpha = np.ones(n, dtype=float)
    for i in range(taper_len):
        t = 0.5 * (1.0 - math.cos(math.pi * i / float(taper_len)))
        alpha[i] = t
        alpha[n - 1 - i] = t
    out = xy + alpha[:, None] * (sm - xy)
    out[0] = xy[0]
    out[-1] = xy[-1]
    return out


def generate_smooth_bypass_curve(
    start_xy: tuple[float, float],
    st: dict[str, Any],
    all_boxes: dict[str, list[float]],
    bounds: list[float],
    policy: dict[str, Any],
    ds: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exclusion-box-driven continuous smooth bypass generator (modeled on 26470c3):
      1. Build sparse collision-free corridor skeleton directly from obstacle exclusion_box(es);
      2. Apply circular-fillet corner rounding + uniform arc-length resampling + edge-pinned Gaussian smoothing;
      3. Secondary full-curve clearance check against ALL static exclusion boxes + arena bounds (iterative normal push-out);
      4. Compute continuous curvature kappa(s), tangent heading psi(s), and forward-backward curvature-coupled speed profile v(s).
    Returns: (xy [N,2], s [N], psi [N], kappa [N], v_profile [N]).
    """
    cor = st["bypass_corridor"]
    side = str(cor["side"])
    clr = float(cor.get("clearance_m", 0.48))
    fillet_r = float(cor.get("fillet_radius_m", 0.45))
    sigma_m = float(cor.get("smooth_sigma_m", 0.16))
    min_safe = float(cor.get("min_safe_clearance_m", 0.43))
    ep = cor["exit_pose"]
    exit_xy = (float(ep[0]), float(ep[1]))

    eboxes = st.get("exclusion_boxes") or ([st["exclusion_box"]] if "exclusion_box" in st else [])
    xmin = min(float(b[0]) for b in eboxes)
    ymin = min(float(b[1]) for b in eboxes)
    xmax = max(float(b[2]) for b in eboxes)
    ymax = max(float(b[3]) for b in eboxes)

    if side == "north":
        y_pass = ymax + clr
        if policy.get("skip_redundant_bypass_stop", False) and (xmax - xmin) > 3.5:
            # Merged Seg2+Seg3 smooth diagonal north corridor with generous drift clearance past tire_array & limit_frame
            x_in = max(start_xy[0] + 0.14, xmin - 0.22)
            x_out = min(exit_xy[0] - 0.18, xmax + 0.48)
            skel = [start_xy, (x_in, y_pass), (x_out, y_pass), exit_xy]
        else:
            x_in = max(start_xy[0] + 0.08, xmin - 0.36) if start_xy[0] < xmin - 0.36 else min(start_xy[0], xmin - clr)
            x_out = min(exit_xy[0] - 0.08, xmax + 0.36) if exit_xy[0] > xmax + 0.36 else max(exit_xy[0], xmax + clr)
            skel = [start_xy, (x_in, y_pass), (x_out, y_pass), exit_xy]
    elif side == "south":
        y_pass = ymin - clr
        if policy.get("skip_redundant_bypass_stop", False) and start_xy[1] < y_pass - 0.25:
            # Smooth sweeping diagonal entry from slalom exit around stepping stones
            x_in = min(start_xy[0] - 0.48, xmax - 0.70)
            x_out = max(exit_xy[0] + 0.26, xmin - 0.26)
            skel = [start_xy, (x_in, y_pass), (x_out, y_pass), exit_xy]
        else:
            x_in = min(start_xy[0] - 0.08, xmax + 0.32) if start_xy[0] > xmax + 0.32 else start_xy[0]
            x_out = max(exit_xy[0] + 0.08, xmin - 0.32) if exit_xy[0] < xmin - 0.32 else min(exit_xy[0], xmin - clr)
            if abs(start_xy[1] - y_pass) < 0.22 and x_in > x_out + 0.3:
                skel = [start_xy, (x_out, y_pass), exit_xy]
            else:
                skel = [start_xy, (x_in, y_pass), (x_out, y_pass), exit_xy]
    elif side == "southeast":
        b_n, b_w = eboxes[0], eboxes[1]
        c_se = (float(b_n[2]) + clr, float(b_n[1]) - clr)
        c_sw = (float(b_w[2]) + clr, float(b_w[1]) - max(clr, 0.62))
        if policy.get("skip_redundant_bypass_stop", False):
            # Continuous sweeping arc from bridge exit straight to ramp staging
            skel = [start_xy, (float(b_n[2]) + clr + 0.02, float(b_n[1]) - 0.05), (float(b_w[2]) + clr + 0.08, float(b_w[1]) - 0.56), exit_xy]
        else:
            skel = [start_xy, (c_se[0], c_se[1] + 0.12), c_sw, exit_xy]
    else:
        raise ValueError(f"Unsupported bypass_corridor side: {side}")

    xy = _fillet_polyline(skel, radius=fillet_r, arc_pts=10)
    xy, s = _resample_uniform(xy, ds=ds)

    # Secondary full-curve exclusion-box clearance verification & smooth normal push-out
    for _ in range(6):
        xy = _gaussian_smooth_pinned(xy, ds=ds, sigma_m=sigma_m)
        xy, s = _resample_uniform(xy, ds=ds)
        pushed = False
        for i in range(1, len(xy) - 1):
            if float(s[i]) < 0.22 or float(s[-1] - s[i]) < 0.22:
                continue
            px, py = float(xy[i, 0]), float(xy[i, 1])
            px = max(bounds[0] + min_safe, min(bounds[2] - min_safe, px))
            py = max(bounds[1] + min_safe, min(bounds[3] - min_safe, py))
            for bname, brect in all_boxes.items():
                req = 0.58 if bname == "rough_pit_west" else min_safe
                d, nx, ny = box_dist_and_normal(brect, px, py)
                if d < req:
                    px += (req - d + 0.015) * nx
                    py += (req - d + 0.015) * ny
                    pushed = True
            xy[i, 0], xy[i, 1] = px, py
        if not pushed:
            break
    # Final light smoothing pass after any push-out so curvature stays C1 smooth
    xy = _gaussian_smooth_pinned(xy, ds=ds, sigma_m=min(0.10, 0.5 * sigma_m))
    xy, s = _resample_uniform(xy, ds=ds)

    n = len(xy)
    psi = np.zeros(n, dtype=float)
    for i in range(n):
        i0, i1 = max(0, i - 1), min(n - 1, i + 1)
        psi[i] = math.atan2(xy[i1, 1] - xy[i0, 1], xy[i1, 0] - xy[i0, 0])
    kappa = np.zeros(n, dtype=float)
    for i in range(1, n - 1):
        ds_loc = max(1e-4, float(s[i + 1] - s[i - 1]))
        kappa[i] = wrap(float(psi[i + 1] - psi[i - 1])) / ds_loc
    kappa[0] = kappa[1]
    kappa[-1] = kappa[-2]

    # Forward-backward curvature-coupled speed profile v(s) (modeled on 26470c3)
    v_cruise = float(policy.get("transit_cruise_speed_m_s", 0.82))
    a_lat = float(policy.get("transit_lat_accel_m_s2", 1.30))
    a_acc = float(policy.get("transit_accel_m_s2", 1.80))
    a_dec = float(policy.get("transit_decel_m_s2", 1.55))
    max_wz = float(policy.get("transition_turn_speed_rad_s", 0.90))
    v_min_curve = float(policy.get("bypass_min_speed_m_s", 0.42))
    v_end_cap = float(policy.get("bypass_end_speed_m_s", 0.28))
    if st.get("id") == "seg8_rough_pit":
        v_end_cap = min(v_end_cap, 0.50)

    v_prof = np.full(n, v_cruise, dtype=float)
    yaw_mult = 1.60 if policy.get("skip_redundant_bypass_stop", False) else 1.35
    for i in range(n):
        ak = max(abs(float(kappa[i])), 1e-4)
        v_curv = math.sqrt(a_lat / ak)
        v_yaw = (yaw_mult * max_wz) / ak
        v_prof[i] = max(v_min_curve, min(v_cruise, v_curv, v_yaw))
    v_prof[0] = min(v_prof[0], max(0.58, v_cruise * 0.90) if policy.get("skip_redundant_bypass_stop", False) else 0.58)
    v_prof[-1] = min(v_prof[-1], v_end_cap)
    for i in range(1, n):
        ds_i = float(s[i] - s[i - 1])
        v_prof[i] = min(v_prof[i], math.sqrt(v_prof[i - 1] ** 2 + 2.0 * a_acc * ds_i))
    for i in range(n - 2, -1, -1):
        ds_i = float(s[i + 1] - s[i])
        v_prof[i] = min(v_prof[i], math.sqrt(v_prof[i + 1] ** 2 + 2.0 * a_dec * ds_i))

    return xy, s, psi, kappa, v_prof


def generate_merged_north_bypass_curve(
    start_xy: tuple[float, float],
    st_first: dict[str, Any],
    st_second: dict[str, Any],
    all_boxes: dict[str, list[float]],
    bounds: list[float],
    policy: dict[str, Any],
    ds: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ONE continuous north bypass corridor spanning seg2 (tire_array) + seg3 (limit_frame)."""
    b1 = st_first["exclusion_box"]
    b2 = st_second["exclusion_box"]
    cor2 = st_second["bypass_corridor"]
    ep = cor2["exit_pose"]
    merged_st = {
        "exclusion_box": [
            min(float(b1[0]), float(b2[0])),
            min(float(b1[1]), float(b2[1])),
            max(float(b1[2]), float(b2[2])),
            max(float(b1[3]), float(b2[3])),
        ],
        "bypass_corridor": {
            "side": "north",
            "clearance_m": 0.61,
            "fillet_radius_m": 0.88,
            "smooth_sigma_m": 0.20,
            "min_safe_clearance_m": 0.55,
            "exit_pose": [float(ep[0]), float(ep[1]), float(ep[2])],
        },
    }
    return generate_smooth_bypass_curve(start_xy, merged_st, all_boxes, bounds, policy, ds=ds)


def verify_static_bypass_waypoints(cfg: dict[str, Any], clearance_r: float = 0.40) -> list[str]:
    """Secondary full-curve verification of every procedural smooth bypass corridor."""
    boxes: dict[str, list[float]] = cfg.get("static_exclusion_boxes", {})
    bounds = cfg.get("bounds", [-7.0, -3.0, 7.0, 3.0])
    policy = cfg.get("odom_policy", {})
    issues: list[str] = []
    for st in cfg.get("stages", []):
        if "bypass_corridor" not in st or st.get("mode") == "traverse":
            continue
        dp = st["detect_pose"]
        xy, _, _, _, _ = generate_smooth_bypass_curve((float(dp[0]), float(dp[1])), st, boxes, bounds, policy)
        for p in xy:
            px, py = float(p[0]), float(p[1])
            if not (bounds[0] + clearance_r <= px <= bounds[2] - clearance_r and
                    bounds[1] + clearance_r <= py <= bounds[3] - clearance_r):
                issues.append(f"{st['id']} out of bounds at ({px:.2f},{py:.2f})")
                break
            for bname, brect in boxes.items():
                if box_overlaps(brect, px, py, clearance_r):
                    issues.append(f"{st['id']} overlaps {bname} (d={box_dist(brect, px, py):.3f}m) at ({px:.2f},{py:.2f})")
                    break
    return issues


@dataclass
class SegmentOutcome:
    index: int
    seg_id: str
    label: str
    obstacle_type: str
    configured_mode: str
    status: str = "PENDING"  # PENDING, ACTIVE, PASSED, BYPASSED, FAILED
    reason: str = ""
    start_time_s: float = 0.0
    end_time_s: float = 0.0
    detected: bool = False
    relocalized: bool = False
    reloc_delta_m: float = 0.0
    reloc_delta_deg: float = 0.0
    entry_err_m: float | None = None
    entry_err_deg: float | None = None
    end_raw_odom_err_m: float | None = None
    end_corr_map_err_m: float | None = None
    end_raw_yaw_err_deg: float | None = None
    end_corr_yaw_err_deg: float | None = None
    mean_speed_m_s: float = 0.0
    path_length_m: float = 0.0
    min_clearance_m: float | None = None
    max_tilt_deg: float = 0.0
    abnormal_contacts: int = 0
    abnormal_contact_geoms: dict[str, int] = field(default_factory=dict)
    fell: bool = False
    notes: list[str] = field(default_factory=list)


class FullLoopController:
    """
    Pure sensor-driven 9-segment closed-loop controller.
    STRICTLY ZERO ground truth input: consumes ONLY (SensorPacket, LegOdomState).
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        profile: str = "safe",
        high_wall_mode_override: str | None = None,
        high_wall_max_pitch_override: float | None = None,
        start_pose_override: tuple[float, float, float] | None = None,
        mission_overrides: dict[str, Any] | None = None,
    ) -> None:
        eff_cfg, merged_mission_overrides = apply_course_profile(cfg, profile=profile, extra_mission_overrides=mission_overrides)
        self.profile = str(eff_cfg.get("active_profile", "safe"))
        self.cfg = eff_cfg
        self.stages: list[dict[str, Any]] = list(eff_cfg["stages"])
        self.policy = eff_cfg.get("odom_policy", {})
        self._rolling_reloc = bool(self.policy.get("rolling_reloc_enabled", False))
        self._reloc_max_spd = float(self.policy.get("rolling_reloc_max_speed_m_s", 0.16))
        self._reloc_max_wz = float(self.policy.get("rolling_reloc_max_yaw_rate_rad_s", 0.24))
        self._skip_bypass_stop = bool(self.policy.get("skip_redundant_bypass_stop", False))
        self._merge_seg2_seg3 = bool(self.policy.get("bypass_merge_seg2_seg3", False))
        self._merged_bypass_active = False
        if start_pose_override is not None:
            self.T_map_odom = Pose2D(
                float(start_pose_override[0]),
                float(start_pose_override[1]),
                float(start_pose_override[2]),
            )
        else:
            sn = eff_cfg["start_nominal"]
            self.T_map_odom = Pose2D(float(sn[0]), float(sn[1]), math.radians(float(sn[2])))
        self.map_body = Pose2D(self.T_map_odom.x, self.T_map_odom.y, self.T_map_odom.yaw)
        self.high_wall_mode_override = high_wall_mode_override
        self.high_wall_max_pitch_override = high_wall_max_pitch_override
        self.mission_overrides: dict[str, Any] = merged_mission_overrides

        self.stage_idx = 0
        self.skill_state = ""
        self.subphase = "INIT"
        self.subphase_start_s = 0.0
        self.stage_start_s = 0.0
        self.done = False
        self.failed = False
        self.fail_reason = ""

        # Outcomes (sensor-side fields only; evaluator enriches GT error metrics externally)
        self.outcomes: list[SegmentOutcome] = [
            SegmentOutcome(
                index=i + 1,
                seg_id=st["id"],
                label=st["label"],
                obstacle_type=st["obstacle_type"],
                configured_mode=st["mode"],
            )
            for i, st in enumerate(self.stages)
        ]

        # Shared C++ detectors for stopped/low-speed observation & relocalization
        self._bridge_det = CppBridgeDetector(
            BridgeDetectorConfig.from_yaml(REPO_ROOT / "configs" / "bridge_detector.yaml")
        )
        self._rs_det = CppRampStairsDetector()
        self._ext_det = CppExtObstacleDetector()
        self._pole_det = CppPoleSlalomDetector()
        self._pit_det = CppRoughPitDetector()

        # Unified C++17 observable-DOF obstacle relocalizer (zero GT, zero AprilTag, zero VO)
        # Strictly honor course.yaml reloc_max_yaw_innov_deg without floor override.
        # Keep V2 default speed gates in safe mode; only widen when rolling_reloc_enabled is true.
        reloc_kwargs: dict[str, Any] = {
            "max_drift_pos_m": float(self.policy.get("reloc_max_pos_innov_m", 0.65)),
            "max_drift_yaw_deg": float(self.policy.get("reloc_max_yaw_innov_deg", 22.0)),
        }
        if self._rolling_reloc:
            reloc_kwargs["max_lin_speed_m_s"] = self._reloc_max_spd
            reloc_kwargs["max_ang_speed_rad_s"] = self._reloc_max_wz
        reloc_cfg = ObstacleRelocConfig(**reloc_kwargs)
        self.reloc = ArenaObstacleRelocalizer(config=reloc_cfg)
        self.reloc.reset(self.T_map_odom)

        # Active single-stage C++ MissionManager (instantiated cleanly per traverse stage)
        self._active_mgr: CppMissionManager | None = None
        self._stage_reloc_applied = False
        self._last_depth_stamp = -1.0

        # Pre-scan / sweep state for large-drift obstacle acquisition
        self._det_hits = 0
        self._wp_idx = 0
        self._settle_ticks = 0
        self._scan_phase = 0
        self._scan_base_yaw = 0.0
        self._scan_hold_start_s = 0.0
        self._arc_xy: np.ndarray | None = None
        self._arc_s: np.ndarray | None = None
        self._arc_psi: np.ndarray | None = None
        self._arc_kappa: np.ndarray | None = None
        self._arc_vprof: np.ndarray | None = None
        self._arc_idx = 0

        # High-wall attempt state
        self._hw_attempt_start_s = 0.0
        self._hw_best_x = 9.9
        self._hw_last_progress_s = 0.0
        self._hw_crossed = False
        self._hw_front_clear_m = 0.0
        self._hw_backup_start_s = 0.0
        self._hw_clamped_x = 9.9
        self._hw_prev_map_x = 9.9
        self._hw_cam_x: float | None = None

        # Event log (for debugging / report)
        self.events: list[dict[str, Any]] = []
        self._start_stage(0, 0.0)

    def close(self) -> None:
        if self._active_mgr is not None:
            self._active_mgr.close()
            self._active_mgr = None
        self._bridge_det.close()
        self._rs_det.close()
        self._ext_det.close()
        self._pole_det.close()
        self._pit_det.close()
        self.reloc.close()

    def _log_event(self, t: float, msg: str) -> None:
        self.events.append({
            "t": round(t, 3),
            "stage": self.stage_idx + 1,
            "seg_id": self.stages[self.stage_idx]["id"] if self.stage_idx < len(self.stages) else "DONE",
            "subphase": self.subphase,
            "msg": msg,
            "map_body": [round(self.map_body.x, 3), round(self.map_body.y, 3), round(math.degrees(self.map_body.yaw), 1)],
        })

    def _start_stage(self, idx: int, t: float) -> None:
        if self._active_mgr is not None:
            self._active_mgr.close()
            self._active_mgr = None
        self.skill_state = ""
        self._bridge_det.reset()
        self._rs_det.reset()
        self._ext_det.reset()
        self._pole_det.reset()
        self._pit_det.reset()
        self.reloc.clear_votes()
        self._det_hits = 0
        self._wp_idx = 0
        self._settle_ticks = 0
        self._scan_phase = 0
        self._scan_base_yaw = self.map_body.yaw
        self._scan_hold_start_s = t
        self._stage_reloc_applied = False
        self._arc_xy = None
        self._arc_s = None
        self._arc_psi = None
        self._arc_kappa = None
        self._arc_vprof = None
        self._arc_idx = 0

        if idx >= len(self.stages):
            self.stage_idx = len(self.stages)
            self.subphase = "DONE"
            self.done = True
            self._log_event(t, "All 9 segments finished! Latched DONE with zero velocity.")
            return

        self.stage_idx = idx
        st = self.stages[idx]
        oc = self.outcomes[idx]
        oc.status = "ACTIVE"
        oc.start_time_s = t
        self.stage_start_s = t
        self.subphase_start_s = t

        mode = st["mode"]
        if st["obstacle_type"] == "high_wall" and self.high_wall_mode_override is not None:
            mode = self.high_wall_mode_override
            oc.configured_mode = mode

        if mode == "traverse":
            if st["obstacle_type"] in ("stairs", "rough_pit"):
                self._scan_base_yaw = math.radians(float(st["prior_entrance"][2])) if "prior_entrance" in st else self.map_body.yaw
                self.subphase = "PRE_SCAN_RELOC"
            elif st["obstacle_type"] == "l_piles_slalom":
                self._scan_base_yaw = math.radians(float(st["staging_pose"][2]))
                self.subphase = "SLALOM_ALIGN_RELOC"
            elif st["obstacle_type"] == "high_wall":
                self._scan_base_yaw = math.radians(float(st["detect_pose"][2]))
                self.subphase = "DETECT_AND_RELOC"
            elif st["obstacle_type"] == "narrow_bridge":
                self._scan_base_yaw = math.radians(float(st["staging_pose"][2]))
                self.subphase = "PRE_SCAN_RELOC"
            elif st["obstacle_type"] == "ramp":
                self._scan_base_yaw = math.radians(float(st["staging_pose"][2]))
                self.subphase = "PRE_SCAN_RELOC"
            else:
                self._init_traverse_mgr(st)
                self.subphase = "TRAVERSE_SKILL"
        elif mode == "attempt_then_bypass":
            self.subphase = "DETECT_AND_RELOC"
        elif mode == "bypass":
            if self._skip_bypass_stop:
                # Race profile: launch smooth bypass curve immediately without redundant dead-stop!
                if (
                    self._merge_seg2_seg3
                    and st.get("id") == "seg2_tire_array"
                    and idx + 1 < len(self.stages)
                    and self.stages[idx + 1].get("id") == "seg3_limit_frame"
                    and self.stages[idx + 1].get("mode") == "bypass"
                ):
                    self._merged_bypass_active = True
                    self._init_merged_north_bypass(st, self.stages[idx + 1])
                else:
                    self._merged_bypass_active = False
                    self._init_smooth_bypass(st)
                self.subphase = "BYPASS_ROUTE"
            else:
                self._merged_bypass_active = False
                self.subphase = "GOTO_DETECT"
        else:
            raise ValueError(f"Unknown stage mode: {mode}")
        self._log_event(t, f"Entered stage {st['id']} mode={mode} profile={self.profile} -> {self.subphase}")

    def _init_traverse_mgr(self, st: dict[str, Any]) -> None:
        if self._active_mgr is not None:
            self._active_mgr.close()
        otype = ObstacleType.from_name(st["obstacle_type"])
        hint = TransitionHint(max_safe_advance_m=float(st.get("max_safe_advance_m", 2.0)))
        spec = MissionStageSpec(
            obstacle_type=otype,
            nominal_length_m=float(st.get("nominal_length_m", 1.0)),
            nominal_width_m=float(st.get("nominal_width_m", 0.8)),
            arm2_length_m=float(st.get("arm2_length_m", 0.0)),
            l_turn_deg=float(st.get("l_turn_deg", 90.0)),
            expect_descending=bool(st.get("expect_descending", False)),
            capability_enabled=True,
            timeout_s=float(st.get("timeout_s", 40.0)),
            transition_hint=hint,
        )
        self._active_mgr = CppMissionManager([spec], **self.mission_overrides)

    def get_planned_path_map(self) -> list[list[float]]:
        if self._arc_xy is not None and len(self._arc_xy) >= 2:
            step_n = max(1, len(self._arc_xy) // 80)
            pts = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in self._arc_xy[::step_n]]
            last = [round(float(self._arc_xy[-1, 0]), 4), round(float(self._arc_xy[-1, 1]), 4)]
            if pts[-1] != last:
                pts.append(last)
            return pts
        if self._active_mgr is not None:
            path = self._active_mgr.get_active_path()
            if path is not None and len(path.points) >= 2:
                step_n = max(1, len(path.points) // 60)
                out: list[list[float]] = []
                for pt in path.points[::step_n]:
                    mx, my = self.T_map_odom.to_parent(float(pt.x), float(pt.y))
                    out.append([round(mx, 4), round(my, 4)])
                return out
        return []

    def get_active_pole_slalom_output(self) -> dict[str, Any] | None:
        if self._active_mgr is None or self.stage_idx >= len(self.stages):
            return None
        if self.stages[self.stage_idx].get("obstacle_type") != "l_piles_slalom":
            return None
        try:
            return self._active_mgr.get_pole_slalom_output()
        except Exception:
            return None

    def get_exclusion_boxes_map(self) -> list[dict[str, Any]]:
        boxes: list[dict[str, Any]] = []
        raw = self.cfg.get("static_exclusion_boxes") or {}
        for name, rect in raw.items():
            if isinstance(rect, (list, tuple)) and len(rect) == 4:
                boxes.append({
                    "name": str(name),
                    "rect": [float(v) for v in rect],
                })
        return boxes

    def _commit_reloc_result(self, res: Any, t: float, label: str) -> bool:
        if res is None:
            return False
        if res.applied:
            self.T_map_odom = res.T_map_odom
            self.map_body = res.map_body
            if 0 <= self.stage_idx < len(self.outcomes):
                oc = self.outcomes[self.stage_idx]
                oc.relocalized = True
                oc.reloc_delta_m = float(res.delta_pos_m)
                oc.reloc_delta_deg = float(res.delta_yaw_deg)
            self._log_event(
                t,
                f"RELOC_ACCEPT[{label}|{res.dof_mode.label}] dpos={res.delta_pos_m:.3f}m dyaw={res.delta_yaw_deg:.1f}deg",
            )
            return True
        if res.status.name == "SKIPPED_SMALL_DELTA":
            if 0 <= self.stage_idx < len(self.outcomes):
                self.outcomes[self.stage_idx].relocalized = True
            return True
        return False

    def _sweep_yaw_target(self, base_yaw: float, elapsed_s: float) -> float:
        # Hold straight for first 0.70 s, then gentle +14 deg and -14 deg scan stops if large yaw drift hid obstacle
        if elapsed_s < 0.70:
            return base_yaw
        if elapsed_s < 1.55:
            return wrap(base_yaw + math.radians(14.0))
        if elapsed_s < 2.40:
            return wrap(base_yaw - math.radians(14.0))
        return base_yaw

    def _turn_cmd(self, target_yaw_map: float, tol_rad: float = 0.055, ost: LegOdomState | None = None) -> tuple[bool, VelocityCmd]:
        err = wrap(target_yaw_map - self.map_body.yaw)
        rate = abs(float(ost.ang_vel_body[2])) if ost is not None else 0.0
        if abs(err) <= tol_rad:
            if rate <= 0.14:
                return True, VelocityCmd()
            return False, VelocityCmd()
        max_wz = float(self.policy.get("transition_turn_speed_rad_s", 0.65))
        wz = max(-max_wz, min(max_wz, 1.75 * err))
        return False, VelocityCmd(0.0, 0.0, wz)

    def _init_smooth_bypass(self, st: dict[str, Any]) -> None:
        boxes = self.cfg.get("static_exclusion_boxes", {})
        bounds = self.cfg.get("bounds", [-7.0, -3.0, 7.0, 3.0])
        self._arc_xy, self._arc_s, self._arc_psi, self._arc_kappa, self._arc_vprof = generate_smooth_bypass_curve(
            (self.map_body.x, self.map_body.y), st, boxes, bounds, self.policy, ds=0.025
        )
        self._arc_idx = 0

    def _init_merged_north_bypass(self, st1: dict[str, Any], st2: dict[str, Any]) -> None:
        boxes = self.cfg.get("static_exclusion_boxes", {})
        bounds = self.cfg.get("bounds", [-7.0, -3.0, 7.0, 3.0])
        self._arc_xy, self._arc_s, self._arc_psi, self._arc_kappa, self._arc_vprof = generate_merged_north_bypass_curve(
            (self.map_body.x, self.map_body.y), st1, st2, boxes, bounds, self.policy, ds=0.025
        )
        self._arc_idx = 0

    def _track_smooth_bypass(self, ost: LegOdomState) -> tuple[bool, VelocityCmd]:
        assert (
            self._arc_xy is not None
            and self._arc_s is not None
            and self._arc_psi is not None
            and self._arc_kappa is not None
            and self._arc_vprof is not None
        )
        xy, s_arr, psi, kappa, v_prof = self._arc_xy, self._arc_s, self._arc_psi, self._arc_kappa, self._arc_vprof
        n = len(xy)
        rx, ry, ryaw = self.map_body.x, self.map_body.y, self.map_body.yaw
        spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))

        # Monotonic forward projection onto uniform resampled smooth curve
        hi = min(n, self._arc_idx + 40)
        dists = np.hypot(xy[self._arc_idx:hi, 0] - rx, xy[self._arc_idx:hi, 1] - ry)
        self._arc_idx += int(np.argmin(dists))
        s_now = float(s_arr[self._arc_idx])
        s_tot = float(s_arr[-1])
        s_rem = max(0.0, s_tot - s_now)
        dist_end = math.hypot(float(xy[-1, 0]) - rx, float(xy[-1, 1]) - ry)

        st_cur = self.stages[self.stage_idx]
        end_spd_lim = 0.72 if self._skip_bypass_stop else 0.18
        end_dist_tol = (0.11 if st_cur.get("id") == "seg8_rough_pit" else 0.18) if self._skip_bypass_stop else 0.11
        end_srem_tol = 0.35 if self._skip_bypass_stop else 0.25
        if dist_end <= end_dist_tol and s_rem <= end_srem_tol:
            if spd <= end_spd_lim:
                return True, VelocityCmd()
            return False, VelocityCmd()

        # Adaptive lookahead along continuous curve
        ld = max(0.30, min(0.46, 0.24 + 0.22 * spd)) if self._skip_bypass_stop else max(0.32, min(0.55, 0.28 + 0.26 * spd))
        tgt_s = min(s_tot, s_now + ld)
        la_idx = min(n - 1, max(self._arc_idx + 1, int(np.searchsorted(s_arr, tgt_s))))
        lx, ly = float(xy[la_idx, 0]), float(xy[la_idx, 1])
        bearing = wrap(math.atan2(ly - ry, lx - rx) - ryaw)
        tangent_err = wrap(float(psi[la_idx]) - ryaw)

        max_wz = float(self.policy.get("transition_turn_speed_rad_s", 0.90))
        if abs(bearing) > 1.48 and s_now < 0.25:
            wz = max(-max_wz, min(max_wz, 2.0 * bearing))
            return False, VelocityCmd(0.0, 0.0, wz)

        # Curvature-coupled speed profile lookup (precomputed forward-backward smooth profile!)
        v_cruise = float(self.policy.get("transit_cruise_speed_m_s", 0.82))
        v_p = min(float(v_prof[self._arc_idx]), float(v_prof[la_idx]))
        v_ref = max(0.24, min(v_cruise, v_p))

        # Smoothly pre-align yaw toward stage exit_yaw during final 0.55 m to eliminate in-place end stops
        st = self.stages[self.stage_idx]
        exit_yaw = math.radians(float(st.get("exit_yaw_deg", 0.0)))
        prealign_win = 0.70 if self._skip_bypass_stop else 0.55
        if s_rem < prealign_win:
            blend = max(0.0, min(1.0, (prealign_win - s_rem) / prealign_win))
            desired_heading = wrap(float(psi[la_idx]) + blend * wrap(exit_yaw - float(psi[la_idx])))
            tangent_err = wrap(desired_heading - ryaw)

        # Tangent-aligned yaw feedforward (v * kappa) + pure-pursuit + cross-track damping
        px_ref, py_ref = float(xy[self._arc_idx, 0]), float(xy[self._arc_idx, 1])
        _, cte_body = self.map_body.to_local(px_ref, py_ref)
        kappa_ff = 0.5 * (float(kappa[self._arc_idx]) + float(kappa[la_idx]))
        wz_ff = v_ref * kappa_ff
        wz = max(-max_wz, min(max_wz, 0.80 * wz_ff + 1.30 * bearing + 0.55 * tangent_err))
        # Holonomic quadruped velocity projection along curve (maintains speed even while pre-aligning yaw!)
        if self._skip_bypass_stop:
            vx = max(0.10, min(v_cruise, v_ref if abs(bearing) < 0.40 else v_ref * math.cos(bearing)))
            vy = max(-0.36, min(0.36, 0.75 * v_ref * math.sin(bearing) + 1.45 * cte_body))
        else:
            vx = max(0.10, min(v_cruise, v_ref * math.cos(bearing)))
            vy = max(-0.26, min(0.26, 0.70 * v_ref * math.sin(bearing) + 1.35 * cte_body))
        return False, VelocityCmd(vx, vy, wz)

    def _move_to_xy(self, tx: float, ty: float, ost: LegOdomState, *, tol_m: float = 0.07, speed_cap: float | None = None) -> tuple[bool, VelocityCmd]:
        dx = tx - self.map_body.x
        dy = ty - self.map_body.y
        dist = math.hypot(dx, dy)
        spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
        if dist <= tol_m:
            if spd <= 0.12:
                return True, VelocityCmd()
            return False, VelocityCmd()
        bearing = wrap(math.atan2(dy, dx) - self.map_body.yaw)
        max_wz = float(self.policy.get("transition_turn_speed_rad_s", 0.85))
        if abs(bearing) > 0.55 and dist > 0.16:
            _, cmd = self._turn_cmd(math.atan2(dy, dx), tol_rad=0.18, ost=ost)
            return False, cmd
        vmax = float(speed_cap if speed_cap is not None else self.policy.get("transit_cruise_speed_m_s", 0.78))
        v = max(0.14, min(vmax, 1.55 * dist))
        vx = max(-0.12, min(vmax, v * math.cos(bearing)))
        vy = max(-0.20, min(0.20, v * math.sin(bearing)))
        wz = max(-max_wz, min(max_wz, 1.5 * bearing))
        return False, VelocityCmd(vx, vy, wz)

    def _fine_align_pose(self, tx: float, ty: float, tyaw: float, ost: LegOdomState, *,
                         pos_tol_x: float = 0.07, pos_tol_y: float = 0.055, yaw_tol: float = 0.055) -> tuple[bool, VelocityCmd]:
        # Express target in current body frame
        ex_b, ey_b = self.map_body.to_local(tx, ty)
        eyaw = wrap(tyaw - self.map_body.yaw)
        spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
        rate = abs(float(ost.ang_vel_body[2]))
        if abs(eyaw) > max(yaw_tol, 0.08):
            _, cmd = self._turn_cmd(tyaw, tol_rad=yaw_tol, ost=ost)
            return False, cmd
        if abs(ex_b) <= pos_tol_x and abs(ey_b) <= pos_tol_y and abs(eyaw) <= yaw_tol:
            spd_lim = 0.18 if self._rolling_reloc else 0.08
            rate_lim = 0.22 if self._rolling_reloc else 0.12
            if spd <= spd_lim and rate <= rate_lim:
                return True, VelocityCmd()
            return False, VelocityCmd()
        vx = 0.0
        if abs(ex_b) > pos_tol_x * 0.5:
            if self._rolling_reloc:
                vx = math.copysign(max(0.12, min(0.38, 1.8 * abs(ex_b))), ex_b)
            else:
                vx = math.copysign(max(0.10, min(0.22, 1.3 * abs(ex_b))), ex_b)
        vy = 0.0
        if abs(ey_b) > pos_tol_y * 0.5:
            if self._rolling_reloc:
                vy = math.copysign(max(0.10, min(0.24, 1.8 * abs(ey_b))), ey_b)
            else:
                vy = math.copysign(max(0.08, min(0.16, 1.4 * abs(ey_b))), ey_b)
        wz = 0.0
        if abs(eyaw) > yaw_tol * 0.5:
            if self._rolling_reloc:
                wz = math.copysign(max(0.20, min(0.65, 2.0 * abs(eyaw))), eyaw)
            else:
                wz = math.copysign(max(0.18, min(0.40, 1.6 * abs(eyaw))), eyaw)
        return False, VelocityCmd(vx, vy, wz)

    def _finish_stage(self, status: str, t: float, reason: str = "") -> None:
        oc = self.outcomes[self.stage_idx]
        oc.status = status
        oc.reason = reason
        oc.end_time_s = t
        self._log_event(t, f"Stage {oc.seg_id} -> {status} ({reason})")
        self._start_stage(self.stage_idx + 1, t)

    def _fail_mission(self, t: float, reason: str) -> None:
        if self.stage_idx < len(self.outcomes):
            oc = self.outcomes[self.stage_idx]
            oc.status = "FAILED"
            oc.reason = reason
            oc.end_time_s = t
        self.failed = True
        self.done = True
        self.fail_reason = reason
        self.subphase = "FAILED"
        self._log_event(t, f"MISSION FAILED: {reason}")

    def step(
        self,
        pkt: SensorPacket,
        ost: LegOdomState,
        *,
        depth_override: DepthFrame | None = None,
        force_drop_vision: bool = False,
    ) -> VelocityCmd:
        if force_drop_vision and pkt.depth_frame is not None:
            pkt = replace(pkt, depth_frame=None)
        elif depth_override is not None:
            pkt = replace(pkt, depth_frame=depth_override)
        t = float(pkt.sim_time_s)
        op = odom_pose2d(ost)
        self.T_map_odom = self.reloc.T_map_odom
        self.map_body = self.T_map_odom.compose(op)

        if self.done:
            if not self.failed:
                self.subphase = "DONE"
            return VelocityCmd(0.0, 0.0, 0.0)

        # Global safety checks
        max_tilt = float(self.policy.get("max_tilt_stop_rad", 0.68))
        if quat_to_tilt(ost.quat_odom_body_wxyz) > max_tilt:
            self._fail_mission(t, "tilt_exceeded")
            return VelocityCmd()
        if not ost.initialized or ost.health == LegOdomHealth.FAULT:
            self._fail_mission(t, "odom_fault")
            return VelocityCmd()

        st = self.stages[self.stage_idx]
        oc = self.outcomes[self.stage_idx]
        if t - self.stage_start_s > float(st.get("timeout_s", 45.0)):
            self._fail_mission(t, f"stage_timeout:{st['id']}:{self.subphase}")
            return VelocityCmd()

        new_depth = (
            pkt.depth_frame is not None
            and pkt.depth_frame.sim_time_s > self._last_depth_stamp + 1e-9
        )
        if new_depth:
            self._last_depth_stamp = float(pkt.depth_frame.sim_time_s)

        mode = oc.configured_mode
        otype = st["obstacle_type"]

        # ------------------------------------------------------------------
        # CASE A: Dedicated Single-Stage Traverse Skills (general OA OFF!)
        # ------------------------------------------------------------------
        if mode == "traverse" and otype != "high_wall":
            if self.subphase == "PRE_SCAN_RELOC":
                elapsed = t - self.subphase_start_s
                pe = st.get("prior_entrance")
                prior_m = (
                    Pose2D(float(pe[0]), float(pe[1]), math.radians(float(pe[2])))
                    if pe is not None
                    else None
                )
                # Gently face nominal obstacle direction (keep straight on elevated stairs deck; +-14 deg sweep elsewhere)
                target_yaw = self._scan_base_yaw if otype in ("stairs", "rough_pit") else self._sweep_yaw_target(self._scan_base_yaw, elapsed)
                if abs(wrap(target_yaw - self.map_body.yaw)) > 0.12 and not self._stage_reloc_applied:
                    _, cmd = self._turn_cmd(target_yaw, tol_rad=0.06, ost=ost)
                    return cmd

                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                reloc_spd_cap = (0.22 if (otype == "ramp") else self._reloc_max_spd) if self._rolling_reloc else 0.16
                if new_depth and not self._stage_reloc_applied and spd < reloc_spd_cap:
                    res = None
                    if otype == "narrow_bridge":
                        bdet = self._bridge_det.detect(pkt.depth_frame, pkt.imu)
                        if bdet.verdict == EvidenceStatus.PASS:
                            oc.detected = True
                            res = self.reloc.observe_bridge(
                                bdet, ost, expected_prior=prior_m, source_name="narrow_bridge_pre_scan"
                            )
                    elif otype == "rough_pit":
                        pit = self._pit_det.detect(pkt.depth_frame, pkt.imu)
                        # Only a visible curb and two corridor sides constrain all three DOFs.
                        if (pit.verdict == EvidenceStatus.PASS and not pit.is_duplicate_frame
                                and pit.entrance_front_edge_valid and pit.corridor_dual_sided
                                and prior_m is not None):
                            oc.detected = True
                            res = self.reloc.observe_locked_feature(
                                sim_time_s=pit.sim_time_s,
                                feature_odom=op.compose(Pose2D(*pit.entrance_bg[:2], pit.axis_yaw_bg)),
                                prior_map=prior_m, odom_state=ost,
                                dof_mode=RelocDofMode.FULL_3DOF, landmark_id=20 + self.stage_idx,
                                source_name="rough_pit_pre_scan", det_confidence=pit.confidence,
                            )
                    elif otype in ("stairs", "ramp"):
                        rdet = self._rs_det.detect(pkt.depth_frame, pkt.imu)
                        if rdet.verdict == EvidenceStatus.PASS:
                            oc.detected = True
                            res = self.reloc.observe_ramp_stairs(
                                rdet, ost, expected_prior=prior_m, source_name=f"{otype}_pre_scan"
                            )
                    if self._commit_reloc_result(res, t, f"{otype}_pre_scan"):
                        self._stage_reloc_applied = True

                max_wait = 1.4 if otype == "stairs" else (1.8 if self._rolling_reloc else 2.6)
                if otype == "rough_pit":
                    # Already facing the pit on bridge exit. Let the skill align locally
                    # even if the camera clips the near curb and cannot correct the map.
                    max_wait = 0.60
                if self._stage_reloc_applied or elapsed >= max_wait:
                    skip_approach = False
                    if self._rolling_reloc and "staging_pose" in st:
                        sx, sy, syaw_deg = st["staging_pose"]
                        ex_b, ey_b = self.map_body.to_local(float(sx), float(sy))
                        eyaw_abs = abs(wrap(math.radians(float(syaw_deg)) - self.map_body.yaw))
                        if otype == "narrow_bridge" and abs(ex_b) <= 0.35 and abs(ey_b) <= 0.14 and eyaw_abs <= math.radians(10.0):
                            skip_approach = True
                    if otype == "stairs" or "staging_pose" not in st or skip_approach:
                        self._init_traverse_mgr(st)
                        self.subphase = "TRAVERSE_SKILL"
                    else:
                        self.subphase = "STAGE_APPROACH"
                    self.subphase_start_s = t
                    self._log_event(
                        t,
                        f"PRE_SCAN_RELOC done (reloc={self._stage_reloc_applied}, t={elapsed:.2f}s) -> {self.subphase}",
                    )
                return VelocityCmd(0.0, 0.0, 0.0)

            if self.subphase == "STAGE_APPROACH":
                sx, sy, syaw_deg = st["staging_pose"]
                syaw = math.radians(float(syaw_deg))
                if otype == "ramp":
                    if self._rolling_reloc and (self._stage_reloc_applied or oc.detected):
                        ok, cmd = self._fine_align_pose(sx, sy, syaw, ost, pos_tol_x=0.14, pos_tol_y=0.09, yaw_tol=0.085)
                    else:
                        ok, cmd = self._fine_align_pose(sx, sy, syaw, ost, pos_tol_x=0.07, pos_tol_y=0.055, yaw_tol=0.055)
                else:
                    ok, cmd = self._fine_align_pose(sx, sy, syaw, ost, pos_tol_x=0.10, pos_tol_y=0.07, yaw_tol=0.07)
                if ok or (t - self.subphase_start_s >= 4.5):
                    self._init_traverse_mgr(st)
                    self.subphase = "TRAVERSE_SKILL"
                    self.subphase_start_s = t
                    self._log_event(t, f"Aligned to staging ({sx:.2f},{sy:.2f},{syaw_deg:.0f}deg) -> TRAVERSE_SKILL")
                return cmd

            if self.subphase == "SLALOM_ALIGN_RELOC":
                sx, sy, syaw_deg = st["staging_pose"]
                syaw = math.radians(float(syaw_deg))
                elapsed = t - self.subphase_start_s
                target_yaw = self._sweep_yaw_target(syaw, elapsed) if not self._stage_reloc_applied else syaw
                if abs(wrap(target_yaw - self.map_body.yaw)) > 0.12 and not self._stage_reloc_applied:
                    _, cmd = self._turn_cmd(target_yaw, tol_rad=0.06, ost=ost)
                    return cmd
                # Observe static poles at low speed with rigid SE(2) Kabsch + anti-dynamic stationary check
                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                if new_depth and not self._stage_reloc_applied and spd < self._reloc_max_spd:
                    pdet = self._pole_det.detect(pkt.depth_frame, pkt.imu)
                    if pdet.verdict == EvidenceStatus.PASS and pdet.num_poles >= 2:
                        prior_poles = [tuple(map(float, p)) for p in st["prior_poles"]]
                        res = self.reloc.observe_pole_slalom(
                            pdet, ost, prior_poles=prior_poles, source_name="slalom_front_pair"
                        )
                        if self._commit_reloc_result(res, t, "slalom_front_pair"):
                            self._stage_reloc_applied = True
                            oc.detected = True
                if not self._stage_reloc_applied and (elapsed < (2.4 if self._rolling_reloc else 3.0)) and spd < self._reloc_max_spd:
                    return VelocityCmd(0.0, 0.0, 0.0)
                if self._rolling_reloc and self._stage_reloc_applied:
                    ex_b, ey_b = self.map_body.to_local(float(sx), float(sy))
                    eyaw_abs = abs(wrap(syaw - self.map_body.yaw))
                    if abs(ex_b) <= 0.24 and abs(ey_b) <= 0.11 and eyaw_abs <= math.radians(9.0):
                        self._init_traverse_mgr(st)
                        self.subphase = "TRAVERSE_SKILL"
                        self.subphase_start_s = t
                        self._log_event(t, f"Slalom rolling-aligned (reloc={self._stage_reloc_applied}) -> TRAVERSE_SKILL")
                        return VelocityCmd(0.0, 0.0, 0.0)
                ok, cmd = self._fine_align_pose(sx, sy, syaw, ost, pos_tol_x=0.09, pos_tol_y=0.06, yaw_tol=0.06)
                if ok or (t - self.subphase_start_s >= 6.5):
                    self._init_traverse_mgr(st)
                    self.subphase = "TRAVERSE_SKILL"
                    self.subphase_start_s = t
                    self._log_event(t, f"Slalom aligned (reloc={self._stage_reloc_applied}) -> TRAVERSE_SKILL")
                return cmd

            if self.subphase == "TRAVERSE_SKILL":
                assert self._active_mgr is not None
                mout = self._active_mgr.step(pkt, ost)
                self.skill_state = mout.active_skill_state.name
                if mout.active_target_locked:
                    oc.detected = True
                    # Fallback multi-frame observable-DOF relocalization during stopped/low-speed skill lock
                    # A pit lock reports the EXIT heading. Never treat this as a fresh
                    # entrance measurement or vote again from a frozen pit anchor.
                    if otype != "rough_pit" and not self._stage_reloc_applied and new_depth and "prior_entrance" in st:
                        pe = st["prior_entrance"]
                        feat_o = Pose2D(
                            float(mout.active_anchor_odom[0]),
                            float(mout.active_anchor_odom[1]),
                            float(mout.active_axis_yaw_odom),
                        )
                        prior_m = Pose2D(float(pe[0]), float(pe[1]), math.radians(float(pe[2])))
                        dof_m = (
                            RelocDofMode.FULL_3DOF
                            if otype == "narrow_bridge"
                            else RelocDofMode.LON_YAW_2DOF
                        )
                        res = self.reloc.observe_locked_feature(
                            sim_time_s=t,
                            feature_odom=feat_o,
                            prior_map=prior_m,
                            odom_state=ost,
                            dof_mode=dof_m,
                            landmark_id=20 + self.stage_idx,
                            source_name=f"{otype}_lock",
                            det_confidence=0.90,
                            fit_rms_m=0.0,
                        )
                        if self._commit_reloc_result(res, t, f"{otype}_lock"):
                            self._stage_reloc_applied = True
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    # Relocalization strictly uses live multi-frame depth observations;
                    # never fabricate synthetic votes or future timestamps on stage exit.
                    self._finish_stage("PASSED", t, "traversed")
                    return VelocityCmd(0.0, 0.0, 0.0)
                if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    self._fail_mission(t, f"{otype}_hold:{mout.hold_reason.name}")
                    return VelocityCmd(0.0, 0.0, 0.0)
                return mout.cmd

        # ------------------------------------------------------------------
        # CASE B: Configurable Bypass Stages (Detect -> Static-Box Bypass)
        # ------------------------------------------------------------------
        if mode == "bypass":
            if self.subphase == "GOTO_DETECT":
                dx, dy, dyaw_deg = st["detect_pose"]
                dyaw = math.radians(float(dyaw_deg))
                dist = math.hypot(dx - self.map_body.x, dy - self.map_body.y)
                if dist > 0.25:
                    ok, cmd = self._move_to_xy(dx, dy, ost, tol_m=0.14)
                    return cmd
                ok, cmd = self._turn_cmd(dyaw, tol_rad=0.10, ost=ost)
                if ok:
                    self.subphase = "DETECT_AND_RELOC"
                    self.subphase_start_s = t
                    self._det_hits = 0
                    self.reloc.clear_votes()
                    self._log_event(t, f"At detect pose ({dx:.2f},{dy:.2f},{dyaw_deg:.0f}deg) -> DETECT_AND_RELOC")
                return cmd

            if self.subphase == "DETECT_AND_RELOC":
                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                if new_depth and spd < 0.16:
                    if otype == "rough_pit":
                        rdet = self._pit_det.detect(pkt.depth_frame, pkt.imu)
                        if rdet.verdict == EvidenceStatus.PASS:
                            self._det_hits += 1
                            oc.detected = True
                    else:
                        ext_t = ObstacleType.from_name(otype)
                        edet = self._ext_det.detect(ext_t, pkt.depth_frame, pkt.imu)
                        if edet.verdict == EvidenceStatus.PASS:
                            self._det_hits += 1
                            oc.detected = True
                            if "reloc_prior" in st and not self._stage_reloc_applied:
                                rp = st["reloc_prior"]
                                prior_m = Pose2D(float(rp[0]), float(rp[1]), math.radians(float(rp[2])))
                                res = self.reloc.observe_ext_obstacle(
                                    edet, ost, expected_prior=prior_m, source_name=f"{otype}_detect"
                                )
                                if self._commit_reloc_result(res, t, f"{otype}_detect"):
                                    self._stage_reloc_applied = True
                need_reloc = "reloc_prior" in st
                det_ready = (self._det_hits >= 3 and (not need_reloc or self._stage_reloc_applied))
                if det_ready or (t - self.subphase_start_s >= 1.8):
                    self.subphase = "BYPASS_ROUTE"
                    self.subphase_start_s = t
                    self._init_smooth_bypass(st)
                    self._log_event(t, f"Detected={oc.detected} (hits={self._det_hits}, reloc={self._stage_reloc_applied}) -> BYPASS_ROUTE (procedural smooth curve len={float(self._arc_s[-1]):.2f}m)")
                return VelocityCmd(0.0, 0.0, 0.0)

            if self.subphase == "BYPASS_ROUTE":
                # Passive detection during glide-through bypasses (honest sensor evidence, zero stop!)
                if self._skip_bypass_stop and new_depth and not oc.detected:
                    if otype == "rough_pit":
                        rdet = self._pit_det.detect(pkt.depth_frame, pkt.imu)
                        if rdet.verdict == EvidenceStatus.PASS:
                            oc.detected = True
                    else:
                        ext_t = ObstacleType.from_name(otype)
                        edet = self._ext_det.detect(ext_t, pkt.depth_frame, pkt.imu)
                        if edet.verdict == EvidenceStatus.PASS:
                            oc.detected = True
                # Seamless seg2 -> seg3 handover mid-corridor on merged north bypass (zero braking!)
                if (
                    self._merged_bypass_active
                    and st.get("id") == "seg2_tire_array"
                    and self.map_body.x >= -0.48
                ):
                    oc.status = "BYPASSED"
                    oc.reason = str(st.get("reason", "gait_capability_gap"))
                    oc.end_time_s = t
                    self._log_event(t, f"Stage {oc.seg_id} -> BYPASSED (merged_north_corridor handover -> seg3_limit_frame)")
                    self.stage_idx += 1
                    st = self.stages[self.stage_idx]
                    oc = self.outcomes[self.stage_idx]
                    oc.status = "ACTIVE"
                    oc.start_time_s = t
                    self.stage_start_s = t
                    self.subphase_start_s = t
                    self._merged_bypass_active = False
                if self._arc_xy is not None:
                    ok, cmd = self._track_smooth_bypass(ost)
                    if ok:
                        self._arc_xy = None
                    return cmd
                exit_yaw = math.radians(float(st.get("exit_yaw_deg", 0.0)))
                if self._skip_bypass_stop and abs(wrap(exit_yaw - self.map_body.yaw)) <= math.radians(11.0):
                    self._finish_stage("BYPASSED", t, str(st.get("reason", "gait_capability_gap")))
                    return VelocityCmd()
                ok, cmd = self._turn_cmd(exit_yaw, tol_rad=0.11 if self._skip_bypass_stop else 0.09, ost=ost)
                if ok:
                    self._finish_stage("BYPASSED", t, str(st.get("reason", "gait_capability_gap")))
                return cmd

        # ------------------------------------------------------------------
        # CASE C: High Wall — Visual Detect + Reloc + 0.80 m/s High-Speed Sprint Traverse
        #         (Falls back to smooth bypass ONLY if genuinely stalled/blocked;
        #          real tilt/fall abort remains active globally!)
        # ------------------------------------------------------------------
        if otype == "high_wall" and mode in ("traverse", "attempt_then_bypass"):
            if self.subphase == "DETECT_AND_RELOC":
                dx, dy, dyaw_deg = st["detect_pose"]
                dyaw = math.radians(float(dyaw_deg))
                if math.hypot(dx - self.map_body.x, dy - self.map_body.y) > 0.25 and self._det_hits == 0:
                    _, cmd = self._move_to_xy(dx, dy, ost, tol_m=0.14)
                    return cmd
                elapsed = t - self.subphase_start_s
                target_yaw = self._sweep_yaw_target(dyaw, elapsed) if not self._stage_reloc_applied else dyaw
                if abs(wrap(target_yaw - self.map_body.yaw)) > 0.14 and not self._stage_reloc_applied:
                    _, cmd = self._turn_cmd(target_yaw, tol_rad=0.07, ost=ost)
                    return cmd
                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                if new_depth and spd < self._reloc_max_spd:
                    edet = self._ext_det.detect(ObstacleType.HIGH_WALL, pkt.depth_frame, pkt.imu)
                    if edet.verdict == EvidenceStatus.PASS:
                        self._det_hits += 1
                        oc.detected = True
                        if "reloc_prior" in st and not self._stage_reloc_applied:
                            rp = st["reloc_prior"]
                            prior_m = Pose2D(float(rp[0]), float(rp[1]), math.radians(float(rp[2])))
                            res = self.reloc.observe_ext_obstacle(
                                edet, ost, expected_prior=prior_m, source_name="high_wall_detect"
                            )
                            if self._commit_reloc_result(res, t, "high_wall_detect"):
                                self._stage_reloc_applied = True
                if (self._det_hits >= 3 and self._stage_reloc_applied) or (elapsed >= (2.0 if self._rolling_reloc else 2.6)):
                    self.subphase = "HW_ALIGN"
                    self.subphase_start_s = t
                    self._log_event(t, f"High wall detected={oc.detected} reloc={self._stage_reloc_applied} -> HW_ALIGN")
                return VelocityCmd(0.0, 0.0, 0.0)

            if self.subphase == "HW_ALIGN":
                ax, ay, ayaw_deg = st.get("sprint_align_pose", [2.20, 2.00, 180.0])
                ayaw = math.radians(float(ayaw_deg))
                if self._rolling_reloc and (self._stage_reloc_applied or oc.detected):
                    ex_b, ey_b = self.map_body.to_local(float(ax), float(ay))
                    eyaw_abs = abs(wrap(ayaw - self.map_body.yaw))
                    if abs(ex_b) <= 0.26 and abs(ey_b) <= 0.08 and eyaw_abs <= math.radians(7.0):
                        self.subphase = "HW_ATTEMPT"
                        self.subphase_start_s = t
                        self._hw_attempt_start_s = t
                        self._hw_best_x = self.map_body.x
                        self._hw_last_progress_s = t
                        self._hw_crossed = False
                        self._hw_front_clear_m = 0.0
                        self._hw_clamped_x = float(self.map_body.x)
                        self._hw_prev_map_x = float(self.map_body.x)
                        self._hw_cam_x = None
                        self._log_event(t, f"Fast-launching {st.get('attempt_speed_m_s', 0.80):.2f} m/s sprint over high_wall_00")
                        return VelocityCmd(float(st.get("attempt_speed_m_s", 0.80)), 0.0, 0.0)
                ok, cmd = self._fine_align_pose(
                    float(ax), float(ay), ayaw, ost,
                    pos_tol_x=0.10, pos_tol_y=0.035, yaw_tol=0.045,
                )
                if ok or (t - self.subphase_start_s >= 3.0):
                    self.subphase = "HW_ATTEMPT"
                    self.subphase_start_s = t
                    self._hw_attempt_start_s = t
                    self._hw_best_x = self.map_body.x
                    self._hw_last_progress_s = t
                    self._hw_crossed = False
                    self._hw_front_clear_m = 0.0
                    self._hw_clamped_x = float(self.map_body.x)
                    self._hw_prev_map_x = float(self.map_body.x)
                    self._hw_cam_x = None
                    self._log_event(t, f"Launching {st.get('attempt_speed_m_s', 0.80):.2f} m/s sprint over high_wall_00")
                return cmd

            if self.subphase == "HW_ATTEMPT":
                clear_x = float(st.get("clear_x_thresh_m", 0.72))
                attempt_speed = float(st.get("attempt_speed_m_s", 0.80))
                attempt_timeout = float(st.get("attempt_timeout_s", 6.0))
                stall_timeout = float(st.get("attempt_stall_timeout_s", 2.2))
                # Only apply low-pitch abort when explicitly requested (attempt_then_bypass legacy mode)
                max_pitch_deg = (
                    float(self.high_wall_max_pitch_override)
                    if self.high_wall_max_pitch_override is not None
                    else (float(st["attempt_max_pitch_deg"]) if "attempt_max_pitch_deg" in st and mode == "attempt_then_bypass" else 99.0)
                )

                if self.map_body.x < self._hw_best_x - 0.05:
                    self._hw_best_x = self.map_body.x
                    self._hw_last_progress_s = t

                if self._rolling_reloc:
                    # Anti-airborne leg-odom spike filter: during a 30 cm high-wall vault, airborne
                    # ticks (stance_legs == 0) can spike leg odom velocity > 2 m/s and inflate
                    # estimated forward progress by 30-45 cm while the body is still over the wall.
                    dx_step = self._hw_prev_map_x - self.map_body.x
                    self._hw_prev_map_x = self.map_body.x
                    max_step = 0.020 if ost.active_stance_legs >= 1 else 0.011
                    self._hw_clamped_x -= max(-0.020, min(max_step, dx_step))

                if new_depth and pkt.depth_frame is not None:
                    df = pkt.depth_frame
                    h_img, w_img = df.depth_m.shape
                    roi_d = df.depth_m[h_img // 3 : 2 * h_img // 3, w_img // 3 : 2 * w_img // 3]
                    roi_m = df.valid_mask[h_img // 3 : 2 * h_img // 3, w_img // 3 : 2 * w_img // 3]
                    vals = roi_d[roi_m]
                    self._hw_front_clear_m = float(np.median(vals)) if vals.size >= 50 else 0.0
                    # Pure-sensor downstream distance cross-check: when platform_04 (x=-0.50 m) is
                    # visibly locked ahead during race_60s sprint exit, confirm true camera-measured X
                    # has cleared the wall before braking into seg7.
                    if self._rolling_reloc and self.map_body.x <= clear_x + 0.35:
                        bdet = self._bridge_det.detect(df, pkt.imu)
                        if bdet.verdict == EvidenceStatus.PASS and float(bdet.entrance_bg[0]) > 0.45:
                            self._hw_cam_x = -0.50 + float(bdet.entrance_bg[0])

                tilt_deg_now = math.degrees(quat_to_tilt(ost.quat_odom_body_wxyz))
                pitch_blocked = (self.map_body.x > 1.15 and tilt_deg_now >= max_pitch_deg)

                # Pure sensor-side clearance check: past wall x_map <= clear_x + front open + level + grounded.
                # In race_60s, cross-check against downstream platform_04 camera distance (x=-0.50 + d_cam)
                # when visible so airborne odom spikes cannot brake the robot on top of high_wall_00;
                # fall back to spike-clamped progress if platform_04 is temporarily unseen.
                if self._rolling_reloc:
                    if self._hw_cam_x is not None:
                        hw_pos_clear = (self.map_body.x <= clear_x) and (self._hw_cam_x <= 0.85)
                    else:
                        hw_pos_clear = (max(self.map_body.x, self._hw_clamped_x) <= clear_x)
                else:
                    hw_pos_clear = (self.map_body.x <= clear_x)
                if (hw_pos_clear and
                        self._hw_front_clear_m >= 0.85 and
                        quat_to_tilt(ost.quat_odom_body_wxyz) <= 0.25 and
                        ost.active_stance_legs >= 2):
                    self._hw_crossed = True
                    self.subphase = "HW_POST_CROSS"
                    self.subphase_start_s = t
                    oc.notes.append(f"high_wall_sprint_crossed_at_t={t:.2f}s_v={attempt_speed:.2f}")
                    self._log_event(t, f"High wall SPRINT CROSSED (x_map={self.map_body.x:.2f}m) -> HW_POST_CROSS")
                    return VelocityCmd()

                stalled = (t - self._hw_last_progress_s >= stall_timeout)
                timed_out = (t - self._hw_attempt_start_s >= attempt_timeout)
                if pitch_blocked or stalled or timed_out:
                    cause = f"pitch_block_{tilt_deg_now:.1f}deg" if pitch_blocked else ("stall" if stalled else "timeout")
                    oc.notes.append(f"high_wall_attempt_aborted({cause} min_x={self._hw_best_x:.2f}m)")
                    self._log_event(t, f"High wall fallback triggered ({cause} at x={self.map_body.x:.2f}m) -> HW_BACKUP")
                    self.subphase = "HW_BACKUP"
                    self.subphase_start_s = t
                    self._hw_backup_start_s = t
                    return VelocityCmd()

                # Continuous high-speed sprint perpendicular to wall with tight yaw + lateral centering
                eyaw = wrap(math.pi - self.map_body.yaw)
                ey_b = -(2.00 - self.map_body.y)
                vy = max(-0.10, min(0.10, 0.75 * ey_b))
                wz = max(-0.65, min(0.65, 1.50 * eyaw))
                return VelocityCmd(attempt_speed, vy, wz)

            if self.subphase == "HW_POST_CROSS":
                # Brief brake/settle then hand directly to Narrow Bridge (which locks platform_04 & resets drift!)
                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                settle_s = float(self.policy.get("high_wall_post_settle_s", 0.30))
                settle_spd = float(self.policy.get("high_wall_post_max_speed_m_s", 0.14))
                if (spd <= settle_spd and (t - self.subphase_start_s >= settle_s)) or (t - self.subphase_start_s >= 1.2):
                    self._finish_stage("PASSED", t, "high_speed_sprint_traversed")
                return VelocityCmd()

            if self.subphase == "HW_BACKUP":
                if self.map_body.x >= 1.85 or (t - self._hw_backup_start_s >= 3.5):
                    self.subphase = "BYPASS_ROUTE"
                    self.subphase_start_s = t
                    self._init_smooth_bypass(st)
                    self._log_event(t, f"Backed off to x={self.map_body.x:.2f}m -> smooth BYPASS_ROUTE")
                    return VelocityCmd()
                eyaw = wrap(math.pi - self.map_body.yaw)
                return VelocityCmd(-0.30, 0.0, max(-0.5, min(0.5, 1.4 * eyaw)))

            if self.subphase == "BYPASS_ROUTE":
                if self._arc_xy is not None:
                    ok, cmd = self._track_smooth_bypass(ost)
                    if ok:
                        self._arc_xy = None
                    return cmd
                exit_yaw = math.radians(float(st.get("exit_yaw_deg", 180.0)))
                ok, cmd = self._turn_cmd(exit_yaw, tol_rad=0.09, ost=ost)
                if ok:
                    self._finish_stage("BYPASSED", t, "gait_capability_gap_fallback_bypass")
                return cmd

        return VelocityCmd()


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _transcode_h264(raw_path: Path, out_path: Path) -> Path:
    ffmpeg = _find_ffmpeg()
    if ffmpeg is not None:
        res = subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", str(raw_path),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_path),
            ],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and out_path.is_file():
            raw_path.unlink(missing_ok=True)
            return out_path
    if raw_path.is_file():
        raw_path.replace(out_path)
    return out_path


class MultiViewVideoRecorder:
    """
    1280x720 HD 4-panel recorder:
      Top-Left  (640x360): 2D course, map estimate and live path
      Bot-Left  (640x360): Third-Person Follow 3D Camera
      Top-Right (640x360): D435i + VisionDebugProcessor
      Bot-Right (640x360): Real-Time Telemetry HUD + 9-Segment Board
    """

    def __init__(self, out_path: Path, runner: MuJoCoSim2SimRunner, fps: float = 12.5) -> None:
        import imageio.v2 as imageio
        from tools.workbench.vision_debug import VisionDebugProcessor

        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.follow_renderer = mujoco.Renderer(runner.model, height=360, width=640)
        self.writer = imageio.get_writer(
            str(out_path), fps=fps, codec="libx264", pixelformat="yuv420p",
            output_params=["-crf", "18", "-preset", "veryfast", "-threads", "1", "-movflags", "+faststart"],
        )
        self.vision = VisionDebugProcessor()
        self.last_depth = np.full((330, 640, 3), (20, 22, 28), dtype=np.uint8)
        self.trail: list[tuple[int, int]] = []

    def update_depth(self, pkt: SensorPacket, ost: LegOdomState, ctrl: FullLoopController) -> None:
        f = pkt.depth_frame
        if f is None:
            return
        oc = ctrl.outcomes[min(ctrl.stage_idx, len(ctrl.outcomes) - 1)]
        pose = ctrl.map_body
        self.vision.process_frame(
            depth_frame=f, imu=pkt.imu, odom=ost, odom_map_pose=(pose.x, pose.y, pose.yaw),
            mode="full_course", preset_id="", fsm_state_name=ctrl.skill_state or ctrl.subphase,
            active_obstacle_type=ObstacleType.from_name(oc.obstacle_type),
            mission_target_locked=oc.detected, drop_active=False, nan_active=False,
        )
        span = max(1e-6, f.max_depth_m - f.min_depth_m)
        norm_u8 = np.clip(np.nan_to_num((f.depth_m - f.min_depth_m) / span, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        rgb[~f.valid_mask] = (42, 22, 58)
        overlay = self.vision.render_overlay(rgb, is_depth=True)
        self.last_depth = cv2.resize(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), (640, 330))

    @staticmethod
    def _stage_label(ctrl: FullLoopController, oc: SegmentOutcome) -> str:
        if oc.obstacle_type == "high_wall" and oc.configured_mode == "traverse":
            speed = float(ctrl.stages[oc.index - 1].get("attempt_speed_m_s", 0.80))
            return f"{oc.index}. High Wall ({speed:.2f} m/s sprint)"
        return oc.label

    def _course_map(self, ctrl: FullLoopController, t: float) -> np.ndarray:
        def px(x: float, y: float) -> tuple[int, int]:
            return round(320 + x * 43), round(180 - y * 43)

        img = np.full((360, 640, 3), (30, 25, 20), dtype=np.uint8)
        for x in range(-7, 8):
            cv2.line(img, px(x, 3), px(x, -3), (49, 44, 38))
        for y in range(-3, 4):
            cv2.line(img, px(-7, y), px(7, y), (49, 44, 38))
        for box in ctrl.get_exclusion_boxes_map():
            x1, y1, x2, y2 = box["rect"]
            cv2.rectangle(img, px(x1, y1), px(x2, y2), (88, 73, 53), -1)
        for st in ctrl.stages:
            for x, y in st.get("prior_poles", []):
                cv2.circle(img, px(x, y), 4, (176, 150, 93), -1, cv2.LINE_AA)
        x1, y1, x2, y2 = ctrl.cfg["goal_zone"]
        cv2.rectangle(img, px(x1, y1), px(x2, y2), (110, 210, 85), 2)
        for x, y in self.vision.get_state_dict()["map_obs_pts"]:
            cv2.circle(img, px(x, y), 1, (48, 136, 255), -1)
        pose = ctrl.map_body
        self.trail.append(px(pose.x, pose.y))
        cv2.polylines(img, [np.int32(self.trail)], False, (110, 228, 112), 2, cv2.LINE_AA)
        plan = [px(x, y) for x, y in ctrl.get_planned_path_map()]
        if plan:
            cv2.polylines(img, [np.int32(plan)], False, (245, 210, 65), 2, cv2.LINE_AA)
        tip = px(*pose.to_parent(0.46, 0.0))
        cv2.arrowedLine(img, self.trail[-1], tip, (235, 246, 252), 3, cv2.LINE_AA, tipLength=0.45)
        cv2.putText(img, f"ROBOCON 2027    /    {ctrl.profile}    /    {t:6.2f} s",
                    (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (235, 240, 248), 1, cv2.LINE_AA)
        for x, label, color in [(18, "Map estimate", (110, 228, 112)), (200, "Active path", (245, 210, 65)),
                                (390, "Depth returns", (48, 136, 255))]:
            cv2.line(img, (x, 334), (x + 24, 334), color, 3)
            cv2.putText(img, label, (x + 32, 339), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
        return img

    def write_frame(
        self,
        runner: MuJoCoSim2SimRunner,
        actual_xyz: np.ndarray,
        actual_rpy: np.ndarray,
        cmd: VelocityCmd,
        ctrl: FullLoopController,
        raw_err_m: float,
        corr_err_m: float,
        raw_yaw_deg: float,
        corr_yaw_deg: float,
        sim_time_s: float,
        spd_actual: float = 0.0,
        cur_clearance_m: float | None = None,
    ) -> None:
        top_bgr = self._course_map(ctrl, sim_time_s)

        # 2. Third-person follow camera
        cam_fol = mujoco.MjvCamera()
        cam_fol.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_fol.lookat[:] = [float(actual_xyz[0]), float(actual_xyz[1]), float(actual_xyz[2]) + 0.05]
        cam_fol.distance = 2.25
        cam_fol.elevation = -42.0
        cam_fol.azimuth = math.degrees(float(actual_rpy[2])) - 35.0
        self.follow_renderer.update_scene(runner.data, camera=cam_fol)
        fol_bgr = cv2.cvtColor(self.follow_renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.rectangle(fol_bgr, (0, 0), (640, 26), (18, 20, 26), -1)
        cv2.putText(
            fol_bgr,
            f"3RD-PERSON FOLLOW   pos=({actual_xyz[0]:+.2f},{actual_xyz[1]:+.2f},{actual_xyz[2]:+.2f})",
            (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA,
        )

        # 3. Top-right: D435i First-Person Depth
        tr = np.full((360, 640, 3), (18, 20, 26), dtype=np.uint8)
        cv2.putText(
            tr,
            "D435i   /   VISION DEBUG    +    LIVE DEPTH",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 235, 255), 1, cv2.LINE_AA,
        )
        tr[30:360, 0:640] = self.last_depth

        # 4. Bottom-right: Telemetry HUD + 9-Segment Checklist
        br = np.full((360, 640, 3), (20, 22, 28), dtype=np.uint8)
        idx = min(ctrl.stage_idx, len(ctrl.outcomes) - 1)
        cur_oc = ctrl.outcomes[idx]
        header_col = (80, 240, 120) if (ctrl.done and not ctrl.failed) else ((80, 90, 255) if ctrl.failed else (80, 215, 255))
        title = "FULL LOOP COMPLETE" if (ctrl.done and not ctrl.failed) else (f"FAILED: {ctrl.fail_reason}" if ctrl.failed else f"[{cur_oc.index}/9] {self._stage_label(ctrl, cur_oc).split('. ', 1)[-1]}")
        if ctrl.done and not ctrl.failed:
            passed = sum(oc.status == "PASSED" for oc in ctrl.outcomes)
            bypassed = sum(oc.status == "BYPASSED" for oc in ctrl.outcomes)
            title = f"DONE   {passed} passed   {bypassed} bypassed   HOLD {sim_time_s - cur_oc.end_time_s:.2f}s"
        cv2.putText(br, title[:52], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, header_col, 2, cv2.LINE_AA)
        clr_str = f"{cur_clearance_m:.2f}m" if (cur_clearance_m is not None and cur_clearance_m < 9.0) else "N/A"
        cv2.putText(
            br,
            f"State: {ctrl.skill_state or ctrl.subphase:16s} | Cmd:({cmd.vx:+.2f},{cmd.vy:+.2f},{cmd.wz:+.2f}) v={spd_actual:.2f}",
            (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 236, 244), 1, cv2.LINE_AA,
        )
        cv2.putText(
            br,
            f"Raw LegOdom: {raw_err_m*100:5.1f} cm / {raw_yaw_deg:4.1f} deg | Bypass gap: {clr_str}",
            (14, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 175, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            br,
            f"Map->Odom  : {corr_err_m*100:5.1f} cm / {corr_yaw_deg:4.1f} deg",
            (14, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 245, 165), 1, cv2.LINE_AA,
        )
        cv2.line(br, (12, 114), (628, 114), (55, 62, 76), 1)

        # 9-segment checklist
        status_colors = {
            "PASSED": (80, 235, 115),
            "BYPASSED": (235, 200, 75),
            "ACTIVE": (80, 210, 255),
            "FAILED": (75, 85, 245),
            "PENDING": (130, 138, 150),
        }
        for i, oc in enumerate(ctrl.outcomes):
            y = 136 + i * 24
            col = status_colors.get(oc.status, (180, 180, 180))
            dt_s = (oc.end_time_s - oc.start_time_s) if oc.end_time_s > oc.start_time_s else (
                max(0.0, sim_time_s - oc.start_time_s) if oc.status == "ACTIVE" else 0.0
            )
            for x, text in [(14, self._stage_label(ctrl, oc)), (413, oc.status), (545, f"{dt_s:5.2f}s")]:
                cv2.putText(br, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[0:360, 0:640] = top_bgr
        canvas[360:720, 0:640] = fol_bgr
        canvas[0:360, 640:1280] = tr
        canvas[360:720, 640:1280] = br
        self.writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    def close(self) -> Path:
        self.writer.close()
        self.vision.close()
        self.follow_renderer.close()
        return self.out_path


def run_episode(
    cfg: dict[str, Any],
    *,
    policy_path: Path,
    seed: int,
    trial: int,
    profile: str = "safe",
    d435i_noise_preset: str = "ideal",
    hold_goal_s: float = 0.0,
    video_path: Path | None = None,
    high_wall_mode: str | None = None,
    high_wall_max_pitch: float | None = None,
    max_ticks: int = 12000,
) -> dict[str, Any]:
    rng = np.random.default_rng([seed, max(trial, 0)])
    sn = cfg["start_nominal"]
    if trial < 0:
        dx = dy = dyaw_deg = 0.0
    else:
        # Perturb initial spawn on platform_08 (0.80x0.80m) WITHOUT telling controller!
        dx = float(rng.uniform(-0.08, 0.06))
        dy = float(rng.uniform(-0.06, 0.06))
        dyaw_deg = float(rng.uniform(-5.0, 5.0))
    spawn = (float(sn[0]) + dx, float(sn[1]) + dy, 0.666)
    spawn_yaw = math.radians(float(sn[2]) + dyaw_deg)

    runner = MuJoCoSim2SimRunner(
        onnx_path=policy_path,
        scene="robocon2027",
        camera_cfg=CameraConfig.from_yaml(DEFAULT_CAMERA),
        enable_camera=True,
    )
    if str(d435i_noise_preset).strip().lower() == "ideal":
        adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    else:
        ncfg = D435iNoiseConfig.from_preset(str(d435i_noise_preset), seed=seed + max(trial, 0) * 101)
        adapter = make_sensor_adapter(runner, noise_cfg=ncfg, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    ctrl = FullLoopController(
        cfg,
        profile=profile,
        high_wall_mode_override=high_wall_mode,
        high_wall_max_pitch_override=high_wall_max_pitch,
    )
    truth = TruthLogger(purpose="evaluation_only")
    recorder = MultiViewVideoRecorder(video_path, runner, fps=12.5) if video_path is not None else None

    # Track non-foot body/shank/thigh contacts against obstacles for diagnostics
    obstacle_gids: dict[int, str] = {}
    robot_nonfoot_gids: set[int] = set()
    robot_base_gids: set[int] = set()
    for gi in range(runner.model.ngeom):
        gname = runner.model.geom(gi).name or ""
        if any(tok in gname for tok in ("base_link", "thigh", "shank", "hip")) and "collision" in gname:
            robot_nonfoot_gids.add(gi)
            if "base_link" in gname:
                robot_base_gids.add(gi)
        elif gname not in ("", "ground", "arena") and not gname.startswith(("start_zone", "L_reach")) and "foot" not in gname and "collision" not in gname:
            obstacle_gids[gi] = gname

    t_wall0 = time.perf_counter()
    try:
        adapter.reset(spawn_pos=spawn, spawn_quat_wxyz=yaw_quat(spawn_yaw))
        replay = PoleContactReplay(runner, procedural=False)
        cmd = VelocityCmd()
        fell = False
        prev_stage_idx = 0
        slalom_start_tick: int | None = None
        slalom_end_tick: int | None = None

        seg_speeds: list[list[float]] = [[] for _ in cfg["stages"]]
        seg_path_len = [0.0 for _ in cfg["stages"]]
        seg_min_clr = [99.0 for _ in cfg["stages"]]
        seg_max_tilt = [0.0 for _ in cfg["stages"]]
        seg_abn_contacts = [0 for _ in cfg["stages"]]
        seg_abn_geoms: list[dict[str, int]] = [{} for _ in cfg["stages"]]
        high_wall_base_contacts = 0
        foot_ids = [gi for gi in range(runner.model.ngeom)
                    if runner.model.geom(gi).name.endswith("foot_link_collision")]
        pit_exit_feet = None
        pit_flat_delay_s = None
        corner_low_ticks = max_corner_low_ticks = 0
        corner_min_z = math.inf
        static_boxes: dict[str, list[float]] = cfg.get("static_exclusion_boxes", {})
        tick_stage_idx: list[int] = []
        tick_in_bypass: list[bool] = []
        prev_xy: tuple[float, float] | None = None
        pose_err_raw: list[float] = []
        pose_err_corr: list[float] = []
        yaw_err_raw: list[float] = []
        yaw_err_corr: list[float] = []

        # Nominal raw odom map transform (no relocalization baseline)
        T_raw_nom = Pose2D(float(sn[0]), float(sn[1]), math.radians(float(sn[2])))

        for tick in range(max_ticks):
            pkt = adapter.step(VelocityCmd() if tick < 20 else cmd)
            replay.record(runner)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))

            if tick >= 20:
                cmd = ctrl.step(pkt, ost)

            # ---- Evaluation & rendering ONLY (strictly after control!) ----
            rec = truth.record_from_runner(runner)
            fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
            actual_x, actual_y, actual_z = float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.pos_world_m[2])
            actual_yaw = float(rec.rpy_rad[2])

            op = odom_pose2d(ost)
            raw_body = T_raw_nom.compose(op)
            corr_body = ctrl.map_body
            r_err = math.hypot(raw_body.x - actual_x, raw_body.y - actual_y)
            c_err = math.hypot(corr_body.x - actual_x, corr_body.y - actual_y)
            ry_err = math.degrees(abs(wrap(raw_body.yaw - actual_yaw)))
            cy_err = math.degrees(abs(wrap(corr_body.yaw - actual_yaw)))
            pose_err_raw.append(r_err)
            pose_err_corr.append(c_err)
            yaw_err_raw.append(ry_err)
            yaw_err_corr.append(cy_err)

            cur_idx = min(ctrl.stage_idx, len(cfg["stages"]) - 1)
            spd_actual = float(np.linalg.norm(rec.lin_vel_world_m_s[:2]))
            tilt_deg = math.degrees(max(abs(rec.rpy_rad[0]), abs(rec.rpy_rad[1])))
            seg_speeds[cur_idx].append(spd_actual)
            if prev_xy is not None:
                seg_path_len[cur_idx] += math.hypot(actual_x - prev_xy[0], actual_y - prev_xy[1])
            prev_xy = (actual_x, actual_y)
            in_byp = ctrl.subphase in ("BYPASS_ROUTE", "GOTO_DETECT", "DETECT_AND_RELOC") and ctrl.outcomes[cur_idx].configured_mode == "bypass"
            tick_stage_idx.append(cur_idx)
            tick_in_bypass.append(in_byp)
            cur_clr = min((box_dist(brect, actual_x, actual_y) for brect in static_boxes.values()), default=99.0)
            if in_byp:
                seg_min_clr[cur_idx] = min(seg_min_clr[cur_idx], cur_clr)
            seg_max_tilt[cur_idx] = max(seg_max_tilt[cur_idx], tilt_deg)
            for ci in range(runner.data.ncon):
                c = runner.data.contact[ci]
                if c.geom1 in robot_nonfoot_gids and c.geom2 in obstacle_gids:
                    seg_abn_contacts[cur_idx] += 1
                    on = obstacle_gids[c.geom2]
                    seg_abn_geoms[cur_idx][on] = seg_abn_geoms[cur_idx].get(on, 0) + 1
                    if c.geom1 in robot_base_gids and on == "high_wall_00":
                        high_wall_base_contacts += 1
                elif c.geom2 in robot_nonfoot_gids and c.geom1 in obstacle_gids:
                    seg_abn_contacts[cur_idx] += 1
                    on = obstacle_gids[c.geom1]
                    seg_abn_geoms[cur_idx][on] = seg_abn_geoms[cur_idx].get(on, 0) + 1
                    if c.geom2 in robot_base_gids and on == "high_wall_00":
                        high_wall_base_contacts += 1

            # Record slalom tick window
            if cfg["stages"][cur_idx]["obstacle_type"] == "l_piles_slalom" and ctrl.subphase == "TRAVERSE_SKILL" and slalom_start_tick is None:
                slalom_start_tick = tick
            if cfg["stages"][prev_stage_idx]["obstacle_type"] == "rough_pit":
                # Same 50 Hz seam-trap criterion as audit_lpit_seam.py.
                z = min((fz for fx, fy, fz in runner.data.geom_xpos[foot_ids]
                         if in_pit_corner_seam_band(fx, fy)), default=math.inf)
                corner_min_z = min(corner_min_z, z)
                corner_low_ticks = corner_low_ticks + 1 if z < 0.085 else 0
                max_corner_low_ticks = max(max_corner_low_ticks, corner_low_ticks)
                if ctrl.stage_idx != prev_stage_idx:
                    pit_exit_feet = arena_feet(runner, "rough_pit")
            # Audit real landing during the handover, before the ramp skill takes
            # over. A swing foot may still be unloaded on the exact switch tick.
            if (pit_exit_feet is not None and pit_flat_delay_s is None
                    and cfg["stages"][cur_idx]["obstacle_type"] == "ramp"
                    and ctrl.subphase in ("PRE_SCAN_RELOC", "STAGE_APPROACH")):
                landing = pit_exit_feet["feet"] if prev_stage_idx != cur_idx else foot_snapshot(runner)
                if len(landing) == 4 and all(
                    any(c["geom"] in ("ground", "arena") and c["force_n"] > 0 for c in foot["support"])
                    for foot in landing.values()
                ):
                    pit_flat_delay_s = round(float(pkt.sim_time_s - ctrl.outcomes[cur_idx].start_time_s), 3)
            if ctrl.stage_idx != prev_stage_idx:
                finished_oc = ctrl.outcomes[prev_stage_idx]
                finished_oc.end_raw_odom_err_m = round(r_err, 4)
                finished_oc.end_corr_map_err_m = round(c_err, 4)
                finished_oc.end_raw_yaw_err_deg = round(ry_err, 2)
                finished_oc.end_corr_yaw_err_deg = round(cy_err, 2)
                finished_oc.fell = fell
                if cfg["stages"][prev_stage_idx]["obstacle_type"] == "l_piles_slalom":
                    slalom_end_tick = tick
                if ctrl.stage_idx < len(cfg["stages"]):
                    # Entry error vs nominal staging/detect pose
                    nxt = cfg["stages"][ctrl.stage_idx]
                    ep = nxt.get("staging_pose") or nxt.get("detect_pose")
                    if ep is not None:
                        ctrl.outcomes[ctrl.stage_idx].entry_err_m = round(math.hypot(actual_x - float(ep[0]), actual_y - float(ep[1])), 4)
                        ctrl.outcomes[ctrl.stage_idx].entry_err_deg = round(math.degrees(abs(wrap(actual_yaw - math.radians(float(ep[2]))))), 2)
                prev_stage_idx = ctrl.stage_idx

            if recorder is not None:
                recorder.update_depth(pkt, ost, ctrl)
            if recorder is not None and ((tick + 1) % 4 == 0 or ctrl.done or fell):
                recorder.write_frame(
                    runner, rec.pos_world_m, rec.rpy_rad, cmd, ctrl,
                    r_err, c_err, ry_err, cy_err, pkt.sim_time_s,
                    spd_actual=spd_actual, cur_clearance_m=cur_clr if in_byp else None,
                )

            if fell:
                ctrl._fail_mission(pkt.sim_time_s, "robot_fell")
                break
            if ctrl.done:
                break

        finish_sim_time_s = float(pkt.sim_time_s)
        goal_hold_ok = False
        goal_hold_max_speed = 0.0
        goal_hold_max_cmd = 0.0
        held_ticks = 0
        if hold_goal_s > 0.0 and ctrl.done and not ctrl.failed and not fell:
            goal_hold_ok = True
            hold_ticks = int(round(hold_goal_s / runner.control_dt))
            gz = cfg["goal_zone"]
            for held_ticks in range(1, hold_ticks + 1):
                pkt_h = adapter.step(VelocityCmd(0.0, 0.0, 0.0))
                replay.record(runner)
                ost_h = odom.update(ProprioPacket.from_sensor_packet(pkt_h))
                cmd_h = ctrl.step(pkt_h, ost_h)
                rec = truth.record_from_runner(runner)
                fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
                spd_h = float(np.linalg.norm(rec.lin_vel_world_m_s[:2]))
                goal_hold_max_speed = max(goal_hold_max_speed, spd_h)
                if recorder is not None:
                    recorder.update_depth(pkt_h, ost_h, ctrl)
                    if held_ticks % 4 == 0 or held_ticks == hold_ticks:
                        raw = T_raw_nom.compose(odom_pose2d(ost_h))
                        corr = ctrl.map_body
                        x, y = rec.pos_world_m[:2]
                        yaw = rec.rpy_rad[2]
                        recorder.write_frame(
                            runner, rec.pos_world_m, rec.rpy_rad, cmd_h, ctrl,
                            math.hypot(raw.x - x, raw.y - y), math.hypot(corr.x - x, corr.y - y),
                            math.degrees(abs(wrap(raw.yaw - yaw))), math.degrees(abs(wrap(corr.yaw - yaw))),
                            pkt_h.sim_time_s, spd_actual=spd_h,
                        )
                goal_hold_max_cmd = max(goal_hold_max_cmd, abs(cmd_h.vx), abs(cmd_h.vy), abs(cmd_h.wz))
                if goal_hold_max_cmd > 1e-6:
                    goal_hold_ok = False
                if fell or float(rec.pos_world_m[2]) <= 0.55:
                    goal_hold_ok = False
                    break
            if goal_hold_ok:
                hold_feet = foot_snapshot(runner)
                goal_hold_ok = all(
                    gz[0] <= fv["xy"][0] <= gz[2] and gz[1] <= fv["xy"][1] <= gz[3]
                    for fv in hold_feet.values()
                )

        # Finalize last active segment errors if needed
        if prev_stage_idx < len(ctrl.outcomes):
            last_oc = ctrl.outcomes[prev_stage_idx]
            if last_oc.end_raw_odom_err_m is None:
                last_oc.end_raw_odom_err_m = round(pose_err_raw[-1], 4)
                last_oc.end_corr_map_err_m = round(pose_err_corr[-1], 4)
                last_oc.end_raw_yaw_err_deg = round(yaw_err_raw[-1], 2)
                last_oc.end_corr_yaw_err_deg = round(yaw_err_corr[-1], 2)
                last_oc.fell = fell
            if not ctrl.done:
                ctrl._fail_mission(pkt.sim_time_s, "max_ticks_exceeded")

        for i, oc in enumerate(ctrl.outcomes):
            oc.mean_speed_m_s = round(float(np.mean(seg_speeds[i])), 3) if seg_speeds[i] else 0.0
            oc.path_length_m = round(seg_path_len[i], 3)
            oc.min_clearance_m = round(seg_min_clr[i], 3) if seg_min_clr[i] < 90.0 else None
            oc.max_tilt_deg = round(seg_max_tilt[i], 2)
            oc.abnormal_contacts = int(seg_abn_contacts[i])
            oc.abnormal_contact_geoms = seg_abn_geoms[i]

        # Exact 200 Hz full-lap collision audit:
        # 1) any robot geom vs any non-floor obstacle during bypass segments;
        # 2) base_link_collision vs high_wall_00 across the ENTIRE episode (all stages + hold),
        #    preventing missed belly contacts after a premature stage handover.
        robot_all_gids = {gi for gi in range(runner.model.ngeom) if "collision" in (runner.model.geom(gi).name or "")}
        high_wall_gids = {gi for gi, nm in obstacle_gids.items() if nm == "high_wall_00"}
        rep_byp = mujoco.MjData(runner.model)
        mujoco.mj_copyData(rep_byp, runner.model, replay._initial)
        bypass_200hz_contacts = 0
        bypass_200hz_geoms: dict[str, int] = {}
        high_wall_base_200hz_contacts = 0
        # Entrance and exit curbs are load-bearing. Audit side walls separately.
        pit_side_gids = {gi for gi, nm in obstacle_gids.items()
                         if nm in ("pit_wall_left", "pit_wall_top", "pit_wall_inner", "pit_wall_right_bot")}
        pit_side_contacts = 0
        for t_i, ctrl_arr in enumerate(replay._controls):
            rep_byp.ctrl[:] = ctrl_arr
            chk = (t_i < len(tick_in_bypass) and tick_in_bypass[t_i])
            for _ in range(runner.control_decimation):
                mujoco.mj_step(runner.model, rep_byp)
                for ci in range(rep_byp.ncon):
                    c = rep_byp.contact[ci]
                    if (
                        (c.geom1 in robot_base_gids and c.geom2 in high_wall_gids)
                        or (c.geom2 in robot_base_gids and c.geom1 in high_wall_gids)
                    ):
                        high_wall_base_200hz_contacts += 1
                    if ((c.geom1 in robot_all_gids and c.geom2 in pit_side_gids)
                            or (c.geom2 in robot_all_gids and c.geom1 in pit_side_gids)):
                        pit_side_contacts += 1
                    if chk:
                        if c.geom1 in robot_all_gids and c.geom2 in obstacle_gids:
                            bypass_200hz_contacts += 1
                            on = obstacle_gids[c.geom2]
                            bypass_200hz_geoms[on] = bypass_200hz_geoms.get(on, 0) + 1
                        elif c.geom2 in robot_all_gids and c.geom1 in obstacle_gids:
                            bypass_200hz_contacts += 1
                            on = obstacle_gids[c.geom1]
                            bypass_200hz_geoms[on] = bypass_200hz_geoms.get(on, 0) + 1
        high_wall_base_contacts = high_wall_base_200hz_contacts

        # Goal verification on platform_09 (start_zone_2)
        final_feet = foot_snapshot(runner)
        gz = cfg["goal_zone"]
        in_goal_zone = all(
            gz[0] <= fv["xy"][0] <= gz[2] and gz[1] <= fv["xy"][1] <= gz[3]
            for fv in final_feet.values()
        ) and float(rec.pos_world_m[2]) > 0.55

        goal_supported_feet = sum(
            any(c["geom"] == "platform_09" and c["force_n"] > 0.0 for c in foot["support"])
            for foot in final_feet.values()
        )
        if hold_goal_s > 0.0:
            goal_hold_ok &= goal_supported_feet == 4

        # Slalom contact & passage scoring
        slalom_score = None
        if slalom_start_tick is not None:
            slalom_score = replay.score(runner, slalom_start_tick, slalom_end_tick)

        traversed_pass = [oc.seg_id for oc in ctrl.outcomes if oc.status == "PASSED"]
        bypassed_list = [oc.seg_id for oc in ctrl.outcomes if oc.status == "BYPASSED"]
        failed_list = [oc.seg_id for oc in ctrl.outcomes if oc.status == "FAILED"]
        loop_completed = bool(ctrl.done and not ctrl.failed and not fell and in_goal_zone)
        if hold_goal_s <= 0.0:
            goal_hold_ok = loop_completed
        projection_clear = bool(slalom_score is not None and slalom_score.get("projection_clear", False))
        min_proj_gap_mm = (
            round(min(v["gap_m_capped_at_100mm"] for v in slalom_score["disk"]) * 1000.0, 3)
            if slalom_score is not None and slalom_score.get("disk")
            else None
        )
        max_acb_m = (
            max(slalom_score["passages"]["closest_acb_m"])
            if slalom_score is not None and slalom_score.get("passages")
            else None
        )
        max_acb_mm = round(max_acb_m * 1000.0, 2) if max_acb_m is not None else None
        acb_within_115mm = bool(max_acb_m is not None and max_acb_m <= 0.115)
        slalom_clean = bool(
            slalom_score is not None
            and slalom_score["contact_steps"] == 0
            and sum(slalom_score.get("mesh_above_post_centre_steps", [])) == 0
            and projection_clear
            and slalom_score["passages"]["ordered"]
            and slalom_score["passages"]["alternating"]
            and slalom_score["passages"]["legacy_350mm"]
            and (acb_within_115mm if ctrl.profile == "race_60s" else True)
        )

        saved_video = str(recorder.close()) if recorder is not None else None
        result = {
            "trial": trial,
            "seed": seed,
            "profile": ctrl.profile,
            "d435i_noise_preset": str(d435i_noise_preset),
            "spawn": [round(spawn[0], 4), round(spawn[1], 4), round(spawn[2], 4), round(math.degrees(spawn_yaw), 2)],
            "high_wall_mode": high_wall_mode or cfg["stages"][5]["mode"],
            "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            "loop_completed": loop_completed,
            "fell": fell,
            "in_goal_zone": in_goal_zone,
            "pit_exit_feet": pit_exit_feet,
            "pit_flat_delay_s": pit_flat_delay_s,
            "pit_trapped": max_corner_low_ticks >= 4,
            "pit_corner_min_z_m": float(corner_min_z) if math.isfinite(corner_min_z) else None,
            "pit_side_200hz_contacts": pit_side_contacts,
            "goal_hold_s": round(held_ticks * runner.control_dt, 2),
            "goal_hold_max_cmd": goal_hold_max_cmd,
            "goal_supported_feet": goal_supported_feet,
            "goal_hold_ok": bool(goal_hold_ok),
            "goal_hold_max_speed_m_s": round(float(goal_hold_max_speed), 4),
            "final_pos_world": np.round(rec.pos_world_m, 4).tolist(),
            "fail_reason": ctrl.fail_reason,
            "sim_time_s": round(float(finish_sim_time_s), 2),
            "wall_time_s": round(time.perf_counter() - t_wall0, 2),
            "traversed_passed_count": len(traversed_pass),
            "traversed_passed": traversed_pass,
            "bypassed_count": len(bypassed_list),
            "bypassed": bypassed_list,
            "failed_segments": failed_list,
            "slalom_clean": slalom_clean,
            "projection_clear": projection_clear,
            "min_proj_gap_mm": min_proj_gap_mm,
            "acb_within_115mm": acb_within_115mm,
            "max_acb_mm": max_acb_mm,
            "slalom_score": slalom_score,
            "bypass_200hz_contacts": bypass_200hz_contacts,
            "bypass_200hz_geoms": bypass_200hz_geoms,
            "high_wall_base_contacts": high_wall_base_contacts,
            "total_bypass_path_m": round(sum(oc.path_length_m for oc in ctrl.outcomes if oc.status == "BYPASSED"), 3),
            "min_bypass_clearance_m": round(min((oc.min_clearance_m for oc in ctrl.outcomes if oc.min_clearance_m is not None), default=99.0), 3),
            "pose_err_p95_raw_m": round(float(np.percentile(pose_err_raw, 95)), 4),
            "pose_err_p95_corr_m": round(float(np.percentile(pose_err_corr, 95)), 4),
            "yaw_err_p95_raw_deg": round(float(np.percentile(yaw_err_raw, 95)), 2),
            "yaw_err_p95_corr_deg": round(float(np.percentile(yaw_err_corr, 95)), 2),
            "segments": [oc.__dict__ for oc in ctrl.outcomes],
            "events": ctrl.events,
            "video": saved_video,
        }
        return result
    finally:
        if recorder is not None and not recorder.writer.closed:
            recorder.close()
        ctrl.close()
        odom.close()
        adapter.close()
        runner.close()


def run_high_wall_standalone(policy_path: Path, out_video: Path | None, trials: int = 10, seed: int = 202709) -> dict[str, Any]:
    """Standalone empirical experiment: attempt direct high_wall_00 crossing WITHOUT bypassing."""
    runner = MuJoCoSim2SimRunner(
        onnx_path=policy_path,
        scene="robocon2027",
        camera_cfg=CameraConfig.from_yaml(DEFAULT_CAMERA),
        enable_camera=True,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    wall_gid = next(i for i in range(runner.model.ngeom) if runner.model.geom(i).name == "high_wall_00")
    rng = np.random.default_rng(seed)
    trial_logs = []
    # Also record 1 representative failure / hang-up video if requested
    recorded_fail = False
    try:
        for tid in range(trials):
            dx = float(rng.uniform(-0.10, 0.10)) if tid > 0 else 0.0
            dy = float(rng.uniform(-0.12, 0.12)) if tid > 0 else 0.0
            dyaw = math.radians(float(rng.uniform(-8.0, 8.0))) if tid > 0 else 0.0
            adapter.reset(spawn_pos=(2.20 + dx, 2.00 + dy, 0.306), spawn_quat_wxyz=yaw_quat(math.pi + dyaw))
            odom = CppLegOdomEstimator()
            truth = TruthLogger(purpose="evaluation_only")
            edet = CppExtObstacleDetector()
            fell = False
            detected = False
            base_contacts = 0
            leg_contacts = 0
            min_x = 9.9
            max_z = 0.0
            max_tilt_deg = 0.0
            for k in range(320):
                if k < 20:
                    cmd = VelocityCmd()
                else:
                    q = ost.quat_odom_body_wxyz
                    oyaw = quat_to_yaw(q)
                    wz = max(-0.5, min(0.5, -1.2 * oyaw))
                    cmd = VelocityCmd(0.45, 0.0, wz)
                pkt = adapter.step(cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                if k >= 20 and not detected and pkt.depth_frame is not None:
                    d = edet.detect(ObstacleType.HIGH_WALL, pkt.depth_frame, pkt.imu)
                    if d.verdict == EvidenceStatus.PASS:
                        detected = True
                rec = truth.record_from_runner(runner)
                fell |= bool(is_robot_fallen(rec.pos_world_m, rec.rpy_rad))
                min_x = min(min_x, float(rec.pos_world_m[0]))
                max_z = max(max_z, float(rec.pos_world_m[2]))
                max_tilt_deg = max(max_tilt_deg, math.degrees(max(abs(rec.rpy_rad[0]), abs(rec.rpy_rad[1]))))
                for ci in range(runner.data.ncon):
                    c = runner.data.contact[ci]
                    if c.geom1 == wall_gid or c.geom2 == wall_gid:
                        other = c.geom2 if c.geom1 == wall_gid else c.geom1
                        oname = runner.model.geom(other).name or ""
                        if "base_link" in oname:
                            base_contacts += 1
                        elif "thigh" in oname or "shank" in oname:
                            leg_contacts += 1
                if fell or rec.pos_world_m[0] < 0.70:
                    break
            crossed = bool((not fell) and (rec.pos_world_m[0] < 0.85) and (abs(rec.pos_world_m[1] - 2.0) < 0.40))
            clean_cross = bool(crossed and (base_contacts == 0))
            trial_logs.append({
                "trial": tid,
                "spawn": [round(2.20 + dx, 3), round(2.00 + dy, 3), round(math.degrees(dyaw), 1)],
                "detected": detected,
                "crossed": crossed,
                "clean_cross_no_base_scrape": clean_cross,
                "fell": fell,
                "base_contacts": base_contacts,
                "thigh_shank_contacts": leg_contacts,
                "min_x": round(min_x, 3),
                "end_xyz": np.round(rec.pos_world_m, 3).tolist(),
                "max_z": round(max_z, 3),
                "max_tilt_deg": round(max_tilt_deg, 1),
                "ticks": k + 1,
            })
            odom.close()
            edet.close()

        # Record a dedicated empirical clip of a representative stalled/failed high-wall trial (or tid=0 if all passed)
        if out_video is not None:
            pick = next((t for t in trial_logs if not t["crossed"]), trial_logs[0])
            sp = pick["spawn"]
            adapter.reset(spawn_pos=(sp[0], sp[1], 0.306), spawn_quat_wxyz=yaw_quat(math.pi + math.radians(sp[2])))
            odom = CppLegOdomEstimator()
            truth = TruthLogger(purpose="evaluation_only")
            out_video.parent.mkdir(parents=True, exist_ok=True)
            raw_v = out_video.with_name(out_video.stem + "_raw.mp4")
            ren_fol = mujoco.Renderer(runner.model, height=480, width=640)
            ren_side = mujoco.Renderer(runner.model, height=480, width=640)
            wr = cv2.VideoWriter(str(raw_v), cv2.VideoWriter_fourcc(*"mp4v"), 16.67, (1280, 480))
            for k in range(320):
                if k < 20:
                    cmd = VelocityCmd()
                else:
                    oyaw = quat_to_yaw(ost.quat_odom_body_wxyz)
                    cmd = VelocityCmd(0.45, 0.0, max(-0.5, min(0.5, -1.2 * oyaw)))
                pkt = adapter.step(cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                rec = truth.record_from_runner(runner)
                if k % 3 == 0:
                    c1 = mujoco.MjvCamera()
                    c1.type = mujoco.mjtCamera.mjCAMERA_FREE
                    c1.lookat[:] = [1.35, 2.00, 0.25]
                    c1.distance = 2.4
                    c1.elevation = -22.0
                    c1.azimuth = -90.0
                    ren_side.update_scene(runner.data, camera=c1)
                    b1 = cv2.cvtColor(ren_side.render(), cv2.COLOR_RGB2BGR)

                    c2 = mujoco.MjvCamera()
                    c2.type = mujoco.mjtCamera.mjCAMERA_FREE
                    c2.lookat[:] = [float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), 0.25]
                    c2.distance = 2.2
                    c2.elevation = -32.0
                    c2.azimuth = -35.0
                    ren_fol.update_scene(runner.data, camera=c2)
                    b2 = cv2.cvtColor(ren_fol.render(), cv2.COLOR_RGB2BGR)

                    frame = np.concatenate([b1, b2], axis=1)
                    cv2.rectangle(frame, (0, 0), (1280, 42), (18, 20, 26), -1)
                    tag = "CROSSED (SCRAPED)" if pick["crossed"] else "BLOCKED / DEFLECTED (gait_capability_gap)"
                    cv2.putText(
                        frame,
                        f"HIGH WALL 30cm DIRECT ATTEMPT (NO BYPASS) | t={pkt.sim_time_s:.2f}s | pos=({rec.pos_world_m[0]:.2f},{rec.pos_world_m[1]:.2f},{rec.pos_world_m[2]:.2f}) | {tag}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (80, 195, 255), 2, cv2.LINE_AA,
                    )
                    wr.write(frame)
            wr.release()
            ren_fol.close()
            ren_side.close()
            odom.close()
            _transcode_h264(raw_v, out_video)
    finally:
        adapter.close()
        runner.close()

    return {
        "trials": len(trial_logs),
        "crossed": sum(1 for r in trial_logs if r["crossed"]),
        "clean_no_base_scrape": sum(1 for r in trial_logs if r["clean_cross_no_base_scrape"]),
        "falls": sum(1 for r in trial_logs if r["fell"]),
        "base_scrape_trials": sum(1 for r in trial_logs if r["base_contacts"] > 0),
        "video": str(out_video) if out_video is not None else None,
        "trial_logs": trial_logs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ROBOCON 2027 9-segment full-loop integration demo")
    parser.add_argument("--course", type=Path, default=DEFAULT_COURSE_YAML)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=list(VALID_FULL_LOOP_PROFILES), default="safe")
    parser.add_argument("--d435i-noise", choices=["ideal", "d435i_nominal", "d435i_harsh"], default="ideal")
    parser.add_argument("--hold-goal-s", type=float, default=10.0, help="Extra zero-vel standstill verification seconds after DONE")
    parser.add_argument("--seed", type=int, default=202729)
    parser.add_argument("--start", type=int, default=-1, help="-1 for nominal run; >=0 for perturbed trials")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--video", type=Path, default=None, help="Output MP4 path for trial 0 / nominal")
    parser.add_argument("--high-wall-mode", choices=["traverse", "attempt_then_bypass", "bypass"], default=None)
    parser.add_argument("--high-wall-max-pitch", type=float, default=None)
    parser.add_argument("--high-wall-standalone", action="store_true")
    parser.add_argument("--high-wall-video", type=Path, default=None)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    cfg = yaml.safe_load(args.course.read_text(encoding="utf-8"))
    static_issues = verify_static_bypass_waypoints(cfg)
    if static_issues:
        print("[WARN] Static bypass verification issues:", static_issues, flush=True)
    else:
        print("[OK] All static bypass waypoint segments verified collision-free against exclusion boxes.", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.high_wall_standalone:
        hw = run_high_wall_standalone(args.policy, args.high_wall_video, trials=10, seed=args.seed)
        (args.out_dir / "high_wall_standalone.json").write_text(json.dumps(hw, indent=2, ensure_ascii=False))
        print(
            f"[HIGH_WALL STANDALONE] crossed={hw['crossed']}/{hw['trials']} "
            f"clean={hw['clean_no_base_scrape']}/{hw['trials']} falls={hw['falls']} "
            f"base_scrape={hw['base_scrape_trials']}/{hw['trials']}",
            flush=True,
        )
        return 0

    results = []
    for i in range(args.count):
        trial = args.start + i
        vpath = args.video if (i == 0 and args.video is not None) else None
        res = run_episode(
            cfg,
            policy_path=args.policy,
            seed=args.seed,
            trial=trial,
            profile=args.profile,
            d435i_noise_preset=args.d435i_noise,
            hold_goal_s=args.hold_goal_s,
            video_path=vpath,
            high_wall_mode=args.high_wall_mode,
            high_wall_max_pitch=args.high_wall_max_pitch,
        )
        out_json = args.out_dir / f"full_loop_seed{args.seed}_t{trial}.json"
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        results.append(res)
        seg_summary = " ".join(f"{s['index']}:{s['status'][0]}" for s in res["segments"])
        print(
            f"trial={trial:2d} completed={res['loop_completed']} fell={res['fell']} goal={res['in_goal_zone']} "
            f"passed={res['traversed_passed_count']} bypassed={res['bypassed_count']} "
            f"pit_trapped={res['pit_trapped']} hold_ok={res['goal_hold_ok']} max_cmd={res['goal_hold_max_cmd']} "
            f"slalom_clean={res['slalom_clean']} byp200Hz={res['bypass_200hz_contacts']} "
            f"bypLen={res['total_bypass_path_m']:.2f}m minClr={res['min_bypass_clearance_m']:.2f}m "
            f"t={res['sim_time_s']:.1f}s "
            f"errP95(raw={res['pose_err_p95_raw_m']*100:.1f}cm -> corr={res['pose_err_p95_corr_m']*100:.1f}cm) "
            f"[{seg_summary}] fail={res['fail_reason'] or 'NONE'}",
            flush=True,
        )
    summary = {
        "trials": len(results),
        "completed": sum(1 for r in results if r["loop_completed"]),
        "falls": sum(1 for r in results if r["fell"]),
        "slalom_clean": sum(1 for r in results if r["slalom_clean"]),
        "results": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
