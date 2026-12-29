#!/usr/bin/env python3
"""
ROBOCON 2027 全场地 9 段临时闭环串联运行器与多视角高清录像脚本（阶段 7 隔离集成）。

严格遵循阶段 7 拍板红线：
1. 全程无 TP、无 AprilTag、无帧间 VO、无外墙定位依赖；
2. 控制器严格零真值隔离（仅消费 SensorPacket + 50 Hz C++ LegOdomState）；
3. 单关闯关（下台阶 / L 绕桩 / 独木桥 / 20° 上斜坡）内彻底关闭通用避障，由 C++17 专用技能 FSM 全权控制；
4. 跨关转场与可配置 Bypass 仅绕行 YAML 中声明的先验静态禁入盒；
5. 绕行段严格标注 BYPASSED 并记录原因（gait_capability_gap），绝不混入实际越障通关数。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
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
    BridgeFsmState,
    CppExtObstacleDetector,
    CppLegOdomEstimator,
    CppMissionManager,
    CppPoleSlalomDetector,
    CppRoughPitDetector,
    EvidenceStatus,
    LegOdomHealth,
    LegOdomState,
    MissionStageSpec,
    MissionState,
    ObstacleType,
    ProprioPacket,
    SensorPacket,
    TransitionHint,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.eval.mission_metrics import PoleContactReplay, foot_check, foot_snapshot
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig


DEFAULT_COURSE_YAML = REPO_ROOT / "configs" / "course_full_loop_temp.yaml"
DEFAULT_POLICY = REPO_ROOT / "inputs" / "policy.onnx"
DEFAULT_CAMERA = REPO_ROOT / "configs" / "camera_d435i.yaml"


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


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float

    def to_parent(self, lx: float, ly: float) -> tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (self.x + c * lx - s * ly, self.y + s * lx + c * ly)

    def to_local(self, px: float, py: float) -> tuple[float, float]:
        dx, dy = px - self.x, py - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (c * dx + s * dy, -s * dx + c * dy)

    def compose(self, child: "Pose2D") -> "Pose2D":
        px, py = self.to_parent(child.x, child.y)
        return Pose2D(px, py, wrap(self.yaw + child.yaw))


def odom_pose2d(ost: LegOdomState) -> Pose2D:
    return Pose2D(float(ost.pos_odom[0]), float(ost.pos_odom[1]), quat_to_yaw(ost.quat_odom_body_wxyz))


def box_overlaps(box: list[float], x: float, y: float, r: float) -> bool:
    xmin, ymin, xmax, ymax = box
    cx = max(xmin, min(xmax, x))
    cy = max(ymin, min(ymax, y))
    return math.hypot(x - cx, y - cy) <= r


def verify_static_bypass_waypoints(cfg: dict[str, Any], clearance_r: float = 0.28) -> list[str]:
    """Verify every declared bypass waypoint segment against static exclusion boxes."""
    boxes: dict[str, list[float]] = cfg.get("static_exclusion_boxes", {})
    bounds = cfg.get("bounds", [-7.0, -3.0, 7.0, 3.0])
    issues: list[str] = []
    for st in cfg.get("stages", []):
        wps = st.get("bypass_waypoints")
        if not wps:
            continue
        # Only check against static obstacles other than current stage's start/exit clearance
        for i in range(len(wps) - 1):
            x0, y0 = float(wps[i][0]), float(wps[i][1])
            x1, y1 = float(wps[i + 1][0]), float(wps[i + 1][1])
            length = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, int(math.ceil(length / 0.04)))
            for k in range(steps + 1):
                f = k / steps
                px = x0 + f * (x1 - x0)
                py = y0 + f * (y1 - y0)
                if not (bounds[0] + clearance_r <= px <= bounds[2] - clearance_r and
                        bounds[1] + clearance_r <= py <= bounds[3] - clearance_r):
                    issues.append(f"{st['id']} seg{i} out of bounds at ({px:.2f},{py:.2f})")
                    break
                for bname, brect in boxes.items():
                    if box_overlaps(brect, px, py, clearance_r):
                        issues.append(f"{st['id']} seg{i} overlaps {bname} at ({px:.2f},{py:.2f})")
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
        high_wall_mode_override: str | None = None,
        high_wall_max_pitch_override: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.stages: list[dict[str, Any]] = list(cfg["stages"])
        self.policy = cfg.get("odom_policy", {})
        sn = cfg["start_nominal"]
        self.T_map_odom = Pose2D(float(sn[0]), float(sn[1]), math.radians(float(sn[2])))
        self.map_body = Pose2D(self.T_map_odom.x, self.T_map_odom.y, self.T_map_odom.yaw)
        self.high_wall_mode_override = high_wall_mode_override
        self.high_wall_max_pitch_override = high_wall_max_pitch_override

        self.stage_idx = 0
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
        self._ext_det = CppExtObstacleDetector()
        self._pole_det = CppPoleSlalomDetector()
        self._pit_det = CppRoughPitDetector()

        # Active single-stage C++ MissionManager (instantiated cleanly per traverse stage)
        self._active_mgr: CppMissionManager | None = None
        self._stage_reloc_applied = False
        self._last_depth_stamp = -1.0

        # Voting buffers for stopped/low-speed geometric relocalization
        self._votes: list[Pose2D] = []
        self._det_hits = 0
        self._wp_idx = 0
        self._settle_ticks = 0
        self._scan_phase = 0

        # High-wall attempt state
        self._hw_attempt_start_s = 0.0
        self._hw_best_x = 9.9
        self._hw_last_progress_s = 0.0
        self._hw_crossed = False
        self._hw_front_clear_m = 0.0
        self._hw_backup_start_s = 0.0

        # Event log (for debugging / report)
        self.events: list[dict[str, Any]] = []
        self._start_stage(0, 0.0)

    def close(self) -> None:
        if self._active_mgr is not None:
            self._active_mgr.close()
            self._active_mgr = None
        self._ext_det.close()
        self._pole_det.close()
        self._pit_det.close()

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
        self._ext_det.reset()
        self._pole_det.reset()
        self._pit_det.reset()
        self._votes.clear()
        self._det_hits = 0
        self._wp_idx = 0
        self._settle_ticks = 0
        self._scan_phase = 0
        self._stage_reloc_applied = False

        if idx >= len(self.stages):
            self.stage_idx = len(self.stages)
            self.subphase = "COMPLETE"
            self.done = True
            self._log_event(t, "All 9 segments finished!")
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
            if st["obstacle_type"] == "stairs":
                self._init_traverse_mgr(st)
                self.subphase = "TRAVERSE_SKILL"
            elif st["obstacle_type"] == "l_piles_slalom":
                self.subphase = "SLALOM_ALIGN_RELOC"
            elif st["obstacle_type"] == "narrow_bridge":
                self.subphase = "STAGE_APPROACH"
            elif st["obstacle_type"] == "ramp":
                self.subphase = "STAGE_APPROACH"
            else:
                self._init_traverse_mgr(st)
                self.subphase = "TRAVERSE_SKILL"
        elif mode == "attempt_then_bypass":
            self.subphase = "DETECT_AND_RELOC"
        elif mode == "bypass":
            self.subphase = "GOTO_DETECT"
        else:
            raise ValueError(f"Unknown stage mode: {mode}")
        self._log_event(t, f"Entered stage {st['id']} mode={mode} -> {self.subphase}")

    def _init_traverse_mgr(self, st: dict[str, Any]) -> None:
        if self._active_mgr is not None:
            self._active_mgr.close()
        otype = ObstacleType.from_name(st["obstacle_type"])
        hint = TransitionHint(max_safe_advance_m=float(st.get("max_safe_advance_m", 2.0)))
        spec = MissionStageSpec(
            obstacle_type=otype,
            nominal_length_m=float(st.get("nominal_length_m", 1.0)),
            nominal_width_m=float(st.get("nominal_width_m", 0.8)),
            l_turn_deg=float(st.get("l_turn_deg", 90.0)),
            expect_descending=bool(st.get("expect_descending", False)),
            capability_enabled=True,
            timeout_s=float(st.get("timeout_s", 40.0)),
            transition_hint=hint,
        )
        self._active_mgr = CppMissionManager([spec])

    def _try_apply_reloc(self, proposal: Pose2D, op: Pose2D, t: float, label: str, max_pos: float | None = None, max_yaw_deg: float | None = None) -> bool:
        max_p = float(max_pos if max_pos is not None else self.policy.get("reloc_max_pos_innov_m", 0.45))
        max_y = math.radians(float(max_yaw_deg if max_yaw_deg is not None else self.policy.get("reloc_max_yaw_innov_deg", 18.0)))
        before = self.T_map_odom.compose(op)
        after = proposal.compose(op)
        dpos = math.hypot(after.x - before.x, after.y - before.y)
        dyaw = abs(wrap(after.yaw - before.yaw))
        if dpos > max_p or dyaw > max_y:
            self._log_event(t, f"RELOC_REJECT[{label}] dpos={dpos:.3f}m dyaw={math.degrees(dyaw):.1f}deg")
            return False
        self.T_map_odom = proposal
        self.map_body = after
        oc = self.outcomes[self.stage_idx]
        oc.relocalized = True
        oc.reloc_delta_m = dpos
        oc.reloc_delta_deg = math.degrees(dyaw)
        self._log_event(t, f"RELOC_ACCEPT[{label}] dpos={dpos:.3f}m dyaw={math.degrees(dyaw):.1f}deg")
        return True

    def _proposal_from_feature_odom(self, feat_o: Pose2D, prior_m: Pose2D) -> Pose2D:
        new_tyaw = wrap(prior_m.yaw - feat_o.yaw)
        c, s = math.cos(new_tyaw), math.sin(new_tyaw)
        new_tx = prior_m.x - (c * feat_o.x - s * feat_o.y)
        new_ty = prior_m.y - (s * feat_o.x + c * feat_o.y)
        return Pose2D(new_tx, new_ty, new_tyaw)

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

    def _move_to_xy(self, tx: float, ty: float, ost: LegOdomState, *, tol_m: float = 0.07, speed_cap: float | None = None) -> tuple[bool, VelocityCmd]:
        dx = tx - self.map_body.x
        dy = ty - self.map_body.y
        dist = math.hypot(dx, dy)
        spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
        if dist <= tol_m:
            if spd <= 0.11:
                return True, VelocityCmd()
            return False, VelocityCmd()
        bearing = wrap(math.atan2(dy, dx) - self.map_body.yaw)
        if abs(bearing) > 0.34 and dist > 0.14:
            _, cmd = self._turn_cmd(math.atan2(dy, dx), tol_rad=0.14, ost=ost)
            return False, cmd
        vmax = float(speed_cap if speed_cap is not None else self.policy.get("transit_cruise_speed_m_s", 0.44))
        v = max(0.10, min(vmax, 1.35 * dist))
        vx = max(-0.12, min(vmax, v * math.cos(bearing)))
        vy = max(-0.20, min(0.20, v * math.sin(bearing)))
        wz = max(-0.38, min(0.38, 1.2 * bearing))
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
            if spd <= 0.08 and rate <= 0.12:
                return True, VelocityCmd()
            return False, VelocityCmd()
        vx = 0.0
        if abs(ex_b) > pos_tol_x * 0.5:
            vx = math.copysign(max(0.10, min(0.22, 1.3 * abs(ex_b))), ex_b)
        vy = 0.0
        if abs(ey_b) > pos_tol_y * 0.5:
            vy = math.copysign(max(0.08, min(0.16, 1.4 * abs(ey_b))), ey_b)
        wz = 0.0
        if abs(eyaw) > yaw_tol * 0.5:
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

    def _observe_feature_vote(self, prop: Pose2D, op: Pose2D, req_votes: int = 3) -> Pose2D | None:
        if self._votes:
            prev = self._votes[-1]
            b0 = prev.compose(op)
            b1 = prop.compose(op)
            if math.hypot(b1.x - b0.x, b1.y - b0.y) > 0.08 or abs(wrap(b1.yaw - b0.yaw)) > 0.06:
                self._votes.clear()
        self._votes.append(prop)
        if len(self._votes) >= req_votes:
            # Average consistent proposals
            xs = [p.x for p in self._votes]
            ys = [p.y for p in self._votes]
            cs = sum(math.cos(p.yaw) for p in self._votes)
            ss = sum(math.sin(p.yaw) for p in self._votes)
            return Pose2D(float(np.mean(xs)), float(np.mean(ys)), math.atan2(ss, cs))
        return None

    def step(self, pkt: SensorPacket, ost: LegOdomState) -> VelocityCmd:
        t = float(pkt.sim_time_s)
        op = odom_pose2d(ost)
        self.map_body = self.T_map_odom.compose(op)

        if self.done:
            return VelocityCmd()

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
        if mode == "traverse":
            if self.subphase == "STAGE_APPROACH":
                sx, sy, syaw_deg = st["staging_pose"]
                syaw = math.radians(float(syaw_deg))
                if otype == "ramp":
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
                # First ensure roughly pointing east toward poles
                eyaw = wrap(syaw - self.map_body.yaw)
                if abs(eyaw) > 0.14 and not self._stage_reloc_applied:
                    _, cmd = self._turn_cmd(syaw, tol_rad=0.06, ost=ost)
                    return cmd
                # Observe poles 0 and 1 at low speed to refine map->odom (Stage 7 Gate 4 + pair fit)
                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                if new_depth and not self._stage_reloc_applied and spd < 0.12:
                    pdet = self._pole_det.detect(pkt.depth_frame, pkt.imu)
                    if pdet.verdict == EvidenceStatus.PASS and pdet.num_poles >= 2:
                        prior_poles = st["prior_poles"]
                        p0_ref = np.array(prior_poles[0], dtype=float)
                        p1_ref = np.array(prior_poles[1], dtype=float)
                        cand0 = cand1 = None
                        for pi in range(pdet.num_poles):
                            cx_bg, cy_bg = float(pdet.pole_centers_bg[pi, 0]), float(pdet.pole_centers_bg[pi, 1])
                            ox_p, oy_p = op.to_parent(cx_bg, cy_bg)
                            mx_p, my_p = self.T_map_odom.to_parent(ox_p, oy_p)
                            if math.hypot(mx_p - p0_ref[0], my_p - p0_ref[1]) <= 0.42:
                                cand0 = np.array([ox_p, oy_p])
                            elif math.hypot(mx_p - p1_ref[0], my_p - p1_ref[1]) <= 0.42:
                                cand1 = np.array([ox_p, oy_p])
                        if cand0 is not None and cand1 is not None:
                            pitch = float(np.linalg.norm(cand1 - cand0))
                            if abs(pitch - 0.90) <= 0.065:
                                arm_yaw_o = math.atan2(cand1[1] - cand0[1], cand1[0] - cand0[0])
                                prop = self._proposal_from_feature_odom(
                                    Pose2D(float(cand0[0]), float(cand0[1]), arm_yaw_o),
                                    Pose2D(float(p0_ref[0]), float(p0_ref[1]), 0.0),
                                )
                                avg = self._observe_feature_vote(prop, op, req_votes=3)
                                if avg is not None:
                                    if self._try_apply_reloc(avg, op, t, "slalom_front_pair"):
                                        self._stage_reloc_applied = True
                                        oc.detected = True
                                    self._votes.clear()
                # If not yet relocalized after 2.5s, proceed with current map_body to staging
                if not self._stage_reloc_applied and (t - self.subphase_start_s < 2.8) and spd < 0.12:
                    # Stay settled while observing
                    return VelocityCmd()
                ok, cmd = self._fine_align_pose(sx, sy, syaw, ost, pos_tol_x=0.09, pos_tol_y=0.06, yaw_tol=0.06)
                if ok:
                    self._init_traverse_mgr(st)
                    self.subphase = "TRAVERSE_SKILL"
                    self.subphase_start_s = t
                    self._log_event(t, f"Slalom aligned (reloc={self._stage_reloc_applied}) -> TRAVERSE_SKILL")
                return cmd

            if self.subphase == "TRAVERSE_SKILL":
                assert self._active_mgr is not None
                mout = self._active_mgr.step(pkt, ost)
                if mout.active_target_locked:
                    oc.detected = True
                    # Geometric relocalization upon skill lock (entrance landmark)
                    if not self._stage_reloc_applied and "prior_entrance" in st:
                        pe = st["prior_entrance"]
                        feat_o = Pose2D(
                            float(mout.active_anchor_odom[0]),
                            float(mout.active_anchor_odom[1]),
                            float(mout.active_axis_yaw_odom),
                        )
                        prior_m = Pose2D(float(pe[0]), float(pe[1]), math.radians(float(pe[2])))
                        prop = self._proposal_from_feature_odom(feat_o, prior_m)
                        if self._try_apply_reloc(prop, op, t, f"{otype}_lock"):
                            self._stage_reloc_applied = True
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    # Post-stage geometric refinement from locked skill geometry (no GT!)
                    if otype == "narrow_bridge" and "prior_entrance" in st:
                        pe = st["prior_entrance"]
                        feat_o = Pose2D(
                            float(mout.active_anchor_odom[0]),
                            float(mout.active_anchor_odom[1]),
                            float(mout.active_axis_yaw_odom),
                        )
                        prior_m = Pose2D(float(pe[0]), float(pe[1]), math.radians(float(pe[2])))
                        self._try_apply_reloc(self._proposal_from_feature_odom(feat_o, prior_m), op, t, "bridge_exit")
                    elif otype == "l_piles_slalom" and "prior_circle_a" in st:
                        # Refine yaw & position using locked L-slalom short-arm axis + Circle A
                        pa = st["prior_circle_a"]
                        feat_o = Pose2D(
                            float(mout.active_anchor_odom[0]),
                            float(mout.active_anchor_odom[1]),
                            float(mout.active_axis_yaw_odom),
                        )
                        # active_axis_yaw_odom for pole_slalom is short-arm yaw (+90 deg)
                        prior_m = Pose2D(float(pa[0]), float(pa[1]), math.radians(90.0))
                        self._try_apply_reloc(self._proposal_from_feature_odom(feat_o, prior_m), op, t, "slalom_exit", max_pos=0.85, max_yaw_deg=20.0)
                    self._finish_stage("PASSED", t, "traversed")
                    return VelocityCmd()
                if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                    self._fail_mission(t, f"{otype}_hold:{mout.hold_reason.name}")
                    return VelocityCmd()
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
                    self._votes.clear()
                    self._log_event(t, f"At detect pose ({dx:.2f},{dy:.2f},{dyaw_deg:.0f}deg) -> DETECT_AND_RELOC")
                return cmd

            if self.subphase == "DETECT_AND_RELOC":
                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                if new_depth and spd < 0.14:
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
                                fx_o, fy_o = op.to_parent(float(edet.trigger_bg[0]), float(edet.trigger_bg[1]))
                                fyaw_o = wrap(op.yaw + float(edet.axis_yaw_bg))
                                prop = self._proposal_from_feature_odom(
                                    Pose2D(fx_o, fy_o, fyaw_o),
                                    Pose2D(float(rp[0]), float(rp[1]), math.radians(float(rp[2]))),
                                )
                                avg = self._observe_feature_vote(prop, op, req_votes=3)
                                if avg is not None:
                                    if self._try_apply_reloc(avg, op, t, f"{otype}_detect"):
                                        self._stage_reloc_applied = True
                                    self._votes.clear()
                need_reloc = "reloc_prior" in st
                det_ready = (self._det_hits >= 3 and (not need_reloc or self._stage_reloc_applied))
                if det_ready or (t - self.subphase_start_s >= 2.2):
                    self.subphase = "BYPASS_ROUTE"
                    self.subphase_start_s = t
                    self._wp_idx = 0
                    self._log_event(t, f"Detected={oc.detected} (hits={self._det_hits}, reloc={self._stage_reloc_applied}) -> BYPASS_ROUTE")
                return VelocityCmd()

            if self.subphase == "BYPASS_ROUTE":
                wps = st["bypass_waypoints"]
                if self._wp_idx < len(wps):
                    wx, wy = float(wps[self._wp_idx][0]), float(wps[self._wp_idx][1])
                    ok, cmd = self._move_to_xy(wx, wy, ost, tol_m=0.09)
                    if ok:
                        self._wp_idx += 1
                    return cmd
                exit_yaw = math.radians(float(st.get("exit_yaw_deg", 0.0)))
                ok, cmd = self._turn_cmd(exit_yaw, tol_rad=0.08, ost=ost)
                if ok:
                    self._finish_stage("BYPASSED", t, str(st.get("reason", "gait_capability_gap")))
                return cmd

        # ------------------------------------------------------------------
        # CASE C: High Wall — Detect, Relocalize, Real Attempt -> Fallback Bypass
        # ------------------------------------------------------------------
        if mode == "attempt_then_bypass":
            if self.subphase == "DETECT_AND_RELOC":
                dx, dy, dyaw_deg = st["detect_pose"]
                dyaw = math.radians(float(dyaw_deg))
                if math.hypot(dx - self.map_body.x, dy - self.map_body.y) > 0.25 and self._det_hits == 0:
                    _, cmd = self._move_to_xy(dx, dy, ost, tol_m=0.14)
                    return cmd
                if abs(wrap(dyaw - self.map_body.yaw)) > 0.14 and self._det_hits == 0:
                    _, cmd = self._turn_cmd(dyaw, tol_rad=0.08, ost=ost)
                    return cmd
                spd = math.hypot(float(ost.vel_body[0]), float(ost.vel_body[1]))
                if new_depth and spd < 0.14:
                    edet = self._ext_det.detect(ObstacleType.HIGH_WALL, pkt.depth_frame, pkt.imu)
                    if edet.verdict == EvidenceStatus.PASS:
                        self._det_hits += 1
                        oc.detected = True
                        if "reloc_prior" in st and not self._stage_reloc_applied:
                            rp = st["reloc_prior"]
                            fx_o, fy_o = op.to_parent(float(edet.trigger_bg[0]), float(edet.trigger_bg[1]))
                            fyaw_o = wrap(op.yaw + float(edet.axis_yaw_bg))
                            prop = self._proposal_from_feature_odom(
                                Pose2D(fx_o, fy_o, fyaw_o),
                                Pose2D(float(rp[0]), float(rp[1]), math.radians(float(rp[2]))),
                            )
                            avg = self._observe_feature_vote(prop, op, req_votes=3)
                            if avg is not None:
                                if self._try_apply_reloc(avg, op, t, "high_wall_detect"):
                                    self._stage_reloc_applied = True
                                self._votes.clear()
                if (self._det_hits >= 3 and self._stage_reloc_applied) or (t - self.subphase_start_s >= 2.8):
                    self.subphase = "HW_ALIGN"
                    self.subphase_start_s = t
                    self._log_event(t, f"High wall detected={oc.detected} reloc={self._stage_reloc_applied} -> HW_ALIGN")
                return VelocityCmd()

            if self.subphase == "HW_ALIGN":
                ok, cmd = self._fine_align_pose(2.05, 2.00, math.pi, ost, pos_tol_x=0.10, pos_tol_y=0.05, yaw_tol=0.05)
                if ok or (t - self.subphase_start_s >= 3.5):
                    self.subphase = "HW_ATTEMPT"
                    self.subphase_start_s = t
                    self._hw_attempt_start_s = t
                    self._hw_best_x = self.map_body.x
                    self._hw_last_progress_s = t
                    self._hw_crossed = False
                    self._log_event(t, "Starting real physical crossing attempt over high_wall_00")
                return cmd

            if self.subphase == "HW_ATTEMPT":
                clear_x = float(st.get("clear_x_thresh_m", 0.78))
                attempt_speed = float(st.get("attempt_speed_m_s", 0.40))
                attempt_timeout = float(st.get("attempt_timeout_s", 6.5))
                stall_timeout = float(st.get("attempt_stall_timeout_s", 1.8))
                max_pitch_deg = float(
                    self.high_wall_max_pitch_override
                    if self.high_wall_max_pitch_override is not None
                    else st.get("attempt_max_pitch_deg", 10.0)
                )

                if self.map_body.x < self._hw_best_x - 0.05:
                    self._hw_best_x = self.map_body.x
                    self._hw_last_progress_s = t

                # Update pure D435i central forward clearance (prevents false clear if legs slip against wall)
                if new_depth and pkt.depth_frame is not None:
                    df = pkt.depth_frame
                    h_img, w_img = df.depth_m.shape
                    roi_d = df.depth_m[h_img // 3 : 2 * h_img // 3, w_img // 3 : 2 * w_img // 3]
                    roi_m = df.valid_mask[h_img // 3 : 2 * h_img // 3, w_img // 3 : 2 * w_img // 3]
                    vals = roi_d[roi_m]
                    self._hw_front_clear_m = float(np.median(vals)) if vals.size >= 50 else 0.0

                tilt_deg_now = math.degrees(quat_to_tilt(ost.quat_odom_body_wxyz))
                # Safe gait_capability_gap abort: if hitting the 30cm vertical wall causes excessive
                # chassis pitch (> attempt_max_pitch_deg) near the wall face before crossing,
                # abort safely before hooking rear legs / scraping belly and execute fallback: bypass!
                pitch_blocked = (self.map_body.x > 1.15 and tilt_deg_now >= max_pitch_deg)

                # Success check (purely via leg_odom map_body + IMU tilt + stance + D435i front open!)
                if (self.map_body.x <= clear_x and
                        self._hw_front_clear_m >= 0.85 and
                        quat_to_tilt(ost.quat_odom_body_wxyz) <= 0.25 and
                        ost.active_stance_legs >= 2):
                    self._hw_crossed = True
                    self.subphase = "HW_POST_CROSS"
                    self.subphase_start_s = t
                    oc.notes.append(f"high_wall_crossed_physically_at_t={t:.2f}s")
                    self._log_event(t, f"High wall CROSSED (x_map={self.map_body.x:.2f}m) -> HW_POST_CROSS")
                    return VelocityCmd()

                # Pitch-block, stall, or timeout -> trigger configurable fallback: bypass
                stalled = (t - self._hw_last_progress_s >= stall_timeout)
                timed_out = (t - self._hw_attempt_start_s >= attempt_timeout)
                if pitch_blocked or stalled or timed_out:
                    cause = f"pitch_block_{tilt_deg_now:.1f}deg" if pitch_blocked else ("stall" if stalled else "timeout")
                    oc.notes.append(f"high_wall_attempt_aborted({cause} min_x={self._hw_best_x:.2f}m)")
                    self._log_event(t, f"High wall gait_capability_gap ({cause} at x={self.map_body.x:.2f}m) -> fallback: bypass")
                    self.subphase = "HW_BACKUP"
                    self.subphase_start_s = t
                    self._hw_backup_start_s = t
                    return VelocityCmd()

                # Drive straight west over high wall with closed-loop heading + lateral centering
                eyaw = wrap(math.pi - self.map_body.yaw)
                # In robot body frame (facing west), +Y_body points SOUTH (-Y_map)
                ey_b = -(2.00 - self.map_body.y)
                vy = max(-0.14, min(0.14, 0.8 * ey_b))
                wz = max(-0.50, min(0.50, 1.4 * eyaw))
                return VelocityCmd(attempt_speed, vy, wz)

            if self.subphase == "HW_POST_CROSS":
                px, py, pyaw_deg = st.get("post_cross_staging", [0.55, 2.00, 180.0])
                ok, cmd = self._fine_align_pose(px, py, math.radians(float(pyaw_deg)), ost, pos_tol_x=0.10, pos_tol_y=0.07, yaw_tol=0.07)
                if ok or (t - self.subphase_start_s >= 4.0):
                    self._finish_stage("PASSED", t, "crossed_with_belly_contact_risk")
                return cmd

            if self.subphase == "HW_BACKUP":
                # Safely back off east of high wall before south bypass
                if self.map_body.x >= 1.85 or (t - self._hw_backup_start_s >= 3.5):
                    self.subphase = "BYPASS_ROUTE"
                    self.subphase_start_s = t
                    self._wp_idx = 0
                    self._log_event(t, f"Backed off to x={self.map_body.x:.2f}m -> south BYPASS_ROUTE")
                    return VelocityCmd()
                eyaw = wrap(math.pi - self.map_body.yaw)
                return VelocityCmd(-0.26, 0.0, max(-0.4, min(0.4, 1.2 * eyaw)))

            if self.subphase == "BYPASS_ROUTE":
                wps = st["bypass_waypoints"]
                if self._wp_idx < len(wps):
                    wx, wy = float(wps[self._wp_idx][0]), float(wps[self._wp_idx][1])
                    ok, cmd = self._move_to_xy(wx, wy, ost, tol_m=0.09)
                    if ok:
                        self._wp_idx += 1
                    return cmd
                exit_yaw = math.radians(float(st.get("exit_yaw_deg", 180.0)))
                ok, cmd = self._turn_cmd(exit_yaw, tol_rad=0.08, ost=ost)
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
      Top-Left  (640x360): God's-eye Overhead 3D Arena Camera
      Bot-Left  (640x360): Third-Person Follow 3D Camera
      Top-Right (640x360): D435i First-Person Depth View (TURBO)
      Bot-Right (640x360): Real-Time Telemetry HUD + 9-Segment Board
    """

    def __init__(self, out_path: Path, runner: MuJoCoSim2SimRunner, fps: float = 12.5) -> None:
        self.out_path = out_path
        self.raw_path = out_path.with_name(out_path.stem + "_raw.mp4")
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.top_renderer = mujoco.Renderer(runner.model, height=360, width=640)
        self.follow_renderer = mujoco.Renderer(runner.model, height=360, width=640)
        self.writer = cv2.VideoWriter(
            str(self.raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720)
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {self.raw_path}")
        self.last_depth = np.full((330, 640, 3), (20, 22, 28), dtype=np.uint8)
        self.frames = 0

    def update_depth(self, pkt: SensorPacket) -> None:
        if pkt.depth_frame is None:
            return
        f = pkt.depth_frame
        span = max(1e-6, f.max_depth_m - f.min_depth_m)
        norm_u8 = np.clip(np.nan_to_num((f.depth_m - f.min_depth_m) / span, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
        d_bgr = cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO)
        d_bgr[~f.valid_mask] = (28, 20, 26)
        self.last_depth = cv2.resize(d_bgr, (640, 330), interpolation=cv2.INTER_AREA)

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
    ) -> None:
        # 1. Overhead camera (full 14m x 6m arena)
        cam_top = mujoco.MjvCamera()
        cam_top.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_top.lookat[:] = [-0.2, 0.0, 0.1]
        cam_top.distance = 13.8
        cam_top.elevation = -89.0
        cam_top.azimuth = 90.0
        self.top_renderer.update_scene(runner.data, camera=cam_top)
        top_bgr = cv2.cvtColor(self.top_renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.rectangle(top_bgr, (0, 0), (640, 26), (18, 20, 26), -1)
        cv2.putText(
            top_bgr,
            f"OVERHEAD ARENA (Robocon2027.xml)   t={sim_time_s:6.2f}s",
            (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 248), 1, cv2.LINE_AA,
        )

        # 2. Third-person follow camera
        cam_fol = mujoco.MjvCamera()
        cam_fol.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_fol.lookat[:] = [float(actual_xyz[0]), float(actual_xyz[1]), float(actual_xyz[2]) + 0.05]
        cam_fol.distance = 2.65
        cam_fol.elevation = -30.0
        cam_fol.azimuth = math.degrees(float(actual_rpy[2])) + 180.0 - 25.0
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
            "D435i FIRST-PERSON DEPTH (424x240, 25Hz, Whitelist)",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 235, 255), 1, cv2.LINE_AA,
        )
        tr[30:360, 0:640] = self.last_depth

        # 4. Bottom-right: Telemetry HUD + 9-Segment Checklist
        br = np.full((360, 640, 3), (20, 22, 28), dtype=np.uint8)
        idx = min(ctrl.stage_idx, len(ctrl.outcomes) - 1)
        cur_oc = ctrl.outcomes[idx]
        header_col = (80, 240, 120) if (ctrl.done and not ctrl.failed) else ((80, 90, 255) if ctrl.failed else (80, 215, 255))
        title = "FULL LOOP COMPLETE" if (ctrl.done and not ctrl.failed) else (f"FAILED: {ctrl.fail_reason}" if ctrl.failed else f"[{cur_oc.index}/9] {cur_oc.label}")
        cv2.putText(br, title[:52], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, header_col, 2, cv2.LINE_AA)
        cv2.putText(
            br,
            f"State: {ctrl.subphase:20s} | Cmd: vx={cmd.vx:+.2f} vy={cmd.vy:+.2f} wz={cmd.wz:+.2f}",
            (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 236, 244), 1, cv2.LINE_AA,
        )
        cv2.putText(
            br,
            f"Raw LegOdom drift: {raw_err_m*100:5.1f} cm / {raw_yaw_deg:4.1f} deg",
            (14, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 175, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            br,
            f"Map->Odom error  : {corr_err_m*100:5.1f} cm / {corr_yaw_deg:4.1f} deg",
            (14, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 245, 165), 1, cv2.LINE_AA,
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
            tag = f"{oc.status:8s}"
            line = f"{oc.label:42s} {tag} {dt_s:5.1f}s"
            cv2.putText(br, line[:62], (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[0:360, 0:640] = top_bgr
        canvas[360:720, 0:640] = fol_bgr
        canvas[0:360, 640:1280] = tr
        canvas[360:720, 640:1280] = br
        self.writer.write(canvas)
        self.frames += 1

    def close(self) -> Path:
        self.writer.release()
        self.top_renderer.close()
        self.follow_renderer.close()
        return _transcode_h264(self.raw_path, self.out_path)


def run_episode(
    cfg: dict[str, Any],
    *,
    policy_path: Path,
    seed: int,
    trial: int,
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
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    ctrl = FullLoopController(
        cfg,
        high_wall_mode_override=high_wall_mode,
        high_wall_max_pitch_override=high_wall_max_pitch,
    )
    truth = TruthLogger(purpose="evaluation_only")
    recorder = MultiViewVideoRecorder(video_path, runner, fps=12.5) if video_path is not None else None

    # Track non-foot body/shank/thigh contacts against obstacles for diagnostics
    obstacle_gids: dict[int, str] = {}
    robot_nonfoot_gids: set[int] = set()
    for gi in range(runner.model.ngeom):
        gname = runner.model.geom(gi).name or ""
        if any(tok in gname for tok in ("base_link", "thigh", "shank", "hip")) and "collision" in gname:
            robot_nonfoot_gids.add(gi)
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
        seg_max_tilt = [0.0 for _ in cfg["stages"]]
        seg_abn_contacts = [0 for _ in cfg["stages"]]
        seg_abn_geoms: list[dict[str, int]] = [{} for _ in cfg["stages"]]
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
            if recorder is not None:
                recorder.update_depth(pkt)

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
            seg_max_tilt[cur_idx] = max(seg_max_tilt[cur_idx], tilt_deg)
            for ci in range(runner.data.ncon):
                c = runner.data.contact[ci]
                if c.geom1 in robot_nonfoot_gids and c.geom2 in obstacle_gids:
                    seg_abn_contacts[cur_idx] += 1
                    on = obstacle_gids[c.geom2]
                    seg_abn_geoms[cur_idx][on] = seg_abn_geoms[cur_idx].get(on, 0) + 1
                elif c.geom2 in robot_nonfoot_gids and c.geom1 in obstacle_gids:
                    seg_abn_contacts[cur_idx] += 1
                    on = obstacle_gids[c.geom1]
                    seg_abn_geoms[cur_idx][on] = seg_abn_geoms[cur_idx].get(on, 0) + 1

            # Record slalom tick window
            if cfg["stages"][cur_idx]["obstacle_type"] == "l_piles_slalom" and ctrl.subphase == "TRAVERSE_SKILL" and slalom_start_tick is None:
                slalom_start_tick = tick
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

            if recorder is not None and (tick % 4 == 0 or ctrl.done or fell):
                recorder.write_frame(
                    runner, rec.pos_world_m, rec.rpy_rad, cmd, ctrl,
                    r_err, c_err, ry_err, cy_err, pkt.sim_time_s,
                )

            if fell:
                ctrl._fail_mission(pkt.sim_time_s, "robot_fell")
                break
            if ctrl.done:
                break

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
            oc.max_tilt_deg = round(seg_max_tilt[i], 2)
            oc.abnormal_contacts = int(seg_abn_contacts[i])
            oc.abnormal_contact_geoms = seg_abn_geoms[i]

        # Goal verification on platform_09 (start_zone_2)
        final_feet = foot_snapshot(runner)
        gz = cfg["goal_zone"]
        in_goal_zone = all(
            gz[0] <= fv["xy"][0] <= gz[2] and gz[1] <= fv["xy"][1] <= gz[3]
            for fv in final_feet.values()
        ) and float(rec.pos_world_m[2]) > 0.55

        # Slalom contact & passage scoring
        slalom_score = None
        if slalom_start_tick is not None:
            slalom_score = replay.score(runner, slalom_start_tick, slalom_end_tick)

        traversed_pass = [oc.seg_id for oc in ctrl.outcomes if oc.status == "PASSED"]
        bypassed_list = [oc.seg_id for oc in ctrl.outcomes if oc.status == "BYPASSED"]
        failed_list = [oc.seg_id for oc in ctrl.outcomes if oc.status == "FAILED"]
        loop_completed = bool(ctrl.done and not ctrl.failed and not fell and in_goal_zone)
        slalom_clean = bool(
            slalom_score is not None
            and slalom_score["contact_steps"] == 0
            and slalom_score["passages"]["ordered"]
            and slalom_score["passages"]["alternating"]
            and slalom_score["passages"]["legacy_350mm"]
        )

        saved_video = str(recorder.close()) if recorder is not None else None
        result = {
            "trial": trial,
            "seed": seed,
            "spawn": [round(spawn[0], 4), round(spawn[1], 4), round(spawn[2], 4), round(math.degrees(spawn_yaw), 2)],
            "high_wall_mode": high_wall_mode or cfg["stages"][5]["mode"],
            "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            "loop_completed": loop_completed,
            "fell": fell,
            "in_goal_zone": in_goal_zone,
            "final_pos_world": np.round(rec.pos_world_m, 4).tolist(),
            "fail_reason": ctrl.fail_reason,
            "sim_time_s": round(float(pkt.sim_time_s), 2),
            "wall_time_s": round(time.perf_counter() - t_wall0, 2),
            "traversed_passed_count": len(traversed_pass),
            "traversed_passed": traversed_pass,
            "bypassed_count": len(bypassed_list),
            "bypassed": bypassed_list,
            "failed_segments": failed_list,
            "slalom_clean": slalom_clean,
            "slalom_score": slalom_score,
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
        if recorder is not None and recorder.writer.isOpened():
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
    parser.add_argument("--seed", type=int, default=202729)
    parser.add_argument("--start", type=int, default=-1, help="-1 for nominal run; >=0 for perturbed trials")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--video", type=Path, default=None, help="Output MP4 path for trial 0 / nominal")
    parser.add_argument("--high-wall-mode", choices=["attempt_then_bypass", "bypass"], default=None)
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
            f"slalom_clean={res['slalom_clean']} t={res['sim_time_s']:.1f}s "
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
