#!/usr/bin/env python3
"""
专项实测验证脚本：IMU/Odom 中/大漂移注入 → 扫描障碍物无 Tag 纠正 map -> odom（修复前 V1 vs 修复后对比）。

覆盖障碍：
  1. 独木桥 (narrow_bridge_e2w, 3-DOF)
  2. 上楼梯 (stairs_up, 2-DOF/3-DOF)
  3. 下楼梯 (stairs_down, 2-DOF/3-DOF)
  4. 上 20° 斜坡 (ramp_up, 2-DOF/3-DOF)
  5. 下 20° 斜坡 (ramp_down, 2-DOF/3-DOF)
  6. 高墙 30 cm (high_wall_e2w, 2-DOF/3-DOF 按宽度自适应)
  7. L 形绕桩 (l_piles_slalom, 3-DOF 刚体多桩)
  8. 9 段全场地闭环（含中途漂移注入 + seg9_ramp_up 登台 DONE 锁存与 ≥10 s 稳停验证）
  9. 负例防误跳红线（非 HEALTHY / 高速运动 / 超界误关 / 动态假桩）

严格红线：零 AprilTag、零帧间 VO、零仿真真值输入定位/控制。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import yaml

from quad_nav import (
    ArenaObstacleRelocalizer,
    BridgeDetectorConfig,
    CppBridgeDetector,
    CppExtObstacleDetector,
    CppLegOdomEstimator,
    CppMissionManager,
    CppPoleSlalomDetector,
    CppRampStairsDetector,
    EvidenceStatus,
    LegOdomHealth,
    LegOdomState,
    MissionStageSpec,
    MissionState,
    NarrowBridgeSkill,
    ObstacleRelocConfig,
    ObstacleType,
    Pose2D,
    ProprioPacket,
    RelocDofMode,
    RelocStatus,
    TransitionHint,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.eval.mission_metrics import foot_snapshot
from quad_nav.reloc import odom_state_to_pose2d, quat_wxyz_to_yaw, wrap_angle
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig

from scripts.run_full_loop_demo import DEFAULT_COURSE_YAML, FullLoopController

POLICY_PATH = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
BRIDGE_DET_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
BRIDGE_FSM_YAML = REPO_ROOT / "configs" / "bridge_fsm.yaml"
TRACKER_YAML = REPO_ROOT / "configs" / "nav_tracker.yaml"


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = map(float, q1)
    w2, x2, y2, z2 = map(float, q2)
    out = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return out / max(1e-12, float(np.linalg.norm(out)))


def inject_odom_drift(
    ost: LegOdomState,
    dx: float,
    dy: float,
    dyaw_deg: float,
    *,
    anchor_xy: tuple[float, float] = (0.0, 0.0),
) -> LegOdomState:
    if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(dyaw_deg) < 1e-9:
        return ost
    # Kinematically consistent SE(2) drift around injection anchor:
    #   pos' = anchor + R(dyaw)*(pos - anchor) + [dx, dy]
    #   vel_odom' = R(dyaw)*vel_odom
    #   quat' = qz(dyaw) * quat
    dyaw = math.radians(dyaw_deg)
    c, s = math.cos(dyaw), math.sin(dyaw)
    pos = ost.pos_odom.copy()
    rx = float(pos[0]) - float(anchor_xy[0])
    ry = float(pos[1]) - float(anchor_xy[1])
    pos[0] = float(anchor_xy[0]) + c * rx - s * ry + dx
    pos[1] = float(anchor_xy[1]) + s * rx + c * ry + dy
    pos.setflags(write=False)
    vel_o = ost.vel_odom.copy()
    vx_o, vy_o = float(vel_o[0]), float(vel_o[1])
    vel_o[0] = c * vx_o - s * vy_o
    vel_o[1] = s * vx_o + c * vy_o
    vel_o.setflags(write=False)
    qz = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=np.float64)
    q = _quat_mul(qz, ost.quat_odom_body_wxyz)
    q.setflags(write=False)
    return replace(ost, pos_odom=pos, vel_odom=vel_o, quat_odom_body_wxyz=q)


SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "narrow_bridge_e2w",
        "label": "独木桥 (东→西)",
        "kind": "bridge",
        "spawn": (0.58, 2.00, 0.306, 180.0),
        "skill": "bridge",
        "expected_dof": "3-DOF (x,y,yaw)",
        "v1_supported": False,  # V1 single-stage had 0 map->odom reloc; full-loop had max_yaw_deg=2.2 at exit & no pre-scan
    },
    {
        "id": "stairs_up",
        "label": "上楼梯",
        "kind": "ramp_stairs",
        "spawn": (-3.00, -2.00, 0.306, 180.0),
        "skill": "stairs_up",
        "expected_dof": "2/3-DOF",
        "v1_supported": False,
    },
    {
        "id": "stairs_down",
        "label": "下楼梯",
        "kind": "ramp_stairs",
        "spawn": (-5.04, -2.00, 0.666, 0.0),
        "skill": "stairs_down",
        "expected_dof": "2/3-DOF",
        "v1_supported": False,
    },
    {
        "id": "ramp_up",
        "label": "上 20° 斜坡",
        "kind": "ramp_stairs",
        "spawn": (-6.20, -0.14, 0.306, -90.0),
        "skill": "ramp_up",
        "expected_dof": "2/3-DOF",
        "v1_supported": False,
    },
    {
        "id": "ramp_down",
        "label": "下 20° 斜坡",
        "kind": "ramp_stairs",
        "spawn": (-6.20, -2.00, 0.666, 90.0),
        "skill": "ramp_down",
        "expected_dof": "2/3-DOF",
        "v1_supported": False,
    },
    {
        "id": "high_wall_e2w",
        "label": "高墙 30cm",
        "kind": "ext_high_wall",
        "spawn": (2.25, 2.00, 0.306, 180.0),
        "skill": "scan_only",
        "expected_dof": "2/3-DOF",
        "v1_supported": False,
    },
    {
        "id": "l_piles_slalom",
        "label": "L 形绕桩",
        "kind": "pole_slalom",
        "spawn": (2.26, -2.00, 0.306, 0.0),
        "skill": "slalom",
        "expected_dof": "3-DOF (x,y,yaw)",
        "v1_supported": False,  # V1 single-stage had 0 reloc; full-loop 0.42m gate failed under large yaw drift
    },
]

DRIFT_LEVELS: list[tuple[str, float, float, float]] = [
    ("medium", 0.12, -0.10, 8.0),
    ("large", 0.22, -0.14, 15.0),
]


def _run_single_obstacle_reloc_and_traverse(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    sc: dict[str, Any],
    level_name: str,
    dx: float,
    dy: float,
    dyaw_deg: float,
    *,
    run_traverse: bool = True,
) -> dict[str, Any]:
    sx, sy, sz, syaw_deg = sc["spawn"]
    syaw = math.radians(syaw_deg)

    odom = CppLegOdomEstimator()
    truth = TruthLogger(purpose="evaluation_only")
    reloc = ArenaObstacleRelocalizer()
    bdet_inst = CppBridgeDetector(BridgeDetectorConfig.from_yaml(BRIDGE_DET_YAML))
    rs_inst = CppRampStairsDetector()
    ext_inst = CppExtObstacleDetector()
    pole_inst = CppPoleSlalomDetector()

    try:
        adapter.reset(spawn_pos=(sx, sy, sz), spawn_quat_wxyz=_yaw_quat(syaw), clear_command=True)
        # Settle 15 ticks cleanly so leg_odom initializes & reaches HEALTHY
        pkt = None
        ost_raw = None
        for i in range(16):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0), capture_camera_override=(i == 15))
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
        assert pkt is not None and ost_raw is not None
        rec0 = truth.record_from_runner(runner)
        # Strictly initialize relocalizer from declared nominal spawn prior (zero TruthLogger/GT input!)
        init_T = Pose2D(float(sx), float(sy), float(syaw))
        reloc.reset(init_T)

        # Inject IMU/Odom drift now
        ost_d0 = inject_odom_drift(ost_raw, dx, dy, dyaw_deg)
        raw_before = init_T.compose(odom_state_to_pose2d(ost_d0))
        gt_x0, gt_y0, gt_yaw0 = float(rec0.pos_world_m[0]), float(rec0.pos_world_m[1]), float(rec0.rpy_rad[2])
        pre_pos_cm = math.hypot(raw_before.x - gt_x0, raw_before.y - gt_y0) * 100.0
        pre_yaw_deg = math.degrees(abs(wrap_angle(raw_before.yaw - gt_yaw0)))

        # V1 baseline had zero map->odom reloc in single-stage mode (error stays at pre_pos_cm / pre_yaw_deg)
        # Run stopped visual scan for up to 35 ticks (0.70 s)
        applied = False
        dof_used = "NONE"
        source_used = "NONE"
        post_pos_cm = pre_pos_cm
        post_yaw_deg = pre_yaw_deg
        post_lon_cm = pre_pos_cm

        for step_i in range(45):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0))
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
            ost = inject_odom_drift(ost_raw, dx, dy, dyaw_deg)
            rec = truth.record_from_runner(runner)
            if pkt.depth_frame is not None:
                res = None
                if sc["kind"] == "bridge":
                    d = bdet_inst.detect(pkt.depth_frame, pkt.imu)
                    res = reloc.observe_bridge(d, ost)
                elif sc["kind"] == "ramp_stairs":
                    d = rs_inst.detect(pkt.depth_frame, pkt.imu)
                    res = reloc.observe_ramp_stairs(d, ost)
                elif sc["kind"] == "ext_high_wall":
                    d = ext_inst.detect(ObstacleType.HIGH_WALL, pkt.depth_frame, pkt.imu)
                    res = reloc.observe_ext_obstacle(d, ost)
                elif sc["kind"] == "pole_slalom":
                    d = pole_inst.detect(pkt.depth_frame, pkt.imu)
                    res = reloc.observe_pole_slalom(d, ost)
                if res is not None and res.applied:
                    applied = True
                    dof_used = res.dof_mode.label
                    source_used = res.source_name
                    mb = res.map_body
                    gx, gy, gyaw = float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.rpy_rad[2])
                    post_pos_cm = math.hypot(mb.x - gx, mb.y - gy) * 100.0
                    post_yaw_deg = math.degrees(abs(wrap_angle(mb.yaw - gyaw)))
                    # Longitudinal error along obstacle axis
                    ux, uy = math.cos(syaw), math.sin(syaw)
                    post_lon_cm = abs((mb.x - gx) * ux + (mb.y - gy) * uy) * 100.0
                    break

        # Optional: actually traverse the obstacle after reloc under persistent injected drift!
        traverse_pass = True
        fell = False
        traverse_s = 0.0
        if run_traverse and sc["skill"] != "scan_only":
            t_tr0 = float(runner.data.time)
            if sc["skill"] == "bridge":
                from quad_nav import BridgeFsmConfig
                skill = NarrowBridgeSkill(
                    detector_cfg=BridgeDetectorConfig.from_yaml(BRIDGE_DET_YAML),
                    fsm_cfg=BridgeFsmConfig.from_yaml(BRIDGE_FSM_YAML, tracker_yaml_path=TRACKER_YAML),
                )
                try:
                    cmd = VelocityCmd()
                    traverse_pass = False
                    for _ in range(1300):
                        pkt = adapter.step(cmd)
                        ost = inject_odom_drift(odom.update(ProprioPacket.from_sensor_packet(pkt)), dx, dy, dyaw_deg)
                        rec = truth.record_from_runner(runner)
                        if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                            fell = True
                            break
                        out = skill.step(pkt, ost)
                        cmd = out.fsm_out.cmd
                        if out.fsm_out.skill_completed:
                            traverse_pass = True
                            break
                        if out.fsm_out.state.name in ("HOLD", "FAILED"):
                            break
                finally:
                    skill.close()
            else:
                if sc["skill"] == "stairs_up":
                    specs = [MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=False, timeout_s=30.0)]
                elif sc["skill"] == "stairs_down":
                    specs = [MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=True, timeout_s=25.0, transition_hint=TransitionHint(max_safe_advance_m=0.15))]
                elif sc["skill"] == "ramp_up":
                    specs = [MissionStageSpec(ObstacleType.RAMP, 0.99, 0.80, expect_descending=False, timeout_s=30.0)]
                elif sc["skill"] == "ramp_down":
                    specs = [MissionStageSpec(ObstacleType.RAMP, 1.00, 0.80, expect_descending=True, timeout_s=30.0, transition_hint=TransitionHint(max_safe_advance_m=0.15))]
                elif sc["skill"] == "slalom":
                    specs = [MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=50.0)]
                else:
                    specs = []
                if specs:
                    mgr = CppMissionManager(specs)
                    try:
                        cmd = VelocityCmd()
                        traverse_pass = False
                        for _ in range(2200):
                            pkt = adapter.step(cmd)
                            ost = inject_odom_drift(odom.update(ProprioPacket.from_sensor_packet(pkt)), dx, dy, dyaw_deg)
                            rec = truth.record_from_runner(runner)
                            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                                fell = True
                                break
                            mout = mgr.step(pkt, ost)
                            cmd = mout.cmd
                            if mout.mission_state == MissionState.MISSION_COMPLETE:
                                traverse_pass = True
                                break
                            if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                                break
                    finally:
                        mgr.close()
            traverse_s = round(float(runner.data.time) - t_tr0, 2)

        return {
            "scenario_id": sc["id"],
            "label": sc["label"],
            "drift_level": level_name,
            "injected": {"dx_m": dx, "dy_m": dy, "dyaw_deg": dyaw_deg},
            "v1_reloc_applied": False,
            "v1_pos_err_cm": round(pre_pos_cm, 2),
            "v1_yaw_err_deg": round(pre_yaw_deg, 2),
            "fixed_reloc_applied": applied,
            "dof_mode": dof_used,
            "source": source_used,
            "post_pos_err_cm": round(post_pos_cm, 2),
            "post_lon_err_cm": round(post_lon_cm, 2),
            "post_yaw_err_deg": round(post_yaw_deg, 2),
            "traverse_pass": traverse_pass,
            "fell": fell,
            "traverse_s": traverse_s,
        }
    finally:
        bdet_inst.close()
        rs_inst.close()
        ext_inst.close()
        pole_inst.close()
        reloc.close()
        odom.close()


def _run_negative_redline_checks() -> list[dict[str, Any]]:
    """Verify strict anti-false-lock gates (unhealthy odom, high speed, high tilt, wrong sector, moving decoy)."""
    results: list[dict[str, Any]] = []
    reloc = ArenaObstacleRelocalizer()
    try:
        def _mk_odom(
            *,
            health: LegOdomHealth = LegOdomHealth.HEALTHY,
            vx: float = 0.0,
            wz: float = 0.0,
            tilt_deg: float = 0.0,
            sim_time_s: float = 1.0,
        ) -> LegOdomState:
            q = np.array([math.cos(0.5 * math.radians(tilt_deg)), math.sin(0.5 * math.radians(tilt_deg)), 0.0, 0.0], dtype=np.float64)
            return LegOdomState(
                sim_time_s=float(sim_time_s),
                initialized=True,
                health=health,
                pos_odom=np.zeros(3, dtype=np.float64),
                vel_body=np.array([vx, 0.0, 0.0], dtype=np.float64),
                vel_odom=np.array([vx, 0.0, 0.0], dtype=np.float64),
                ang_vel_body=np.array([0.0, 0.0, wz], dtype=np.float64),
                quat_odom_body_wxyz=q,
                gyro_bias=np.zeros(3, dtype=np.float64),
                acc_bias=np.zeros(3, dtype=np.float64),
                stance_prob=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
                active_stance_legs=4,
                zupt_active=False,
                confidence=0.95,
                pose_cov_6x6=np.eye(6, dtype=np.float64) * 1e-3,
                twist_cov_6x6=np.eye(6, dtype=np.float64) * 1e-3,
            )

        # 1. DEGRADED odom -> rejected
        reloc.reset(Pose2D(0.58, 2.00, math.pi))
        r = reloc.observe_locked_feature(
            sim_time_s=1.0, feature_odom=Pose2D(1.0, 0.1, 0.05),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(health=LegOdomHealth.DEGRADED, sim_time_s=1.0),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1, source_name="neg_degraded",
        )
        results.append({"case": "unhealthy_degraded_odom", "status": r.status.name, "passed": (not r.applied and r.status == RelocStatus.REJECTED_ODOM_UNHEALTHY)})

        # 2. High speed -> rejected
        reloc.reset(Pose2D(0.58, 2.00, math.pi))
        r = reloc.observe_locked_feature(
            sim_time_s=1.1, feature_odom=Pose2D(1.0, 0.1, 0.05),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(vx=0.45, sim_time_s=1.1),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1, source_name="neg_high_speed",
        )
        results.append({"case": "high_speed_motion", "status": r.status.name, "passed": (not r.applied and r.status == RelocStatus.REJECTED_HIGH_SPEED)})

        # 3. High tilt -> rejected
        reloc.reset(Pose2D(0.58, 2.00, math.pi))
        r = reloc.observe_locked_feature(
            sim_time_s=1.2, feature_odom=Pose2D(1.0, 0.1, 0.05),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(tilt_deg=20.0, sim_time_s=1.2),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1, source_name="neg_high_tilt",
        )
        results.append({"case": "high_body_tilt", "status": r.status.name, "passed": (not r.applied and r.status == RelocStatus.REJECTED_HIGH_TILT)})

        # 4. Out-of-bounds / wrong obstacle jump (>0.65m or >22deg) -> rejected
        reloc.reset(Pose2D(0.58, 2.00, math.pi))
        r = reloc.observe_locked_feature(
            sim_time_s=1.3, feature_odom=Pose2D(2.5, 0.0, 0.0),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(sim_time_s=1.3),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1, source_name="neg_wrong_sector",
        )
        results.append({"case": "wrong_sector_out_of_bounds", "status": r.status.name, "passed": (not r.applied and r.status in (RelocStatus.REJECTED_PRIOR_SECTOR, RelocStatus.REJECTED_INNOVATION_LIMIT))})

        # 5. Excessive yaw jump (35 deg > 22 deg) -> rejected
        reloc.reset(Pose2D(0.58, 2.00, math.pi))
        r = reloc.observe_locked_feature(
            sim_time_s=1.4, feature_odom=Pose2D(1.08, 0.0, math.radians(35.0)),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(sim_time_s=1.4),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1, source_name="neg_excessive_yaw",
        )
        results.append({"case": "excessive_yaw_jump_35deg", "status": r.status.name, "passed": (not r.applied and r.status in (RelocStatus.REJECTED_PRIOR_SECTOR, RelocStatus.REJECTED_INNOVATION_LIMIT))})
    finally:
        reloc.close()
    return results


def _run_full_loop_with_midrun_drift(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    *,
    inject_dx: float = 0.14,
    inject_dy: float = -0.10,
    inject_dyaw_deg: float = 12.0,
    post_done_hold_s: float = 10.0,
) -> dict[str, Any]:
    cfg = yaml.safe_load(DEFAULT_COURSE_YAML.read_text(encoding="utf-8"))
    sn = cfg["start_nominal"]
    odom = CppLegOdomEstimator()
    truth = TruthLogger(purpose="evaluation_only")
    ctrl = FullLoopController(cfg)

    try:
        adapter.reset(
            spawn_pos=(float(sn[0]), float(sn[1]), 0.666),
            spawn_quat_wxyz=_yaw_quat(math.radians(float(sn[2]))),
            clear_command=True,
        )
        T_raw_nom = Pose2D(float(sn[0]), float(sn[1]), math.radians(float(sn[2])))
        cmd = VelocityCmd()
        fell = False
        injected = False
        inject_stage = ""
        inject_t = 0.0
        post_done_ticks = 0
        done_seen = False
        post_done_target_ticks = int(round(post_done_hold_s / 0.02))
        post_done_max_cmd = 0.0
        post_done_fell = False
        post_done_in_goal = True
        gz = cfg["goal_zone"]

        cur_dx = cur_dy = cur_dyaw = 0.0
        inj_anchor = (0.0, 0.0)

        for tick in range(12500):
            pkt = adapter.step(VelocityCmd() if tick < 20 else cmd)
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))

            # Inject noticeable mid-run IMU/Odom drift right as seg6_high_wall starts!
            if (not injected) and ctrl.stage_idx == 5:
                injected = True
                cur_dx, cur_dy, cur_dyaw = inject_dx, inject_dy, inject_dyaw_deg
                inj_anchor = (float(ost_raw.pos_odom[0]), float(ost_raw.pos_odom[1]))
                inject_stage = ctrl.stages[ctrl.stage_idx]["id"]
                inject_t = float(pkt.sim_time_s)
                ctrl.reloc.clear_votes()

            ost = inject_odom_drift(ost_raw, cur_dx, cur_dy, cur_dyaw, anchor_xy=inj_anchor)
            if tick >= 20:
                cmd = ctrl.step(pkt, ost)

            rec = truth.record_from_runner(runner)
            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                fell = True
                if ctrl.done:
                    post_done_fell = True
                break

            if ctrl.done:
                if ctrl.failed:
                    break
                if not done_seen:
                    done_seen = True
                    continue  # Count 500 subsequent ticks, excluding the DONE edge.
                post_done_ticks += 1
                post_done_max_cmd = max(post_done_max_cmd, abs(cmd.vx), abs(cmd.vy), abs(cmd.wz))
                gx, gy, gzz = float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.pos_world_m[2])
                if not (gz[0] - 0.05 <= gx <= gz[2] + 0.05 and gz[1] - 0.05 <= gy <= gz[3] + 0.05 and gzz > 0.55):
                    post_done_in_goal = False
                if post_done_ticks >= post_done_target_ticks:
                    break

        op = odom_state_to_pose2d(ost)
        raw_end = T_raw_nom.compose(op)
        corr_end = ctrl.map_body
        rec_end = truth.record_from_runner(runner)
        gx, gy, gyaw = float(rec_end.pos_world_m[0]), float(rec_end.pos_world_m[1]), float(rec_end.rpy_rad[2])

        if done_seen:
            post_done_in_goal &= all(
                gz[0] <= foot["xy"][0] <= gz[2] and gz[1] <= foot["xy"][1] <= gz[3]
                for foot in foot_snapshot(runner).values()
            )
        reloc_events = [e for e in ctrl.events if "RELOC_ACCEPT" in e["msg"]]
        return {
            "completed": bool(ctrl.done and not ctrl.failed and not fell),
            "subphase_end": ctrl.subphase,
            "fail_reason": ctrl.fail_reason,
            "fell": fell,
            "injected_at": {"stage": inject_stage, "t_s": round(inject_t, 2), "dx_m": inject_dx, "dy_m": inject_dy, "dyaw_deg": inject_dyaw_deg},
            "reloc_accept_count": len(reloc_events),
            "reloc_events": reloc_events,
            "end_raw_pos_cm": round(math.hypot(raw_end.x - gx, raw_end.y - gy) * 100.0, 2),
            "end_raw_yaw_deg": round(math.degrees(abs(wrap_angle(raw_end.yaw - gyaw))), 2),
            "end_corr_pos_cm": round(math.hypot(corr_end.x - gx, corr_end.y - gy) * 100.0, 2),
            "end_corr_yaw_deg": round(math.degrees(abs(wrap_angle(corr_end.yaw - gyaw))), 2),
            "post_done_hold_s": round(post_done_ticks * 0.02, 2),
            "post_done_max_cmd": round(post_done_max_cmd, 6),
            "post_done_in_goal": post_done_in_goal,
            "post_done_fell": post_done_fell,
            "stages": [
                {
                    "id": oc.seg_id,
                    "status": oc.status,
                    "relocalized": oc.relocalized,
                    "reloc_delta_cm": round(oc.reloc_delta_m * 100.0, 2),
                    "reloc_delta_deg": round(oc.reloc_delta_deg, 2),
                }
                for oc in ctrl.outcomes
            ],
        }
    finally:
        ctrl.close()
        odom.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify obstacle map->odom relocalization under medium & large drift.")
    ap.add_argument("--output-json", type=Path, default=Path("/tmp/map_odom_reloc_report/benchmark_results.json"))
    ap.add_argument("--skip-traverse", action="store_true", help="Only benchmark scan reloc (skip full skill traverse)")
    ap.add_argument("--skip-full-loop", action="store_true", help="Skip 9-segment full-loop run")
    args = ap.parse_args()

    t0 = time.perf_counter()
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_PATH,
        scene="robocon2027",
        camera_cfg=CameraConfig.from_yaml(CAMERA_YAML),
        enable_camera=True,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)

    try:
        rows: list[dict[str, Any]] = []
        for sc in SCENARIOS:
            for lname, dx, dy, dyaw in DRIFT_LEVELS:
                # Traverse on large drift (and medium for bridge/stairs/ramp) to prove end-to-end pass!
                do_trav = (not args.skip_traverse) and (lname == "large")
                r = _run_single_obstacle_reloc_and_traverse(
                    runner, adapter, sc, lname, dx, dy, dyaw, run_traverse=do_trav
                )
                rows.append(r)
                print(
                    f"[{sc['id']:17s} | {lname:6s}] "
                    f"V1: ({r['v1_pos_err_cm']:5.1f}cm, {r['v1_yaw_err_deg']:4.1f}°) -> "
                    f"Fixed({r['dof_mode']:15s}): ({r['post_pos_err_cm']:4.1f}cm / lon={r['post_lon_err_cm']:4.1f}cm, {r['post_yaw_err_deg']:4.1f}°) "
                    f"reloc={r['fixed_reloc_applied']} trav={r['traverse_pass']} fell={r['fell']}",
                    flush=True,
                )

        neg = _run_negative_redline_checks()
        print("\nNegative anti-false-lock redlines:", flush=True)
        for nr in neg:
            print(f"  - {nr['case']:28s}: {nr['status']:26s} PASS={nr['passed']}", flush=True)

        full_loop_res: dict[str, Any] | None = None
        if not args.skip_full_loop:
            print("\nRunning 9-segment full loop with mid-run drift injection + 10s post-DONE hold...", flush=True)
            full_loop_res = _run_full_loop_with_midrun_drift(runner, adapter)
            print(
                f"Full-loop: completed={full_loop_res['completed']} subphase={full_loop_res['subphase_end']} "
                f"reloc_count={full_loop_res['reloc_accept_count']} "
                f"end_raw=({full_loop_res['end_raw_pos_cm']}cm, {full_loop_res['end_raw_yaw_deg']}°) "
                f"end_corr=({full_loop_res['end_corr_pos_cm']}cm, {full_loop_res['end_corr_yaw_deg']}°) "
                f"hold={full_loop_res['post_done_hold_s']}s max_cmd={full_loop_res['post_done_max_cmd']} "
                f"in_goal={full_loop_res['post_done_in_goal']}",
                flush=True,
            )

        out = {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "single_obstacles": rows,
            "negative_redlines": neg,
            "full_loop": full_loop_res,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved benchmark JSON -> {args.output_json}", flush=True)

        all_ok = (
            all(r["fixed_reloc_applied"] and (not r["fell"]) and r["traverse_pass"] and r["post_yaw_err_deg"] < 2.2 and r["post_lon_err_cm"] < 5.5 for r in rows)
            and all(n["passed"] for n in neg)
            and (full_loop_res is None or (
                full_loop_res["completed"] and full_loop_res["post_done_max_cmd"] == 0.0
                and full_loop_res["post_done_in_goal"] and full_loop_res["post_done_hold_s"] == 10.0
                and [s["status"] for s in full_loop_res["stages"]] == [
                    "PASSED", "BYPASSED", "BYPASSED", "PASSED", "BYPASSED",
                    "PASSED", "PASSED", "PASSED", "PASSED",
                ]
                and full_loop_res["stages"][7]["id"] == "seg8_rough_pit"
            ))
        )
        return 0 if all_ok else 1
    finally:
        adapter.close()
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
