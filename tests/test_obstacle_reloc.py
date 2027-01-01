"""
永久单测：全障碍物视觉扫描无 Tag 纠正 map -> odom + 负例防误锁 + 工作台全赛道第 9 段斜坡登台 DONE 锁存稳停。
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from quad_nav import (
    ArenaObstacleRelocalizer,
    BridgeDetectorConfig,
    BridgeFsmConfig,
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
    ObstacleType,
    Pose2D,
    ProprioPacket,
    RelocDofMode,
    RelocStatus,
    VelocityCmd,
)
from quad_nav.adapters import D435iNoiseConfig, SimSensorAdapter, make_sensor_adapter
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.eval.mission_metrics import arena_exit_reached
from quad_nav.reloc import odom_state_to_pose2d, wrap_angle
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig
from scripts.run_full_loop_demo import DEFAULT_COURSE_YAML, FullLoopController
from tools.workbench.sim_engine import WorkbenchSimEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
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


def _inject_drift(ost: LegOdomState, dx: float, dy: float, dyaw_deg: float) -> LegOdomState:
    dyaw = math.radians(dyaw_deg)
    c, s = math.cos(dyaw), math.sin(dyaw)
    pos = ost.pos_odom.copy()
    px, py = float(pos[0]), float(pos[1])
    pos[0] = c * px - s * py + dx
    pos[1] = s * px + c * py + dy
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


def _mk_odom(
    *,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    health: LegOdomHealth = LegOdomHealth.HEALTHY,
    vx: float = 0.0,
    wz: float = 0.0,
    tilt_rad: float = 0.0,
    sim_time_s: float = 1.0,
) -> LegOdomState:
    # Roll tilt + yaw
    qz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)
    qx = np.array([math.cos(0.5 * tilt_rad), math.sin(0.5 * tilt_rad), 0.0, 0.0], dtype=np.float64)
    q = _quat_mul(qz, qx)
    q.setflags(write=False)
    return LegOdomState(
        sim_time_s=float(sim_time_s),
        initialized=True,
        health=health,
        pos_odom=np.array([x, y, 0.0], dtype=np.float64),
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


def test_relocalizer_observable_2dof_and_negative_gates() -> None:
    """2-DOF projection preserves unobserved transverse axis; safety gates block unhealthy/fast/out-of-bounds updates."""
    reloc = ArenaObstacleRelocalizer()
    try:
        # True robot at (2.25, 2.00, pi); odom drifted by (+0.20, -0.15, +12 deg)
        reloc.reset(Pose2D(2.25, 2.00, math.pi))
        ost = _mk_odom(x=0.20, y=-0.15, yaw=math.radians(12.0))
        op = odom_state_to_pose2d(ost)
        # Wall prior at (1.24, 2.00, pi). In true body frame, wall is 1.01m ahead with biased lateral center +0.18m
        fx_o, fy_o = op.to_parent(1.01, 0.18)
        fyaw_o = wrap_angle(op.yaw + 0.0)
        body_before = reloc.compose_map_body(ost)

        res = None
        for k in range(3):
            t_k = 1.0 + 0.04 * k
            ost_k = _mk_odom(x=0.20, y=-0.15, yaw=math.radians(12.0), sim_time_s=t_k)
            res = reloc.observe_locked_feature(
                sim_time_s=t_k,
                feature_odom=Pose2D(fx_o, fy_o, fyaw_o),
                prior_map=Pose2D(1.24, 2.00, math.pi),
                odom_state=ost_k,
                dof_mode=RelocDofMode.LON_YAW_2DOF,
                landmark_id=8,
                source_name="high_wall_2dof",
            )
        assert res is not None and res.applied is True
        assert res.dof_mode == RelocDofMode.LON_YAW_2DOF
        # Longitudinal x and yaw snapped accurately to (2.25, pi)
        assert res.map_body.x == pytest.approx(2.25, abs=0.01)
        assert abs(wrap_angle(res.map_body.yaw - math.pi)) < math.radians(0.5)
        # Transverse y MUST be preserved from body_before (NOT shifted by +0.18m biased lateral center!)
        assert res.map_body.y == pytest.approx(body_before.y, abs=0.01)

        # Negative gates: DEGRADED, high speed, high tilt, wrong sector must NEVER apply
        reloc.reset(Pose2D(0.58, 2.00, math.pi))
        r_deg = reloc.observe_locked_feature(
            sim_time_s=2.0, feature_odom=Pose2D(1.0, 0.0, 0.0),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(health=LegOdomHealth.DEGRADED, sim_time_s=2.0),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1,
        )
        assert not r_deg.applied and r_deg.status == RelocStatus.REJECTED_ODOM_UNHEALTHY

        r_spd = reloc.observe_locked_feature(
            sim_time_s=2.1, feature_odom=Pose2D(1.0, 0.0, 0.0),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(vx=0.40, sim_time_s=2.1),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1,
        )
        assert not r_spd.applied and r_spd.status == RelocStatus.REJECTED_HIGH_SPEED

        r_tilt = reloc.observe_locked_feature(
            sim_time_s=2.2, feature_odom=Pose2D(1.0, 0.0, 0.0),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(tilt_rad=0.35, sim_time_s=2.2),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1,
        )
        assert not r_tilt.applied and r_tilt.status == RelocStatus.REJECTED_HIGH_TILT

        r_oob = reloc.observe_locked_feature(
            sim_time_s=2.3, feature_odom=Pose2D(2.8, 0.0, 0.0),
            prior_map=Pose2D(-0.50, 2.00, math.pi),
            odom_state=_mk_odom(sim_time_s=2.3),
            dof_mode=RelocDofMode.FULL_3DOF, landmark_id=1,
        )
        assert not r_oob.applied and r_oob.status in (
            RelocStatus.REJECTED_PRIOR_SECTOR,
            RelocStatus.REJECTED_INNOVATION_LIMIT,
        )
    finally:
        reloc.close()


@pytest.mark.skipif(not POLICY_ONNX.is_file(), reason="inputs/policy.onnx not available")
def test_mujoco_all_obstacles_reloc_under_large_drift() -> None:
    """Real MuJoCo D435i scans snap large IMU/odom drift (+20cm, -12cm, +14 deg) across bridge, stairs, ramp, high wall, and L-piles."""
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene="robocon2027",
        camera_cfg=CameraConfig.from_yaml(CAMERA_YAML),
        enable_camera=True,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    bdet = CppBridgeDetector(BridgeDetectorConfig.from_yaml(BRIDGE_DET_YAML))
    rsdet = CppRampStairsDetector()
    extdet = CppExtObstacleDetector()
    pdet = CppPoleSlalomDetector()
    odom = CppLegOdomEstimator()
    reloc = ArenaObstacleRelocalizer()
    truth = TruthLogger(purpose="evaluation_only")

    cases = [
        ("bridge", (0.58, 2.00, 0.306, 180.0)),
        ("stairs_up", (-3.00, -2.00, 0.306, 180.0)),
        ("stairs_down", (-5.04, -2.00, 0.666, 0.0)),
        ("ramp_up", (-6.20, -0.14, 0.306, -90.0)),
        ("ramp_down", (-6.20, -2.00, 0.666, 90.0)),
        ("high_wall", (2.25, 2.00, 0.306, 180.0)),
        ("slalom", (2.26, -2.00, 0.306, 0.0)),
    ]

    try:
        for kind, (sx, sy, sz, syaw_deg) in cases:
            syaw = math.radians(syaw_deg)
            odom.reset()
            adapter.reset(spawn_pos=(sx, sy, sz), spawn_quat_wxyz=_yaw_quat(syaw), clear_command=True)
            for i in range(16):
                pkt = adapter.step(VelocityCmd(), capture_camera_override=(i == 15))
                ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
            reloc.reset(Pose2D(float(sx), float(sy), float(syaw)))

            applied_res = None
            for _ in range(40):
                pkt = adapter.step(VelocityCmd())
                ost = _inject_drift(odom.update(ProprioPacket.from_sensor_packet(pkt)), 0.20, -0.12, 14.0)
                rec = truth.record_from_runner(runner)
                if pkt.depth_frame is None:
                    continue
                if kind == "bridge":
                    r = reloc.observe_bridge(bdet.detect(pkt.depth_frame, pkt.imu), ost)
                elif kind in ("stairs_up", "stairs_down", "ramp_up", "ramp_down"):
                    r = reloc.observe_ramp_stairs(rsdet.detect(pkt.depth_frame, pkt.imu), ost)
                elif kind == "high_wall":
                    r = reloc.observe_ext_obstacle(extdet.detect(ObstacleType.HIGH_WALL, pkt.depth_frame, pkt.imu), ost)
                else:
                    r = reloc.observe_pole_slalom(pdet.detect(pkt.depth_frame, pkt.imu), ost)
                if r is not None and r.applied:
                    applied_res = (r, rec)
                    break

            assert applied_res is not None, f"Reloc did not fire on {kind}"
            res, rec = applied_res
            gx, gy, gyaw = float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.rpy_rad[2])
            yaw_err_deg = math.degrees(abs(wrap_angle(res.map_body.yaw - gyaw)))
            assert yaw_err_deg < 2.0, f"{kind} yaw_err={yaw_err_deg:.2f}deg"
            ux, uy = math.cos(syaw), math.sin(syaw)
            lon_err_cm = abs((res.map_body.x - gx) * ux + (res.map_body.y - gy) * uy) * 100.0
            assert lon_err_cm < 5.0, f"{kind} lon_err={lon_err_cm:.2f}cm"
            if res.dof_mode == RelocDofMode.FULL_3DOF:
                pos_err_cm = math.hypot(res.map_body.x - gx, res.map_body.y - gy) * 100.0
                assert pos_err_cm < 5.5, f"{kind} 3-DOF pos_err={pos_err_cm:.2f}cm"
    finally:
        bdet.close()
        rsdet.close()
        extdet.close()
        pdet.close()
        reloc.close()
        odom.close()
        adapter.close()
        runner.close()


@pytest.mark.skipif(not POLICY_ONNX.is_file(), reason="inputs/policy.onnx not available")
def test_workbench_reloc_and_seg9_ramp_done_standstill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    1. Workbench single-stage (bridge & stairs) snaps map_pose to GT after odom_offset injection while raw_odom stays drifted.
    2. Workbench full_course final segment (seg9_ramp_up -> platform_09) latches DONE + MISSION_COMPLETE,
       outputs strict (0, 0, 0) velocity, and holds stable on platform_09 for >= 10.0 s without falling!
    """
    import tools.workbench.sim_engine as sim_engine_mod

    eng = WorkbenchSimEngine(policy_onnx=POLICY_ONNX, initial_preset="bridge_e2w", start_paused=True)
    try:
        # Part A: Single-stage bridge & stairs reloc in WorkbenchSimEngine
        for preset_id, mode_name in (("bridge_e2w", "skill_bridge"), ("stairs_bottom", "skill_stairs")):
            eng.teleport(preset_id)
            eng.set_mode("manual")
            # Settle leg_odom to HEALTHY while stationary, then inject IMU/odom drift and run skill scan!
            for _ in range(12):
                eng.control("step")
            eng.set_fault({"action": "odom_offset_set", "dx": 0.16, "dy": -0.10, "dyaw_deg": 12.0})
            eng.set_mode(mode_name)
            for _ in range(25):
                eng.control("step")
            st = eng.get_state()
            assert st["reloc"]["applied_count"] >= 1, f"Workbench reloc failed on {preset_id}: reloc={st['reloc']} odom={st['odom_pose']}"
            assert st["drift"]["raw_d2_cm"] > 15.0
            assert abs(st["drift"]["raw_dyaw_deg"]) > 9.0
            assert st["drift"]["d2_cm"] < 5.5, f"{preset_id} corr d2={st['drift']['d2_cm']}"
            assert abs(st["drift"]["dyaw_deg"]) < 2.2, f"{preset_id} corr dyaw={st['drift']['dyaw_deg']}"
            eng.set_fault({"action": "clear_all"})
    finally:
        eng.close()

    # Part B: Genuine WorkbenchSimEngine full_course running seg9_ramp_up -> platform_09 -> DONE -> 10s standstill
    cfg = yaml.safe_load(DEFAULT_COURSE_YAML.read_text(encoding="utf-8"))
    seg9_cfg = dict(cfg)
    seg9_cfg["start_nominal"] = [-6.20, -0.02, -90.0]
    seg9_cfg["stages"] = [cfg["stages"][-1]]
    seg9_yaml = tmp_path / "seg9_only.yaml"
    seg9_yaml.write_text(yaml.safe_dump(seg9_cfg, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(sim_engine_mod, "DEFAULT_FULL_LOOP_YAML", seg9_yaml)

    eng2 = WorkbenchSimEngine(policy_onnx=POLICY_ONNX, initial_preset="ramp_bottom_up", start_paused=True)
    try:
        eng2.set_active_views(["d435i_depth"])
        # Switch to full_course, then teleport to ramp_bottom_up so robot starts cleanly at seg9
        eng2.set_mode("full_course")
        eng2.teleport("ramp_bottom_up")

        reached_done = False
        for _ in range(1800):
            eng2.control("step")
            st = eng2.get_state()
            if st["fsm_state"] == "DONE" and st["mission_state"] == "MISSION_COMPLETE":
                reached_done = True
                break
            assert st["mission_state"] != "SAFETY_HOLD", f"Unexpected hold: {st['hold_reason']}"
        assert reached_done, "Workbench full_course seg9_ramp_up did not reach DONE / MISSION_COMPLETE"

        # Hold >= 10.0 s (500 ticks @ 50 Hz) after DONE and verify strict zero cmd + no fall on platform_09
        for _ in range(500):
            eng2.control("step")
            st = eng2.get_state()
            assert st["fsm_state"] == "DONE"
            assert st["mission_state"] == "MISSION_COMPLETE"
            assert st["cmd"]["vx"] == pytest.approx(0.0, abs=1e-6)
            assert st["cmd"]["vy"] == pytest.approx(0.0, abs=1e-6)
            assert st["cmd"]["wz"] == pytest.approx(0.0, abs=1e-6)
            gt = st["gt_pose"]
            assert -6.65 <= gt["x"] <= -5.75, f"Robot drifted X off platform_09: {gt}"
            assert -2.45 <= gt["y"] <= -1.55, f"Robot drifted Y off platform_09: {gt}"
            assert gt["z"] > 0.55, f"Robot fell off platform_09: {gt}"
            assert not any("FALLEN" in e for e in st.get("abnormal_contacts", []))
    finally:
        eng2.close()


@pytest.mark.skipif(not POLICY_ONNX.is_file(), reason="inputs/policy.onnx not available")
def test_combined_large_drift_and_d435i_nominal_noise_bridge_and_stairs() -> None:
    """
    Combined stress regression: simultaneous large IMU/Odom drift (+15 cm, -10 cm, +12 deg)
    AND real nonlinear d435i_nominal depth noise on BOTH narrow_bridge and stairs.
    Verifies:
      1) Visual scan snaps map->odom back to ground truth (< 4.0 cm / < 2.0 deg);
      2) Full closed-loop traversal under persistent drift + d435i_nominal noise completes
         with 0 falls and verified physical exit clearance.
    """
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene="robocon2027",
        camera_cfg=CameraConfig.from_yaml(CAMERA_YAML),
        enable_camera=True,
    )
    bdet = CppBridgeDetector(BridgeDetectorConfig.from_yaml(BRIDGE_DET_YAML))
    rsdet = CppRampStairsDetector()
    odom = CppLegOdomEstimator()
    reloc = ArenaObstacleRelocalizer()
    truth = TruthLogger(purpose="evaluation_only")

    dx_drift, dy_drift, dyaw_drift_deg = 0.15, -0.10, 12.0
    scenarios = [
        ("narrow_bridge", 1, (0.58, 2.00, 0.306, 180.0)),
        ("stairs", 3, (-3.00, -2.00, 0.306, 180.0)),
    ]

    try:
        for name, sc_id, (sx, sy, sz, syaw_deg) in scenarios:
            syaw = math.radians(syaw_deg)
            ncfg = D435iNoiseConfig.from_preset(
                "d435i_nominal", seed=202707, scenario_id=sc_id, trial_id=0, backend="opencv"
            )
            adapter = make_sensor_adapter(runner, ncfg, include_rgb_for_vis=False)
            try:
                odom.reset()
                bdet.reset()
                rsdet.reset()
                adapter.reset(spawn_pos=(sx, sy, sz), spawn_quat_wxyz=_yaw_quat(syaw), clear_command=True)
                ost_raw = None
                for i in range(16):
                    pkt = adapter.step(VelocityCmd(), capture_camera_override=(i == 15))
                    ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
                assert ost_raw is not None
                rec0 = truth.record_from_runner(runner)
                init_T = Pose2D(float(sx), float(sy), float(syaw))
                reloc.reset(init_T)

                # Confirm large pre-reloc drift (~12+ cm, >10 deg) using nominal spawn prior (zero GT init)
                pre_pose = init_T.compose(odom_state_to_pose2d(_inject_drift(ost_raw, dx_drift, dy_drift, dyaw_drift_deg)))
                assert math.hypot(pre_pose.x - float(rec0.pos_world_m[0]), pre_pose.y - float(rec0.pos_world_m[1])) > 0.11
                assert math.degrees(abs(wrap_angle(pre_pose.yaw - float(rec0.rpy_rad[2])))) > 10.0

                # 1) Stopped visual scan under simultaneous large drift + d435i_nominal noise
                applied_res = None
                for _ in range(55):
                    pkt = adapter.step(VelocityCmd())
                    ost = _inject_drift(odom.update(ProprioPacket.from_sensor_packet(pkt)), dx_drift, dy_drift, dyaw_drift_deg)
                    rec = truth.record_from_runner(runner)
                    if pkt.depth_frame is None:
                        continue
                    if name == "narrow_bridge":
                        r = reloc.observe_bridge(bdet.detect(pkt.depth_frame, pkt.imu), ost)
                    else:
                        r = reloc.observe_ramp_stairs(rsdet.detect(pkt.depth_frame, pkt.imu), ost)
                    if r is not None and r.applied:
                        applied_res = (r, rec)
                        break

                assert applied_res is not None, f"Combined drift+noise reloc failed to fire on {name}"
                res, rec = applied_res
                gx, gy, gyaw = float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.rpy_rad[2])
                yaw_err_deg = math.degrees(abs(wrap_angle(res.map_body.yaw - gyaw)))
                ux, uy = math.cos(syaw), math.sin(syaw)
                lon_err_cm = abs((res.map_body.x - gx) * ux + (res.map_body.y - gy) * uy) * 100.0
                pos_err_cm = math.hypot(res.map_body.x - gx, res.map_body.y - gy) * 100.0
                assert yaw_err_deg < 2.0, f"{name} combined yaw_err={yaw_err_deg:.2f}deg >= 2.0deg"
                assert lon_err_cm < 4.0, f"{name} combined lon_err={lon_err_cm:.2f}cm >= 4.0cm"
                if res.dof_mode == RelocDofMode.FULL_3DOF:
                    assert pos_err_cm < 4.0, f"{name} combined 3-DOF pos_err={pos_err_cm:.2f}cm >= 4.0cm"

                # 2) Full closed-loop traverse under persistent drift + continuous d435i_nominal noise
                fell = False
                traversed = False
                if name == "narrow_bridge":
                    skill = NarrowBridgeSkill(
                        detector_cfg=BridgeDetectorConfig.from_yaml(BRIDGE_DET_YAML),
                        fsm_cfg=BridgeFsmConfig.from_yaml(BRIDGE_FSM_YAML, tracker_yaml_path=TRACKER_YAML),
                    )
                    try:
                        cmd = VelocityCmd()
                        for _ in range(1350):
                            pkt = adapter.step(cmd)
                            ost = _inject_drift(odom.update(ProprioPacket.from_sensor_packet(pkt)), dx_drift, dy_drift, dyaw_drift_deg)
                            rec = truth.record_from_runner(runner)
                            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                                fell = True
                                break
                            out = skill.step(pkt, ost)
                            cmd = out.fsm_out.cmd
                            if out.fsm_out.skill_completed:
                                traversed = True
                                break
                            if out.fsm_out.state.name in ("HOLD", "FAILED"):
                                break
                    finally:
                        skill.close()
                else:
                    mgr = CppMissionManager(
                        [MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=False, timeout_s=30.0)]
                    )
                    try:
                        cmd = VelocityCmd()
                        for _ in range(1200):
                            pkt = adapter.step(cmd)
                            ost = _inject_drift(odom.update(ProprioPacket.from_sensor_packet(pkt)), dx_drift, dy_drift, dyaw_drift_deg)
                            rec = truth.record_from_runner(runner)
                            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                                fell = True
                                break
                            mout = mgr.step(pkt, ost)
                            cmd = mout.cmd
                            if mout.mission_state == MissionState.MISSION_COMPLETE:
                                traversed = True
                                break
                            if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                                break
                    finally:
                        mgr.close()

                assert not fell, f"{name} fell during combined drift+noise traverse!"
                assert traversed, f"{name} failed to complete combined drift+noise traverse!"
                assert arena_exit_reached(name, rec.pos_world_m), f"{name} did not physically clear exit: {rec.pos_world_m}"
            finally:
                adapter.close()
    finally:
        bdet.close()
        rsdet.close()
        reloc.close()
        odom.close()
        runner.close()


def test_reloc_2dof_moving_multiframe_zero_transverse_leak() -> None:
    """Blocker #2 regression: 2-DOF multi-frame commit under robot motion + yaw jitter MUST have 0.000 mm transverse leak."""
    reloc = ArenaObstacleRelocalizer()
    try:
        for name, step_dt, vx, vy, yaws_deg in [
            ("zero", 0.04, 0.0, 0.0, [0.0, 0.0, 0.0]),
            ("normal", 0.04, 0.15, 0.0, [0.0, 0.0, 0.0]),
            ("sparse", 0.60, 0.15, 0.0, [0.0, 0.0, 0.0]),
            ("yaw_jitter", 0.04, 0.0, 0.0, [0.0, 1.5, -1.5]),
        ]:
            reloc.reset(Pose2D(6.0, 1.0, 0.0))
            res = None
            body_before = None
            # Static physical obstacle fixed in odom at (0.90, 0.25, -15 deg) while robot moves
            static_feat_o = Pose2D(0.90, 0.25, math.radians(-15.0))
            for k in range(3):
                t_k = 1.0 + step_dt * k
                ox = vx * step_dt * k
                oy = vy * step_dt * k
                oyaw = math.radians(yaws_deg[k])
                ost = _mk_odom(x=ox, y=oy, yaw=oyaw, vx=vx, sim_time_s=t_k)
                body_before = reloc.compose_map_body(ost)
                res = reloc.observe_locked_feature(
                    sim_time_s=t_k,
                    feature_odom=static_feat_o,
                    prior_map=Pose2D(7.0, 1.0, math.radians(-15.0)),
                    odom_state=ost,
                    dof_mode=RelocDofMode.LON_YAW_2DOF,
                    landmark_id=8,
                    source_name=f"test_2dof_{name}",
                )
            assert res is not None and res.applied and body_before is not None, f"2-DOF {name} failed to commit"
            # Prior transverse normal vector is (-sin(-15deg), cos(-15deg))
            pyaw = math.radians(-15.0)
            nx, ny = -math.sin(pyaw), math.cos(pyaw)
            delta_t_mm = ((res.map_body.x - body_before.x) * nx + (res.map_body.y - body_before.y) * ny) * 1e3
            assert abs(delta_t_mm) < 1e-6, f"2-DOF {name} leaked transverse coordinate: {delta_t_mm:.6f} mm"
    finally:
        reloc.close()


def test_full_loop_no_synthetic_seg4_votes_and_honors_yaml_yaw_cap() -> None:
    """Blocker #3 regression: strictly honors YAML reloc_max_yaw_innov_deg=18.0, rejects future stamps, zero synthetic seg4 votes."""
    from types import SimpleNamespace
    import yaml
    from scripts import run_full_loop_demo as fl
    from tests.test_stage7_relay import _mk_packet

    cfg_raw = yaml.safe_load(fl.DEFAULT_COURSE_YAML.read_text(encoding="utf-8"))
    yaml_yaw_cap = float(cfg_raw["odom_policy"]["reloc_max_yaw_innov_deg"])
    ctrl = fl.FullLoopController(cfg_raw, start_pose_override=(0.0, 0.0, 0.0))
    try:
        assert ctrl.reloc._core.config.max_drift_yaw_deg == pytest.approx(yaml_yaw_cap, abs=1e-9)

        # Single non-depth tick on seg4 MISSION_COMPLETE MUST NOT fabricate synthetic votes or commit reloc!
        ctrl._start_stage(3, 9.0)
        ctrl.subphase = "TRAVERSE_SKILL"
        ctrl._active_mgr = SimpleNamespace(
            step=lambda *args: SimpleNamespace(
                active_target_locked=True,
                active_skill_state=fl.BridgeFsmState.NEXT,
                mission_state=MissionState.MISSION_COMPLETE,
                active_anchor_odom=(2.65, -2.0, 0.0),
                active_axis_yaw_odom=0.5 * math.pi,
            ),
            close=lambda: None,
        )
        ctrl.step(_mk_packet(10.0, 500, None), _mk_odom(x=5.8, y=0.26, yaw=0.5 * math.pi, sim_time_s=10.0))
        assert ctrl.reloc.applied_count == 0, "Seg 4 exit fabricated a synthetic reloc commit without depth!"

        # 17 deg accepted vs 19 deg rejected when YAML cap is 18.0 deg
        ctrl.reloc.reset(Pose2D(0.0, 0.0, 0.0))
        r17 = None
        for k in range(3):
            t_k = 10.5 + 0.04 * k
            ost = _mk_odom(x=0.0, y=0.0, yaw=0.0, sim_time_s=t_k)
            r17 = ctrl.reloc.observe_locked_feature(
                sim_time_s=t_k,
                feature_odom=Pose2D(1.0, 0.0, math.radians(17.0)),
                prior_map=Pose2D(1.0, 0.0, 0.0),
                odom_state=ost,
                dof_mode=RelocDofMode.FULL_3DOF,
                landmark_id=1,
            )
        assert r17 is not None and r17.applied, "17 deg yaw innovation should be accepted under 18.0 deg cap"

        ctrl.reloc.reset(Pose2D(0.0, 0.0, 0.0))
        for k in range(3):
            t_k = 11.0 + 0.04 * k
            ost = _mk_odom(x=0.0, y=0.0, yaw=0.0, sim_time_s=t_k)
            r19 = ctrl.reloc.observe_locked_feature(
                sim_time_s=t_k,
                feature_odom=Pose2D(1.0, 0.0, math.radians(19.0)),
                prior_map=Pose2D(1.0, 0.0, 0.0),
                odom_state=ost,
                dof_mode=RelocDofMode.FULL_3DOF,
                landmark_id=1,
            )
            assert not r19.applied and r19.status == RelocStatus.REJECTED_PRIOR_SECTOR

        # Default config (22.0 deg cap): 21 deg accepted vs 23 deg rejected
        def_reloc = ArenaObstacleRelocalizer()
        try:
            def_reloc.reset(Pose2D(0.0, 0.0, 0.0))
            r21 = None
            for k in range(3):
                t_k = 1.0 + 0.04 * k
                r21 = def_reloc.observe_locked_feature(
                    sim_time_s=t_k,
                    feature_odom=Pose2D(1.0, 0.0, math.radians(21.0)),
                    prior_map=Pose2D(1.0, 0.0, 0.0),
                    odom_state=_mk_odom(x=0.0, y=0.0, yaw=0.0, sim_time_s=t_k),
                    dof_mode=RelocDofMode.FULL_3DOF,
                    landmark_id=1,
                )
            assert r21 is not None and r21.applied, "21 deg should be accepted under default 22.0 deg cap"
            def_reloc.reset(Pose2D(0.0, 0.0, 0.0))
            r23 = def_reloc.observe_locked_feature(
                sim_time_s=2.0,
                feature_odom=Pose2D(1.0, 0.0, math.radians(23.0)),
                prior_map=Pose2D(1.0, 0.0, 0.0),
                odom_state=_mk_odom(x=0.0, y=0.0, yaw=0.0, sim_time_s=2.0),
                dof_mode=RelocDofMode.FULL_3DOF,
                landmark_id=1,
            )
            assert not r23.applied and r23.status == RelocStatus.REJECTED_PRIOR_SECTOR
        finally:
            def_reloc.close()

        # Synthetic future timestamp (obs.sim_time_s > odom.sim_time_s) MUST be rejected
        ost_now = _mk_odom(x=0.0, y=0.0, yaw=0.0, sim_time_s=12.0)
        r_fut = ctrl.reloc.observe_locked_feature(
            sim_time_s=12.01,
            feature_odom=Pose2D(1.0, 0.0, 0.0),
            prior_map=Pose2D(1.0, 0.0, 0.0),
            odom_state=ost_now,
            dof_mode=RelocDofMode.FULL_3DOF,
            landmark_id=1,
        )
        assert not r_fut.applied and r_fut.status == RelocStatus.REJECTED_DUPLICATE_STAMP

        # Gate 0 strict clock validation: odom_time in (0.0, -1.0, NaN, +Inf) and obs_time in (0.0, -1.0, NaN)
        for bad_t in (0.0, -1.0, float("nan"), float("inf")):
            ctrl.reloc.reset(Pose2D(0.0, 0.0, 0.0))
            for k in (1, 2, 3):
                r_bad = ctrl.reloc.observe_locked_feature(
                    sim_time_s=0.01 * k,
                    feature_odom=Pose2D(0.8, 0.0, 0.0),
                    prior_map=Pose2D(1.0, 0.0, 0.0),
                    odom_state=_mk_odom(x=0.0, y=0.0, yaw=0.0, sim_time_s=bad_t),
                    dof_mode=RelocDofMode.FULL_3DOF,
                    landmark_id=2,
                )
                assert not r_bad.applied and r_bad.status == RelocStatus.REJECTED_ODOM_UNHEALTHY
            assert ctrl.reloc.applied_count == 0
            assert ctrl.reloc.T_map_odom == Pose2D(0.0, 0.0, 0.0)

        for bad_obs_t in (0.0, -1.0, float("nan")):
            ctrl.reloc.reset(Pose2D(0.0, 0.0, 0.0))
            r_bad_obs = ctrl.reloc.observe_locked_feature(
                sim_time_s=bad_obs_t,
                feature_odom=Pose2D(0.8, 0.0, 0.0),
                prior_map=Pose2D(1.0, 0.0, 0.0),
                odom_state=_mk_odom(x=0.0, y=0.0, yaw=0.0, sim_time_s=1.0),
                dof_mode=RelocDofMode.FULL_3DOF,
                landmark_id=2,
            )
            assert not r_bad_obs.applied and r_bad_obs.status == RelocStatus.REJECTED_DUPLICATE_STAMP
            assert ctrl.reloc.applied_count == 0
            assert ctrl.reloc.T_map_odom == Pose2D(0.0, 0.0, 0.0)
    finally:
        ctrl.close()


@pytest.mark.skipif(not POLICY_ONNX.is_file(), reason="inputs/policy.onnx not available")
def test_workbench_reloc_init_invariant_to_truthlogger_tamper() -> None:
    """Blocker #4 regression: WorkbenchSimEngine._reloc init & 15-tick state MUST be 100% invariant to TruthLogger tamper."""
    from dataclasses import replace as dc_replace
    from tools.workbench.sim_engine import WorkbenchSimEngine

    orig = TruthLogger.record_from_runner
    snapshots = []
    try:
        for dx in (0.0, 0.25):
            def _tampered(self, runner, _dx=dx):
                rec = orig(self, runner)
                if rec.sim_time_s < 0.03:
                    return dc_replace(rec, pos_world_m=rec.pos_world_m + np.array([_dx, 0.0, 0.0], dtype=np.float64))
                return rec

            TruthLogger.record_from_runner = _tampered
            eng = WorkbenchSimEngine(policy_onnx=POLICY_ONNX, initial_preset="bridge_e2w", start_paused=True)
            try:
                eng.teleport("bridge_e2w")
                eng.set_mode("manual")
                t0 = eng._reloc.T_map_odom
                for _ in range(15):
                    eng.control("step")
                st = eng.get_state()["reloc"]
                snapshots.append(((t0.x, t0.y, t0.yaw), st))
            finally:
                eng.close()
    finally:
        TruthLogger.record_from_runner = orig

    assert snapshots[0][0] == snapshots[1][0], f"TruthLogger leaked into _reloc init: {snapshots[0][0]} vs {snapshots[1][0]}"
    assert snapshots[0][1] == snapshots[1][1], f"TruthLogger leaked into 15-tick reloc state: {snapshots[0][1]} vs {snapshots[1][1]}"


@pytest.mark.skipif(not POLICY_ONNX.is_file(), reason="inputs/policy.onnx not available")
def test_single_sided_clipped_ramp_stairs_downgrades_to_2dof() -> None:
    """Blocker #5 regression: single-sided FOV/NaN clipping MUST downgrade ramp/stairs reloc to LON_YAW_2DOF (0.000 mm lateral shift)."""
    from dataclasses import replace as dc_replace

    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene="robocon2027",
        camera_cfg=CameraConfig.from_yaml(CAMERA_YAML),
        enable_camera=True,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    det = CppRampStairsDetector()
    reloc = ArenaObstacleRelocalizer()
    try:
        adapter.reset(spawn_pos=(-3.0, -2.0, 0.306), spawn_quat_wxyz=_yaw_quat(math.pi), clear_command=True)
        pkt = None
        for _ in range(20):
            pkt = adapter.step(VelocityCmd(), capture_camera_override=True)
        assert pkt is not None and pkt.depth_frame is not None
        df = pkt.depth_frame

        for cut in (124, 136, 140, 144, 150):
            d = df.depth_m.copy()
            d[:, :cut] = np.nan
            v = df.valid_mask.copy()
            v[:, :cut] = False
            det.reset()
            reloc.reset(Pose2D(-3.0, -2.0, math.pi))
            res = None
            obs = None
            for j in range(3):
                t_j = 1.0 + 0.04 * j
                obs = det.detect(
                    dc_replace(df, depth_m=d, valid_mask=v, sim_time_s=t_j, step_index=j + 1),
                    dc_replace(pkt.imu, sim_time_s=t_j, step_index=j + 1),
                )
                res = reloc.observe_ramp_stairs(obs, _mk_odom(sim_time_s=t_j))
            assert obs is not None and obs.verdict == EvidenceStatus.PASS
            assert not (obs.left_edge_visible and obs.right_edge_visible), f"cut={cut} falsely reported both edges visible"
            assert res is not None and res.dof_mode == RelocDofMode.LON_YAW_2DOF, f"cut={cut} did not downgrade to 2-DOF"
            assert abs(res.delta_y_m) < 1e-9, f"cut={cut} leaked lateral shift: {res.delta_y_m * 1e3:.3f} mm"

        # 3D lateral camera-ray clipping (exact Codex clip_live.py: (cx-u)*z/fx > +0.34 m on stairs_up & > +0.32 m on ramp_up)
        fx, cx = float(df.K[0, 0]), float(df.K[0, 2])
        uu = np.arange(df.width, dtype=np.float32)[None, :]
        for lim in (0.32, 0.34, 0.36):
            y_left = (cx - uu) * df.depth_m / fx
            drop = np.isfinite(y_left) & (y_left > lim)
            d = df.depth_m.copy()
            v = df.valid_mask.copy()
            d[drop] = np.nan
            v[drop] = False
            det.reset()
            reloc.reset(Pose2D(-3.0, -2.0, math.pi))
            res = None
            obs = None
            for j in range(3):
                t_j = 2.0 + 0.04 * j
                obs = det.detect(
                    dc_replace(df, depth_m=d, valid_mask=v, sim_time_s=t_j, step_index=j + 1),
                    dc_replace(pkt.imu, sim_time_s=t_j, step_index=j + 1),
                )
                res = reloc.observe_ramp_stairs(obs, _mk_odom(sim_time_s=t_j))
            assert obs is not None and obs.verdict == EvidenceStatus.PASS
            assert not obs.left_edge_visible and obs.right_edge_visible, f"3D clip +{lim}m bad edges: {obs.left_edge_visible}/{obs.right_edge_visible}"
            assert res is not None and res.dof_mode == RelocDofMode.LON_YAW_2DOF
            assert abs(res.delta_y_m) < 1e-9

        # Same 3D lateral clip on ramp_up (+0.32 m)
        adapter.reset(spawn_pos=(-6.20, -0.14, 0.306), spawn_quat_wxyz=_yaw_quat(math.radians(-90.0)), clear_command=True)
        pkt_r = None
        for _ in range(20):
            pkt_r = adapter.step(VelocityCmd(), capture_camera_override=True)
        assert pkt_r is not None and pkt_r.depth_frame is not None
        df_r = pkt_r.depth_frame
        y_left_r = (float(df_r.K[0, 2]) - uu) * df_r.depth_m / float(df_r.K[0, 0])
        drop_r = np.isfinite(y_left_r) & (y_left_r > 0.32)
        d_r, v_r = df_r.depth_m.copy(), df_r.valid_mask.copy()
        d_r[drop_r] = np.nan
        v_r[drop_r] = False
        det.reset()
        obs_r = det.detect(dc_replace(df_r, depth_m=d_r, valid_mask=v_r, sim_time_s=3.0, step_index=1), dc_replace(pkt_r.imu, sim_time_s=3.0, step_index=1))
        assert obs_r.verdict == EvidenceStatus.PASS and (not obs_r.left_edge_visible) and obs_r.right_edge_visible
    finally:
        reloc.close()
        det.close()
        adapter.close()
        runner.close()


def test_observe_pole_slalom_rejects_slow_moving_decoy_pairs() -> None:
    """Blocker #6 regression: moving 2-pole decoys (0.25/0.50/1.0/1.5 m/s) produce 0 reloc commits while static v=0 commits."""
    from tests.test_stage7_relay import _mk_packet, _render_cylinders_depth

    det = CppPoleSlalomDetector()
    reloc = ArenaObstacleRelocalizer()
    try:
        for speed in (0.0, 0.25, 0.50, 1.0, 1.5):
            det.reset()
            reloc.reset(Pose2D(2.26, -2.0, 0.0))
            applied = False
            for j in range(8):
                t_j = 1.0 + 0.04 * j
                df = _render_cylinders_depth(
                    [(1.04 + 0.9 * k, 0.10 + 0.04 * j * speed, 0.05, 0.10) for k in range(2)],
                    w=424,
                    h=240,
                    step_index=j + 1,
                    sim_time_s=t_j,
                )
                obs = det.detect(df, _mk_packet(t_j, j + 1, df).imu)
                res = reloc.observe_pole_slalom(obs, _mk_odom(sim_time_s=t_j))
                if res is not None and res.applied:
                    applied = True
                    break
            if speed == 0.0:
                assert applied, "Static 2-pole pair failed to relocalize within 8 frames"
            else:
                assert not applied, f"Moving 2-pole decoy at {speed} m/s falsely triggered relocalization!"
    finally:
        reloc.close()
        det.close()


def test_gate0_rejects_sub_microsecond_future_and_same_odom_multi_votes() -> None:
    """Gate 0 regression: zero-tolerance future stamps (+0.2us/+1.0us) & same-odom sub-ms multi-votes produce 0 commits."""
    reloc = ArenaObstacleRelocalizer()
    try:
        t0 = Pose2D(0.08, -0.02, 0.0)

        # 1) Any positive lead over odom clock (even +0.2 us or +1.0 us) must be rejected with 0 commits.
        for delta_s in (1e-2, 1.01e-6, 1e-6, 2e-7):
            reloc.reset(t0)
            for k in range(1, 4):
                od_t = 1.0 + 0.04 * k
                res = reloc.observe_locked_feature(
                    sim_time_s=od_t + delta_s,
                    feature_odom=Pose2D(0.80, 0.0, 0.0),
                    prior_map=Pose2D(1.08, -0.02, 0.0),
                    odom_state=_mk_odom(sim_time_s=od_t),
                    dof_mode=RelocDofMode.FULL_3DOF,
                    landmark_id=3,
                    det_confidence=0.95,
                    fit_rms_m=0.005,
                )
                assert res.status == RelocStatus.REJECTED_DUPLICATE_STAMP and not res.applied
            assert reloc.applied_count == 0 and reloc.T_map_odom == t0

        # 2) Same fixed odom tick t=1.0 with 3 sub-microsecond future or sub-ms non-future stamps -> 0 commits.
        for stamps in ((1.00000025, 1.00000050, 1.00000075), (0.99999925, 0.99999950, 0.99999975)):
            reloc.reset(t0)
            for st in stamps:
                res = reloc.observe_locked_feature(
                    sim_time_s=st,
                    feature_odom=Pose2D(0.80, 0.0, 0.0),
                    prior_map=Pose2D(1.08, -0.02, 0.0),
                    odom_state=_mk_odom(sim_time_s=1.0),
                    dof_mode=RelocDofMode.FULL_3DOF,
                    landmark_id=3,
                    det_confidence=0.95,
                    fit_rms_m=0.005,
                )
                assert not res.applied
            assert reloc.applied_count == 0 and reloc.T_map_odom == t0
    finally:
        reloc.close()
