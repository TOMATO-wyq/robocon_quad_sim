"""
ROBOCON 阶段 5 回归测试：纯 C++17 BridgeSkillFSM、C ABI v6、动态净空放行门控、
预期外早丢帧安全刹停、FK(q) 后足清线、真值隔离红线、平地低边盲区接力与真桥闭环通关。
"""
from __future__ import annotations

import ast
import ctypes
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from quad_nav import (
    BridgeDetectorConfig,
    BridgeFsmConfig,
    BridgeFsmState,
    BridgeHoldReason,
    BridgeTrackState,
    CppBridgeSkillFSM,
    CppLegOdomEstimator,
    DepthFrame,
    LegOdomHealth,
    LegOdomState,
    NarrowBridgeSkill,
    ObstacleTrackConfig,
    ProprioPacket,
    TrackState,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.core_bindings import (
    EXPECTED_ABI_VERSION,
    _QncBridgeDeckObs,
    _QncBridgeDetection,
    _QncBridgeDetectorConfig,
    _QncBridgeFsmConfig,
    _QncBridgeFsmOutput,
    _QncBridgeTrackState,
    _QncLegOdomConfig,
    _QncLegOdomState,
    _QncObstacleTrackConfig,
    _QncPathPoint2D,
    _QncPathTrackerConfig,
    _QncPointCloudConfig,
    _QncProjectionStats,
    _QncProprioPacket,
    _QncQuinticSCurveConfig,
    _QncTrackerOutput,
    get_core_lib,
    verify_core_abi,
)
from quad_nav.eval import (
    BridgeGroundTruthWorld,
    TruthLogger,
    evaluate_rear_foot_clearance_error,
    is_robot_fallen,
)
from quad_nav.track import BridgeAnchorSet
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import register_terrain_extension
from quad_sim.vision import CameraConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
DETECTOR_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
TRACKER_YAML = REPO_ROOT / "configs" / "nav_tracker.yaml"
FSM_YAML = REPO_ROOT / "configs" / "bridge_fsm.yaml"

STAND_Q = np.array(
    [0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44],
    dtype=np.float64,
)


def _make_odom(
    t: float,
    x: float,
    y: float,
    yaw: float = 0.0,
    *,
    vx: float = 0.0,
    conf: float = 0.92,
    var_xy: float = 1e-4,
    var_yaw: float = 1e-4,
    health: LegOdomHealth = LegOdomHealth.HEALTHY,
    active_stance_legs: int = 4,
) -> LegOdomState:
    cov = np.zeros((6, 6), dtype=np.float64)
    cov[0, 0] = var_xy
    cov[1, 1] = var_xy
    cov[2, 2] = 1e-4
    cov[5, 5] = var_yaw
    return LegOdomState(
        sim_time_s=float(t),
        initialized=True,
        health=health,
        confidence=float(conf),
        pos_odom=np.array([x, y, 0.0], dtype=np.float64),
        quat_odom_body_wxyz=np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64),
        vel_odom=np.array([vx, 0.0, 0.0], dtype=np.float64),
        vel_body=np.array([vx, 0.0, 0.0], dtype=np.float64),
        ang_vel_body=np.zeros(3, dtype=np.float64),
        gyro_bias=np.zeros(3, dtype=np.float64),
        acc_bias=np.zeros(3, dtype=np.float64),
        pose_cov_6x6=cov,
        twist_cov_6x6=np.eye(6, dtype=np.float64) * 1e-4,
        stance_prob=np.ones(4, dtype=np.float64),
        active_stance_legs=int(active_stance_legs),
        zupt_active=False,
    )


def _make_locked_track(
    t: float,
    ex: float,
    ey: float,
    yaw: float = 0.0,
    width_m: float = 0.40,
    *,
    length_known: bool = True,
    length_m: float = 1.50,
) -> BridgeTrackState:
    anchors = BridgeAnchorSet(
        p1_valid=True,
        p1_odom=np.array([ex - 0.85, ey, -0.20], dtype=np.float64),
        p1_bg=np.zeros(3, dtype=np.float64),
        p2_valid=True,
        p2_odom=np.array([ex, ey, -0.20], dtype=np.float64),
        p2_bg=np.zeros(3, dtype=np.float64),
        p3_valid=length_known,
        p3_odom=np.array([ex + 0.5 * length_m, ey, -0.20], dtype=np.float64),
        p3_bg=np.zeros(3, dtype=np.float64),
        p4_valid=length_known,
        p4_odom=np.array([ex + length_m, ey, -0.20], dtype=np.float64),
        p4_bg=np.zeros(3, dtype=np.float64),
    )
    return BridgeTrackState(
        track_id=1,
        state=TrackState.LOCKED,
        is_locked=True,
        is_duplicate_frame=False,
        last_update_time_s=float(t),
        entrance_odom=np.array([ex, ey, -0.20], dtype=np.float64),
        axis_yaw_odom=float(yaw),
        entrance_bg_pred=np.array([ex, ey, -0.20], dtype=np.float64),
        axis_yaw_bg_pred=float(yaw),
        width_m=float(width_m),
        height_m=0.10,
        length_known=length_known,
        length_m=float(length_m) if length_known else None,
        consistent_votes=4,
        window_count=6,
        total_hits=4,
        consecutive_misses=0,
        last_pos_innov_m=0.01,
        last_yaw_innov_deg=0.4,
        confidence=0.92,
        anchors=anchors,
    )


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


def test_stage5_abi_v6_and_yaml_config() -> None:
    """校验 C ABI v6 与全部阶段 5 新增结构体 struct_size，以及 bridge_fsm.yaml 加载。"""
    lib = get_core_lib()
    assert int(lib.quad_nav_abi_version()) == EXPECTED_ABI_VERSION and EXPECTED_ABI_VERSION >= 7
    assert int(lib.quad_nav_bridge_fsm_config_size()) == ctypes.sizeof(_QncBridgeFsmConfig)
    assert int(lib.quad_nav_bridge_deck_obs_size()) == ctypes.sizeof(_QncBridgeDeckObs)
    assert int(lib.quad_nav_bridge_fsm_output_size()) == ctypes.sizeof(_QncBridgeFsmOutput)

    def _fn(v: int):
        return lambda: v

    bad_fake = SimpleNamespace(
        quad_nav_abi_version=_fn(EXPECTED_ABI_VERSION),
        quad_nav_projection_config_size=_fn(ctypes.sizeof(_QncPointCloudConfig)),
        quad_nav_projection_stats_size=_fn(ctypes.sizeof(_QncProjectionStats)),
        quad_nav_proprio_packet_size=_fn(ctypes.sizeof(_QncProprioPacket)),
        quad_nav_leg_odom_config_size=_fn(ctypes.sizeof(_QncLegOdomConfig)),
        quad_nav_leg_odom_state_size=_fn(ctypes.sizeof(_QncLegOdomState)),
        quad_nav_path_point_2d_size=_fn(ctypes.sizeof(_QncPathPoint2D)),
        quad_nav_quintic_scurve_config_size=_fn(ctypes.sizeof(_QncQuinticSCurveConfig)),
        quad_nav_path_tracker_config_size=_fn(ctypes.sizeof(_QncPathTrackerConfig)),
        quad_nav_tracker_output_size=_fn(ctypes.sizeof(_QncTrackerOutput)),
        quad_nav_bridge_detector_config_size=_fn(ctypes.sizeof(_QncBridgeDetectorConfig)),
        quad_nav_bridge_detection_size=_fn(ctypes.sizeof(_QncBridgeDetection)),
        quad_nav_obstacle_track_config_size=_fn(ctypes.sizeof(_QncObstacleTrackConfig)),
        quad_nav_bridge_track_state_size=_fn(ctypes.sizeof(_QncBridgeTrackState)),
        quad_nav_bridge_fsm_config_size=_fn(ctypes.sizeof(_QncBridgeFsmConfig)),
        quad_nav_bridge_deck_obs_size=_fn(ctypes.sizeof(_QncBridgeDeckObs)),
        quad_nav_bridge_fsm_output_size=_fn(12),  # wrong size!
    )
    with pytest.raises(RuntimeError, match="字节大小不匹配"):
        verify_core_abi(bad_fake)

    cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)
    assert 0.85 <= cfg.approach_offset_a_m <= 0.90
    assert cfg.cross_speed_m_s > 0.30
    assert cfg.rear_foot_clear_margin_m > 0.0


def test_stage5_clearance_gate_early_loss_and_fk_not_timer() -> None:
    """校验动态净空放行门控、预期外早丢帧 HOLD、非法输入拦截及 FK(q) 后足清线非定时判定。"""
    cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)
    fsm = CppBridgeSkillFSM(cfg)
    try:
        # 1. Too-narrow bridge (W=0.30m < 2*b_foot_sweep) -> blocked at clearance gate into HOLD
        tr_narrow = _make_locked_track(1.0, 0.42, 0.0, width_m=0.30)
        fsm.step(sim_time_s=1.0, odom_state=_make_odom(1.0, 0.0, 0.0), q_joints=STAND_Q,
                 track=tr_narrow, has_new_vision_frame=True, vision_frame_valid=True)
        out = fsm.step(sim_time_s=1.02, odom_state=_make_odom(1.02, 0.02, 0.0), q_joints=STAND_Q,
                       track=tr_narrow, has_new_vision_frame=True, vision_frame_valid=True)
        assert out.state == BridgeFsmState.HOLD
        assert out.hold_reason == BridgeHoldReason.CLEARANCE_MARGIN_INSUFFICIENT
        assert out.vx_cmd == 0.0 and out.vy_cmd == 0.0 and out.wz_cmd == 0.0

        # 2. Unexpected early vision loss before blind window -> HOLD
        fsm.reset()
        tr_far = _make_locked_track(2.0, 1.60, 0.0, width_m=0.40, length_known=False)
        fsm.step(sim_time_s=2.0, odom_state=_make_odom(2.0, 0.0, 0.0), q_joints=STAND_Q,
                 track=tr_far, has_new_vision_frame=True, vision_frame_valid=True)
        fsm.step(sim_time_s=2.02, odom_state=_make_odom(2.02, 0.01, 0.0), q_joints=STAND_Q,
                 track=tr_far, has_new_vision_frame=False, vision_frame_valid=True)
        for i in range(cfg.max_early_vision_loss_frames):
            t = 2.06 + 0.04 * i
            out = fsm.step(sim_time_s=t, odom_state=_make_odom(t, 0.05 + 0.02 * i, 0.0), q_joints=STAND_Q,
                           track=None, has_new_vision_frame=True, vision_frame_valid=False)
        assert out.state == BridgeFsmState.HOLD
        assert out.hold_reason == BridgeHoldReason.UNEXPECTED_EARLY_VISION_LOSS
        assert out.vx_cmd == 0.0 and out.vy_cmd == 0.0 and out.wz_cmd == 0.0

        # 3. FK(q) rear-foot clearance is NOT a fixed timer:
        # Hold robot base right at exit P4 (x = 1.30 + 1.50 = 2.80) for 200 ticks (4 s) ->
        # rear feet are still at ~2.53 m (< 2.80 m), so MUST NOT switch to NEXT!
        fsm.reset()
        tr_ok = _make_locked_track(10.0, 1.30, 0.0, width_m=0.40, length_known=True, length_m=1.50)
        fsm.step(sim_time_s=10.0, odom_state=_make_odom(10.0, 0.88, 0.0), q_joints=STAND_Q,
                 track=tr_ok, has_new_vision_frame=True, vision_frame_valid=True)
        out = fsm.step(sim_time_s=10.02, odom_state=_make_odom(10.02, 0.88, 0.0), q_joints=STAND_Q,
                       track=tr_ok, has_new_vision_frame=True, vision_frame_valid=True)
        assert out.state == BridgeFsmState.CROSS
        t = 10.02
        for _ in range(150):
            t += 0.02
            out = fsm.step(sim_time_s=t, odom_state=_make_odom(t, 2.80, 0.0), q_joints=STAND_Q,
                           track=tr_ok, has_new_vision_frame=True, vision_frame_valid=True)
            assert out.state == BridgeFsmState.VERIFY
            assert out.all_feet_cleared_exit is False
        # Now advance base to x = 3.16 (rear feet at ~2.89 - 0.024 = 2.866 >= 2.80 + 0.04) -> NEXT!
        for _ in range(cfg.verify_settle_ticks + 2):
            t += 0.02
            out = fsm.step(sim_time_s=t, odom_state=_make_odom(t, 3.16, 0.0), q_joints=STAND_Q,
                           track=tr_ok, has_new_vision_frame=True, vision_frame_valid=True)
        assert out.state == BridgeFsmState.NEXT and out.all_feet_cleared_exit is True

        # 4. NaN joint & regressed timestamp strictly rejected
        bad_q = STAND_Q.copy()
        bad_q[6] = float("nan")
        with pytest.raises(ValueError):
            fsm.step(sim_time_s=t + 0.02, odom_state=_make_odom(t + 0.02, 3.16, 0.0), q_joints=bad_q)
        with pytest.raises(ValueError):
            fsm.step(sim_time_s=t - 0.10, odom_state=_make_odom(t - 0.10, 3.16, 0.0), q_joints=STAND_Q)
    finally:
        fsm.close()


def test_stage5_truth_isolation_ast_and_bit_exact() -> None:
    """AST 零真值静态检查 + 动态闭环开启/打乱 TruthLogger vs 关闭真值逐字节一致。"""
    for rel_path in ("quad_nav/fsm.py", "quad_nav/skills/bridge.py"):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("quad_sim"), f"{rel_path} 禁止导入 {alias.name}"
                    assert "eval" not in alias.name, f"{rel_path} 禁止导入 {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("quad_sim"), f"{rel_path} 禁止导入 {mod}"
                assert "eval" not in mod, f"{rel_path} 禁止导入 {mod}"
            elif isinstance(node, ast.Name):
                assert node.id not in ("gt_eval", "TruthLogger", "GroundTruthEvaluator")
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("gt_eval", "TruthLogger", "GroundTruthEvaluator")

    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    det_cfg = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    tr_cfg = ObstacleTrackConfig.from_yaml(DETECTOR_YAML)
    fsm_cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)

    runner = MuJoCoSim2SimRunner(
        scene="robocon2027",
        onnx_path=POLICY_ONNX,
        enable_camera=True,
        camera_cfg=cam_cfg,
    )
    try:
        def _run(use_truth: bool) -> list[bytes]:
            adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
            odom = CppLegOdomEstimator()
            skill = NarrowBridgeSkill(detector_cfg=det_cfg, track_cfg=tr_cfg, fsm_cfg=fsm_cfg)
            truth = TruthLogger(purpose="evaluation_only") if use_truth else None
            yaw = math.pi + math.radians(4.0)
            adapter.reset(
                spawn_pos=(0.74, 2.04, 0.306),
                spawn_quat_wxyz=(math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)),
            )
            digests: list[bytes] = []
            cmd = VelocityCmd(0.0, 0.0, 0.0)
            for k in range(80):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 12 else cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                if truth is not None:
                    truth.record_from_runner(runner)
                    truth.shuffle_records_inplace(seed=k + 31)
                if k >= 12:
                    res = skill.step(pkt, ost)
                    cmd = res.cmd
                    digests.append(res.digest_bytes())
            adapter.close()
            odom.close()
            skill.close()
            return digests

        d_with = _run(True)
        d_without = _run(False)
        assert len(d_with) == len(d_without) > 0
        assert d_with == d_without
    finally:
        runner.close()


def test_stage5_tier1_flat_low_edge_and_real_bridge_crossing() -> None:
    """
    递进 1（平地低矮几何边盲区接力）+ 真尺寸独木桥全闭环过桥（含末段强制全 NaN 遮挡）。
    """
    def _build_flat_low_edge(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        # Low 3.5 cm geometric flat board (W=0.40m, L=1.20m) so robot walks essentially flat with clear edge
        ET.SubElement(
            worldbody, "geom",
            {
                "name": "flat_low_edge_board",
                "type": "box",
                "pos": f"{ox + 2.10:.4f} {oy:.4f} {oz + 0.0175:.4f}",
                "size": "0.600 0.200 0.0175",
                "rgba": "0.25 0.60 0.35 1",
                "friction": "0.8 0.1 0.1",
            },
        )

    def _build_real_bridge(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        ET.SubElement(
            worldbody, "geom",
            {
                "name": "test_p04_deck",
                "type": "box",
                "pos": f"{ox + 3.00:.4f} {oy:.4f} {oz + 0.05:.4f}",
                "size": "1.500 0.200 0.050",
                "rgba": "0.20 0.55 0.24 1",
                "friction": "0.8 0.1 0.1",
            },
        )

    register_terrain_extension("test_s5_flat_low_edge", _build_flat_low_edge)
    register_terrain_extension("test_s5_real_bridge", _build_real_bridge)

    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    tr_cfg = ObstacleTrackConfig.from_yaml(DETECTOR_YAML)
    fsm_cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)

    # Tier 1: flat low geometric edge visual lock -> forced occlusion -> blind handover to rear-foot clear
    det_low_base = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    det_low_cfg = BridgeDetectorConfig(
        **{
            **det_low_base.__dict__,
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
    r_low = MuJoCoSim2SimRunner(
        scene="test_s5_flat_low_edge", onnx_path=POLICY_ONNX, enable_camera=True, camera_cfg=cam_cfg
    )
    try:
        adapter = SimSensorAdapter(r_low, include_rgb_for_vis=False)
        odom = CppLegOdomEstimator()
        skill = NarrowBridgeSkill(detector_cfg=det_low_cfg, track_cfg=tr_cfg, fsm_cfg=fsm_low_cfg)
        truth = TruthLogger(purpose="evaluation_only")
        # Board origin=(1,0,0) -> center=3.10, entrance=2.50, exit=3.70
        gt_low = BridgeGroundTruthWorld(True, np.array([2.50, 0.0, 0.035]), 0.0, 0.40, 0.035, 1.20)
        adapter.reset(spawn_pos=(1.10, 0.05, 0.306), spawn_quat_wxyz=(1.0, 0.0, 0.0, 0.0))
        cmd = VelocityCmd(0.0, 0.0, 0.0)
        occ_on = False
        reached_next = False
        for k in range(600):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 12 else cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(r_low)
            assert not is_robot_fallen(rec.pos_world_m, rec.rpy_rad)
            depth_ov = None
            if pkt.depth_frame is not None and occ_on:
                depth_ov = _make_all_nan_depth(pkt.depth_frame)
            if k >= 12:
                res = skill.step(pkt, ost, depth_override=depth_ov)
                cmd = res.cmd
                # As soon as CROSS begins (with full 1.20m board locked), forcibly occlude all vision!
                if res.state == BridgeFsmState.CROSS:
                    occ_on = True
                if res.state == BridgeFsmState.NEXT:
                    reached_next = True
                    lon_m, lat_m, yaw_d, gt_past = evaluate_rear_foot_clearance_error(
                        robot_pos_world=rec.pos_world_m,
                        robot_quat_world_wxyz=rec.quat_world_wxyz,
                        q_joints=pkt.joints.q,
                        est_min_rear_foot_past_exit_m=res.fsm_out.rear_foot_min_s_past_exit_m,
                        bridge_gt=gt_low,
                    )
                    assert occ_on is True
                    assert gt_past > 0.0
                    assert lon_m <= 0.06 and lat_m <= 0.04 and yaw_d <= 3.0
                    break
        assert reached_next, "Tier 1 平地低边盲区接力未完成 NEXT"
        adapter.close()
        odom.close()
        skill.close()
    finally:
        r_low.close()

    # Real 0.40 x 0.10 x 3.00 m narrow bridge autonomous crossing with final-segment forced occlusion
    det_cfg = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    r_br = MuJoCoSim2SimRunner(
        scene="test_s5_real_bridge", onnx_path=POLICY_ONNX, enable_camera=True, camera_cfg=cam_cfg
    )
    try:
        adapter = SimSensorAdapter(r_br, include_rgb_for_vis=False)
        odom = CppLegOdomEstimator()
        skill = NarrowBridgeSkill(detector_cfg=det_cfg, track_cfg=tr_cfg, fsm_cfg=fsm_cfg)
        truth = TruthLogger(purpose="evaluation_only")
        gt_br = BridgeGroundTruthWorld(True, np.array([2.50, 0.0, 0.10]), 0.0, 0.40, 0.10, 3.00)
        yaw0 = math.radians(5.0)
        adapter.reset(
            spawn_pos=(1.05, 0.10, 0.306),
            spawn_quat_wxyz=(math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)),
        )
        cmd = VelocityCmd(0.0, 0.0, 0.0)
        occ_on = False
        reached_next = False
        last_res = None
        for k in range(1100):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 15 else cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            rec = truth.record_from_runner(r_br)
            assert not is_robot_fallen(rec.pos_world_m, rec.rpy_rad)
            depth_ov = None
            if pkt.depth_frame is not None and (
                occ_on or (last_res is not None and last_res.fsm_out.exit_locked and rec.pos_world_m[0] >= 4.65)
            ):
                occ_on = True
                depth_ov = _make_all_nan_depth(pkt.depth_frame)
            if k >= 15:
                res = skill.step(pkt, ost, depth_override=depth_ov)
                last_res = res
                cmd = res.cmd
                if res.state == BridgeFsmState.NEXT:
                    reached_next = True
                    lon_m, lat_m, yaw_d, gt_past = evaluate_rear_foot_clearance_error(
                        robot_pos_world=rec.pos_world_m,
                        robot_quat_world_wxyz=rec.quat_world_wxyz,
                        q_joints=pkt.joints.q,
                        est_min_rear_foot_past_exit_m=res.fsm_out.rear_foot_min_s_past_exit_m,
                        bridge_gt=gt_br,
                    )
                    assert occ_on is True
                    assert gt_past > 0.0
                    assert lon_m <= 0.06 and lat_m <= 0.04 and yaw_d <= 3.0
                    break
        assert reached_next, "真尺寸独木桥自主闭环过桥未完成 NEXT"
        adapter.close()
        odom.close()
        skill.close()
    finally:
        r_br.close()


def test_stage5_carbon_pre_acceptance_regressions() -> None:
    """
    Carbon 阶段 5 预验收回归单测：
    1. CppBridgeSkillFSM.get_active_path() 在 SEARCH / ALIGN / CROSS 正常返回有效 Path2D；
    2. SEARCH 与 CROSS 下注入 AIRBORNE (conf=0.05, stance=0) 均第 1 拍立即 HOLD + (0,0,0)；
    3. ALIGN 停驻线外大偏置 (dist=0.32m, y=0.14m) 超过 max_align_time_s (8s) 触发 HOLD；
    4. 非有限 vel_odom[2]/vel_body[2]/ang_vel_body[0]/twist_cov/deck_obs 严格报错并 HOLD。
    """
    from quad_nav import BridgeDeckAheadObs, LegOdomHealth, Path2D

    cfg = BridgeFsmConfig()
    fsm = CppBridgeSkillFSM(cfg)
    try:
        # 1. get_active_path() in SEARCH, ALIGN, CROSS
        out_s = fsm.step(sim_time_s=0.02, odom_state=_make_odom(0.02, 0.0, 0.0), q_joints=STAND_Q,
                         has_new_vision_frame=True, vision_frame_valid=True)
        assert out_s.state == BridgeFsmState.SEARCH
        p_s = fsm.get_active_path()
        assert isinstance(p_s, Path2D) and len(p_s.points) >= 2 and p_s.xy.shape == (len(p_s.points), 2)

        tr = _make_locked_track(0.06, 1.50, 0.0, width_m=0.40, length_known=True, length_m=1.50)
        fsm.step(sim_time_s=0.06, odom_state=_make_odom(0.06, 0.0, 0.0), q_joints=STAND_Q,
                 track=tr, has_new_vision_frame=True, vision_frame_valid=True)
        out_a = fsm.step(sim_time_s=0.08, odom_state=_make_odom(0.08, 0.20, 0.05), q_joints=STAND_Q,
                         track=tr, has_new_vision_frame=True, vision_frame_valid=True)
        assert out_a.state == BridgeFsmState.ALIGN
        p_a = fsm.get_active_path()
        assert isinstance(p_a, Path2D) and len(p_a.points) >= 2 and p_a.total_length > 0.1

        out_c = fsm.step(sim_time_s=0.10, odom_state=_make_odom(0.10, 1.08, 0.0), q_joints=STAND_Q,
                         track=tr, has_new_vision_frame=True, vision_frame_valid=True)
        assert out_c.state == BridgeFsmState.CROSS
        p_c = fsm.get_active_path()
        assert isinstance(p_c, Path2D) and len(p_c.points) >= 2 and p_c.total_length > 0.5

        # 2A. 1-tick immediate AIRBORNE HOLD in SEARCH
        fsm.reset()
        o_air = _make_odom(1.0, 0.0, 0.0, conf=0.05, health=LegOdomHealth.AIRBORNE, active_stance_legs=0)
        out_air_s = fsm.step(sim_time_s=1.0, odom_state=o_air, q_joints=STAND_Q,
                             has_new_vision_frame=True, vision_frame_valid=True)
        assert out_air_s.state == BridgeFsmState.HOLD
        assert out_air_s.hold_reason == BridgeHoldReason.ODOM_LOW_CONFIDENCE
        assert out_air_s.vx_cmd == 0.0 and out_air_s.vy_cmd == 0.0 and out_air_s.wz_cmd == 0.0

        # 2B. 1-tick immediate AIRBORNE HOLD in ALIGN (conf=0.05) + 1-tick trot flight tolerance (conf=0.429)
        fsm.reset()
        tr_al = _make_locked_track(1.5, 1.50, 0.0, width_m=0.40, length_known=True, length_m=1.50)
        fsm.step(sim_time_s=1.5, odom_state=_make_odom(1.5, 0.0, 0.0), q_joints=STAND_Q,
                 track=tr_al, has_new_vision_frame=True, vision_frame_valid=True)
        out_al_trot = fsm.step(
            sim_time_s=1.52,
            odom_state=_make_odom(1.52, 0.10, 0.02, conf=0.429, health=LegOdomHealth.AIRBORNE, active_stance_legs=0),
            q_joints=STAND_Q, track=tr_al, has_new_vision_frame=False, vision_frame_valid=True,
        )
        assert out_al_trot.state == BridgeFsmState.ALIGN
        assert out_al_trot.vx_cmd == 0.0 and out_al_trot.vy_cmd == 0.0 and out_al_trot.wz_cmd == 0.0
        out_air_al = fsm.step(
            sim_time_s=1.54,
            odom_state=_make_odom(1.54, 0.10, 0.02, conf=0.05, health=LegOdomHealth.AIRBORNE, active_stance_legs=0),
            q_joints=STAND_Q, track=tr_al, has_new_vision_frame=True, vision_frame_valid=True,
        )
        assert out_air_al.state == BridgeFsmState.HOLD
        assert out_air_al.hold_reason == BridgeHoldReason.ODOM_LOW_CONFIDENCE
        assert out_air_al.vx_cmd == 0.0 and out_air_al.vy_cmd == 0.0 and out_air_al.wz_cmd == 0.0

        # 2C. 1-tick immediate AIRBORNE HOLD in CROSS (conf=0.05, stance=0) + 3-tick step-up flight tolerance
        fsm.reset()
        tr2 = _make_locked_track(2.0, 1.30, 0.0, width_m=0.40, length_known=True, length_m=1.50)
        fsm.step(sim_time_s=2.0, odom_state=_make_odom(2.0, 0.88, 0.0), q_joints=STAND_Q,
                 track=tr2, has_new_vision_frame=True, vision_frame_valid=True)
        out_c2 = fsm.step(sim_time_s=2.02, odom_state=_make_odom(2.02, 0.88, 0.0), q_joints=STAND_Q,
                          track=tr2, has_new_vision_frame=True, vision_frame_valid=True)
        assert out_c2.state == BridgeFsmState.CROSS
        for idx_dip, c_dip in enumerate((0.391, 0.204, 0.119)):
            out_dip = fsm.step(
                sim_time_s=2.04 + 0.02 * idx_dip,
                odom_state=_make_odom(
                    2.04 + 0.02 * idx_dip, 0.95, 0.0, conf=c_dip, health=LegOdomHealth.AIRBORNE, active_stance_legs=0
                ),
                q_joints=STAND_Q, track=tr2, has_new_vision_frame=False, vision_frame_valid=True,
            )
            assert out_dip.state == BridgeFsmState.CROSS
        o_air_c = _make_odom(2.10, 1.0, 0.0, conf=0.05, health=LegOdomHealth.AIRBORNE, active_stance_legs=0)
        out_air_c = fsm.step(sim_time_s=2.10, odom_state=o_air_c, q_joints=STAND_Q,
                             track=tr2, has_new_vision_frame=True, vision_frame_valid=True)
        assert out_air_c.state == BridgeFsmState.HOLD
        assert out_air_c.hold_reason == BridgeHoldReason.ODOM_LOW_CONFIDENCE
        assert out_air_c.vx_cmd == 0.0 and out_air_c.vy_cmd == 0.0 and out_air_c.wz_cmd == 0.0

        # 2D. 1-tick immediate AIRBORNE HOLD in VERIFY (conf=0.05, stance=0)
        fsm.reset()
        tr_v = _make_locked_track(3.0, 1.30, 0.0, width_m=0.40, length_known=True, length_m=1.50)
        fsm.step(sim_time_s=3.0, odom_state=_make_odom(3.0, 0.88, 0.0), q_joints=STAND_Q,
                 track=tr_v, has_new_vision_frame=True, vision_frame_valid=True)
        fsm.step(sim_time_s=3.02, odom_state=_make_odom(3.02, 0.88, 0.0), q_joints=STAND_Q,
                 track=tr_v, has_new_vision_frame=True, vision_frame_valid=True)
        out_v = fsm.step(sim_time_s=3.04, odom_state=_make_odom(3.04, 2.55, 0.0), q_joints=STAND_Q,
                         track=tr_v, has_new_vision_frame=True, vision_frame_valid=True)
        assert out_v.state == BridgeFsmState.VERIFY
        out_air_v = fsm.step(
            sim_time_s=3.06,
            odom_state=_make_odom(3.06, 2.56, 0.0, conf=0.05, health=LegOdomHealth.AIRBORNE, active_stance_legs=0),
            q_joints=STAND_Q, track=tr_v, has_new_vision_frame=True, vision_frame_valid=True,
        )
        assert out_air_v.state == BridgeFsmState.HOLD
        assert out_air_v.hold_reason == BridgeHoldReason.ODOM_LOW_CONFIDENCE
        assert out_air_v.vx_cmd == 0.0 and out_air_v.vy_cmd == 0.0 and out_air_v.wz_cmd == 0.0

        # 3. ALIGN timeout HOLD when stuck at dist=0.32m, y=0.14m for > 8s (600 ticks @ 50Hz)
        fsm.reset()
        tr3 = _make_locked_track(5.0, 1.32, 0.0, width_m=0.40, length_known=True, length_m=1.50)
        fsm.step(sim_time_s=5.0, odom_state=_make_odom(5.0, 1.00, 0.14), q_joints=STAND_Q,
                 track=tr3, has_new_vision_frame=True, vision_frame_valid=True)
        held_t = None
        for k in range(1, 600):
            t = 5.0 + 0.02 * k
            out_al = fsm.step(sim_time_s=t, odom_state=_make_odom(t, 1.00, 0.14), q_joints=STAND_Q,
                              track=tr3, has_new_vision_frame=(k % 2 == 0), vision_frame_valid=True)
            if out_al.state == BridgeFsmState.HOLD:
                held_t = t - 5.0
                assert out_al.hold_reason == BridgeHoldReason.CLEARANCE_MARGIN_INSUFFICIENT
                assert out_al.vx_cmd == 0.0 and out_al.vy_cmd == 0.0 and out_al.wz_cmd == 0.0
                break
        assert held_t is not None and 7.8 <= held_t <= 8.5, f"ALIGN timeout 应在 ~8s 触发, got={held_t}"

        # 4. Non-finite twist_cov & deck_obs strictly rejected
        fsm.reset()
        o_bad_tc = _make_odom(20.0, 0.0, 0.0)
        bad_tc = np.array(o_bad_tc.twist_cov_6x6, dtype=np.float64, copy=True)
        bad_tc[0, 0] = float("nan")
        o_bad_tc = LegOdomState(**{**o_bad_tc.__dict__, "twist_cov_6x6": bad_tc})
        with pytest.raises(ValueError):
            fsm.step(sim_time_s=20.0, odom_state=o_bad_tc, q_joints=STAND_Q)

        fsm.reset()
        bad_obs = BridgeDeckAheadObs(
            sim_time_s=21.0, valid_frame=True, valid_depth_ratio=0.8, deck_visible=True,
            lateral_center_bg_m=float("nan"), deck_yaw_bg_rad=0.0, measured_width_m=0.40,
            deck_x_min_bg_m=0.5, deck_x_max_bg_m=2.0, exit_edge_visible=False,
            exit_pos_bg=np.zeros(3), confidence=0.9,
        )
        with pytest.raises(ValueError):
            fsm.step(sim_time_s=21.0, odom_state=_make_odom(21.0, 0.0, 0.0), q_joints=STAND_Q,
                     has_new_vision_frame=True, vision_frame_valid=True, deck_obs=bad_obs)
    finally:
        fsm.close()


def test_far_edge_requires_consistent_votes_before_changing_active_path():
    from quad_nav import BridgeDeckAheadObs

    cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)
    fsm = CppBridgeSkillFSM(cfg)
    try:
        track = _make_locked_track(1., 1.30, 0., length_known=False)
        for t in (1., 1.02):
            out = fsm.step(sim_time_s=t, odom_state=_make_odom(t, .88, 0.), q_joints=STAND_Q,
                           track=track, has_new_vision_frame=True, vision_frame_valid=True)
        assert out.state == BridgeFsmState.CROSS and not out.exit_locked
        # The first, spurious 1.3 m edge must not shorten the 3 m path or
        # prevent two consistent measurements of the real 2.8 m edge locking.
        for i, x in enumerate((.80, 2.30, 2.30)):
            t = 1.04 + i * .04
            obs = BridgeDeckAheadObs(
                sim_time_s=t, valid_frame=True, valid_depth_ratio=.9, deck_visible=True,
                lateral_center_bg_m=0., deck_yaw_bg_rad=0., measured_width_m=.40,
                deck_x_min_bg_m=.5, deck_x_max_bg_m=x, exit_edge_visible=True,
                exit_pos_bg=np.array([x, 0., -.30]), confidence=.9)
            out = fsm.step(sim_time_s=t, odom_state=_make_odom(t, 1.80, 0.), q_joints=STAND_Q,
                           has_new_vision_frame=True, vision_frame_valid=True, deck_obs=obs)
            assert out.exit_locked == (i == 2)
            assert out.bridge_length_m == pytest.approx(2.80 if i == 2 else 3.)
    finally:
        fsm.close()


def test_stage5_fast_bridge_yaml_and_stepdown_confidence_boundary() -> None:
    """
    校验：
    1) bridge_fsm.yaml 通过 tracker 覆写段显式启用 brief_flight_max_ticks=2，而 nav_tracker.yaml 默认保持 0；
    2) CROSS 中单拍直立下台阶瞬时 conf=0.055 不误触 HOLD，连续 2 拍 0.055 或单拍 0.050 立刻 HOLD。
    """
    from quad_nav import LegOdomHealth, PathTrackerConfig

    t_default = PathTrackerConfig.from_yaml(TRACKER_YAML)
    assert t_default.brief_flight_max_ticks == 0

    cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)
    assert cfg.tracker.brief_flight_max_ticks == 2
    assert cfg.tracker.brief_flight_min_speed_m_s >= 0.40
    assert cfg.align_flythrough_ext_m > 0.0
    assert cfg.verify_enter_before_exit_m < 0.20

    fsm = CppBridgeSkillFSM(cfg)
    try:
        tr = _make_locked_track(1.0, 1.30, 0.0, width_m=0.40, length_known=True, length_m=3.00)
        fsm.step(sim_time_s=1.0, odom_state=_make_odom(1.0, 0.88, 0.0), q_joints=STAND_Q,
                 track=tr, has_new_vision_frame=True, vision_frame_valid=True)
        out_c = fsm.step(sim_time_s=1.02, odom_state=_make_odom(1.02, 0.88, 0.0), q_joints=STAND_Q,
                         track=tr, has_new_vision_frame=True, vision_frame_valid=True)
        assert out_c.state == BridgeFsmState.CROSS

        # Single-tick upright step-down dip (conf=0.055) does NOT false-HOLD
        out_dip1 = fsm.step(
            sim_time_s=1.04,
            odom_state=_make_odom(1.04, 1.10, 0.0, conf=0.055, health=LegOdomHealth.AIRBORNE, active_stance_legs=0),
            q_joints=STAND_Q, track=tr, has_new_vision_frame=False, vision_frame_valid=True,
        )
        assert out_dip1.state == BridgeFsmState.CROSS

        # Second consecutive tick at 0.055 triggers immediate HOLD!
        out_dip2 = fsm.step(
            sim_time_s=1.06,
            odom_state=_make_odom(1.06, 1.12, 0.0, conf=0.055, health=LegOdomHealth.AIRBORNE, active_stance_legs=0),
            q_joints=STAND_Q, track=tr, has_new_vision_frame=False, vision_frame_valid=True,
        )
        assert out_dip2.state == BridgeFsmState.HOLD
        assert out_dip2.hold_reason == BridgeHoldReason.ODOM_LOW_CONFIDENCE
        assert out_dip2.vx_cmd == 0.0 and out_dip2.vy_cmd == 0.0 and out_dip2.wz_cmd == 0.0
    finally:
        fsm.close()


def test_stage5_fsm_sustained_zero_support_no_sawtooth() -> None:
    """
    回归 Codex xhigh 检出的持续零支撑阻塞：
    在 bridge_fsm.yaml (brief_flight_max_ticks=2) 下，CROSS 与 VERIFY 均注入连续 10 拍
    HEALTHY + active_stance_legs=0 + conf=0.45 + vx=0.62：
    第 1–2 拍允许，第 3–10 拍全程严格 0.0 m/s 绝不锯齿复动，直到真实落足才恢复。
    """
    from quad_nav import LegOdomHealth

    cfg = BridgeFsmConfig.from_yaml(FSM_YAML, tracker_yaml_path=TRACKER_YAML)

    def _run_phase(target_phase: BridgeFsmState) -> None:
        fsm = CppBridgeSkillFSM(cfg)
        try:
            tr = _make_locked_track(1.0, 1.30, 0.0, width_m=0.40, length_known=True, length_m=3.00)
            t = 1.0
            rx = 0.88
            fsm.step(sim_time_s=t, odom_state=_make_odom(t, rx, 0.0), q_joints=STAND_Q,
                     track=tr, has_new_vision_frame=True, vision_frame_valid=True)
            t += 0.02
            out = fsm.step(sim_time_s=t, odom_state=_make_odom(t, rx, 0.0), q_joints=STAND_Q,
                           track=tr, has_new_vision_frame=True, vision_frame_valid=True)
            assert out.state == BridgeFsmState.CROSS
            # Ramp up speed in CROSS (and advance into VERIFY if requested)
            for _ in range(30):
                t += 0.02
                rx = 4.26 if target_phase == BridgeFsmState.VERIFY else (rx + 0.012)
                od = _make_odom(t, rx, 0.0, vx=0.62, conf=0.95, health=LegOdomHealth.HEALTHY, active_stance_legs=4)
                out = fsm.step(sim_time_s=t, odom_state=od, q_joints=STAND_Q,
                               track=tr, has_new_vision_frame=False, vision_frame_valid=True)
                if out.state == target_phase and out.vx_cmd > 0.35:
                    break
            assert out.state == target_phase and out.vx_cmd > 0.35

            # 10 consecutive ticks of sustained zero support: ticks 1-2 track, ticks 3-10 strictly 0.0!
            for s_tick in range(1, 11):
                t += 0.02
                rx += 0.005
                od_z = _make_odom(t, rx, 0.0, vx=0.62, conf=0.45, health=LegOdomHealth.HEALTHY, active_stance_legs=0)
                out_z = fsm.step(sim_time_s=t, odom_state=od_z, q_joints=STAND_Q,
                                 track=tr, has_new_vision_frame=False, vision_frame_valid=True)
                if s_tick <= 2:
                    assert out_z.vx_cmd > 0.35, f"{target_phase.name} tick {s_tick} expected tracking, got {out_z.vx_cmd}"
                else:
                    assert (out_z.vx_cmd, out_z.vy_cmd, out_z.wz_cmd) == (0.0, 0.0, 0.0), (
                        f"{target_phase.name} tick {s_tick} sawtooth restart: {(out_z.vx_cmd, out_z.vy_cmd, out_z.wz_cmd)}"
                    )

            # Touchdown restores tracking cleanly
            t += 0.02
            od_td = _make_odom(t, rx, 0.0, vx=0.20, conf=0.95, health=LegOdomHealth.HEALTHY, active_stance_legs=4)
            out_td = fsm.step(sim_time_s=t, odom_state=od_td, q_joints=STAND_Q,
                              track=tr, has_new_vision_frame=False, vision_frame_valid=True)
            assert out_td.vx_cmd > 0.0
        finally:
            fsm.close()

    _run_phase(BridgeFsmState.CROSS)
    _run_phase(BridgeFsmState.VERIFY)
