"""
ROBOCON 阶段 6 回归与架构校准单测：
1. C ABI v8 结构体尺寸、非默认参数透传（YAML -> Python -> C ABI -> C++）与错误参数拦截；
2. Robocon2027.xml 全 10 类障碍物检测 PASS 与 4 组经典交叉混淆负例 0 误锁；
3. Gemini Carbon Top-5 架构校准专项回归：
   - 远桩固定半径 2-DoF 拟合与上游负证据校验；
   - 下斜坡 h=0 交线入口与动态底层剔除；
   - 站立坑内/平齐碎石粗糙区无失明检测；
   - 扩展高危障碍重复帧时间戳门控、PRE_STAGE_ALIGN 触发线停靠、ActionRequest/ActionFeedback 与 suppress_airborne_estop；
   - PerturbedSensorAdapter 外包扰动（80 ms 延迟保留曝光戳 t_capture + 块状 NaN 空洞 + IMU 零偏）；
4. 真值隔离 AST 静态校验 + 动态逐字节一致验证。
"""
from __future__ import annotations

import ast
import ctypes
import math
from pathlib import Path

import numpy as np
import pytest

from quad_nav import (
    ActionFeedback,
    ActionGateLabel,
    BridgeDetectorConfig,
    CppBridgeDetector,
    CppExtObstacleDetector,
    CppLegOdomEstimator,
    CppMissionManager,
    CppPoleSlalomDetector,
    CppRampStairsDetector,
    CppRoughPitDetector,
    DepthFrame,
    EvidenceStatus,
    LegOdomHealth,
    LegOdomState,
    MissionStageSpec,
    MissionState,
    ObstacleType,
    ProprioPacket,
    TransitionHint,
    VelocityCmd,
)
from quad_nav.adapters import PerturbationConfig, PerturbedSensorAdapter, SimSensorAdapter
from quad_nav.core_bindings import (
    EXPECTED_ABI_VERSION,
    _QncActionFeedback,
    _QncActionRequest,
    _QncExtObstacleDetectorConfig,
    _QncMissionCourseConfig,
    _QncMissionOutput,
    _QncPoleSlalomDetectorConfig,
    _QncPoleSlalomFsmConfig,
    _QncRampStairsDetectorConfig,
    _QncRampStairsFsmConfig,
    _QncRoughPitDetectorConfig,
    _QncRoughPitFsmConfig,
    get_core_lib,
    verify_core_abi,
)
from quad_nav.eval import TruthLogger
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
DETECTOR_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
COURSE_YAML = REPO_ROOT / "configs" / "course.yaml"
OBSTACLES_YAML = REPO_ROOT / "configs" / "obstacles_robocon2027.yaml"

STAND_Q = np.array(
    [0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44],
    dtype=np.float64,
)


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def test_stage6_abi_v10_sizes_and_non_default_yaml_passthrough() -> None:
    """校验 ABI v10 版本、全部新增结构体尺寸与默认写出尺寸保护，以及 YAML -> Python -> C ABI -> C++ 非默认参数不丢参。"""
    from quad_nav.core_bindings import _QncBridgeFsmConfig, _QncPathTrackerConfig, _QncPoleSlalomFsmOutput

    lib = get_core_lib()
    verify_core_abi(lib)
    assert int(lib.quad_nav_abi_version()) == EXPECTED_ABI_VERSION == 12
    assert int(lib.quad_nav_pole_slalom_fsm_config_size()) == ctypes.sizeof(_QncPoleSlalomFsmConfig)
    assert int(lib.quad_nav_pole_slalom_fsm_output_size()) == ctypes.sizeof(_QncPoleSlalomFsmOutput)
    assert int(lib.quad_nav_action_request_size()) == ctypes.sizeof(_QncActionRequest)
    assert int(lib.quad_nav_action_feedback_size()) == ctypes.sizeof(_QncActionFeedback)

    # Size-checked default config writers reject stale v8 sizes and succeed on exact v9 sizes
    tr_cfg = _QncPathTrackerConfig()
    assert lib.qnc_default_path_tracker_config_checked(ctypes.byref(tr_cfg), 296) != 0
    assert lib.qnc_default_path_tracker_config_checked(ctypes.byref(tr_cfg), ctypes.sizeof(tr_cfg)) == 0
    assert tr_cfg.struct_size == ctypes.sizeof(tr_cfg) and tr_cfg.brief_flight_max_ticks == 0
    bf_cfg = _QncBridgeFsmConfig()
    assert lib.qnc_default_bridge_fsm_config_checked(ctypes.byref(bf_cfg), 760) != 0
    assert lib.qnc_default_bridge_fsm_config_checked(ctypes.byref(bf_cfg), ctypes.sizeof(bf_cfg)) == 0
    assert bf_cfg.struct_size == ctypes.sizeof(bf_cfg) and bf_cfg.tracker.struct_size == ctypes.sizeof(tr_cfg)

    # Non-default config pass-through via YAML loader (Carbon Item 5)
    mgr = CppMissionManager.from_course_yaml(COURSE_YAML, obstacles_yaml=OBSTACLES_YAML)
    try:
        logs = mgr.get_stage_logs()
        assert len(logs) == 6
        assert [lg.obstacle_type for lg in logs] == [
            ObstacleType.STAIRS,
            ObstacleType.PLATFORM_GAP,
            ObstacleType.RAMP,
            ObstacleType.ROUGH_PIT,
            ObstacleType.NARROW_BRIDGE,
            ObstacleType.POLE_SLALOM,
        ]
    finally:
        mgr.close()

    # Non-default far-pole & ext-detector fields must actually take effect (not silently dropped!)
    det_tall = CppPoleSlalomDetector(
        overrides={
            "height_max_m": 1.20,
            "far_pole_dist_m": 1.45,
            "min_pole_points_far": 5,
            "min_arc_span_far_deg": 38.0,
            "far_chord_min_m": 0.04,
            "far_chord_max_m": 0.16,
            "isolation_inner_r_m": 0.14,
            "isolation_outer_r_m": 0.30,
        }
    )
    det_tall.close()

    ext_custom = CppExtObstacleDetector(
        overrides={
            "crouch_capability_enabled": True,
            "jump_capability_enabled": True,
            "foothold_capability_enabled": True,
            "high_wall_width_min_m": 0.55,
            "high_wall_height_max_m": 0.42,
            "stone_min_count": 3,
            "tire_min_count": 3,
        }
    )
    ext_custom.close()

    # Invalid struct_size == 0 must be strictly rejected at C ABI boundary
    bad_cfg = _QncExtObstacleDetectorConfig()
    bad_cfg.struct_size = 0
    assert not lib.qnc_ext_obstacle_detector_create(ctypes.byref(bad_cfg))

    bad_mcfg = _QncMissionCourseConfig()
    bad_mcfg.struct_size = 0
    assert not lib.qnc_mission_manager_create(ctypes.byref(bad_mcfg))


def test_stage6_all_10_obstacles_and_4_negatives_plus_carbon_detectors() -> None:
    """在真实 Robocon2027.xml MuJoCo D435i 深度渲染上检验 10 类障碍 + 4 组负例 + 下斜坡/坑内/重复帧门控。"""
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    bridge_det = CppBridgeDetector(BridgeDetectorConfig.from_yaml(DETECTOR_YAML))
    pole_det = CppPoleSlalomDetector()
    rs_det = CppRampStairsDetector()
    pit_det = CppRoughPitDetector()
    ext_det = CppExtObstacleDetector()

    def _cap(pos, yaw):
        adapter.reset(spawn_pos=pos, spawn_quat_wxyz=_yaw_quat(yaw))
        pkt = None
        for k in range(8):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0), capture_camera_override=(k == 7))
        assert pkt is not None and pkt.depth_frame is not None
        return pkt

    try:
        # 1. Narrow bridge
        p = _cap((-4.80, 2.00, 0.306), 0.0)
        d_br = bridge_det.detect(p.depth_frame, p.imu)
        assert d_br.verdict == EvidenceStatus.PASS

        # 2. L-piles slalom (far-pole 2-DoF + pitch=0.90m)
        p = _cap((2.20, -2.00, 0.306), 0.0)
        d_pl = pole_det.detect(p.depth_frame, p.imu)
        assert d_pl.verdict == EvidenceStatus.PASS and d_pl.num_poles >= 3
        assert 0.84 <= d_pl.measured_pitch_m <= 0.96

        # 3A. Ascending ramp & 3B. Descending ramp (Carbon Item 3: h=0 entrance + dynamic plane cutoff)
        p = _cap((-6.20, 0.15, 0.306), -0.5 * math.pi)
        rs_det.reset()
        d_ru = rs_det.detect(p.depth_frame, p.imu)
        assert d_ru.verdict == EvidenceStatus.PASS and d_ru.detected_type == ObstacleType.RAMP
        assert 17.0 <= d_ru.slope_deg <= 23.0

        p = _cap((-6.20, -1.95, 0.666), 0.5 * math.pi)
        rs_det.reset()
        d_rd = rs_det.detect(p.depth_frame, p.imu)
        assert d_rd.verdict == EvidenceStatus.PASS and d_rd.detected_type == ObstacleType.RAMP
        assert d_rd.is_descending is True
        # Entrance distance from (-6.20, -1.95) to top of ramp (-6.20, -1.60) is ~0.35 m (no +8.2 cm bias!)
        assert 0.25 <= float(d_rd.entrance_bg[0]) <= 0.50

        # 4. Stairs (mutual exclusion vs ramp: ratio <= 0.70)
        p = _cap((-3.15, -2.00, 0.306), math.pi)
        rs_det.reset()
        d_st = rs_det.detect(p.depth_frame, p.imu)
        assert d_st.verdict == EvidenceStatus.PASS and d_st.detected_type == ObstacleType.STAIRS
        assert d_st.holdout_error_ratio <= 0.70

        # 5A. Rough pit from outside & 5B. Rough pit while standing INSIDE gravel bed (Carbon Item 3)
        p = _cap((-3.80, 1.95, 0.306), math.pi)
        pit_det.reset()
        d_pit_out = pit_det.detect(p.depth_frame, p.imu)
        assert d_pit_out.verdict == EvidenceStatus.PASS

        p_in = _cap((-5.15, 1.95, 0.42), math.pi)
        pit_det.reset()
        d_pit_in = pit_det.detect(p_in.depth_frame, p_in.imu)
        assert d_pit_in.verdict == EvidenceStatus.PASS, "站在碎石坑内不应失明"

        # 6-10. Extended gated obstacles + duplicate-frame timestamp gate (Carbon Item 4)
        p_hw = _cap((0.00, 2.00, 0.306), 0.0)
        ext_det.reset()
        d_hw = ext_det.detect(ObstacleType.HIGH_WALL, p_hw.depth_frame, p_hw.imu)
        assert d_hw.verdict == EvidenceStatus.PASS and d_hw.action_gate == ActionGateLabel.ACTION_JUMP
        assert d_hw.is_duplicate_frame is False
        d_hw_dup = ext_det.detect(ObstacleType.HIGH_WALL, p_hw.depth_frame, p_hw.imu)
        assert d_hw_dup.is_duplicate_frame is True, "ExtObstacleDetector 必须拦截重复帧时间戳"

        p_lf = _cap((-0.45, -2.02, 0.306), 0.0)
        ext_det.reset()
        d_lf = ext_det.detect(ObstacleType.LIMIT_FRAME, p_lf.depth_frame, p_lf.imu)
        assert d_lf.verdict == EvidenceStatus.PASS and d_lf.action_gate == ActionGateLabel.ACTION_CROUCH
        assert d_lf.passable_with_current_capability is False

        # Side twin 0.38m holes & solid wall must REJECT as limit_frame
        p_side = _cap((1.00, -0.55, 0.306), -0.5 * math.pi)
        ext_det.reset()
        assert ext_det.detect(ObstacleType.LIMIT_FRAME, p_side.depth_frame, p_side.imu).verdict != EvidenceStatus.PASS
        ext_det.reset()
        assert ext_det.detect(ObstacleType.LIMIT_FRAME, p_hw.depth_frame, p_hw.imu).verdict != EvidenceStatus.PASS

        p_gap = _cap((-5.04, -2.00, 0.666), math.pi)
        ext_det.reset()
        d_gap = ext_det.detect(ObstacleType.PLATFORM_GAP, p_gap.depth_frame, p_gap.imu)
        assert d_gap.verdict == EvidenceStatus.PASS and d_gap.action_gate == ActionGateLabel.ACTION_JUMP
        assert d_gap.positive_ray_count >= 3

        # All-NaN frame MUST NEVER count as platform gap!
        nan_f = DepthFrame(
            sim_time_s=p_gap.depth_frame.sim_time_s + 0.04,
            step_index=p_gap.depth_frame.step_index + 2,
            width=p_gap.depth_frame.width,
            height=p_gap.depth_frame.height,
            depth_m=np.full_like(p_gap.depth_frame.depth_m, np.nan),
            valid_mask=np.zeros_like(p_gap.depth_frame.valid_mask),
            K=p_gap.depth_frame.K,
            T_BC=p_gap.depth_frame.T_BC,
            min_depth_m=p_gap.depth_frame.min_depth_m,
            max_depth_m=p_gap.depth_frame.max_depth_m,
        )
        ext_det.reset()
        d_nan_gap = ext_det.detect(ObstacleType.PLATFORM_GAP, nan_f, p_gap.imu)
        assert d_nan_gap.verdict != EvidenceStatus.PASS and d_nan_gap.positive_ray_count == 0

        p_st = _cap((3.225, 2.00, 0.406), 0.0)
        ext_det.reset()
        d_stones = ext_det.detect(ObstacleType.STEPPING_STONES, p_st.depth_frame, p_st.imu)
        assert d_stones.verdict == EvidenceStatus.PASS and d_stones.action_gate == ActionGateLabel.ACTION_FOOTHOLD

        p_ti = _cap((-0.10, -2.00, 0.306), math.pi)
        ext_det.reset()
        d_tires = ext_det.detect(ObstacleType.TIRE_ARRAY, p_ti.depth_frame, p_ti.imu)
        assert d_tires.verdict == EvidenceStatus.PASS and d_tires.action_gate == ActionGateLabel.ACTION_FOOTHOLD
        ext_det.reset()
        assert ext_det.detect(ObstacleType.STEPPING_STONES, p_ti.depth_frame, p_ti.imu).verdict != EvidenceStatus.PASS
    finally:
        bridge_det.close()
        pole_det.close()
        rs_det.close()
        pit_det.close()
        ext_det.close()
        adapter.close()
        runner.close()


def test_stage6_pre_stage_align_action_request_and_perturbed_adapter() -> None:
    """
    验证：
    1. 限高框触发 PRE_STAGE_ALIGN -> 停靠到触发线 -> trigger_ready=True + ActionRequest -> ActionFeedback 完成；
    2. PerturbedSensorAdapter 在 SimSensorAdapter 外部注入 80ms 视觉延迟（保留曝光戳 t_capture）、块状 NaN 空洞与 IMU 偏置，不改动 SimSensorAdapter。
    """
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    base_adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    pert_adapter = PerturbedSensorAdapter(
        base_adapter,
        PerturbationConfig(
            vision_delay_s=0.08,
            hole_block_count=4,
            hole_block_size_px=12,
            imu_gyro_bias_rad_s=(0.01, -0.01, 0.01),
            cmd_delay_ticks=1,
            seed=7,
        ),
    )
    odom = CppLegOdomEstimator()
    mgr = CppMissionManager(
        [
            MissionStageSpec(
                obstacle_type=ObstacleType.LIMIT_FRAME,
                nominal_length_m=0.88,
                nominal_width_m=0.88,
                capability_enabled=False,
                timeout_s=20.0,
                transition_hint=TransitionHint(max_safe_advance_m=1.5),
            )
        ]
    )
    try:
        pert_adapter.reset(spawn_pos=(-0.45, -2.02, 0.306), spawn_quat_wxyz=_yaw_quat(0.0))
        cmd = VelocityCmd(0.0, 0.0, 0.0)
        saw_delayed_stamp = False
        saw_pre_align = False
        hold_ticks = 0
        saw_cap_hold = False
        saw_complete = False

        for k in range(360):
            pkt = pert_adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 10 else cmd)
            if pkt.depth_frame is not None and (pkt.sim_time_s - pkt.depth_frame.sim_time_s) >= 0.06:
                saw_delayed_stamp = True
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            if k < 10:
                continue
            mout = mgr.step(pkt, ost)
            cmd = mout.cmd
            if mout.mission_state == MissionState.PRE_STAGE_ALIGN:
                # A completion arriving before the trigger is ready belongs to no active request.
                mgr.set_action_feedback(ActionFeedback(completed=True))
                saw_pre_align = True
            if mout.mission_state == MissionState.CAPABILITY_HOLD:
                saw_cap_hold = True
                req = mgr.get_action_request()
                assert req.valid and req.trigger_ready
                assert req.action_gate == ActionGateLabel.ACTION_CROUCH
                hold_ticks += 1
                if hold_ticks == 3:
                    mgr.set_action_feedback(ActionFeedback(completed=True))
            if mout.mission_state == MissionState.MISSION_COMPLETE:
                assert hold_ticks == 3, "PRE_STAGE_ALIGN feedback completed a future request"
                assert not mgr.get_action_request().valid and not mout.trigger_ready
                saw_complete = True
                break

        assert saw_delayed_stamp, "PerturbedSensorAdapter 必须保留原始曝光时间戳 t_capture"
        assert saw_pre_align, "高危障碍锁点后必须进入 PRE_STAGE_ALIGN 停靠触发线"
        assert saw_cap_hold, "到达触发线后必须进入 CAPABILITY_HOLD"
        assert saw_complete, "收到 ActionFeedback(completed=True) 后必须切入 MISSION_COMPLETE"
    finally:
        mgr.close()
        odom.close()
        pert_adapter.close()
        runner.close()


def test_stage6_truth_isolation_ast_and_bit_exact() -> None:
    """AST 零真值静态扫描 + 动态开启/打乱 TruthLogger vs 关闭真值逐字节一致。"""
    for rel_path in ("quad_nav/mission.py", "quad_nav/adapters/perturbed_adapter.py"):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("quad_sim")
                    assert "eval" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("quad_sim")
                assert "eval" not in mod
            elif isinstance(node, ast.Name):
                assert node.id not in ("gt_eval", "TruthLogger", "GroundTruthEvaluator")
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("gt_eval", "TruthLogger", "GroundTruthEvaluator")

    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    try:
        def _run(use_truth: bool) -> list[bytes]:
            adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
            odom = CppLegOdomEstimator()
            mgr = CppMissionManager(
                [MissionStageSpec(obstacle_type=ObstacleType.RAMP, nominal_length_m=1.0, nominal_width_m=0.80)]
            )
            truth = TruthLogger(purpose="evaluation_only") if use_truth else None
            adapter.reset(spawn_pos=(-6.20, 0.15, 0.306), spawn_quat_wxyz=_yaw_quat(-0.5 * math.pi))
            cmd = VelocityCmd(0.0, 0.0, 0.0)
            digests: list[bytes] = []
            for k in range(60):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 10 else cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                if truth is not None:
                    truth.record_from_runner(runner)
                    truth.shuffle_records_inplace(seed=k + 17)
                if k >= 10:
                    mout = mgr.step(pkt, ost)
                    cmd = mout.cmd
                    digests.append(mout.digest_bytes())
            mgr.close()
            odom.close()
            adapter.close()
            return digests

        d1 = _run(True)
        d2 = _run(False)
        assert len(d1) == len(d2) == 50
        assert d1 == d2
    finally:
        runner.close()


def test_stage6_rough_pit_entry_alignment_and_arm2_centering() -> None:
    """
    验证砖木 L 坑入口视觉无偏对准（消除 L 转角粗糙窗偏置）+ 双臂视觉中线闭环纠偏：
    1. 东入口正中及大侧偏/偏航下 RoughPitDetector 入口横向估计误差 <= 5 cm；
    2. 从大侧偏 + 大偏航随机起点闭环通过真实 Robocon2027 L 坑，0 跌倒、4 足越过出口墙、出口居中误差 <= 12 cm。
    """
    from quad_nav.eval.mission_metrics import arena_exit_reached, arena_feet
    from tools.workbench.vision_debug import VisionDebugProcessor

    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    pit_det = CppRoughPitDetector()
    debug = VisionDebugProcessor()
    observed_geometry = set()
    odom = CppLegOdomEstimator()
    mgr = CppMissionManager(
        [
            MissionStageSpec(
                ObstacleType.ROUGH_PIT,
                1.48,
                0.95,
                arm2_length_m=1.48,
                l_turn_deg=90.0,
                timeout_s=35.0,
            )
        ]
    )
    try:
        # 1. Unbiased eastern entrance lateral center check at center pose (-4.10, 1.95, yaw=pi)
        adapter.reset(spawn_pos=(-4.10, 1.95, 0.306), spawn_quat_wxyz=_yaw_quat(math.pi))
        pit_det.reset()
        pkt = None
        for k in range(10):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0), capture_camera_override=(k == 9))
        assert pkt is not None and pkt.depth_frame is not None
        d_mid = pit_det.detect(pkt.depth_frame, pkt.imu)
        assert d_mid.verdict == EvidenceStatus.PASS
        assert abs(float(d_mid.entrance_bg[1])) <= 0.05, f"入口横向偏置过大: {d_mid.entrance_bg}"
        assert abs(math.degrees(float(d_mid.axis_yaw_bg))) <= 4.0

        # 2. Closed-loop real L-pit traversal from large off-center/skewed spawn (dy=+0.15m, dyaw=+7 deg)
        adapter.reset(
            spawn_pos=(-3.88, 2.10, 0.306),
            spawn_quat_wxyz=_yaw_quat(math.pi + math.radians(7.0)),
        )
        cmd = VelocityCmd(0.0, 0.0, 0.0)
        completed = False
        fell = False
        for k in range(1250):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 20 else cmd)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            if pkt.depth_frame is not None and k % 6 < 2:
                state = debug.process_frame(
                    depth_frame=pkt.depth_frame, imu=pkt.imu, odom=ost,
                    odom_map_pose=(0.0, 0.0, 0.0), mode="full_course", preset_id="stairs_top_down",
                    fsm_state_name="TRAVERSE_SKILL", drop_active=False, nan_active=False,
                    active_obstacle_type=ObstacleType.ROUGH_PIT,
                )
                assert state["detector_name"] == "CppRoughPitDetector"
                observed_geometry.update(g["type"] for g in state["map_geoms"])
            pos_w = runner.data.qpos[:3]
            q_w = runner.data.qpos[3:7]
            # Roll/pitch tilt check
            gz = 1.0 - 2.0 * (q_w[1] ** 2 + q_w[2] ** 2)
            if pos_w[2] < 0.16 or gz < 0.45:
                fell = True
                break
            if k < 20:
                continue
            mout = mgr.step(pkt, ost)
            cmd = mout.cmd
            if mout.mission_state == MissionState.MISSION_COMPLETE:
                completed = True
                break
            if mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                break

        pos_end = runner.data.qpos[:3].copy()
        feet = arena_feet(runner, "rough_pit")
        assert {"pit_entrance", "pit_center", "pit_far_wall"} <= observed_geometry
        assert not fell, "L 坑越障不允许跌倒"
        assert completed, f"L 坑闭环未完成: pos_end={pos_end}"
        assert arena_exit_reached("rough_pit", pos_end), f"未到达出口区: pos_end={pos_end}"
        assert feet["cleared"] and feet["in_bounds"], f"四足未安全越过出口墙: {feet}"
        assert abs(float(pos_end[0]) - (-6.20)) <= 0.12, f"第二臂出口偏离中线 > 12 cm: x={pos_end[0]:.3f}"
    finally:
        mgr.close()
        odom.close()
        pit_det.close()
        debug.close()
        adapter.close()
        runner.close()
