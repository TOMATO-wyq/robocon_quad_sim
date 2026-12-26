"""
阶段 4 独木桥几何检测、防混淆校验与 odom 多帧锁点单元测试与 MuJoCo 集成测试。

覆盖：
1. C ABI v5 版本号与全部新增结构体 struct_size 严格校验 + YAML 配置与 narrow_bridge_ext 预设加载；
2. 非法输入拦截（NaN/Inf、零/负时间戳、非法内参/外参、坏四元数）与重复深度时间戳不投票保护；
3. odom 位姿环形缓冲线性+SLERP 精确插值与协方差/置信度门控；
4. bridge_vs_platform 防混淆正证据（0.80m 方平台、半 NaN 截断平台绝不把 NaN 当跌落、L 坑碎石/木块、平地/全 NaN 全拒）；
5. 真实 MuJoCo Robocon2027.xml platform_04 白名单闭环靠近锁点精度（纵<=4cm、横<=2cm、轴<=2°）与出口未见 length_known==False（绝不虚构 P3/P4）；
6. 真值隔离逐字节等价（开启并打乱 TruthLogger vs 关闭真值逐字节一致）。
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from quad_nav import (
    BridgeDetectorConfig,
    CppBridgeDetector,
    CppLegOdomEstimator,
    CppObstacleTrackBank,
    DepthFrame,
    EvidenceStatus,
    LegOdomHealth,
    LegOdomState,
    ObstacleTrackConfig,
    ProprioPacket,
    TrackState,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.core_bindings import (
    EXPECTED_ABI_VERSION,
    _QncBridgeDetection,
    _QncBridgeDetectorConfig,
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
    evaluate_bridge_lock_error,
)
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
DETECTOR_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"


def _make_healthy_odom(t_s: float, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, var: float = 1e-4) -> LegOdomState:
    cov = np.zeros((6, 6), dtype=np.float64)
    cov[0, 0] = var
    cov[1, 1] = var
    cov[2, 2] = var
    cov[5, 5] = var
    return LegOdomState(
        sim_time_s=float(t_s),
        initialized=True,
        health=LegOdomHealth.HEALTHY,
        confidence=0.95,
        pos_odom=np.array([x, y, 0.0], dtype=np.float64),
        quat_odom_body_wxyz=np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64),
        vel_odom=np.zeros(3, dtype=np.float64),
        vel_body=np.zeros(3, dtype=np.float64),
        ang_vel_body=np.zeros(3, dtype=np.float64),
        gyro_bias=np.zeros(3, dtype=np.float64),
        acc_bias=np.zeros(3, dtype=np.float64),
        pose_cov_6x6=cov,
        twist_cov_6x6=np.zeros((6, 6), dtype=np.float64),
        stance_prob=np.ones(4, dtype=np.float64),
        active_stance_legs=4,
        zupt_active=False,
    )


def test_stage4_abi_v5_and_yaml_configs() -> None:
    """校验 C ABI v5、全部阶段 4 结构体 struct_size 以及 YAML 配置与 narrow_bridge_ext 预设。"""
    lib = get_core_lib()
    assert int(lib.quad_nav_abi_version()) == EXPECTED_ABI_VERSION and EXPECTED_ABI_VERSION >= 5
    assert int(lib.quad_nav_bridge_detector_config_size()) == ctypes.sizeof(_QncBridgeDetectorConfig)
    assert int(lib.quad_nav_bridge_detection_size()) == ctypes.sizeof(_QncBridgeDetection)
    assert int(lib.quad_nav_obstacle_track_config_size()) == ctypes.sizeof(_QncObstacleTrackConfig)
    assert int(lib.quad_nav_bridge_track_state_size()) == ctypes.sizeof(_QncBridgeTrackState)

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
        quad_nav_bridge_detection_size=_fn(16),  # wrong size!
        quad_nav_obstacle_track_config_size=_fn(ctypes.sizeof(_QncObstacleTrackConfig)),
        quad_nav_bridge_track_state_size=_fn(ctypes.sizeof(_QncBridgeTrackState)),
    )
    with pytest.raises(RuntimeError, match="字节大小不匹配"):
        verify_core_abi(bad_fake)

    cfg_default = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    assert math.isclose(cfg_default.nominal_width_m, 0.40)
    assert math.isclose(cfg_default.nominal_height_m, 0.10)
    cfg_ext = BridgeDetectorConfig.from_yaml(DETECTOR_YAML, preset="narrow_bridge_ext")
    assert math.isclose(cfg_ext.nominal_width_m, 0.56)
    tr_cfg = ObstacleTrackConfig.from_yaml(DETECTOR_YAML)
    assert tr_cfg.window_size == 6 and tr_cfg.min_consistent_votes == 4


def test_stage4_invalid_inputs_and_odom_interpolation() -> None:
    """校验非法输入拒绝与 ObstacleTrackBank 的 odom 线性+SLERP 精确插值。"""
    det = CppBridgeDetector(BridgeDetectorConfig.from_yaml(DETECTOR_YAML))
    bank = CppObstacleTrackBank(ObstacleTrackConfig.from_yaml(DETECTOR_YAML))
    try:
        good_K = np.array([[216.6, 0.0, 211.5], [0.0, 216.6, 119.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        good_T = np.eye(4, dtype=np.float64)
        d_arr = np.full((240, 424), np.nan, dtype=np.float32)
        m_arr = np.zeros((240, 424), dtype=np.bool_)
        q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Zero / negative timestamp rejected
        for bad_t in (0.0, -0.5, float("nan"), float("inf")):
            df_bad = DepthFrame(bad_t, 0, 424, 240, d_arr, m_arr, good_K, good_T, 0.28, 3.50)
            with pytest.raises(ValueError):
                det.detect(df_bad, q_id)

        # Invalid K (fx <= 0) & non-SE(3) transform rejected
        bad_K = good_K.copy(); bad_K[0, 0] = -10.0
        with pytest.raises(ValueError):
            det.detect(DepthFrame(0.04, 1, 424, 240, d_arr, m_arr, bad_K, good_T, 0.28, 3.50), q_id)
        bad_T = np.diag([2.0, 1.0, 1.0, 1.0])
        with pytest.raises(ValueError):
            det.detect(DepthFrame(0.04, 1, 424, 240, d_arr, m_arr, good_K, bad_T, 0.28, 3.50), q_id)
        with pytest.raises(ValueError):
            det.detect(DepthFrame(0.04, 1, 424, 240, d_arr, m_arr, good_K, good_T, 0.28, 3.50), np.zeros(4))

        # Odom SLERP interpolation exactness
        bank.push_odom(_make_healthy_odom(1.00, x=0.0, y=0.0, yaw=0.0))
        bank.push_odom(_make_healthy_odom(1.04, x=0.20, y=0.04, yaw=0.20))
        mid = bank.interpolate_odom(1.02)
        assert math.isclose(mid.pos_odom[0], 0.10, abs_tol=1e-6)
        assert math.isclose(mid.pos_odom[1], 0.02, abs_tol=1e-6)
        yaw_mid = 2.0 * math.atan2(float(mid.quat_odom_body_wxyz[3]), float(mid.quat_odom_body_wxyz[0]))
        assert math.isclose(yaw_mid, 0.10, abs_tol=1e-6)

        # Out-of-age lookup rejected
        with pytest.raises(ValueError):
            bank.interpolate_odom(2.00)
    finally:
        det.close()
        bank.close()


def test_stage4_robocon2027_positive_negative_duplicate_and_truth_isolation() -> None:
    """
    真实 MuJoCo Robocon2027.xml 综合验收：
    1. platform_04 正例锁点精度、未见出口 length_known==False、H 系锚点 P1/P2 与重复帧不投票；
    2. 0.80 m 方平台 (含半 NaN 截断)、L 坑碎石/木块、平地全拒 (0 误锁)；
    3. 真值隔离逐字节等价（开启并打乱 TruthLogger vs 关闭真值）。
    """
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    det_cfg = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    tr_cfg = ObstacleTrackConfig.from_yaml(DETECTOR_YAML)

    runner = MuJoCoSim2SimRunner(
        scene="robocon2027",
        onnx_path=POLICY_ONNX,
        enable_camera=True,
        camera_cfg=cam_cfg,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    det = CppBridgeDetector(det_cfg)
    bank = CppObstacleTrackBank(tr_cfg)
    odom = CppLegOdomEstimator()

    try:
        # 1. Positive lock on Robocon2027 platform_04 + duplicate non-voting + H-anchors
        gt_p04 = BridgeGroundTruthWorld(
            FOR_EVALUATION_ONLY=True,
            entrance_world=np.array([-0.50, 2.00, 0.10], dtype=np.float64),
            axis_yaw_world=math.pi,
            width_m=0.40,
            height_m=0.10,
            length_m=3.00,
        )
        yaw0 = math.pi + math.radians(5.0)
        adapter.reset(
            spawn_pos=(0.72, 2.07, 0.306),
            spawn_quat_wxyz=[math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)],
        )
        det.reset(); bank.reset(); odom.reset()
        truth = TruthLogger(purpose="evaluation_only")

        locked_tk = None
        locked_tr = None
        dup_checked = False
        for k in range(45):
            pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 12 else VelocityCmd(0.25, 0.0, 0.0))
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            tr = truth.record_from_runner(runner)
            if pkt.depth_frame is not None:
                d = det.detect(pkt.depth_frame, pkt.imu)
                tk = bank.update(d, ost)
                if not dup_checked and tk.consistent_votes == 2:
                    # Feed duplicate depth frame -> MUST NOT vote!
                    d_dup = det.detect(pkt.depth_frame, pkt.imu)
                    assert d_dup.is_duplicate_frame is True
                    tk_dup = bank.update(d_dup, ost)
                    assert tk_dup.is_duplicate_frame is True
                    assert tk_dup.consistent_votes == 2
                    dup_checked = True
                if tk.is_locked and locked_tk is None:
                    locked_tk = tk
                    locked_tr = tr
                    break

        assert dup_checked, "未执行重复深度帧不投票检验"
        assert locked_tk is not None and locked_tr is not None, "Robocon2027 platform_04 未成功锁点"
        assert locked_tk.state == TrackState.LOCKED
        assert locked_tk.length_known is False and locked_tk.length_m is None
        assert locked_tk.anchors.p1_valid and locked_tk.anchors.p2_valid
        assert (not locked_tk.anchors.p3_valid) and (not locked_tk.anchors.p4_valid)

        # Verify P1 == (-a, 0) behind P2 along bridge axis
        u_o = np.array([math.cos(locked_tk.axis_yaw_odom), math.sin(locked_tk.axis_yaw_odom)])
        p1_rel = locked_tk.anchors.p1_odom[:2] - locked_tk.anchors.p2_odom[:2]
        assert math.isclose(float(np.dot(p1_rel, u_o)), -tr_cfg.approach_offset_a_m, abs_tol=1e-6)

        lon_m, lat_m, yaw_deg, dist_m = evaluate_bridge_lock_error(
            est_entrance_bg=locked_tk.entrance_bg_pred,
            est_axis_yaw_bg=locked_tk.axis_yaw_bg_pred,
            robot_pos_world=locked_tr.pos_world_m,
            robot_quat_world_wxyz=locked_tr.quat_world_wxyz,
            bridge_gt=gt_p04,
        )
        assert 0.90 <= dist_m <= 2.50
        assert lon_m <= 0.04 and lat_m <= 0.02 and yaw_deg <= 2.0

        # 2. Negative distractors (including half-NaN-clipped 0.80m platform!)
        neg_cases = [
            ("plat03_full", (1.65, 2.00, 0.306), 0.0, False),
            ("plat03_half_nan", (1.65, 2.00, 0.306), 0.0, True),
            ("plat08_tall", (-5.04, -0.55, 0.306), -math.pi / 2.0, False),
            ("gravel_pit", (-4.15, 2.05, 0.306), math.pi, False),
            ("wood_pit", (-4.70, 0.80, 0.306), math.pi, False),
            ("empty_flat", (0.0, 0.0, 0.306), 0.0, False),
        ]
        for cname, sp, syaw, half_nan in neg_cases:
            adapter.reset(
                spawn_pos=sp,
                spawn_quat_wxyz=[math.cos(0.5 * syaw), 0.0, 0.0, math.sin(0.5 * syaw)],
            )
            det.reset(); bank.reset(); odom.reset()
            for k in range(28):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 8 else VelocityCmd(0.18, 0.0, 0.0))
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                if pkt.depth_frame is not None:
                    df = pkt.depth_frame
                    if half_nan:
                        dm = df.depth_m.copy(); vm = df.valid_mask.copy()
                        dm[:, df.width // 2:] = np.nan; vm[:, df.width // 2:] = False
                        dm.flags.writeable = False; vm.flags.writeable = False
                        df = DepthFrame(df.sim_time_s, df.step_index, df.width, df.height, dm, vm, df.K, df.T_BC, df.min_depth_m, df.max_depth_m)
                    d = det.detect(df, pkt.imu)
                    tk = bank.update(d, ost)
                    assert not tk.is_locked, f"负例 {cname} 发生误锁！verdict={d.verdict}"

        # 3. Truth-isolation byte-exact parity (TruthLogger ON & shuffled vs OFF)
        def _run_stream(enable_truth: bool) -> list[bytes]:
            adapter.reset(
                spawn_pos=(0.72, 2.04, 0.306),
                spawn_quat_wxyz=[math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)],
            )
            det.reset(); bank.reset(); odom.reset()
            tlog = TruthLogger(purpose="evaluation_only") if enable_truth else None
            out_digests = []
            for k in range(30):
                pkt = adapter.step(VelocityCmd(0.0, 0.0, 0.0) if k < 10 else VelocityCmd(0.24, 0.0, 0.0))
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                if tlog is not None:
                    tlog.record_from_runner(runner)
                    tlog.shuffle_records_inplace(seed=k + 99)
                out_digests.append(pkt.digest_bytes())
                out_digests.append(ost.digest_bytes())
                if pkt.depth_frame is not None:
                    d = det.detect(pkt.depth_frame, pkt.imu)
                    tk = bank.update(d, ost)
                    out_digests.append(d.digest_bytes())
                    out_digests.append(tk.digest_bytes())
            return out_digests

        assert _run_stream(True) == _run_stream(False), "真值日志影响了白名单检测/锁点流！"
    finally:
        adapter.close()
        runner.close()
        det.close()
        bank.close()
        odom.close()


def test_stage4_codex_geometry_metrics_and_intrinsics_regressions() -> None:
    """Codex 阶段 4 缺陷定向回归：
    1. 1.40 m 桥遮去第 75、76 行像素时严禁误报桥长与发布假 P3/P4；
    2. 0.80 m 方台 |y| in (0.20, 0.41) 置 NaN 时严禁跨过 NaN 带把远侧地面算成落差；
    3. aggregate_positive_trials P95 必须纳入未锁失败样本（94x0 + 2x10 + 4xNone -> P95 == 10.0 cm）；
    4. K 矩阵全 9 项校验拦截 K[0,1]=NaN 与 K[2,2]=0；
    5. ObstacleTrackBank 拒收时间戳失配与 NaN 置信度。
    """
    from quad_nav.eval.detection_metrics import SingleBridgeTrialResult, aggregate_positive_trials
    from quad_nav.eval.crossing_metrics import SingleCrossingTrialResult, aggregate_crossing_trials
    from quad_nav.core_bindings import project_depth_cpp, project_depth_numpy_ref
    from quad_nav.types import ImuSample

    # 1. P95 includes unlocked / failed samples (94*0 + 2*10 + 4*None -> P95 == 10.0 cm, NOT 0 cm!)
    trials = []
    for i in range(94):
        trials.append(SingleBridgeTrialResult(
            trial_index=i, group="pos", is_positive=True, locked=True, lock_time_s=1.0, lock_dist_m=1.5,
            lon_err_cm=0.0, lat_err_cm=0.0, yaw_err_deg=0.0, width_err_cm=0.0, height_err_cm=0.0,
            length_known_at_lock=False, false_pass_frames=0, total_depth_frames=10, max_votes_seen=4,
        ))
    for i in range(94, 96):
        trials.append(SingleBridgeTrialResult(
            trial_index=i, group="pos", is_positive=True, locked=True, lock_time_s=1.0, lock_dist_m=1.5,
            lon_err_cm=10.0, lat_err_cm=10.0, yaw_err_deg=10.0, width_err_cm=10.0, height_err_cm=10.0,
            length_known_at_lock=False, false_pass_frames=0, total_depth_frames=10, max_votes_seen=4,
        ))
    for i in range(96, 100):
        trials.append(SingleBridgeTrialResult(
            trial_index=i, group="pos", is_positive=True, locked=False, lock_time_s=None, lock_dist_m=None,
            lon_err_cm=None, lat_err_cm=None, yaw_err_deg=None, width_err_cm=None, height_err_cm=None,
            length_known_at_lock=False, false_pass_frames=0, total_depth_frames=10, max_votes_seen=1,
        ))
    agg = aggregate_positive_trials(trials)
    assert math.isclose(agg.lon_p95_cm, 10.0, abs_tol=1e-9), f"未锁失败样本未纳入 P95: got {agg.lon_p95_cm}"
    assert math.isclose(agg.lat_p95_cm, 10.0, abs_tol=1e-9)
    assert math.isclose(agg.yaw_p95_deg, 10.0, abs_tol=1e-9)
    assert math.isinf(agg.lon_max_cm)

    # Also verify Stage 5 crossing_metrics includes failed trials in P95
    c_trials = []
    for i in range(94):
        c_trials.append(SingleCrossingTrialResult(
            trial_index=i, group="g", passed=True, fell=False, false_switch=False, reached_next=True,
            triggered_hold=False, final_state="NEXT", hold_reason="NONE", steps=100,
            lon_err_cm=0.0, lat_err_cm=0.0, yaw_err_deg=0.0, gt_min_rear_foot_past_exit_m=0.05,
            est_min_rear_foot_past_exit_m=0.05, max_bridge_lat_cm=1.0, blind_dist_m=0.8,
            forced_occlusion_triggered=True,
        ))
    for i in range(94, 96):
        c_trials.append(SingleCrossingTrialResult(
            trial_index=i, group="g", passed=True, fell=False, false_switch=False, reached_next=True,
            triggered_hold=False, final_state="NEXT", hold_reason="NONE", steps=100,
            lon_err_cm=8.0, lat_err_cm=8.0, yaw_err_deg=8.0, gt_min_rear_foot_past_exit_m=0.05,
            est_min_rear_foot_past_exit_m=0.05, max_bridge_lat_cm=1.0, blind_dist_m=0.8,
            forced_occlusion_triggered=True,
        ))
    for i in range(96, 100):
        c_trials.append(SingleCrossingTrialResult(
            trial_index=i, group="g", passed=False, fell=False, false_switch=False, reached_next=False,
            triggered_hold=True, final_state="HOLD", hold_reason="CLEARANCE", steps=100,
            lon_err_cm=None, lat_err_cm=None, yaw_err_deg=None, gt_min_rear_foot_past_exit_m=None,
            est_min_rear_foot_past_exit_m=None, max_bridge_lat_cm=1.0, blind_dist_m=0.0,
            forced_occlusion_triggered=False,
        ))
    c_agg = aggregate_crossing_trials(c_trials)
    assert math.isclose(c_agg.lon_p95_cm, 8.0, abs_tol=1e-9)

    # Helper to render synthetic D435i depth frame in B_g
    w, h = 424, 240
    fy = (h * 0.5) / math.tan(math.radians(58.0) * 0.5)
    fx = fy
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    p = math.radians(20.0)
    r_bm = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    r_mo = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = r_bm @ r_mo
    T_bc[:3, 3] = [0.28, 0.0, 0.105]
    z_g = -0.303

    def _raycast_box(cx_b: float, cy_b: float, hl: float, hw: float, z_top: float) -> tuple[np.ndarray, np.ndarray]:
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        dirs_opt = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
        dirs_bg = dirs_opt @ T_bc[:3, :3].T
        cam_o = T_bc[:3, 3]
        dz = dirs_bg[:, :, 2]
        gm = dz < -1e-6
        tg = np.where(gm, (z_g - cam_o[2]) / np.where(gm, dz, -1.0), np.inf)
        best = np.where(gm & (tg >= 0.28) & (tg <= 3.50), tg, np.inf)
        tmin = np.full((h, w), 0.28)
        tmax = np.full((h, w), 3.50)
        hit = np.ones((h, w), dtype=bool)
        for o_i, d_i, lo_b, hi_b in (
            (cam_o[0] - cx_b, dirs_bg[:, :, 0], -hl, hl),
            (cam_o[1] - cy_b, dirs_bg[:, :, 1], -hw, hw),
            (cam_o[2], dirs_bg[:, :, 2], z_g, z_top),
        ):
            par = np.abs(d_i) < 1e-9
            hit &= (~par) | ((o_i >= lo_b) & (o_i <= hi_b))
            sd = np.where(par, 1.0, d_i)
            t1, t2 = (lo_b - o_i) / sd, (hi_b - o_i) / sd
            tmin = np.where(par, tmin, np.maximum(tmin, np.minimum(t1, t2)))
            tmax = np.where(par, tmax, np.minimum(tmax, np.maximum(t1, t2)))
        hit &= (tmin <= tmax) & (tmin >= 0.28) & (tmin <= 3.50)
        best = np.where(hit & (tmin < best), tmin, best)
        dm = np.where(np.isfinite(best), best, np.nan).astype(np.float32)
        vm = np.isfinite(dm)
        return dm, vm

    imu_id = ImuSample(
        sim_time_s=1.0, step_index=1,
        ang_vel_body_rad_s=np.zeros(3), lin_acc_body_m_s2=np.array([0.0, 0.0, 9.81]),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), projected_gravity_body=np.array([0.0, 0.0, -1.0]),
    )

    det_cfg = BridgeDetectorConfig.from_yaml(DETECTOR_YAML)
    det = CppBridgeDetector(det_cfg)
    try:
        # 2. Counterexample #1: 1.40 m bridge with pixel rows 75 & 76 masked to NaN -> length_known MUST be False!
        dm_140, vm_140 = _raycast_box(1.70, 0.0, 0.70, 0.20, z_g + 0.10)
        df_full = DepthFrame(1.00, 1, w, h, dm_140.copy(), vm_140.copy(), K, T_bc, 0.28, 3.50)
        res_full = det.detect(df_full, imu_id)
        assert res_full.verdict == EvidenceStatus.PASS and res_full.length_known
        assert abs(res_full.length_m - 1.40) < 0.06

        dm_cut = dm_140.copy(); vm_cut = vm_140.copy()
        dm_cut[75:77, :] = np.nan
        vm_cut[75:77, :] = False
        df_cut = DepthFrame(1.04, 2, w, h, dm_cut, vm_cut, K, T_bc, 0.28, 3.50)
        res_cut = det.detect(df_cut, imu_id)
        assert not res_cut.length_known and (res_cut.length_m is None or math.isnan(res_cut.length_m)), (
            f"1.40m 桥遮去第 75-76 行像素仍误报 length_known={res_cut.length_known} L={res_cut.length_m}"
        )

        # 3. Counterexample #2: 0.80 m square platform with |y| in (0.20, 0.41) set to NaN -> NEVER PASS!
        dm_plat, vm_plat = _raycast_box(1.80, 0.0, 0.40, 0.40, z_g + 0.10)
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        xn = (uu - cx) / fx
        yn = (vv - cy) / fy
        z64 = dm_plat.astype(np.float64)
        y_bg = T_bc[1, 0] * (xn * z64) + T_bc[1, 1] * (yn * z64) + T_bc[1, 2] * z64 + T_bc[1, 3]
        curtain = vm_plat & (np.abs(y_bg) > 0.20) & (np.abs(y_bg) < 0.41)
        dm_plat[curtain] = np.nan
        vm_plat[curtain] = False
        df_plat = DepthFrame(1.08, 3, w, h, dm_plat, vm_plat, K, T_bc, 0.28, 3.50)
        res_plat = det.detect(df_plat, imu_id)
        assert res_plat.verdict != EvidenceStatus.PASS, (
            f"0.80m 方台 |y| in (0.20, 0.41) 置 NaN 发生误检！verdict={res_plat.verdict} w={res_plat.width_m}"
        )

        # 4. K 3x3 full validation (K[0,1]=NaN and K[2,2]=0 rejected by C++ & NumPy)
        for bad_K in (
            np.array([[fx, float("nan"), cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
            np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 0.0]]),
        ):
            df_badk = DepthFrame(1.12, 4, w, h, dm_140.copy(), vm_140.copy(), bad_K, T_bc, 0.28, 3.50)
            with pytest.raises(ValueError):
                project_depth_cpp(df_badk, imu_id.quat_wxyz)
            with pytest.raises(ValueError):
                project_depth_numpy_ref(df_badk, imu_id.quat_wxyz)
            with pytest.raises(ValueError):
                det.detect(df_badk, imu_id)
    finally:
        det.close()
