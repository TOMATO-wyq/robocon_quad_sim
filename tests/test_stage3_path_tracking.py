"""
ROBOCON 阶段 3 硬验收自动化测试套件：
1. 纯 C++17 路径生成器（直线、五次多项式 S 曲线起终点 1/2 阶导严格为 0 + 峰值横速校验、Catmull-Rom 样条）与非法输入拒收；
2. C ABI v4 版本与全部新增结构体 struct_size 校验（含不兼容拦截单测）；
3. 安全保护检验：低置信度 / 失支撑 / 超时 (>0.15s) / 大倾角 / NaN / dt<=0 立即输出精确零速；
4. 真值隔离逐字节检验（开并反复打乱 TruthLogger vs 关真值，闭环命令流与里程计轨迹逐字节一致）+ 静态 AST 隔离守卫；
5. 真实闭环（阶段 2 LegOdom + 阶段 3 PathTracker 驱动 policy.onnx）2.0 m 直线 × 30 次：
   - 离线起点对齐真值：横向 P95 <= 3 cm、航向 P95 <= 3.0°、终点 P95 <= 5 cm、零跌倒 (30/30)；
6. 真实闭环 ±0.20 m 五次多项式 S 弯 × 30 次（左移 +0.20 m 15 次 + 右移 -0.20 m 15 次，前进 2.0 m，车头朝前）：
   - 离线起点对齐真值：横向 P95 <= 3 cm、航向 P95 <= 3.0°、终点 P95 <= 5 cm、零跌倒 (30/30)；
7. 1500 拍 C++ 控制器单步耗时基准（mean 与 P99 < 0.5 ms）。
"""
from __future__ import annotations

import ast
import ctypes
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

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
    generate_catmull_rom_path,
    generate_quintic_scurve_path,
    generate_straight_path,
    generate_straight_path_from_heading,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.core_bindings import (
    EXPECTED_ABI_VERSION,
    _QncLegOdomConfig,
    _QncLegOdomState,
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
    SingleRunTrackingResult,
    TruthLogger,
    aggregate_batch_tracking,
    align_gt_2d_to_odom_start,
    evaluate_gt_against_path2d,
    quat_wxyz_to_yaw,
    wrap_angle_rad,
)
from quad_sim.runner import MuJoCoSim2SimRunner

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
TRACKER_YAML = REPO_ROOT / "configs" / "nav_tracker.yaml"


def _make_healthy_odom_state(
    t: float = 0.02,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    vx_o: float = 0.0,
    vy_o: float = 0.0,
    wz: float = 0.0,
    confidence: float = 0.95,
    health: LegOdomHealth = LegOdomHealth.HEALTHY,
    roll: float = 0.0,
    pitch: float = 0.0,
) -> LegOdomState:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    quat = np.array([
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    ], dtype=np.float64)
    return LegOdomState(
        sim_time_s=t,
        initialized=True,
        health=health,
        confidence=confidence,
        pos_odom=np.array([x, y, 0.0], dtype=np.float64),
        quat_odom_body_wxyz=quat,
        vel_odom=np.array([vx_o, vy_o, 0.0], dtype=np.float64),
        vel_body=np.array([vx_o, vy_o, 0.0], dtype=np.float64),
        ang_vel_body=np.array([0.0, 0.0, wz], dtype=np.float64),
        gyro_bias=np.zeros(3, dtype=np.float64),
        acc_bias=np.zeros(3, dtype=np.float64),
        pose_cov_6x6=np.eye(6, dtype=np.float64) * 1e-4,
        twist_cov_6x6=np.eye(6, dtype=np.float64) * 1e-4,
        stance_prob=np.ones(4, dtype=np.float64),
        active_stance_legs=4,
        zupt_active=False,
    )


def _run_closed_loop_trial(
    runner: MuJoCoSim2SimRunner,
    adapter: SimSensorAdapter,
    odom: CppLegOdomEstimator,
    tracker: CppPathTracker,
    *,
    mode: str,
    run_index: int,
    lateral_offset_m: float,
    rng: np.random.Generator,
) -> SingleRunTrackingResult:
    spawn_yaw = float(rng.uniform(-math.pi, math.pi))
    spawn_x = float(rng.uniform(-0.20, 0.20))
    spawn_y = float(rng.uniform(-0.20, 0.20))
    q_spawn = [math.cos(0.5 * spawn_yaw), 0.0, 0.0, math.sin(0.5 * spawn_yaw)]
    adapter.reset(spawn_pos=(spawn_x, spawn_y, 0.306), spawn_quat_wxyz=q_spawn, clear_command=True)
    odom.reset()
    tracker.reset()
    truth = TruthLogger(purpose="evaluation_only")

    # Random standing settle (25..55 steps) varies initial gait phase & micro-stance across runs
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

    # Small random initial path alignment micro-perturbation (lateral +-0.8cm, heading +-1.0deg)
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
    fell = False
    reached_step: int | None = None
    for step in range(520):
        out = tracker.track(st, path, 0.02)
        pkt = adapter.step_proprio(out.cmd)
        tr = truth.record_from_runner(runner)
        st = odom.update(pkt)

        gt_pos_w.append(tr.pos_world_m.copy())
        gt_quat_w.append(tr.quat_world_wxyz.copy())
        est_pos_o.append(st.pos_odom[:2].copy())
        est_yaw_o.append(quat_wxyz_to_yaw(st.quat_odom_body_wxyz))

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

    return SingleRunTrackingResult(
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


def test_stage3_path_generators_and_validation() -> None:
    """验证直线、五次多项式 S 曲线（起终点 1/2 阶导为 0、峰值横速约束）与 Catmull-Rom 样条及非法输入拦截。"""
    p_line = generate_straight_path((0.0, 0.0), (2.0, 0.0), ds_m=0.02)
    assert p_line.total_length == pytest.approx(2.0, abs=1e-12)
    assert p_line.max_abs_curvature == pytest.approx(0.0, abs=1e-12)
    assert not p_line.xy.flags.writeable

    # Quintic S-curve (+0.20m)
    peak_vy = compute_quintic_scurve_peak_vy(2.0, 0.20, 0.40)
    assert peak_vy == pytest.approx(1.875 * 0.20 * 0.40 / 2.0, abs=1e-12)
    scfg = QuinticSCurveConfig(
        start_x=0.5, start_y=-0.3, longitudinal_length_m=2.0, lateral_offset_m=0.20,
        frame_yaw_rad=0.42, ds_m=0.02, nominal_vx_m_s=0.40, max_lateral_vel_m_s=0.30,
        keep_heading_aligned_to_frame=True,
    )
    p_s = generate_quintic_scurve_path(scfg)
    assert p_s.total_length > 2.0
    assert abs(wrap_angle_rad(p_s.tangent_yaw[0] - 0.42)) < 1e-12
    assert abs(wrap_angle_rad(p_s.tangent_yaw[-1] - 0.42)) < 1e-12
    assert abs(p_s.curvature[0]) < 1e-12 and abs(p_s.curvature[-1]) < 1e-12
    assert np.all(np.abs(np.arctan2(np.sin(p_s.heading_yaw - 0.42), np.cos(p_s.heading_yaw - 0.42))) < 1e-12)

    # Reject peak vy violation & non-positive length / NaN
    with pytest.raises(ValueError):
        generate_quintic_scurve_path(QuinticSCurveConfig(
            longitudinal_length_m=2.0, lateral_offset_m=0.20, nominal_vx_m_s=0.40, max_lateral_vel_m_s=0.05
        ))
    with pytest.raises(ValueError):
        generate_quintic_scurve_path(QuinticSCurveConfig(longitudinal_length_m=0.0))
    with pytest.raises(ValueError):
        generate_straight_path((float("nan"), 0.0), (1.0, 0.0))
    with pytest.raises(ValueError):
        generate_straight_path((0.0, 0.0), (0.0, 0.0))

    # Catmull-Rom spline
    wps = np.array([[0.0, 0.0], [0.8, 0.2], [1.6, -0.2], [2.4, 0.0]], dtype=np.float64)
    p_cr = generate_catmull_rom_path(wps, ds_m=0.02)
    assert p_cr.total_length > 2.4
    assert np.linalg.norm(p_cr.xy[0] - wps[0]) < 1e-9
    assert np.linalg.norm(p_cr.xy[-1] - wps[-1]) < 1e-9
    with pytest.raises(ValueError):
        generate_catmull_rom_path(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        generate_catmull_rom_path(np.array([[0.0, 0.0], [float("inf"), 1.0]]))


def test_stage3_abi_v4_and_safety_protections() -> None:
    """校验 C ABI v4 与全部新增结构体 struct_size，以及低置信度/超时/倾角/NaN/dt<=0 零速保护。"""
    lib = get_core_lib()
    assert int(lib.quad_nav_abi_version()) == EXPECTED_ABI_VERSION and EXPECTED_ABI_VERSION >= 4
    assert int(lib.quad_nav_path_point_2d_size()) == ctypes.sizeof(_QncPathPoint2D)
    assert int(lib.quad_nav_quintic_scurve_config_size()) == ctypes.sizeof(_QncQuinticSCurveConfig)
    assert int(lib.quad_nav_path_tracker_config_size()) == ctypes.sizeof(_QncPathTrackerConfig)
    assert int(lib.quad_nav_tracker_output_size()) == ctypes.sizeof(_QncTrackerOutput)

    # Incompatible struct_size rejection in verify_core_abi
    def _fn(v):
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
        quad_nav_path_tracker_config_size=_fn(12),  # wrong size!
        quad_nav_tracker_output_size=_fn(ctypes.sizeof(_QncTrackerOutput)),
    )
    with pytest.raises(RuntimeError, match="字节大小不匹配"):
        verify_core_abi(bad_fake)

    # Safety protections
    cfg = PathTrackerConfig.from_yaml(TRACKER_YAML)
    tracker = CppPathTracker(cfg)
    path = generate_straight_path((0.0, 0.0), (2.0, 0.0), ds_m=0.02)
    try:
        good = _make_healthy_odom_state(t=0.02, x=0.2, y=-0.05)
        out = tracker.track(good, path, 0.02)
        assert out.tracker_status == TrackerStatus.TRACKING and out.vx_cmd > 0.0

        # Low confidence
        o_low = tracker.track(_make_healthy_odom_state(t=0.04, x=0.2, confidence=0.10), path, 0.02)
        assert o_low.tracker_status == TrackerStatus.SAFETY_STOP_LOW_CONFIDENCE
        assert (o_low.vx_cmd, o_low.vy_cmd, o_low.wz_cmd) == (0.0, 0.0, 0.0)

        # Airborne health
        o_air = tracker.track(_make_healthy_odom_state(t=0.06, x=0.2, health=LegOdomHealth.AIRBORNE), path, 0.02)
        assert o_air.tracker_status == TrackerStatus.SAFETY_STOP_LOW_CONFIDENCE
        assert (o_air.vx_cmd, o_air.vy_cmd, o_air.wz_cmd) == (0.0, 0.0, 0.0)

        # Odom timeout (> 0.15s)
        o_to = tracker.track(good, path, 0.02, odom_age_s=0.20)
        assert o_to.tracker_status == TrackerStatus.SAFETY_STOP_TIMEOUT
        assert (o_to.vx_cmd, o_to.vy_cmd, o_to.wz_cmd) == (0.0, 0.0, 0.0)

        # Large tilt
        o_tilt = tracker.track(_make_healthy_odom_state(t=0.08, x=0.2, roll=0.55), path, 0.02)
        assert o_tilt.tracker_status == TrackerStatus.SAFETY_STOP_TILT
        assert (o_tilt.vx_cmd, o_tilt.vy_cmd, o_tilt.wz_cmd) == (0.0, 0.0, 0.0)

        # NaN input & dt <= 0
        o_nan = tracker.track(_make_healthy_odom_state(t=0.10, x=float("nan")), path, 0.02)
        assert o_nan.tracker_status == TrackerStatus.SAFETY_STOP_INVALID_INPUT
        assert (o_nan.vx_cmd, o_nan.vy_cmd, o_nan.wz_cmd) == (0.0, 0.0, 0.0)

        o_dt0 = tracker.track(good, path, 0.0)
        assert o_dt0.tracker_status == TrackerStatus.SAFETY_STOP_INVALID_INPUT
        assert (o_dt0.vx_cmd, o_dt0.vy_cmd, o_dt0.wz_cmd) == (0.0, 0.0, 0.0)

        # Codex Stage 3 regression: empty path & NaN/Inf path must return safe zero velocity (never raise ValueError!)
        from quad_nav.path import Path2D, PathPoint2D
        empty_arr = np.zeros((0, 2), dtype=np.float64)
        empty_1d = np.zeros((0,), dtype=np.float64)
        empty_path = Path2D(
            points=(), xy=empty_arr, s=empty_1d, tangent_yaw=empty_1d,
            heading_yaw=empty_1d, curvature=empty_1d, total_length=0.0, max_abs_curvature=0.0,
        )
        o_empty = tracker.track(good, empty_path, 0.02)
        assert o_empty.tracker_status == TrackerStatus.NO_PATH
        assert (o_empty.vx_cmd, o_empty.vy_cmd, o_empty.wz_cmd) == (0.0, 0.0, 0.0)

        nan_pts = (
            PathPoint2D(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            PathPoint2D(float("nan"), 0.0, 1.0, 0.0, 0.0, 0.0),
        )
        nan_path = Path2D(
            points=nan_pts,
            xy=np.array([[0.0, 0.0], [float("nan"), 0.0]]),
            s=np.array([0.0, 1.0]),
            tangent_yaw=np.zeros(2),
            heading_yaw=np.zeros(2),
            curvature=np.zeros(2),
            total_length=1.0,
            max_abs_curvature=0.0,
        )
        o_nan_path = tracker.track(good, nan_path, 0.02)
        assert o_nan_path.tracker_status == TrackerStatus.SAFETY_STOP_INVALID_INPUT
        assert (o_nan_path.vx_cmd, o_nan_path.vy_cmd, o_nan_path.wz_cmd) == (0.0, 0.0, 0.0)

        # Codex Stage 3 final-acceptance regression: non-finite / non-positive total_length & max_abs_curvature
        valid_pts = (
            PathPoint2D(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            PathPoint2D(1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        )
        for bad_len, bad_curv in (
            (float("nan"), 0.0),
            (float("inf"), 0.0),
            (0.0, 0.0),
            (-0.5, 0.0),
            (1.0, float("nan")),
            (1.0, -0.1),
        ):
            bad_meta_path = Path2D(
                points=valid_pts,
                xy=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64),
                s=np.array([0.0, 1.0], dtype=np.float64),
                tangent_yaw=np.zeros(2, dtype=np.float64),
                heading_yaw=np.zeros(2, dtype=np.float64),
                curvature=np.zeros(2, dtype=np.float64),
                total_length=bad_len,
                max_abs_curvature=bad_curv,
            )
            o_bad_meta = tracker.track(good, bad_meta_path, 0.02)
            assert o_bad_meta.tracker_status == TrackerStatus.SAFETY_STOP_INVALID_INPUT
            assert (o_bad_meta.vx_cmd, o_bad_meta.vy_cmd, o_bad_meta.wz_cmd) == (0.0, 0.0, 0.0)

        # Codex C ABI regression: all 3 path generators reject out_points[0].struct_size in {0, 1}
        cap = 128
        c_scfg = _QncQuinticSCurveConfig()
        lib.qnc_default_quintic_scurve_config(ctypes.byref(c_scfg))
        wps_c = (ctypes.c_double * 6)(0.0, 0.0, 0.5, 0.1, 1.0, 0.0)
        for bad_sz in (0, 1):
            buf = (_QncPathPoint2D * cap)()
            for i in range(cap):
                buf[i].struct_size = ctypes.sizeof(_QncPathPoint2D)
            buf[0].struct_size = bad_sz
            cnt = ctypes.c_uint64(0)
            tlen = ctypes.c_double(0.0)
            assert lib.qnc_generate_straight_path(
                0.0, 0.0, 1.0, 0.0, 0.05, 0, 0.0, 0.0, buf, cap, ctypes.byref(cnt), ctypes.byref(tlen)
            ) != 0
            assert lib.qnc_generate_quintic_scurve_path(
                ctypes.byref(c_scfg), buf, cap, ctypes.byref(cnt), ctypes.byref(tlen)
            ) != 0
            assert lib.qnc_generate_catmull_rom_path(
                wps_c, 3, 0.05, 1, 0.0, 0.5, buf, cap, ctypes.byref(cnt), ctypes.byref(tlen)
            ) != 0

        # Type safety: reject raw dict / non-LegOdomState
        with pytest.raises(TypeError):
            tracker.track({"pos_odom": [0, 0, 0]}, path, 0.02)  # type: ignore[arg-type]
    finally:
        tracker.close()


def test_stage3_truth_isolation_bit_exact_and_cpp_latency() -> None:
    """开启并随机打乱 TruthLogger vs 关闭真值：闭环指令流与里程计轨迹逐字节一致 + AST 守卫 + 1500 拍耗时。"""
    cfg = PathTrackerConfig.from_yaml(TRACKER_YAML)

    def _run_one(with_truth: bool) -> tuple[list[bytes], list[bytes]]:
        r = MuJoCoSim2SimRunner(
            onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=with_truth
        )
        a = SimSensorAdapter(r, include_rgb_for_vis=False)
        o = CppLegOdomEstimator()
        tr_ctrl = CppPathTracker(cfg)
        tl = TruthLogger(purpose="evaluation_only") if with_truth else None
        cmd_bytes: list[bytes] = []
        odom_bytes: list[bytes] = []
        try:
            st = None
            for _ in range(25):
                pkt = a.step_proprio(VelocityCmd(0.0, 0.0, 0.0))
                st = o.update(pkt)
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
            for k in range(160):
                out = tr_ctrl.track(st, path, 0.02)
                cmd = out.cmd
                cmd_bytes.append(cmd.to_bytes())
                pkt = a.step_proprio(cmd)
                st = o.update(pkt)
                odom_bytes.append(st.digest_bytes())
                if tl is not None:
                    tl.record_from_runner(r)
                    if k % 15 == 0 and len(tl.records) > 2:
                        tl.shuffle_records_inplace(seed=k + 77)
        finally:
            tr_ctrl.close()
            o.close()
            a.close()
            r.close()
        return cmd_bytes, odom_bytes

    cmds_a, odom_a = _run_one(True)
    cmds_b, odom_b = _run_one(False)
    assert cmds_a == cmds_b, "开启/打乱 TruthLogger 改变了闭环控制指令流！"
    assert odom_a == odom_b, "开启/打乱 TruthLogger 改变了闭环估计轨迹！"

    # Static AST isolation guard on path.py and tracker.py
    forbidden = {"GroundTruthEvaluator", "TruthLogger", "gt_eval", "ncon", "efc_force", "MuJoCoSim2SimRunner"}
    for fname in ("path.py", "tracker.py"):
        py_path = REPO_ROOT / "quad_nav" / fname
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden:
                raise AssertionError(f"{py_path} 违规引用了隔离符号: {node.id}")
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                raise AssertionError(f"{py_path} 违规访问了隔离属性: {node.attr}")

    # 1500-step C++ tracker latency benchmark
    tracker = CppPathTracker(cfg)
    path = generate_quintic_scurve_path(QuinticSCurveConfig(longitudinal_length_m=2.0, lateral_offset_m=0.20))
    tracker.set_path(path)
    try:
        lat_us = []
        for k in range(1500):
            s_frac = (k % 100) / 100.0
            st = _make_healthy_odom_state(t=0.02 * (k + 1), x=1.8 * s_frac, y=0.18 * s_frac, vx_o=0.35)
            if k % 100 == 0:
                tracker.reset()
            t0 = time.perf_counter()
            tracker.track(st, path, 0.02)
            lat_us.append((time.perf_counter() - t0) * 1e6)
        assert float(np.mean(lat_us)) < 500.0
        assert float(np.percentile(lat_us, 99)) < 500.0
    finally:
        tracker.close()


def test_stage3_closed_loop_straight_30_runs() -> None:
    """2.0 m 直线真实闭环 × 30 次（仅用阶段 2 LegOdom，离线起点对齐打分，30/30 零跌倒）。"""
    cfg = PathTrackerConfig.from_yaml(TRACKER_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    tracker = CppPathTracker(cfg)
    rng = np.random.default_rng(20270301)
    try:
        runs = [
            _run_closed_loop_trial(
                runner, adapter, odom, tracker,
                mode="straight", run_index=i, lateral_offset_m=0.0, rng=rng,
            )
            for i in range(30)
        ]
        m = aggregate_batch_tracking("straight", runs)
        assert m.fall_count == 0, f"直线闭环出现跌倒: {m.fall_count}/30"
        assert m.reached_count == 30, f"直线闭环未全部到达停稳: {m.reached_count}/30"
        assert m.lat_p95_cm <= 3.0, f"直线横向误差 P95 超标: {m.lat_p95_cm:.2f} cm > 3.0 cm"
        assert m.head_p95_deg <= 3.0, f"直线航向误差 P95 超标: {m.head_p95_deg:.2f} deg > 3.0 deg"
        assert m.endpoint_p95_cm <= 5.0, f"直线终点误差 P95 超标: {m.endpoint_p95_cm:.2f} cm > 5.0 cm"
    finally:
        tracker.close()
        odom.close()
        adapter.close()
        runner.close()


def test_stage3_closed_loop_scurve_30_runs() -> None:
    """横移 ±0.20 m 五次多项式 S 弯真实闭环 × 30 次（左 15 + 右 15，保持车头朝前，30/30 零跌倒）。"""
    cfg = PathTrackerConfig.from_yaml(TRACKER_YAML)
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    tracker = CppPathTracker(cfg)
    rng = np.random.default_rng(20270302)
    try:
        runs = [
            _run_closed_loop_trial(
                runner, adapter, odom, tracker,
                mode="scurve", run_index=i, lateral_offset_m=(+0.20 if i < 15 else -0.20), rng=rng,
            )
            for i in range(30)
        ]
        m = aggregate_batch_tracking("scurve", runs)
        assert m.fall_count == 0, f"S 弯闭环出现跌倒: {m.fall_count}/30"
        assert m.reached_count == 30, f"S 弯闭环未全部到达停稳: {m.reached_count}/30"
        assert m.lat_p95_cm <= 3.0, f"S 弯横向误差 P95 超标: {m.lat_p95_cm:.2f} cm > 3.0 cm"
        assert m.head_p95_deg <= 3.0, f"S 弯航向误差 P95 超标: {m.head_p95_deg:.2f} deg > 3.0 deg"
        assert m.endpoint_p95_cm <= 5.0, f"S 弯终点误差 P95 超标: {m.endpoint_p95_cm:.2f} cm > 5.0 cm"
    finally:
        tracker.close()
        odom.close()
        adapter.close()
        runner.close()


def test_stage3_configurable_brief_flight_debounce() -> None:
    """
    校验可配置高速短腾空去抖：
    1) 默认 nav_tracker.yaml (brief_flight_max_ticks=0) 在高速下遇到零支撑仍第 1 拍立刻停车；
    2) 显式开启 (brief_flight_max_ticks=2, min_speed=0.45) 时，高速直立短腾空 1-2 拍不断速，
       第 3 拍无支撑或真悬空 (conf=0.05) 立刻刹停归零。
    """
    base_cfg = PathTrackerConfig.from_yaml(TRACKER_YAML)
    assert base_cfg.brief_flight_max_ticks == 0

    path = generate_straight_path((0.0, 0.0), (3.0, 0.0), ds_m=0.02)

    def _mk_odom(t: float, x: float, vx: float, stance: int, health: LegOdomHealth, conf: float) -> LegOdomState:
        return LegOdomState(
            sim_time_s=t,
            initialized=True,
            health=health,
            confidence=conf,
            pos_odom=np.array([x, 0.0, 0.0], dtype=np.float64),
            quat_odom_body_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            vel_odom=np.array([vx, 0.0, 0.0], dtype=np.float64),
            vel_body=np.array([vx, 0.0, 0.0], dtype=np.float64),
            ang_vel_body=np.zeros(3, dtype=np.float64),
            gyro_bias=np.zeros(3, dtype=np.float64),
            acc_bias=np.zeros(3, dtype=np.float64),
            pose_cov_6x6=np.eye(6, dtype=np.float64) * 1e-4,
            twist_cov_6x6=np.eye(6, dtype=np.float64) * 1e-4,
            stance_prob=np.full(4, 0.9 if stance > 0 else 0.0, dtype=np.float64),
            active_stance_legs=stance,
            zupt_active=False,
        )

    # 1) Default (brief_flight_max_ticks=0) stops immediately on tick 1
    def_fast = PathTrackerConfig(**{**base_cfg.__dict__, "cruise_speed_m_s": 0.65, "max_vx_fwd_m_s": 0.80, "max_ax_m_s2": 2.5})
    tr_def = CppPathTracker(def_fast)
    try:
        tr_def.set_path(path)
        for k in range(20):
            out = tr_def.track(_mk_odom(0.02 * (k + 1), 0.01 * k, 0.62, 2, LegOdomHealth.HEALTHY, 0.90), path, dt=0.02)
        assert out.vx_cmd > 0.50
        out0 = tr_def.track(_mk_odom(0.42, 0.22, 0.62, 0, LegOdomHealth.DEGRADED, 0.45), path, dt=0.02)
        assert out0.tracker_status == TrackerStatus.SAFETY_STOP_LOW_CONFIDENCE
        assert out0.vx_cmd == 0.0 and out0.vy_cmd == 0.0 and out0.wz_cmd == 0.0
    finally:
        tr_def.close()

    # 2) Enabled (brief_flight_max_ticks=2): tolerates 1-2 ticks, stops on tick 3 or true airborne (conf=0.05)
    en_cfg = PathTrackerConfig(
        **{
            **def_fast.__dict__,
            "min_confidence": 0.03,
            "brief_flight_max_ticks": 2,
            "brief_flight_min_speed_m_s": 0.45,
        }
    )
    tr_en = CppPathTracker(en_cfg)
    try:
        tr_en.set_path(path)
        for k in range(20):
            out = tr_en.track(_mk_odom(0.02 * (k + 1), 0.01 * k, 0.62, 2, LegOdomHealth.HEALTHY, 0.90), path, dt=0.02)
        assert out.vx_cmd > 0.50
        out1 = tr_en.track(_mk_odom(0.42, 0.22, 0.62, 0, LegOdomHealth.HEALTHY, 0.45), path, dt=0.02)
        out2 = tr_en.track(_mk_odom(0.44, 0.23, 0.62, 0, LegOdomHealth.HEALTHY, 0.45), path, dt=0.02)
        assert out1.tracker_status == TrackerStatus.TRACKING and out1.vx_cmd > 0.50
        assert out2.tracker_status == TrackerStatus.TRACKING and out2.vx_cmd > 0.50
        # Sustained zero-support ticks 3..10 (HEALTHY, conf=0.45, vx=0.62):
        # MUST remain strictly 0.0 m/s with zero sawtooth restart until touchdown!
        for s_tick in range(3, 11):
            out_s = tr_en.track(
                _mk_odom(0.40 + 0.02 * s_tick, 0.21 + 0.01 * s_tick, 0.62, 0, LegOdomHealth.HEALTHY, 0.45),
                path,
                dt=0.02,
            )
            assert out_s.tracker_status == TrackerStatus.SAFETY_STOP_LOW_CONFIDENCE
            assert out_s.vx_cmd == 0.0 and out_s.vy_cmd == 0.0 and out_s.wz_cmd == 0.0

        # Recover on real touchdown (active_stance_legs > 0), then verify true suspension (conf=0.05) stops on tick 1
        for k in range(15):
            out = tr_en.track(_mk_odom(0.62 + 0.02 * k, 0.32 + 0.01 * k, 0.62, 2, LegOdomHealth.HEALTHY, 0.90), path, dt=0.02)
        assert out.vx_cmd > 0.50
        out_air = tr_en.track(_mk_odom(0.94, 0.48, 0.62, 0, LegOdomHealth.AIRBORNE, 0.05), path, dt=0.02)
        assert out_air.tracker_status == TrackerStatus.SAFETY_STOP_LOW_CONFIDENCE and out_air.vx_cmd == 0.0

        # Enabling brief_flight_max_ticks > 0 with min_speed <= 0 MUST be rejected
        bad_min_spd = PathTrackerConfig(
            **{
                **def_fast.__dict__,
                "brief_flight_max_ticks": 2,
                "brief_flight_min_speed_m_s": 0.0,
            }
        )
        with pytest.raises((ValueError, RuntimeError)):
            CppPathTracker(bad_min_spd)
    finally:
        tr_en.close()
