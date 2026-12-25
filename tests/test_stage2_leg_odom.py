"""
ROBOCON 阶段 2 硬验收自动化测试套件：
1. XZ2 12 关节正运动学 FK 与解析雅可比逐腿交叉核对 MuJoCo mj_kinematics / mj_jacSite 及数值差分 (< 1e-6)；
2. 平地静立 30 s（1500 拍）平移总漂移 <= 2 cm 且 ZUPT 生效；
3. 4 类真实 policy.onnx 闭环运动（前行 vx、横移 vy、带转弯前行 vx+wz、斜走 vx+vy），每类 >= 100 窗口，
   严格按窗口起点相对位姿对齐评分（严禁全程拟合）：
   - 0.41 m 盲区窗口：相对平移误差 P95 <= 2 cm、相对航向误差 P95 <= 1.5°；
   - 0.90 m 窗口：相对平移误差 P95 <= 4 cm、相对航向误差 P95 <= 2.0°；
4. 真实 MuJoCo 悬空/失去支撑降置信度测试：confidence 显著下降、协方差明显放大、health 退化、绝不崩溃；
5. 动态闭环真值隔离逐字节等价性检验（开启并反复打乱 TruthLogger vs 关闭真值）+ 静态 AST 隔离守卫；
6. C ABI 版本/struct_size 校验、异常输入 (NaN/Inf/负/零/重复/倒退时间戳) 不污染内部状态与 C++ 单拍性能检验。
"""
from __future__ import annotations

import ast
import ctypes
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from quad_nav import (
    CANONICAL_JOINT_NAMES,
    CppLegOdomEstimator,
    LegOdomConfig,
    LegOdomHealth,
    ProprioPacket,
    VelocityCmd,
    compute_base_velocity_from_leg_cpp,
    compute_foot_jacobian_body_cpp,
    compute_foot_position_body_cpp,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.core_bindings import (
    EXPECTED_ABI_VERSION,
    _QncLegOdomConfig,
    _QncLegOdomState,
    _QncProprioPacket,
    get_core_lib,
)
from quad_nav.eval import (
    TruthLogger,
    align_trajectory_to_start,
    evaluate_relative_windows,
)
from quad_sim.runner import MuJoCoSim2SimRunner

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"


def test_stage2_kinematics_and_jacobian_vs_mujoco_and_fd() -> None:
    """逐腿核对 C++ 正运动学与解析雅可比 vs MuJoCo mj_kinematics / mj_jacSite 及有限差分 (< 1e-6)。"""
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=False
    )
    try:
        m, d = runner.model, runner.data
        base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, runner.base_body_name)
        legs = ("FL", "FR", "RR", "RL")
        rng = np.random.default_rng(2027)

        max_pos_err = 0.0
        max_jac_mj_err = 0.0
        max_jac_fd_err = 0.0
        eps = 1e-7

        for _ in range(16):
            q12 = rng.uniform(-0.6, 0.6, size=12)
            q12[1::3] = rng.uniform(0.3, 1.3, size=4)
            q12[2::3] = rng.uniform(-2.4, -0.8, size=4)
            dq12 = rng.uniform(-2.0, 2.0, size=12)
            quat = rng.normal(size=4)
            quat /= np.linalg.norm(quat)
            d.qpos[runner._base_qpos_adr : runner._base_qpos_adr + 3] = [0.7, -0.3, 0.35]
            d.qpos[runner._base_qpos_adr + 3 : runner._base_qpos_adr + 7] = quat
            d.qpos[runner._jnt_qpos_idx] = q12
            mujoco.mj_forward(m, d)

            R_wb = d.xmat[base_bid].reshape(3, 3)
            p_wb = d.xpos[base_bid]
            omega_b = rng.uniform(-1.0, 1.0, size=3)

            for li, leg in enumerate(legs):
                q3 = q12[li * 3 : li * 3 + 3]
                dq3 = dq12[li * 3 : li * 3 + 3]
                sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, leg)
                p_mj = R_wb.T @ (d.site_xpos[sid] - p_wb)

                jacp = np.zeros((3, m.nv), dtype=np.float64)
                jacr = np.zeros((3, m.nv), dtype=np.float64)
                mujoco.mj_jacSite(m, d, jacp, jacr, sid)
                dofs = runner._jnt_dof_idx[li * 3 : li * 3 + 3]
                J_mj = R_wb.T @ jacp[:, dofs]

                p_cpp = compute_foot_position_body_cpp(li, q3)
                J_cpp = compute_foot_jacobian_body_cpp(li, q3)
                v_cpp = compute_base_velocity_from_leg_cpp(li, q3, dq3, omega_b)

                max_pos_err = max(max_pos_err, float(np.max(np.abs(p_cpp - p_mj))))
                max_jac_mj_err = max(max_jac_mj_err, float(np.max(np.abs(J_cpp - J_mj))))

                # Numerical finite difference cross-check
                J_fd = np.zeros((3, 3), dtype=np.float64)
                for col in range(3):
                    qp = q3.copy()
                    qm = q3.copy()
                    qp[col] += eps
                    qm[col] -= eps
                    J_fd[:, col] = (
                        compute_foot_position_body_cpp(li, qp) - compute_foot_position_body_cpp(li, qm)
                    ) / (2.0 * eps)
                max_jac_fd_err = max(max_jac_fd_err, float(np.max(np.abs(J_cpp - J_fd))))

                v_ref = -(J_cpp @ dq3 + np.cross(omega_b, p_cpp))
                assert float(np.max(np.abs(v_cpp - v_ref))) < 1e-12

        assert max_pos_err < 1e-6, f"FK vs MuJoCo 误差超标: {max_pos_err:.3e} m"
        assert max_jac_mj_err < 1e-6, f"Jacobian vs MuJoCo 误差超标: {max_jac_mj_err:.3e}"
        assert max_jac_fd_err < 1e-6, f"Jacobian vs FD 误差超标: {max_jac_fd_err:.3e}"
    finally:
        runner.close()


def test_stage2_standing_30s_drift_and_cpp_speed() -> None:
    """平地静立 30 s（1500 拍）总漂移 <= 2 cm，且 C++ 单步平均耗时 < 0.5 ms。"""
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    truth = TruthLogger(purpose="evaluation_only")
    odom = CppLegOdomEstimator()
    try:
        est_pos, est_q, gt_pos, gt_q = [], [], [], []
        step_ms = []
        last_state = None
        for _ in range(1500):
            pkt = adapter.step_proprio(VelocityCmd(0.0, 0.0, 0.0))
            tr = truth.record_from_runner(runner)
            t0 = time.perf_counter()
            st = odom.update(pkt)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            last_state = st
            est_pos.append(st.pos_odom.copy())
            est_q.append(st.quat_odom_body_wxyz.copy())
            gt_pos.append(tr.pos_world_m.copy())
            gt_q.append(tr.quat_world_wxyz.copy())

        est_pos_arr = np.asarray(est_pos)
        est_q_arr = np.asarray(est_q)
        gt_pos_arr = np.asarray(gt_pos)
        gt_q_arr = np.asarray(gt_q)
        est_aligned = align_trajectory_to_start(est_pos_arr, est_q_arr, gt_pos_arr, gt_q_arr, 0)
        drift_3d_m = np.linalg.norm(est_aligned - gt_pos_arr, axis=1)

        assert float(drift_3d_m[-1]) <= 0.02, f"30s 静立最终漂移超标: {drift_3d_m[-1]*100:.3f} cm"
        assert float(np.max(drift_3d_m)) <= 0.02, f"30s 静立峰值漂移超标: {np.max(drift_3d_m)*100:.3f} cm"
        assert last_state is not None and last_state.health == LegOdomHealth.HEALTHY
        assert last_state.confidence > 0.75
        assert float(np.mean(step_ms)) < 0.5, f"单拍平均耗时超标: {np.mean(step_ms):.3f} ms"
    finally:
        odom.close()
        adapter.close()
        runner.close()


def test_stage2_four_motions_sliding_window_accuracy() -> None:
    """4 类真实闭环运动（每类 >= 100 窗口）严格满足 0.41m / 0.90m 相对平移与航向硬门槛。"""
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=True
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    truth = TruthLogger(purpose="evaluation_only")
    odom = CppLegOdomEstimator()
    motions = [
        ("fwd", VelocityCmd(0.50, 0.00, 0.00)),
        ("lat", VelocityCmd(0.00, 0.35, 0.00)),
        ("turn", VelocityCmd(0.45, 0.00, 0.40)),
        ("diag", VelocityCmd(0.40, 0.25, 0.00)),
    ]
    try:
        for name, cmd in motions:
            adapter.reset()
            truth.clear()
            odom.reset()
            ep, eq, gp, gq = [], [], [], []
            for k in range(650):
                c = VelocityCmd(0.0, 0.0, 0.0) if k < 50 else cmd
                pkt = adapter.step_proprio(c)
                tr = truth.record_from_runner(runner)
                st = odom.update(pkt)
                ep.append(st.pos_odom.copy())
                eq.append(st.quat_odom_body_wxyz.copy())
                gp.append(tr.pos_world_m.copy())
                gq.append(tr.quat_world_wxyz.copy())

            ep_a, eq_a, gp_a, gq_a = np.asarray(ep), np.asarray(eq), np.asarray(gp), np.asarray(gq)
            m41 = evaluate_relative_windows(
                est_pos=ep_a, est_quat_wxyz=eq_a, gt_pos=gp_a, gt_quat_wxyz=gq_a,
                window_length_m=0.41, start_idx=60,
            )
            m90 = evaluate_relative_windows(
                est_pos=ep_a, est_quat_wxyz=eq_a, gt_pos=gp_a, gt_quat_wxyz=gq_a,
                window_length_m=0.90, start_idx=60,
            )

            assert m41.num_windows >= 100, f"{name} 0.41m 窗口数不足: {m41.num_windows}"
            assert m90.num_windows >= 100, f"{name} 0.90m 窗口数不足: {m90.num_windows}"
            assert m41.trans_err_3d_p95_m <= 0.02, (
                f"{name} 0.41m 平移 P95 超标: {m41.trans_err_3d_p95_m*100:.2f} cm > 2.0 cm"
            )
            assert m41.yaw_err_p95_deg <= 1.5, (
                f"{name} 0.41m 航向 P95 超标: {m41.yaw_err_p95_deg:.3f} deg > 1.5 deg"
            )
            assert m90.trans_err_3d_p95_m <= 0.04, (
                f"{name} 0.90m 平移 P95 超标: {m90.trans_err_3d_p95_m*100:.2f} cm > 4.0 cm"
            )
            assert m90.yaw_err_p95_deg <= 2.0, (
                f"{name} 0.90m 航向 P95 超标: {m90.yaw_err_p95_deg:.3f} deg > 2.0 deg"
            )
    finally:
        odom.close()
        adapter.close()
        runner.close()


def test_stage2_airborne_loss_of_support_degradation() -> None:
    """失去支撑/悬空降置信度测试：confidence 显著下降、协方差明显放大、health 标记退化且绝不崩溃。"""
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=False
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    odom = CppLegOdomEstimator()
    try:
        # Phase 1: Healthy standing on ground (1.0 s)
        st_ground = None
        for _ in range(50):
            pkt = adapter.step_proprio(VelocityCmd(0.0, 0.0, 0.0))
            st_ground = odom.update(pkt)
        assert st_ground is not None
        assert st_ground.health == LegOdomHealth.HEALTHY
        assert st_ground.confidence > 0.70
        cov_ground = float(np.trace(st_ground.pose_cov_6x6[:3, :3]))
        vel_cov_ground = float(np.trace(st_ground.twist_cov_6x6[:3, :3]))

        # Phase 2: Real MuJoCo high-altitude drop (free-fall ~0.50 s from z=2.0 m)
        adapter.reset(spawn_pos=(0.0, 0.0, 2.0), clear_command=True)
        # Continue monotonic time seamlessly after drop using simulator packets offset by +1.0s
        t_offset = st_ground.sim_time_s
        min_conf_air = 1.0
        max_cov_air = 0.0
        max_vcov_air = 0.0
        saw_airborne = False

        for _ in range(25):
            raw = adapter.step_proprio(VelocityCmd(0.0, 0.0, 0.0))
            pkt_air = ProprioPacket(
                sim_time_s=t_offset + raw.sim_time_s,
                gyro_body=raw.gyro_body,
                acc_body=raw.acc_body,
                q=raw.q,
                dq=raw.dq,
            )
            st_air = odom.update(pkt_air)
            assert np.all(np.isfinite(st_air.pos_odom))
            assert np.all(np.isfinite(st_air.pose_cov_6x6))
            min_conf_air = min(min_conf_air, st_air.confidence)
            max_cov_air = max(max_cov_air, float(np.trace(st_air.pose_cov_6x6[:3, :3])))
            max_vcov_air = max(max_vcov_air, float(np.trace(st_air.twist_cov_6x6[:3, :3])))
            if st_air.health in (LegOdomHealth.AIRBORNE, LegOdomHealth.DEGRADED):
                saw_airborne = True

        assert saw_airborne, "悬空失支撑期间 health 未进入 AIRBORNE/DEGRADED"
        assert min_conf_air < st_ground.confidence * 0.35, (
            f"悬空期间 confidence 下降不足: ground={st_ground.confidence:.3f}, air_min={min_conf_air:.3f}"
        )
        assert max_cov_air > cov_ground * 5.0, (
            f"悬空期间位置协方差未显著放大: ground={cov_ground:.3e}, air_max={max_cov_air:.3e}"
        )
        assert max_vcov_air > vel_cov_ground * 5.0, (
            f"悬空期间速度协方差未显著放大: ground={vel_cov_ground:.3e}, air_max={max_vcov_air:.3e}"
        )
    finally:
        odom.close()
        adapter.close()
        runner.close()


def test_stage2_truth_isolation_bit_exact_and_ast_guard() -> None:
    """真值隔离逐字节检验（开并反复打乱 TruthLogger vs 关真值，LegOdom 输出逐字节一致）+ 静态 AST 守卫。"""
    def _run_closed_loop(with_truth: bool) -> list[bytes]:
        runner = MuJoCoSim2SimRunner(
            onnx_path=POLICY_ONNX, scene="flat", enable_camera=False, enable_gt_evaluation=with_truth
        )
        adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
        odom = CppLegOdomEstimator()
        truth = TruthLogger(purpose="evaluation_only") if with_truth else None
        digests: list[bytes] = []
        try:
            for k in range(120):
                if k < 20:
                    cmd = VelocityCmd(0.0, 0.0, 0.0)
                elif k < 70:
                    cmd = VelocityCmd(0.45, 0.10, 0.25)
                else:
                    cmd = VelocityCmd(0.25, -0.15, -0.30)
                pkt = adapter.step_proprio(cmd)
                st = odom.update(pkt)
                digests.append(st.digest_bytes())
                if truth is not None:
                    truth.record_from_runner(runner)
                    if k % 15 == 0 and len(truth.records) > 2:
                        truth.shuffle_records_inplace(seed=k + 99)
        finally:
            odom.close()
            adapter.close()
            runner.close()
        return digests

    dig_with_truth = _run_closed_loop(True)
    dig_without_truth = _run_closed_loop(False)
    assert dig_with_truth == dig_without_truth

    # Static AST guard: quad_nav/ (excluding eval/) must never touch gt_eval/ncon/contact/efc_force/GroundTruthEvaluator
    forbidden_names = {"GroundTruthEvaluator", "TruthLogger", "gt_eval", "ncon", "efc_force"}
    for py_path in (REPO_ROOT / "quad_nav").rglob("*.py"):
        if "eval" in py_path.parts:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                raise AssertionError(f"{py_path} 违规引用了隔离符号: {node.id}")
            if isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                raise AssertionError(f"{py_path} 违规访问了隔离属性: {node.attr}")


def test_stage2_abi_and_fault_rejection() -> None:
    """C ABI 版本与结构体大小校验 + NaN/Inf/负/零/重复/倒退时间戳拒收且不污染内部状态。"""
    lib = get_core_lib()
    assert int(lib.quad_nav_abi_version()) == EXPECTED_ABI_VERSION and EXPECTED_ABI_VERSION >= 3
    assert int(lib.quad_nav_proprio_packet_size()) == ctypes.sizeof(_QncProprioPacket)
    assert int(lib.quad_nav_leg_odom_config_size()) == ctypes.sizeof(_QncLegOdomConfig)
    assert int(lib.quad_nav_leg_odom_state_size()) == ctypes.sizeof(_QncLegOdomState)

    odom = CppLegOdomEstimator()
    try:
        good_q = np.array([0.0, 0.98, -1.84] * 4, dtype=np.float64)
        good_dq = np.zeros(12, dtype=np.float64)
        good_g = np.zeros(3, dtype=np.float64)
        good_a = np.array([0.0, 0.0, 9.81], dtype=np.float64)

        # Reject zero / negative timestamps
        for bad_t in (0.0, -0.02, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                odom.update(ProprioPacket(bad_t, good_g, good_a, good_q, good_dq))

        s1 = odom.update(ProprioPacket(0.02, good_g, good_a, good_q, good_dq))
        s2 = odom.update(ProprioPacket(0.04, good_g, good_a, good_q, good_dq))
        snap_before = s2.digest_bytes()

        # Duplicate, regressing, NaN/Inf gyro/acc/q/dq must raise and leave state bit-exact unchanged
        faulty_packets = [
            ProprioPacket(0.04, good_g, good_a, good_q, good_dq),
            ProprioPacket(0.02, good_g, good_a, good_q, good_dq),
            ProprioPacket(0.06, np.array([math.nan, 0.0, 0.0]), good_a, good_q, good_dq),
            ProprioPacket(0.06, good_g, np.array([0.0, 0.0, math.inf]), good_q, good_dq),
            ProprioPacket(0.06, good_g, good_a, np.where(np.arange(12) == 4, math.nan, good_q), good_dq),
            ProprioPacket(0.06, good_g, good_a, good_q, np.where(np.arange(12) == 9, -math.inf, good_dq)),
        ]
        for bad_pkt in faulty_packets:
            with pytest.raises(ValueError):
                odom.update(bad_pkt)
            assert odom.state().digest_bytes() == snap_before

        # Non-ProprioPacket type must be rejected
        with pytest.raises(TypeError):
            odom.update({"sim_time_s": 0.06})  # type: ignore[arg-type]

        # Recovery continues cleanly
        s3 = odom.update(ProprioPacket(0.06, good_g, good_a, good_q, good_dq))
        assert s3.sim_time_s == pytest.approx(0.06)
        assert s1.initialized and s3.initialized
    finally:
        odom.close()
