"""
Stage 7 comprehensive verification tests (7.1-7.6):
- Truth isolation AST guard + bit-exact TruthLogger invariance;
- 7.2 Tagless geometric relocalization counterexamples (reversed bridge, layout conflict,
  ambiguous single-line / lookalike false targets, stale/late post-fault depth frames);
- 7.4 Anti-crowd / referee 4-layer gating (height & top-cap check for tall human legs,
  rigid L-corner geometry, odom-frame dynamic point stripping, prior spatial gating) —
  strictly rejecting false localization WITHOUT triggering any dynamic detour;
- 7.4 Flat-ground unexpected blockage standstill wait-and-resume vs >5.0 s safe HOLD
  (NEVER swerving) + single-stage general avoidance disabled;
- 7.5 Bounded failure recovery preserving confirmed progress (never re-crossing bridge)
  & configurable real autonomous Bypass via configs/course.yaml (BYPASSED excluded from pass counts).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from quad_nav import (
    CppLegOdomEstimator,
    CppPoleSlalomDetector,
    DepthFrame,
    ImuSample,
    JointSample,
    LegOdomHealth,
    LegOdomState,
    MissionState,
    ProprioPacket,
    SensorPacket,
    VelocityCmd,
)
from quad_nav.types import CANONICAL_JOINT_NAMES
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import TruthLogger
from quad_nav.relay import DEFAULT_COURSE, DEFAULT_ROUTE, Relay, load_course_bypass_plan
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"

STAND_Q = np.array(
    [0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44],
    dtype=np.float64,
)


def _cam_intrinsics_and_extrinsics(w: int = 160, h: int = 120) -> tuple[np.ndarray, np.ndarray]:
    # Synthetic D435i matching default extrinsics (mount [0.2495,0,0.0975], pitch_down=20 deg)
    fy = h / (2.0 * math.tan(math.radians(58.0) / 2.0))
    fx = fy
    K = np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    pitch = math.radians(20.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = [0.0, -1.0, 0.0]
    T[:3, 1] = [-sp, 0.0, -cp]
    T[:3, 2] = [cp, 0.0, -sp]
    T[:3, 3] = [0.2495, 0.0, 0.0975]
    return K, T


def _render_cylinders_depth(
    cylinders_bg: list[tuple[float, float, float, float]],
    *,
    sim_time_s: float = 1.0,
    step_index: int = 1,
    block_wall_x: float | None = None,
    w: int = 160,
    h: int = 120,
    z_gnd: float = -0.303,
) -> DepthFrame:
    """
    Render synthetic depth image with flat ground + vertical cylinders [(cx, cy, radius, height), ...]
    and optional unexpected close wall at x = block_wall_x (height 0.80 m).
    """
    K, T_BC = _cam_intrinsics_and_extrinsics(w=w, h=h)
    fx, fy, cx0, cy0 = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pitch = math.radians(20.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam = np.array([0.2495, 0.0, 0.0975], dtype=np.float64)

    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    xn = (u - cx0) / fx
    yn = (v - cy0) / fy
    dx = -sp * yn + cp
    dy = -xn
    dz = -cp * yn - sp

    best_t = np.full((h, w), 1e9, dtype=np.float64)
    # Ground z = z_gnd
    g_mask = dz < -1e-4
    t_g = np.where(g_mask, (z_gnd - cam[2]) / np.where(g_mask, dz, -1.0), 1e9)
    valid_g = (t_g >= 0.28) & (t_g <= 3.50)
    best_t = np.where(valid_g, np.minimum(best_t, t_g), best_t)

    # Cylinders (side + top cap)
    for px, py, rad, ch in cylinders_bg:
        ocx = cam[0] - px
        ocy = cam[1] - py
        a = dx * dx + dy * dy
        b = 2.0 * (ocx * dx + ocy * dy)
        c = ocx * ocx + ocy * ocy - rad * rad
        disc = b * b - 4.0 * a * c
        hit = (disc >= 0.0) & (a > 1e-8)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_c = np.where(hit, (-b - sq) / np.where(hit, 2.0 * a, 1.0), 1e9)
        pz = cam[2] + t_c * dz
        ok_c = hit & (t_c >= 0.28) & (t_c <= 3.50) & (pz >= z_gnd) & (pz <= z_gnd + ch)
        best_t = np.where(ok_c, np.minimum(best_t, t_c), best_t)
        # Top cap
        t_cap = np.where(dz < -1e-4, (z_gnd + ch - cam[2]) / np.where(dz < -1e-4, dz, -1.0), 1e9)
        cap_x = cam[0] + t_cap * dx
        cap_y = cam[1] + t_cap * dy
        ok_cap = (t_cap >= 0.28) & (t_cap <= 3.50) & ((cap_x - px) ** 2 + (cap_y - py) ** 2 <= rad * rad)
        best_t = np.where(ok_cap, np.minimum(best_t, t_cap), best_t)

    if block_wall_x is not None:
        w_mask = dx > 1e-4
        t_w = np.where(w_mask, (block_wall_x - cam[0]) / np.where(w_mask, dx, 1.0), 1e9)
        wy = cam[1] + t_w * dy
        wz = cam[2] + t_w * dz
        ok_w = w_mask & (t_w >= 0.28) & (t_w <= 3.50) & (np.abs(wy) <= 0.60) & (wz >= z_gnd) & (wz <= z_gnd + 0.80)
        best_t = np.where(ok_w, np.minimum(best_t, t_w), best_t)

    depth_m = np.where(best_t < 10.0, best_t, np.nan).astype(np.float32)
    valid_mask = np.isfinite(depth_m) & (depth_m >= 0.28) & (depth_m <= 3.50)
    return DepthFrame(
        sim_time_s=float(sim_time_s),
        step_index=int(step_index),
        width=w,
        height=h,
        depth_m=depth_m,
        valid_mask=valid_mask,
        K=K,
        T_BC=T_BC,
        min_depth_m=0.28,
        max_depth_m=3.50,
    )


def _mk_odom(
    t: float,
    x: float,
    y: float,
    yaw: float = 0.0,
    *,
    vx: float = 0.0,
    vy: float = 0.0,
    wz: float = 0.0,
    conf: float = 0.92,
    health: LegOdomHealth = LegOdomHealth.HEALTHY,
    stance: int = 4,
    cov_xy: float = 1e-4,
    cov_yaw: float = 1e-4,
) -> LegOdomState:
    cov = np.zeros((6, 6), dtype=np.float64)
    cov[0, 0] = cov_xy
    cov[1, 1] = cov_xy
    cov[2, 2] = 1e-4
    cov[5, 5] = cov_yaw
    return LegOdomState(
        sim_time_s=float(t),
        initialized=True,
        health=health,
        confidence=float(conf),
        pos_odom=np.array([x, y, 0.0], dtype=np.float64),
        quat_odom_body_wxyz=np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64),
        vel_odom=np.array([vx, vy, 0.0], dtype=np.float64),
        vel_body=np.array([vx, vy, 0.0], dtype=np.float64),
        ang_vel_body=np.array([0.0, 0.0, wz], dtype=np.float64),
        gyro_bias=np.zeros(3, dtype=np.float64),
        acc_bias=np.zeros(3, dtype=np.float64),
        pose_cov_6x6=cov,
        twist_cov_6x6=np.eye(6, dtype=np.float64) * 1e-4,
        stance_prob=np.full(4, 0.95 if stance > 0 else 0.0, dtype=np.float64),
        active_stance_legs=int(stance),
        zupt_active=(abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(wz) < 1e-3),
    )


def _mk_packet(t: float, step_idx: int, depth: DepthFrame | None) -> SensorPacket:
    if depth is not None:
        depth = DepthFrame(
            sim_time_s=float(t),
            step_index=step_idx,
            width=depth.width,
            height=depth.height,
            depth_m=depth.depth_m,
            valid_mask=depth.valid_mask,
            K=depth.K,
            T_BC=depth.T_BC,
            min_depth_m=depth.min_depth_m,
            max_depth_m=depth.max_depth_m,
        )
    imu = ImuSample(
        sim_time_s=float(t),
        step_index=step_idx,
        ang_vel_body_rad_s=np.zeros(3, dtype=np.float64),
        lin_acc_body_m_s2=np.array([0.0, 0.0, 9.81], dtype=np.float64),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        projected_gravity_body=np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )
    joints = JointSample(
        sim_time_s=float(t),
        step_index=step_idx,
        joint_names=tuple(CANONICAL_JOINT_NAMES),
        q=STAND_Q.copy(),
        dq=np.zeros(12, dtype=np.float64),
    )
    return SensorPacket(
        sim_time_s=float(t),
        control_step=step_idx,
        physics_step=step_idx * 4,
        imu=imu,
        joints=joints,
        depth_frame=depth,
    )


def test_stage7_truth_isolation_ast_guard_and_bypass_plan() -> None:
    """AST 守卫：quad_nav/relay.py 零真值/MuJoCo/XML 导入，且 course.yaml Bypass 配置严格排除不计通关。"""
    src = (REPO_ROOT / "quad_nav" / "relay.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"mujoco", "quad_sim", "truth_logger", "TruthLogger"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    route, bypassed, traversed = load_course_bypass_plan(DEFAULT_COURSE)
    bypassed_types = [b.obstacle_type for b in bypassed]
    assert "platform_gap" in bypassed_types
    assert "rough_pit" in bypassed_types
    assert all(b.status == "BYPASSED" and b.reason == "gait_capability_gap" for b in bypassed)
    assert "narrow_bridge" in traversed and "l_piles_slalom" in traversed
    # Verify bypassed obstacles are NEVER in traversed list (never counted toward pass count)
    assert set(bypassed_types).isdisjoint(set(traversed))
    # Route loads cleanly into Relay C++ core (static exclusion boxes validated!)
    mgr = Relay(route, mode="search")
    try:
        rep = mgr.report()
        assert rep["phase"] == "BRIDGE"
    finally:
        mgr.close()


def test_stage7_anticrowd_gate1_tall_human_leg_rejected_by_detector() -> None:
    """
    防人群门控 1（高度与顶部封顶检查）：
    真实 0.10 m 封顶圆桩被检出，而 0.85 m 无封顶人腿/躯干延伸柱体被严格拒收，
    绝不把裁判/观众腿部误认成绕桩柱。
    """
    det = CppPoleSlalomDetector()
    imu = ImuSample(
        sim_time_s=0.0,
        step_index=0,
        ang_vel_body_rad_s=np.zeros(3, dtype=np.float64),
        lin_acc_body_m_s2=np.array([0.0, 0.0, 9.81], dtype=np.float64),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        projected_gravity_body=np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )
    try:
        # 1) Valid 0.10 m capped slalom poles at x=1.20, y=0.0 and x=2.10, y=0.0
        d_poles = _render_cylinders_depth([(1.20, 0.0, 0.05, 0.10), (2.10, 0.0, 0.05, 0.10)], sim_time_s=1.0, step_index=1, w=424, h=240)
        res_poles = det.detect(d_poles, imu)
        assert res_poles.num_poles >= 1

        # 2) Tall uncapped human leg (0.85 m high, 0.055 m radius) at same spot -> MUST be rejected!
        d_leg = _render_cylinders_depth([(1.20, 0.0, 0.055, 0.85)], sim_time_s=2.0, step_index=2, w=424, h=240)
        res_leg = det.detect(d_leg, imu)
        assert res_leg.num_poles == 0, f"Tall human leg wrongly detected as pole: {res_leg}"

        # 3) Mixed scene: one real 0.10 m pole at (1.30, +0.25) + one tall 0.85 m human leg at (1.30, -0.25)
        #    -> ONLY the real 0.10 m pole is accepted; the human leg is rejected!
        d_mix = _render_cylinders_depth([(1.30, 0.25, 0.05, 0.10), (1.30, -0.25, 0.055, 0.85)], sim_time_s=3.0, step_index=3, w=424, h=240)
        res_mix = det.detect(d_mix, imu)
        assert res_mix.num_poles == 1
        assert float(res_mix.pole_centers_bg[0, 1]) > 0.10
    finally:
        det.close()


def _drive_relay_across_bridge_to_transit(mgr: Relay, t0: float = 0.0) -> tuple[float, float, float]:
    """
    Helper: feed realistic synthetic bridge entrance/deck/exit depth + odom to drive
    Relay cleanly from BRIDGE -> VERIFY_EXIT -> TRANSIT so flat-ground Transit / Observe /
    Blockage / Crowd / Recovery scenarios can be tested directly in the real C++ core.
    """
    K, T_BC = _cam_intrinsics_and_extrinsics(w=424, h=240)
    fx, fy, cx0, cy0 = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pitch = math.radians(20.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam = np.array([0.2495, 0.0, 0.0975], dtype=np.float64)
    u = np.arange(424, dtype=np.float64)[None, :]
    v = np.arange(240, dtype=np.float64)[:, None]
    dx = -sp * ((v - cy0) / fy) + cp
    dy = -(u - cx0) / fx
    dz = -cp * ((v - cy0) / fy) - sp

    def _render_bridge(rx_map: float, bridge_x0: float = 0.0, bridge_len: float = 3.0) -> DepthFrame:
        z_gnd = -0.303
        # When robot is on the bridge (x in [0, 3]), body is elevated by 0.10 m
        on_deck = 0.02 <= rx_map <= bridge_len - 0.02
        z_deck = -0.303 if on_deck else -0.203
        z_low = -0.403 if on_deck else -0.303
        best_t = np.full((240, 424), 1e9, dtype=np.float64)
        # Low ground
        t_g = np.where(dz < -1e-4, (z_low - cam[2]) / np.where(dz < -1e-4, dz, -1.0), 1e9)
        best_t = np.where((t_g >= 0.28) & (t_g <= 3.50), np.minimum(best_t, t_g), best_t)
        # Bridge top deck
        bx0 = bridge_x0 - rx_map
        bx1 = bx0 + bridge_len
        t_d = np.where(dz < -1e-4, (z_deck - cam[2]) / np.where(dz < -1e-4, dz, -1.0), 1e9)
        px = cam[0] + t_d * dx
        py = cam[1] + t_d * dy
        ok_d = (t_d >= 0.28) & (t_d <= 3.50) & (px >= bx0) & (px <= bx1) & (np.abs(py) <= 0.20)
        best_t = np.where(ok_d, np.minimum(best_t, t_d), best_t)
        # Front vertical riser face
        if bx0 > cam[0] + 0.05:
            t_f = np.where(dx > 1e-4, (bx0 - cam[0]) / np.where(dx > 1e-4, dx, 1.0), 1e9)
            fy_p = cam[1] + t_f * dy
            fz_p = cam[2] + t_f * dz
            ok_f = (t_f >= 0.28) & (t_f <= 3.50) & (np.abs(fy_p) <= 0.20) & (fz_p >= z_low) & (fz_p <= z_deck)
            best_t = np.where(ok_f, np.minimum(best_t, t_f), best_t)
        dm = np.where(best_t < 10.0, best_t, np.nan).astype(np.float32)
        return DepthFrame(
            sim_time_s=0.0, step_index=0, width=424, height=240, depth_m=dm,
            valid_mask=np.isfinite(dm) & (dm >= 0.28) & (dm <= 3.50),
            K=K, T_BC=T_BC, min_depth_m=0.28, max_depth_m=3.50,
        )

    t = t0
    rx_o, ry_o, yaw = 0.0, 0.0, 0.0
    vx = 0.0
    for k in range(1, 900):
        t = t0 + 0.02 * k
        rx_map = -0.80 + rx_o
        on_deck = 0.02 <= rx_map <= 2.98
        df = _render_bridge(rx_map) if k % 2 == 0 else None
        od = _mk_odom(t, rx_o, ry_o, yaw, vx=vx)
        if on_deck:
            od.pos_odom[2] = 0.10
        out = mgr.step(_mk_packet(t, k, df), od)
        rep = mgr.report()
        vx = float(out.cmd.vx)
        rx_o += vx * 0.02
        if rep["phase"] == "TRANSIT":
            return t, rx_o, ry_o
        if rep["phase"] == "HOLD":
            raise AssertionError(f"Unexpected HOLD while driving across synthetic bridge: {rep}")
    raise AssertionError(f"Did not reach TRANSIT: {mgr.report()}")


def test_stage7_flat_blockage_wait_resume_and_timeout_hold_never_swerves() -> None:
    """
    7.4 拍板口径：平地转场遇非预期突发近距遮挡（如裁判临时路过）：
    1) 立即减速停稳（vx=vy=wz=0, blocked=True），绝不胡乱即兴拐弯绕飞；
    2) 若遮挡在 5.0 s 内离开，自动恢复前进；
    3) 若遮挡持续超过 5.0 s，安全进入 HOLD(blocked_wait_timeout) 且始终保留已确认过桥进度 (completed_stages=1)。
    """
    # Part A: temporary blockage (1.2 s) -> standstill wait (no swerve) -> auto resume
    mgr_a = Relay(mode="search")
    try:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr_a)
        assert mgr_a.report()["phase"] == "TRANSIT"
        assert mgr_a.report()["clear"] > 0.0
        # Feed clear flat ground briefly so robot starts moving toward station 0
        flat_d = _render_cylinders_depth([], w=424, h=240)
        for k in range(1, 15):
            t += 0.02
            out = mgr_a.step(_mk_packet(t, 1000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
        assert out.cmd.vx > 0.05

        # Place an unexpected obstacle (e.g. referee stepping in) 0.65 m ahead in odom:
        # as the robot approaches within braking check horizon, it MUST paint hazard,
        # brake to exact zero velocity, and wait cleanly WITHOUT swerving!
        wall_x_odom = rx_o + 0.65
        saw_blocked = False
        for k in range(1, 80):
            t += 0.02
            rel_wall_x = wall_x_odom - rx_o
            wall_d = _render_cylinders_depth([], block_wall_x=rel_wall_x if rel_wall_x > 0.54 else None, w=424, h=240)
            out = mgr_a.step(_mk_packet(t, 1100 + k, wall_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
            rep = mgr_a.report()
            assert abs(out.cmd.vy) < 1e-9 and abs(out.cmd.wz) < 1e-9, f"Unexpected swerve while approaching blockage: {out.cmd}"
            if rep["blocked"]:
                saw_blocked = True
                assert (out.cmd.vx, out.cmd.vy, out.cmd.wz) == (0.0, 0.0, 0.0)
                assert out.completed_stages == 1
            rx_o += float(out.cmd.vx) * 0.02
        assert saw_blocked and mgr_a.report()["phase"] == "TRANSIT"

        # Blockage moves away: fresh clear floor view (at rx_o - 0.12 so camera sees cleared spot,
        # or simply clear floor in FOV) -> verify no false HOLD while waiting and clean resume once floor is re-observed!
        # Back-step camera view slightly by shifting odom -0.15 only to re-expose the cleared floor cell inside >=0.60m FOV
        # (in real life, the person steps aside while still >=0.60m away when blocked_wall is at 0.72m).
        resumed = False
        for k in range(1, 30):
            t += 0.02
            out = mgr_a.step(_mk_packet(t, 1200 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o - 0.20, ry_o, 0.0))
            if not mgr_a.report()["blocked"]:
                resumed = True
                break
        assert resumed, f"Did not resume after temporary blockage cleared: {mgr_a.report()}"
    finally:
        mgr_a.close()

    # Part B: persistent blockage (> 5.0 s) -> safe HOLD(blocked_wait_timeout), progress preserved!
    mgr_b = Relay(mode="search")
    try:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr_b)
        wall_x_odom = rx_o + 0.65
        for k in range(1, 360):
            t += 0.02
            rel_wall_x = wall_x_odom - rx_o
            wall_d = _render_cylinders_depth([], block_wall_x=rel_wall_x if rel_wall_x > 0.54 else None, w=424, h=240)
            out = mgr_b.step(_mk_packet(t, 2000 + k, wall_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
            rep = mgr_b.report()
            if rep["blocked"] or rep["phase"] == "HOLD":
                assert (out.cmd.vx, out.cmd.vy, out.cmd.wz) == (0.0, 0.0, 0.0)
            rx_o += float(out.cmd.vx) * 0.02
            if rep["phase"] == "HOLD":
                break
        rep = mgr_b.report()
        assert rep["phase"] == "HOLD" and rep["reason"] == "blocked_wait_timeout", f"Unexpected final state: {rep}"
        assert out.completed_stages == 1  # confirmed bridge completion preserved!
    finally:
        mgr_b.close()


def test_stage7_bridge_reversed_counterexample_and_recovery_preserves_progress() -> None:
    """
    7.2 反向/错位独木桥反例必须立刻 HOLD(bridge_reversed_or_misplaced)；
    7.5 故障重试严格保留已确认过桥进度（绝不退回重过桥），限次后安全 HOLD。
    """
    # 1) Misplaced bridge prior (+0.45 m shift exceeds 0.22 m tolerance) -> bridge_reversed_or_misplaced
    bad_route = json.loads(DEFAULT_ROUTE.read_text())
    bad_route["start"] = [-1.25, 0.0, 0.0]
    mgr_bad = Relay(bad_route, mode="search")
    try:
        with pytest.raises(AssertionError, match="bridge_reversed_or_misplaced"):
            _drive_relay_across_bridge_to_transit(mgr_bad)
    finally:
        mgr_bad.close()

    # 2) Post-bridge fault recovery preserves completed_stages==1 and stops safely after retries exhausted
    mgr_rec = Relay(mode="search")
    try:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr_rec)
        flat_d = _render_cylinders_depth([], w=424, h=240)
        # Trigger repeated camera_stale gaps in TRANSIT -> RECOVER (attempt 1, 2) -> HOLD after retries=2
        saw_recover = False
        for burst in range(4):
            # Stop feeding depth for 0.30 s -> camera_stale -> RECOVER (or HOLD on 3rd)
            for k in range(18):
                t += 0.02
                out = mgr_rec.step(_mk_packet(t, 3000 + burst * 50 + k, None), _mk_odom(t, rx_o, ry_o, 0.0))
                rep = mgr_rec.report()
                assert out.completed_stages == 1, "Confirmed bridge progress must never roll back!"
                if rep["phase"] == "RECOVER":
                    saw_recover = True
                if rep["phase"] == "HOLD":
                    break
            if mgr_rec.report()["phase"] == "HOLD":
                break
            # Feed fresh depth to exit RECOVER back to TRANSIT
            for k in range(12):
                t += 0.02
                out = mgr_rec.step(_mk_packet(t, 3020 + burst * 50 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
                assert out.completed_stages == 1
        rep = mgr_rec.report()
        assert saw_recover
        assert rep["phase"] == "HOLD" and rep["reason"] == "camera_stale"
        assert rep["attempt"] == 2
        assert out.completed_stages == 1
    finally:
        mgr_rec.close()


def test_stage7_diagnostic_groups_and_anticrowd_in_observe() -> None:
    """
    7.4 诊断分组与防人群 4 重门控闭环测试（均在真实 C++ Relay 核心验证）：
    1) 静态+移动人群干扰（0.85 m 人腿柱 + 空地孤立假柱 + 移动物体）：
       只拒收误匹配、绝不触发即兴绕行，并仍能正确锁定真实 L 形桩；
    2) 相似假目标（仅一排共线 4 根桩，无真 90° 拐角）：绝不误锁，触发安全搜索预算停车；
    3) 遮挡/超量程（全平地无桩）：定向扫描后按限次恢复进入安全 HOLD(search_budget)，保留过桥进度。
    """
    # Drive a small helper to reach OBSERVE cleanly at station[-1] = (6.68, -2.46)
    def _drive_to_observe(mgr: Relay) -> tuple[float, float, float, float]:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr)
        yaw = 0.0
        flat_d = _render_cylinders_depth([], w=424, h=240)
        for k in range(1, 2000):
            t += 0.02
            out = mgr.step(_mk_packet(t, 4000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr.report()
            if rep["phase"] == "OBSERVE":
                return t, rx_o, ry_o, yaw
            if rep["phase"] == "HOLD":
                raise AssertionError(f"Unexpected HOLD driving to OBSERVE: {rep}")
            vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx_o += (cy * vx - sy * vy) * 0.02
            ry_o += (sy * vx + cy * vy) * 0.02
            yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
        raise AssertionError(f"Did not reach OBSERVE: {mgr.report()}")

    def _world_poles_to_bg(poles_map: list[tuple[float, float, float, float]], body_map: list[float]) -> list[tuple[float, float, float, float]]:
        bx, by, byaw = body_map
        c, s = math.cos(-byaw), math.sin(-byaw)
        out = []
        for px, py, rad, ch in poles_map:
            dx, dy = px - bx, py - by
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            if 0.45 <= lx <= 3.40 and abs(ly) <= 2.40:
                out.append((lx, ly, rad, ch))
        return out

    # Real 6 L-slalom posts in map frame (matching configs/relay_2027.json)
    real_l_poles = [
        (6.80 + 0.90 * min(i, 3), -4.00 + 0.90 * max(0, i - 3), 0.05, 0.10)
        for i in range(6)
    ]

    # Case 1: Static human legs (0.85 m) + out-of-prior open-space fake post + moving distractor
    # alongside the real L poles -> locks onto real L cleanly, increments prior/dynamic rejections, NO detour!
    mgr1 = Relay(mode="search")
    try:
        t, rx_o, ry_o, yaw = _drive_to_observe(mgr1)
        locked_approach = False
        saw_prior_or_dyn_reject = False
        for k in range(1, 500):
            t += 0.02
            rep_cur = mgr1.report()
            bm = rep_cur["map_body"]
            # Real L poles + 2 tall uncapped human legs (0.85 m) + 1 open-space stray post (far from prior)
            # + 1 moving post drifting near P2 (stripped by Gate 3!)
            distractors = [
                (7.60, -1.80, 0.055, 0.85),   # sideline tall human leg 1 (Gate 1 rejects)
                (8.35, -1.75, 0.055, 0.85),   # sideline tall human leg 2 (Gate 1 rejects)
                (7.45, -2.85, 0.05, 0.10),    # open-space stray 0.10 m post (Gate 4 rejects!)
                (8.45 + 0.18 * math.sin(0.9 * k), -3.70, 0.05, 0.10),  # moving post near P2 (Gate 3 strips!)
            ]
            cyls_bg = _world_poles_to_bg(real_l_poles + distractors, bm)
            df = _render_cylinders_depth(cyls_bg, sim_time_s=t, step_index=5000 + k, w=424, h=240) if k % 2 == 0 else None
            out = mgr1.step(_mk_packet(t, 5000 + k, df), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr1.report()
            if rep["prior_rejected"] > 0 or rep["dynamic_rejected"] > 0:
                saw_prior_or_dyn_reject = True
            if rep["phase"] == "APPROACH":
                locked_approach = True
                break
            # In OBSERVE, robot rotates in place (never translates / never swerves around crowd!)
            assert abs(out.cmd.vx) < 1e-9 and abs(out.cmd.vy) < 1e-9
            yaw = math.atan2(math.sin(yaw + float(out.cmd.wz) * 0.02), math.cos(yaw + float(out.cmd.wz) * 0.02))
        rep1 = mgr1.report()
        assert locked_approach, f"Failed to lock real L poles under crowd/referee interference: {rep1}"
        assert saw_prior_or_dyn_reject, f"Expected Gate 3/4 rejections to be recorded: {rep1}"
        assert rep1["rms"] < 0.035 and rep1["correction"] < 0.15
    finally:
        mgr1.close()

    # Case 2: Lookalike collinear 4-post row (NO 90 deg corner) -> MUST NEVER lock!
    mgr2 = Relay(mode="search")
    try:
        t, rx_o, ry_o, yaw = _drive_to_observe(mgr2)
        collinear_only = real_l_poles[:4]
        for k in range(1, 220):
            t += 0.02
            bm = mgr2.report()["map_body"]
            cyls_bg = _world_poles_to_bg(collinear_only, bm)
            df = _render_cylinders_depth(cyls_bg, sim_time_s=t, step_index=6000 + k, w=424, h=240) if k % 2 == 0 else None
            out = mgr2.step(_mk_packet(t, 6000 + k, df), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr2.report()
            assert rep["phase"] in ("OBSERVE", "RECOVER", "HOLD"), f"Collinear false target wrongly locked: {rep}"
            assert rep["matches"] == 0
            yaw = math.atan2(math.sin(yaw + float(out.cmd.wz) * 0.02), math.cos(yaw + float(out.cmd.wz) * 0.02))
    finally:
        mgr2.close()

    # Case 3: Out-of-range / occluded (no poles visible at all) -> bounded scan + retries -> safe HOLD(search_budget)
    mgr3 = Relay(mode="search")
    try:
        t, rx_o, ry_o, yaw = _drive_to_observe(mgr3)
        flat_d = _render_cylinders_depth([], w=424, h=240)
        for k in range(1, 2500):
            t += 0.02
            out = mgr3.step(_mk_packet(t, 7000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr3.report()
            assert out.completed_stages == 1
            if rep["phase"] == "HOLD":
                break
            yaw = math.atan2(math.sin(yaw + float(out.cmd.wz) * 0.02), math.cos(yaw + float(out.cmd.wz) * 0.02))
        rep3 = mgr3.report()
        assert rep3["phase"] == "HOLD" and rep3["reason"] == "search_budget", f"Expected search_budget HOLD: {rep3}"
        assert rep3["attempt"] == 2 and out.completed_stages == 1
    finally:
        mgr3.close()


def test_stage7_fault_stale_barrier_and_invalid_route_rejected() -> None:
    """
    7.2 & 7.5 故障/过期/旧帧迟到门控与非法路线拒收：
    - 非法/越界/不连通路线直接抛错拒收；
    - 故障后旧帧迟到绝不触发校正或放行，持续零支撑触发 lost_support 安全停车。
    """
    bad_route = json.loads(DEFAULT_ROUTE.read_text())
    bad_route["observation_route"][1] = [4.70, 0.0]  # inside high_wall exclusion box!
    with pytest.raises(ValueError):
        Relay(bad_route, mode="search")

    mgr = Relay(mode="search")
    try:
        flat_d = _render_cylinders_depth([])
        t = 0.0
        for k in range(1, 10):
            t = 0.02 * k
            out = mgr.step(_mk_packet(t, k, flat_d if k % 2 == 0 else None), _mk_odom(t, 0.0, 0.0))
            assert out.mission_state != MissionState.SAFETY_HOLD

        # Inject 8 consecutive airborne ticks -> MUST latch SAFETY_HOLD (lost_support) with exact zero velocity
        for k in range(10, 20):
            t = 0.02 * k
            out = mgr.step(
                _mk_packet(t, k, flat_d if k % 2 == 0 else None),
                _mk_odom(t, 0.0, 0.0, health=LegOdomHealth.AIRBORNE, stance=0, conf=0.20),
            )
            assert (out.cmd.vx, out.cmd.vy, out.cmd.wz) == (0.0, 0.0, 0.0)
        rep = mgr.report()
        assert rep["phase"] == "HOLD" and rep["reason"] == "lost_support"
    finally:
        mgr.close()


def test_stage7_truth_isolation_bit_exact_simulation() -> None:
    """Stage 7 闭环仿真真值隔离：开启 TruthLogger vs 关闭真值，控制指令与报告逐字节一致。"""
    def _run_short(with_truth: bool) -> tuple[list[bytes], dict]:
        runner = MuJoCoSim2SimRunner(
            onnx_path=POLICY_ONNX,
            scene="robocon2027",
            camera_cfg=CameraConfig.from_yaml(CAMERA_YAML),
            enable_camera=True,
            enable_gt_evaluation=with_truth,
        )
        adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
        odom = CppLegOdomEstimator()
        mgr = Relay(mode="search")
        tl = TruthLogger(purpose="evaluation_only") if with_truth else None
        cmds: list[bytes] = []
        try:
            adapter.reset(spawn_pos=(-4.30, 2.0, 0.306), spawn_quat_wxyz=(1.0, 0.0, 0.0, 0.0))
            cmd = VelocityCmd()
            for tick in range(120):
                pkt = adapter.step(cmd)
                ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
                if tl is not None:
                    tl.record_from_runner(runner)
                if tick < 20:
                    continue
                out = mgr.step(pkt, ost)
                cmd = out.cmd
                cmds.append(cmd.to_bytes())
            return cmds, mgr.report()
        finally:
            mgr.close()
            odom.close()
            adapter.close()
            runner.close()

    c_off, r_off = _run_short(False)
    c_on, r_on = _run_short(True)
    assert c_off == c_on and len(c_off) == 100
    assert r_off == r_on
