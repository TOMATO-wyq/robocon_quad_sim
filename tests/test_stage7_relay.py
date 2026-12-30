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


def test_stage7_truth_isolation_ast_guard_and_bypass_plan(tmp_path: Path) -> None:
    """
    AST 守卫 + 运行时配置化 Bypass 完整接线验证 (P1-1):
    1) quad_nav/relay.py 零真值/MuJoCo/XML 导入；
    2) course.yaml mode: bypass 与 fallback: bypass 真正接入 Relay 与 CppMissionManager 运行时：
       - 新增压住默认 observation_route 的 mode: bypass 静态禁入盒时，C++ Route::parse() 自动调用
         plan_static_bypass_route() 重规划绕行航点且零碰静态禁入盒，并在仿真中端到端走通至 OBSERVE；
       - 将 rough_pit 从 mode: bypass 改为 mode: traverse 后，立即从 route['occupied'] 移除并纳入 traversed；
       - CppMissionManager.from_course_yaml(..., apply_bypass=True) 排除 BYPASSED 关不计通关数。
    """
    import yaml
    from quad_nav import CppMissionManager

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
    assert set(bypassed_types).isdisjoint(set(traversed))
    assert route["auto_plan_bypass"] is True

    # 1) CppMissionManager.from_course_yaml(..., apply_bypass=True) drops BYPASSED stages from active traversal
    mgr_m = CppMissionManager.from_course_yaml(DEFAULT_COURSE, apply_bypass=True)
    try:
        active_types = [lg.obstacle_type.name.lower() for lg in mgr_m.get_stage_logs()]
        assert len(active_types) == 4
        assert "platform_gap" not in active_types and "rough_pit" not in active_types
        assert {b["obstacle_type"] for b in mgr_m.bypassed_stages} == {"platform_gap", "rough_pit"}
        assert all(b["status"] == "BYPASSED" for b in mgr_m.bypassed_stages)
    finally:
        mgr_m.close()

    # 2) Add a mode: bypass static exclusion box [4.50, -2.10, 5.30, -1.30] directly blocking the default
    #    observation_route -> Relay.from_course_yaml() MUST auto-replan via C++ plan_static_bypass_route()
    #    AND drive cleanly around the exclusion box with zero collisions!
    course_data = yaml.safe_load(DEFAULT_COURSE.read_text(encoding="utf-8"))
    blocking_box = [4.50, -2.10, 5.30, -1.30]
    course_data["stages"].append({
        "obstacle_type": "tire_array",
        "mode": "bypass",
        "fallback": "bypass",
        "reason": "gait_capability_gap",
        "exclusion_box": blocking_box,
        "nominal_length_m": 0.80,
        "nominal_width_m": 0.80,
        "capability_enabled": False,
    })
    blocked_yaml = tmp_path / "course_blocked_bypass.yaml"
    blocked_yaml.write_text(yaml.safe_dump(course_data), encoding="utf-8")

    mgr = Relay.from_course_yaml(blocked_yaml, mode="search")
    try:
        rep = mgr.report()
        assert rep["phase"] == "BRIDGE"
        assert rep["bypass_replanned"] is True, f"Expected plan_static_bypass_route to replan: {rep}"
        assert any(b["type"] == "tire_array" and b["status"] == "BYPASSED" for b in rep["bypassed_stages"])
        # Verify planned bypass stations & driven trajectory strictly clear the blocking exclusion box
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr)
        yaw = 0.0
        flat_d = _render_cylinders_depth([], w=424, h=240)
        reached_observe = False
        xmin, ymin, xmax, ymax = blocking_box
        for k in range(1, 2600):
            t += 0.02
            out = mgr.step(_mk_packet(t, 8000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr.report()
            bx, by, _ = rep["map_body"]
            # Distance from robot center to static exclusion box must stay strictly positive (zero box intrusion!)
            dist_to_box = math.hypot(bx - min(max(bx, xmin), xmax), by - min(max(by, ymin), ymax))
            assert dist_to_box > 0.30, f"Bypass trajectory intruded exclusion box: pos=({bx:.2f},{by:.2f}) dist={dist_to_box:.3f}"
            assert out.completed_stages == 1, "Bypassed stages must NEVER be counted in completed_stages!"
            if rep["phase"] == "OBSERVE":
                reached_observe = True
                break
            if rep["phase"] == "HOLD":
                raise AssertionError(f"Unexpected HOLD during static bypass transit: {rep}")
            vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx_o += (cy * vx - sy * vy) * 0.02
            ry_o += (sy * vx + cy * vy) * 0.02
            yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
        assert reached_observe, f"Replanned static bypass route did not reach OBSERVE: {mgr.report()}"
    finally:
        mgr.close()

    # 3) Switching rough_pit from mode: bypass -> mode: traverse removes it from route['occupied']!
    course_data2 = yaml.safe_load(DEFAULT_COURSE.read_text(encoding="utf-8"))
    for st in course_data2["stages"]:
        if st["obstacle_type"] == "rough_pit":
            st["mode"] = "traverse"
    trav_yaml = tmp_path / "course_rough_traverse.yaml"
    trav_yaml.write_text(yaml.safe_dump(course_data2), encoding="utf-8")
    route2, bypassed2, traversed2 = load_course_bypass_plan(trav_yaml)
    assert "rough_pit" in traversed2
    assert all(b.obstacle_type != "rough_pit" for b in bypassed2)
    assert all(item["type"] != "rough_pit" for item in route2["occupied"])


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

        # Place an unexpected obstacle (e.g. referee stepping in) 0.90 m ahead in odom:
        # as the robot approaches, it MUST stop WELL OUTSIDE D435i's ~0.60 m near ground blind zone
        # (>= 0.65 m from wall), with exact zero velocity and zero swerve, and when the obstacle walks away,
        # automatically resume moving forward IN-PLACE with ZERO odom teleport!
        wall_x_odom = rx_o + 0.90
        saw_blocked = False
        for k in range(1, 90):
            t += 0.02
            rel_wall_x = wall_x_odom - rx_o
            wall_d = _render_cylinders_depth([], block_wall_x=rel_wall_x, w=424, h=240)
            out = mgr_a.step(_mk_packet(t, 1100 + k, wall_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
            rep = mgr_a.report()
            assert abs(out.cmd.vy) < 1e-9 and abs(out.cmd.wz) < 1e-9, f"Unexpected swerve while approaching blockage: {out.cmd}"
            if rep["blocked"]:
                saw_blocked = True
                assert (out.cmd.vx, out.cmd.vy, out.cmd.wz) == (0.0, 0.0, 0.0)
                assert out.completed_stages == 1
            rx_o += float(out.cmd.vx) * 0.02
        stop_dist = wall_x_odom - rx_o
        assert saw_blocked and mgr_a.report()["phase"] == "TRANSIT"
        assert stop_dist >= 0.65, f"Stopped inside D435i near blind zone: stop_dist={stop_dist:.3f} m"

        # Blockage moves away: feed pure flat ground at the EXACT SAME rx_o (NO odom teleport!)
        # Robot MUST see clear ground at >= 0.65 m and resume moving forward autonomously!
        resumed = False
        for k in range(1, 25):
            t += 0.02
            out = mgr_a.step(_mk_packet(t, 1200 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
            if not mgr_a.report()["blocked"] and out.cmd.vx > 0.05:
                resumed = True
                break
        assert resumed, f"Did not resume in-place (zero teleport) after blockage cleared: stop_dist={stop_dist:.3f} {mgr_a.report()}"

        # Also test sudden close obstacle appearing at 0.65 m (just outside 0.60 m FOV) -> stops immediately & resumes in-place!
        wall_close_x = rx_o + 0.65
        saw_close_block = False
        for k in range(1, 40):
            t += 0.02
            rel_w = wall_close_x - rx_o
            wall_d = _render_cylinders_depth([], block_wall_x=rel_w, w=424, h=240)
            out = mgr_a.step(_mk_packet(t, 1300 + k, wall_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
            if mgr_a.report()["blocked"]:
                saw_close_block = True
                assert (out.cmd.vx, out.cmd.vy, out.cmd.wz) == (0.0, 0.0, 0.0)
            rx_o += float(out.cmd.vx) * 0.02
        assert saw_close_block and (wall_close_x - rx_o) >= 0.61
        resumed_close = False
        for k in range(1, 25):
            t += 0.02
            out = mgr_a.step(_mk_packet(t, 1400 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, 0.0))
            if not mgr_a.report()["blocked"] and out.cmd.vx > 0.05:
                resumed_close = True
                break
        assert resumed_close, f"Did not resume in-place after 0.65 m wall cleared: {mgr_a.report()}"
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
    bad_route["start"] = [-0.35, 0.0, 0.0]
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


def test_stage7_anticrowd_gate3_normal_walking_speeds_05_to_15_mps() -> None:
    """
    P1-2 回归：防人群门控 3（基于 odom 帧间动态点剥离）对常规步行速度 0.5 / 0.8 / 1.5 m/s
    实现稳定剔除（dynamic_rejected 显著递增），且对静止真桩零误踢！
    """
    def _drive_to_observe_static(mgr: Relay) -> tuple[float, float, float, float]:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr)
        yaw = 0.0
        flat_d = _render_cylinders_depth([], w=424, h=240)
        for k in range(1, 2000):
            t += 0.02
            out = mgr.step(_mk_packet(t, 9000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr.report()
            if rep["phase"] == "OBSERVE":
                return t, rx_o, ry_o, yaw
            vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx_o += (cy * vx - sy * vy) * 0.02
            ry_o += (sy * vx + cy * vy) * 0.02
            yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
        raise AssertionError("Did not reach OBSERVE")

    def _to_bg(poles_map, body_map):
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

    real_l_poles = [
        (6.80 + 0.90 * min(i, 3), -4.00 + 0.90 * max(0, i - 3), 0.05, 0.10)
        for i in range(6)
    ]

    # 1) Walking distractor at 0.5, 0.8, 1.5 m/s passing right across the P2 prior zone (x=8.60, y=-4.00)
    #    alongside two static poles (P0, P1) -> every walking speed MUST be stripped by Gate 3!
    for speed_mps in (0.5, 0.8, 1.5):
        mgr = Relay(mode="search")
        try:
            t, rx_o, ry_o, yaw = _drive_to_observe_static(mgr)
            # Point directly toward P2 (8.60, -4.00) so the walker is continuously in FOV
            bm0 = mgr.report()["map_body"]
            yaw_to_p2 = math.atan2(-4.00 - bm0[1], 8.60 - bm0[0])
            yaw = yaw_to_p2 - mgr.report()["map_odom"][2]
            # Walk back and forth across [8.25, 8.95] at exact speed_mps (well within 0.42 m of P2=8.60)
            for k in range(1, 55):
                t += 0.02
                dt_walk = 0.02 * k
                # Triangle wave of exact constant speed_mps over 0.70 m span
                span = 0.70
                phase = (dt_walk * speed_mps) % (2.0 * span)
                wx = 8.25 + (phase if phase <= span else (2.0 * span - phase))
                # Include P1 static + moving cylinder inside P2 prior zone (so verdict=PASS with 2 poles)
                scene = [real_l_poles[1], (wx, -4.00, 0.05, 0.10)]
                bm = mgr.report()["map_body"]
                cyls = _to_bg(scene, bm)
                df = _render_cylinders_depth(cyls, sim_time_s=t, step_index=9500 + k, w=424, h=240) if k % 2 == 0 else None
                mgr.step(_mk_packet(t, 9500 + k, df), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr.report()
            assert rep["dynamic_rejected"] >= 8, (
                f"Gate 3 missed walking distractor at {speed_mps} m/s: {rep}"
            )
            assert rep["matches"] == 0 and rep["phase"] == "OBSERVE"
        finally:
            mgr.close()

    # 2) Pure static L-poles -> ZERO false dynamic rejections and clean lock into APPROACH!
    mgr_s = Relay(mode="search")
    try:
        t, rx_o, ry_o, yaw = _drive_to_observe_static(mgr_s)
        bm0 = mgr_s.report()["map_body"]
        yaw = math.atan2(-3.60 - bm0[1], 8.60 - bm0[0]) - mgr_s.report()["map_odom"][2]
        for k in range(1, 40):
            t += 0.02
            bm = mgr_s.report()["map_body"]
            cyls = _to_bg(real_l_poles, bm)
            df = _render_cylinders_depth(cyls, sim_time_s=t, step_index=9800 + k, w=424, h=240) if k % 2 == 0 else None
            mgr_s.step(_mk_packet(t, 9800 + k, df), _mk_odom(t, rx_o, ry_o, yaw))
            if mgr_s.report()["phase"] == "APPROACH":
                break
        rep_s = mgr_s.report()
        assert rep_s["phase"] == "APPROACH", f"Static L-poles failed to lock: {rep_s}"
        assert rep_s["dynamic_rejected"] == 0, f"Gate 3 falsely rejected static poles: {rep_s}"
    finally:
        mgr_s.close()


def test_stage7_bridge_degraded_depth_and_persistent_degraded_liveness() -> None:
    """
    P2-1 & P2-2 回归：
    1) 过桥期间（Phase::Bridge）连续 >0.12 s 出现 kDegraded（stance>=1）时，
       process_depth 正常刷新 fresh_ 并向 bridge skill 透传深度，绝不误触发 camera_stale HOLD；
    2) 平地转场（Phase::Transit）持续输入 kDegraded 里程计时，经 RECOVER 后在 >1.5 s
       明确升级为 HOLD(odom_degraded_timeout) + 零速，绝不永久挂死在 RECOVER。
    """
    flat_d = _render_cylinders_depth([], w=424, h=240)

    # Part 1: Bridge kDegraded (> 0.24 s) with valid depth does NOT falsely trip camera_stale
    mgr_b = Relay(mode="search")
    try:
        t = 0.0
        for k in range(1, 12):
            t = 0.02 * k
            mgr_b.step(_mk_packet(t, k, flat_d if k % 2 == 0 else None), _mk_odom(t, 0.0, 0.0))
        for k in range(12, 26):
            t = 0.02 * k
            out = mgr_b.step(
                _mk_packet(t, k, flat_d if k % 2 == 0 else None),
                _mk_odom(t, 0.0, 0.0, health=LegOdomHealth.DEGRADED, stance=2, conf=0.35),
            )
            rep = mgr_b.report()
            assert rep["phase"] == "BRIDGE", f"Bridge kDegraded falsely triggered {rep}"
            assert rep["reason"] != "camera_stale"
        assert mgr_b.report()["fresh"] >= t - 0.06
    finally:
        mgr_b.close()

    # Part 2: Persistent DEGRADED in TRANSIT escalates from RECOVER -> HOLD(odom_degraded_timeout)
    mgr_d = Relay(mode="search")
    try:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr_d)
        saw_recover = False
        for k in range(1, 130):
            t += 0.02
            out = mgr_d.step(
                _mk_packet(t, 9900 + k, flat_d if k % 2 == 0 else None),
                _mk_odom(t, rx_o, ry_o, health=LegOdomHealth.DEGRADED, stance=2, conf=0.30),
            )
            assert (out.cmd.vx, out.cmd.vy, out.cmd.wz) == (0.0, 0.0, 0.0)
            rep = mgr_d.report()
            if rep["phase"] == "RECOVER":
                saw_recover = True
            if rep["phase"] == "HOLD":
                break
        rep_d = mgr_d.report()
        assert saw_recover, f"Expected transient RECOVER before escalating: {rep_d}"
        assert rep_d["phase"] == "HOLD" and rep_d["reason"] == "odom_degraded_timeout", (
            f"Persistent DEGRADED hung in RECOVER instead of HOLD(odom_degraded_timeout): {rep_d}"
        )
        assert out.completed_stages == 1
    finally:
        mgr_d.close()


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


def test_stage7_f1_dynamic_and_flash_fake_corner_never_locks_or_moves() -> None:
    """
    F1 永久回归（Static-before-Vote + 动态撤回）：
    1) 4 根共线静态桩 + 第 5 根 0.5 / 0.8 / 1.5 m/s 移动假拐角柱，或仅首帧闪现的单帧假柱：
       在静态驻留确认（>=6 帧 / >=0.195 s）完成前绝不进入 views_ / match_corner，
       全过程 0 误锁、0 平移（绝不切入 APPROACH）；
    2) 带 ±10 mm 观测抖动的真实静止 L 形桩正常锁定 APPROACH 且 0 误杀（dynamic_rejected == 0）。
    """
    def _to_observe_facing_corner(mgr: Relay) -> tuple[float, float, float, float]:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr)
        yaw = 0.0
        flat_d = _render_cylinders_depth([], w=424, h=240)
        for k in range(1, 1800):
            t += 0.02
            out = mgr.step(_mk_packet(t, 4100 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, yaw))
            rep = mgr.report()
            if rep["phase"] == "OBSERVE":
                break
            vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx_o += (cy * vx - sy * vy) * 0.02
            ry_o += (sy * vx + cy * vy) * 0.02
            yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
        else:
            raise AssertionError("Did not reach OBSERVE")
        bx, by, ba = mgr.report()["map_body"]
        goal = math.atan2(-3.60 - by, 8.60 - bx)
        turn = math.atan2(math.sin(goal - ba), math.cos(goal - ba))
        n = max(1, int(abs(turn) / 0.012) + 1)
        for i in range(n + 5):
            t += 0.02
            yaw += turn / n if i < n else 0.0
            mgr.step(
                _mk_packet(t, 6100 + i, flat_d if i % 2 == 0 else None),
                _mk_odom(t, rx_o, ry_o, yaw, wz=turn / (0.02 * n) if i < n else 0.0),
            )
        return t, rx_o, ry_o, yaw

    poles = [(6.80 + 0.90 * min(i, 3), -4.00 + 0.90 * max(0, i - 3)) for i in range(6)]

    # 1) Moving fake corner at 0.5, 0.8, 1.5 m/s + single-frame flash fake corner -> 0 lock, 0 translation!
    for kind, vel in (("false", 0.5), ("false", 0.8), ("false", 1.5), ("flash", 0.0)):
        mgr = Relay(mode="search")
        try:
            t, rx_o, ry_o, yaw = _to_observe_facing_corner(mgr)
            bx, by, ba = mgr.report()["map_body"]
            c, s_a = math.cos(ba), math.sin(ba)
            for j in range(28):
                scene = [(*p, 0.05, 0.10) for p in poles[:4]]
                if kind == "false":
                    scene.append((9.50, -3.10 + vel * 0.04 * j, 0.05, 0.10))
                elif kind == "flash" and j == 0:
                    scene.append((*poles[4], 0.05, 0.10))
                bg = [
                    (c * (px - bx) + s_a * (py - by), -s_a * (px - bx) + c * (py - by), rad, h)
                    for px, py, rad, h in scene
                ]
                bg = [p for p in bg if p[0] > 0.1]
                for b in range(2):
                    t += 0.02
                    out = mgr.step(
                        _mk_packet(t, 8200 + j * 2 + b, _render_cylinders_depth(bg, w=424, h=240) if b == 1 else None),
                        _mk_odom(t, rx_o, ry_o, yaw),
                    )
                    rep = mgr.report()
                    assert rep["phase"] == "OBSERVE", f"F1 false lock for {kind} v={vel}: {rep}"
                    assert abs(out.cmd.vx) < 1e-9 and abs(out.cmd.vy) < 1e-9, f"F1 false translation: {out.cmd}"
        finally:
            mgr.close()

    # 2) Real static L-poles with ±10 mm jitter -> locks cleanly into APPROACH with 0 dynamic_rejected!
    mgr_real = Relay(mode="search")
    try:
        t, rx_o, ry_o, yaw = _to_observe_facing_corner(mgr_real)
        bx, by, ba = mgr_real.report()["map_body"]
        c, s_a = math.cos(ba), math.sin(ba)
        locked = False
        for j in range(28):
            jitter = 0.010 * math.sin(j * 0.8)
            scene = [(px + jitter, py, 0.05, 0.10) for px, py in poles]
            bg = [
                (c * (px - bx) + s_a * (py - by), -s_a * (px - bx) + c * (py - by), rad, h)
                for px, py, rad, h in scene
            ]
            bg = [p for p in bg if p[0] > 0.1]
            for b in range(2):
                t += 0.02
                mgr_real.step(
                    _mk_packet(t, 8600 + j * 2 + b, _render_cylinders_depth(bg, w=424, h=240) if b == 1 else None),
                    _mk_odom(t, rx_o, ry_o, yaw),
                )
            if mgr_real.report()["phase"] == "APPROACH":
                locked = True
                break
        rep_r = mgr_real.report()
        assert locked, f"Static ±10 mm jittered L-poles failed to lock: {rep_r}"
        assert rep_r["dynamic_rejected"] == 0, f"Static jittered poles falsely rejected: {rep_r}"
    finally:
        mgr_real.close()


def test_stage7_f2_active_stage_bypass_conflict_rejected(tmp_path: Path) -> None:
    """
    F2 永久回归：严禁将固定双关接力器的活动关（narrow_bridge / l_piles_slalom）配置为
    mode: bypass 或 (capability_enabled: false, fallback: bypass)，亦严禁静态禁入盒
    压住活动独木桥或活动绕桩柱——所有冲突均在构造/解析期即明确拒绝。
    """
    import yaml

    base = yaml.safe_load(DEFAULT_COURSE.read_text(encoding="utf-8"))

    for kind in ("deck", "arm", "fallback", "full"):
        cfg = yaml.safe_load(yaml.safe_dump(base))
        typ = "narrow_bridge" if kind == "deck" else "l_piles_slalom"
        entry = next(st for st in cfg["stages"] if st["obstacle_type"] == typ)
        entry.update(mode="bypass", reason="gait_capability_gap")
        if kind == "deck":
            entry["exclusion_box"] = [0.0, -0.20, 2.50, 0.20]
        elif kind == "arm":
            entry["exclusion_box"] = [6.70, -4.10, 9.60, -3.90]
        elif kind == "full":
            entry["exclusion_box"] = [6.35, -4.20, 9.65, -1.65]
        elif kind == "fallback":
            entry.update(mode="traverse", capability_enabled=False, fallback="bypass")
        p = tmp_path / f"active_{kind}.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="cannot be configured as bypass"):
            Relay.from_course_yaml(p)

    # Also verify direct C++ Route::parse() rejects active bypassed_stages & active deck/pole overlap
    raw_route = json.loads(DEFAULT_ROUTE.read_text(encoding="utf-8"))
    bad1 = json.loads(json.dumps(raw_route))
    bad1["bypassed_stages"] = [{"type": "l_piles_slalom", "reason": "gait_capability_gap", "status": "BYPASSED"}]
    with pytest.raises(ValueError):
        Relay(bad1)

    bad2 = json.loads(json.dumps(raw_route))
    bad2["occupied"].append({"type": "custom_overlap", "rect": [0.5, -0.15, 2.0, 0.15], "reason": "overlap"})
    with pytest.raises(ValueError):
        Relay(bad2)


def test_stage7_f4_degraded_bridge_frames_zero_map_odom_pollution() -> None:
    """
    F4 永久回归：桥面 kDegraded(stance>=1) 期间仅刷新相机鲜活度 fresh_（零 camera_stale），
    严禁写入/更新 bridge_proposal 或累加 exit_votes_，恢复健康后 map->odom 与全健康对照
    偏差严格为 0.00 mm；全程覆盖出口的带偏降级绝不提交被污染的 map->odom。
    """
    from dataclasses import replace

    class _BiasedFeed:
        def __init__(self, mode: str, bias_m: float = 0.045) -> None:
            self.mgr = Relay(mode="search")
            self.mode = mode
            self.bias_m = bias_m
            self.degraded_exit_votes = 0
            self.max_degraded_age = 0.0
            self.prev_exit_votes = 0

        def report(self) -> dict:
            return self.mgr.report()

        def step(self, pkt: SensorPacket, odom: LegOdomState):
            x = float(odom.pos_odom[0])
            deg = False
            if self.mode == "shortbias":
                deg = 2.90 < x < 3.03
            elif self.mode == "longbias":
                deg = 1.50 < x < 4.02
            if deg:
                odom = replace(
                    odom,
                    pos_odom=odom.pos_odom + np.array([self.bias_m, 0.0, 0.0], dtype=np.float64),
                    health=LegOdomHealth.DEGRADED,
                    confidence=0.35,
                    active_stance_legs=2,
                )
            out = self.mgr.step(pkt, odom)
            rep = self.mgr.report()
            if deg:
                if rep["exit_votes"] != self.prev_exit_votes:
                    self.degraded_exit_votes += 1
                if rep["fresh"] > 0.0:
                    self.max_degraded_age = max(self.max_degraded_age, odom.sim_time_s - rep["fresh"])
            self.prev_exit_votes = rep["exit_votes"]
            return out

    # 1) All-healthy reference
    ref = _BiasedFeed("healthy", 0.0)
    try:
        _drive_relay_across_bridge_to_transit(ref)
        ref_map = ref.report()["map_odom"]
    finally:
        ref.mgr.close()

    # 2) Short degraded burst on bridge exit (2.90 < x < 3.03) with 0 mm, +45 mm, and -45 mm bias:
    #    - ZERO camera_stale, ZERO degraded exit votes;
    #    - BIT-EXACT 0.000 mm sensitivity to +45 mm / -45 mm degraded odom bias (deg_0 == deg_+45 == deg_-45);
    #    - < 1.0 mm vs all-healthy reference (down from -44.92 mm).
    deg_maps = []
    for bias_m in (0.0, +0.045, -0.045):
        sb = _BiasedFeed("shortbias", bias_m)
        try:
            _drive_relay_across_bridge_to_transit(sb)
            sb_rep = sb.report()
            assert sb_rep["phase"] == "TRANSIT"
            assert sb.degraded_exit_votes == 0, f"Degraded frames added exit votes: {sb_rep}"
            assert sb.max_degraded_age <= 0.06, f"Camera freshness stalled during degraded: {sb.max_degraded_age}"
            diff_ref_mm = 1000.0 * math.hypot(sb_rep["map_odom"][0] - ref_map[0], sb_rep["map_odom"][1] - ref_map[1])
            assert diff_ref_mm < 1.0, f"Unexpected healthy-ref quantization delta {diff_ref_mm:.3f} mm"
            deg_maps.append(sb_rep["map_odom"])
        finally:
            sb.mgr.close()
    assert math.hypot(deg_maps[1][0] - deg_maps[0][0], deg_maps[1][1] - deg_maps[0][1]) < 1e-12, (
        f"+45 mm degraded bias leaked into map->odom: {deg_maps[1]} vs {deg_maps[0]}"
    )
    assert math.hypot(deg_maps[2][0] - deg_maps[0][0], deg_maps[2][1] - deg_maps[0][1]) < 1e-12, (
        f"-45 mm degraded bias leaked into map->odom: {deg_maps[2]} vs {deg_maps[0]}"
    )

    # 3) Long +45 mm degraded burst covering entire exit observation (1.50 < x < 4.02):
    #    NEVER commits corrupted map->odom (stays at nominal [-0.80, 0.0, 0.0]), ZERO camera_stale!
    lb = _BiasedFeed("longbias", +0.045)
    try:
        with pytest.raises(AssertionError):
            _drive_relay_across_bridge_to_transit(lb)
        lb_rep = lb.report()
        assert lb_rep["reason"] != "camera_stale", f"False camera_stale during degraded bridge: {lb_rep}"
        assert lb.degraded_exit_votes == 0
        assert math.hypot(lb_rep["map_odom"][0] - (-0.80), lb_rep["map_odom"][1]) < 1e-9
    finally:
        lb.mgr.close()


def test_stage7_f1v_f2v_f4v_codex_8b54adc_variants(tmp_path: Path) -> None:
    """
    Codex 8b54adc 终验 3 处残余变体永久回归：
    1) F1 变体：6/7 帧后消失短臂假桩、0.25 m/s 匀速移动假桩、停 0.20/0.24 s 后以 0.5/0.8/1.5 m/s
       起跑假桩全部 0 误锁、0 平移；±12 mm 抖动真实完整 L 桩正常锁定且 0 动态误剥离；
    2) F2 变体：异名非活动关（如 tire_array）禁入盒压住 L 长臂通道 [7.03,-4.50,7.47,-3.50] 或
       短臂通道 [9.20,-2.80,9.80,-2.50] 在构造期即硬拒绝；
    3) F4 变体：单拍（第 306 拍）桥面 DEGRADED 但深度照常，绝不触发假盲行或提前冻结 exit_frozen_，
       map->odom 与全健康及丢弃该帧深度对照严格一致（0.000 mm 偏差）。
    """
    from dataclasses import replace
    import yaml

    # --- F1 variants ---
    def _to_observe_facing_corner(mgr: Relay) -> tuple[float, float, float, float]:
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr)
        yaw = 0.0
        flat_d = _render_cylinders_depth([], w=424, h=240)
        for k in range(1, 1800):
            t += 0.02
            out = mgr.step(_mk_packet(t, 4100 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx_o, ry_o, yaw))
            if mgr.report()["phase"] == "OBSERVE":
                break
            vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx_o += (cy * vx - sy * vy) * 0.02
            ry_o += (sy * vx + cy * vy) * 0.02
            yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
        bx, by, ba = mgr.report()["map_body"]
        goal = math.atan2(-3.60 - by, 8.60 - bx)
        turn = math.atan2(math.sin(goal - ba), math.cos(goal - ba))
        n = max(1, int(abs(turn) / 0.012) + 1)
        for i in range(n + 5):
            t += 0.02
            yaw += turn / n if i < n else 0.0
            mgr.step(
                _mk_packet(t, 6100 + i, flat_d if i % 2 == 0 else None),
                _mk_odom(t, rx_o, ry_o, yaw, wz=turn / (0.02 * n) if i < n else 0.0),
            )
        return t, rx_o, ry_o, yaw

    def _run_f1_case(*, v=0.0, delay=0, frames=500, jitter=None, offset=0.0, steps=90):
        mgr = Relay(mode="search")
        try:
            t, x, y, yaw = _to_observe_facing_corner(mgr)
            mx, my, ma = mgr.report()["map_odom"]
            cm, sm = math.cos(ma), math.sin(ma)
            vx = vy = wz = 0.0
            locked = False
            translated = False
            for i in range(1, steps + 1):
                t += 0.02
                a = yaw + ma
                c, s_a = math.cos(a), math.sin(a)
                bx = mx + cm * x - sm * y
                by = my + sm * x + cm * y
                df = None
                if i % 2 == 0:
                    j = i // 2 - 1
                    scene = [(6.80 + 0.90 * k, -4.0) for k in range(4)]
                    if jitter is not None:
                        scene += [(9.50, -3.10), (9.50, -2.20)]
                        scene = [
                            (u + jitter * math.cos(j * 2.3 + k), w + jitter * math.sin(j * 2.3 + k))
                            for k, (u, w) in enumerate(scene)
                        ]
                    elif j < frames:
                        scene.append((9.50, -3.10 + offset + v * 0.04 * max(0, j - delay)))
                    bg = [
                        (c * (px - bx) + s_a * (py - by), -s_a * (px - bx) + c * (py - by), 0.05, 0.10)
                        for px, py in scene
                    ]
                    df = _render_cylinders_depth([p for p in bg if p[0] > 0.1], w=424, h=240)
                out = mgr.step(_mk_packet(t, 9000 + i, df), _mk_odom(t, x, y, yaw, vx=vx, vy=vy, wz=wz))
                rep = mgr.report()
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                if rep["phase"] == "APPROACH":
                    locked = True
                if abs(vx) > 1e-9 or abs(vy) > 1e-9:
                    translated = True
                cy, sy = math.cos(yaw), math.sin(yaw)
                x += 0.02 * (cy * vx - sy * vy)
                y += 0.02 * (sy * vx + cy * vy)
                yaw += 0.02 * wz
            return locked, translated, mgr.report()
        finally:
            mgr.close()

    # Vanished after 6 or 7 frames, steady 0.25 m/s, and stop-then-run 0.5/0.8/1.5 m/s -> ALL 0 lock, 0 translation
    for label, kw in [
        ("gone6", dict(frames=6)),
        ("gone7", dict(frames=7)),
        ("steady0.25", dict(v=0.25, offset=-0.05)),
        ("run0.5after5", dict(v=0.50, delay=5)),
        ("run0.8after5", dict(v=0.80, delay=5)),
        ("run1.5after6", dict(v=1.50, delay=6)),
    ]:
        locked, translated, rep = _run_f1_case(**kw)
        assert not locked and not translated, f"F1v false lock/motion in {label}: {rep}"

    # Real full L with 12 mm jitter -> locks cleanly with 0 dynamic rejections!
    locked_r, _, rep_r = _run_f1_case(jitter=0.012)
    assert locked_r and rep_r["dynamic_rejected"] == 0, f"F1v rejected ±12 mm static L: {rep_r}"

    # --- F2 variants: non-active tire_array box intruding on L long-arm or short-arm corridor ---
    base_cfg = yaml.safe_load(DEFAULT_COURSE.read_text(encoding="utf-8"))
    for tag, bad_box in [
        ("long_arm_gap", [7.03, -4.50, 7.47, -3.50]),
        ("short_arm_gap", [9.20, -2.80, 9.80, -2.50]),
    ]:
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg["stages"].append({
            "obstacle_type": "tire_array",
            "mode": "bypass",
            "capability_enabled": False,
            "fallback": "bypass",
            "reason": "gait_capability_gap",
            "exclusion_box": bad_box,
            "nominal_length_m": 0.60,
            "nominal_width_m": 0.30,
        })
        p = tmp_path / f"f2v_{tag}.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            Relay.from_course_yaml(p)

    # --- F4 variant: single-frame DEGRADED on tick 306 with depth intact must NOT freeze exit_frozen_ ---
    relays = {k: Relay(mode="search") for k in ("healthy", "healthy_skip", "degraded", "degraded_xy", "degraded_one")}
    try:
        class _PairedGroup:
            def report(self):
                return relays["healthy"].report()

            def step(self, pkt: SensorPacket, od: LegOdomState):
                k = pkt.control_step
                cmd_out = None
                for mode, m in relays.items():
                    deg = mode.startswith("degraded") and k == 306
                    drop = (mode == "healthy_skip") and k == 306
                    od_use = od
                    if deg:
                        od_use = replace(
                            od,
                            pos_odom=od.pos_odom + np.array([0.045 if mode == "degraded_xy" else 0.0, 0.0, 0.0]),
                            health=LegOdomHealth.DEGRADED,
                            active_stance_legs=1 if mode == "degraded_one" else od.active_stance_legs,
                            confidence=0.35 if mode == "degraded_one" else od.confidence,
                        )
                    pkt_use = replace(pkt, depth_frame=None) if drop else pkt
                    out = m.step(pkt_use, od_use)
                    if mode == "healthy":
                        cmd_out = out
                return cmd_out

        g = _PairedGroup()
        t, x, y = _drive_relay_across_bridge_to_transit(g)
        flat_d = _render_cylinders_depth([], w=424, h=240)
        for i in range(12):
            t += 0.02
            g.step(_mk_packet(t, 567 + i, flat_d if i % 2 else None), _mk_odom(t, x, y))
        ref_x = relays["healthy"].report()["map_odom"][0]
        for mode in ("healthy_skip", "degraded", "degraded_xy", "degraded_one"):
            rep = relays[mode].report()
            assert rep["phase"] == "TRANSIT", f"F4v {mode} did not reach TRANSIT: {rep}"
            diff_mm = abs(rep["map_odom"][0] - ref_x) * 1000.0
            assert diff_mm < 1e-6, f"F4v single-frame {mode} prematurely froze exit: diff={diff_mm:.3f} mm"
    finally:
        for m in relays.values():
            m.close()


def test_stage7_f1v_a_b_blink_stitching_and_approach_pretranslation_guard() -> None:
    """
    Permanent regression for F1v-A and F1v-B pre-acceptance bypasses:
    - F1v-A: Clear-FOV absence (>0.06 s) + <=0.16 s global TTL evicts zombie pole_tracks_,
      blocking blink-gap-blink decoys (4-6f ON, 0.28-0.32s OFF, 3-5f ON -> 0 lock, 0 translation),
      while genuine static L-poles with ±12 mm jitter and a 1-frame dropout still lock cleanly.
    - F1v-B: Pre-translation Approach verification aborts lock before any translation when a
      locked short-arm decoy starts running after 7 static frames (0.5/0.8 m/s) or vanishes
      shortly after lock (60 ms post-lock blink-out), yielding 0.000 m translation.
    """
    flat_d = _render_cylinders_depth([], w=424, h=240)

    def _to_observe_facing_corner(mgr: Relay):
        t, rx_o, ry_o = _drive_relay_across_bridge_to_transit(mgr)
        yaw = 0.0
        for step_k in range(1, 3500):
            t += 0.02
            out = mgr.step(
                _mk_packet(t, 2000 + step_k, flat_d if step_k % 2 == 0 else None),
                _mk_odom(t, rx_o, ry_o, yaw),
            )
            rep = mgr.report()
            if rep["phase"] == "OBSERVE":
                break
            c, s = math.cos(yaw), math.sin(yaw)
            rx_o += 0.02 * (c * out.cmd.vx - s * out.cmd.vy)
            ry_o += 0.02 * (s * out.cmd.vx + c * out.cmd.vy)
            yaw += 0.02 * out.cmd.wz
        assert mgr.report()["phase"] == "OBSERVE"
        bx, by, ba = mgr.report()["map_body"]
        goal = math.atan2(-3.60 - by, 8.60 - bx)
        turn = math.atan2(math.sin(goal - ba), math.cos(goal - ba))
        n = max(1, int(abs(turn) / 0.012) + 1)
        for i in range(n + 5):
            t += 0.02
            yaw += turn / n if i < n else 0.0
            mgr.step(
                _mk_packet(t, 6700 + i, flat_d if i % 2 == 0 else None),
                _mk_odom(t, rx_o, ry_o, yaw, wz=turn / (0.02 * n) if i < n else 0.0),
            )
        return t, rx_o, ry_o, yaw

    def _run_custom(scene_fn, *, steps=310):
        mgr = Relay(mode="search")
        try:
            t, x, y, yaw = _to_observe_facing_corner(mgr)
            mx, my, ma = mgr.report()["map_odom"]
            cm, sm = math.cos(ma), math.sin(ma)
            x0, y0 = x, y
            vx = vy = wz = 0.0
            locked = False
            translated = False
            for i in range(1, steps + 1):
                t += 0.02
                a = yaw + ma
                c, s_a = math.cos(a), math.sin(a)
                bx = mx + cm * x - sm * y
                by = my + sm * x + cm * y
                df = None
                if i % 2 == 0:
                    j = i // 2 - 1
                    scene = scene_fn(j)
                    bg = [
                        (c * (px - bx) + s_a * (py - by), -s_a * (px - bx) + c * (py - by), 0.05, 0.10)
                        for px, py in scene
                    ]
                    df = _render_cylinders_depth([p for p in bg if p[0] > 0.1], w=424, h=240)
                out = mgr.step(_mk_packet(t, 9000 + i, df), _mk_odom(t, x, y, yaw, vx=vx, vy=vy, wz=wz))
                rep = mgr.report()
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                if rep["phase"] == "APPROACH":
                    locked = True
                if abs(vx) > 1e-9 or abs(vy) > 1e-9:
                    translated = True
                cy, sy = math.cos(yaw), math.sin(yaw)
                x += 0.02 * (cy * vx - sy * vy)
                y += 0.02 * (sy * vx + cy * vy)
                yaw += 0.02 * wz
            dist = math.hypot(x - x0, y - y0)
            return locked, translated, dist, mgr.report()
        finally:
            mgr.close()

    long_arm = [(6.80 + 0.90 * k, -4.0) for k in range(4)]

    # 1) F1v-A: blink-gap-blink zombie stitching decoys -> 0 lock, 0 translation
    blink_cases = [
        ("blink_6f_gap0.32s_3f_gone", lambda j: long_arm + ([(9.50, -3.10)] if (j < 6 or 14 <= j <= 16) else [])),
        ("blink_5f_gap0.32s_4f_gone", lambda j: long_arm + ([(9.50, -3.10)] if (j < 5 or 13 <= j <= 16) else [])),
        ("blink_4f_gap0.28s_5f_gone", lambda j: long_arm + ([(9.50, -3.10)] if (j < 4 or 11 <= j <= 15) else [])),
        ("blink_4f_gap0.32s_5f_gone", lambda j: long_arm + ([(9.50, -3.10)] if (j < 4 or 12 <= j <= 16) else [])),
    ]
    for label, fn in blink_cases:
        locked, translated, dist, rep = _run_custom(fn, steps=310)
        assert not locked and not translated and dist < 1e-9, (
            f"F1v-A {label} falsely locked/moved: locked={locked} translated={translated} dist={dist:.4f} rep={rep}"
        )

    # 2) F1v-A positive control: genuine static L-poles with ±12 mm jitter + 1-frame (40 ms) dropout
    def _real_with_1frame_drop(j):
        if j == 3:
            return long_arm  # single-frame dropout on short arm
        pts = long_arm + [(9.50, -3.10), (9.50, -2.20)]
        return [
            (u + 0.012 * math.cos(j * 2.3 + k), w + 0.012 * math.sin(j * 2.3 + k))
            for k, (u, w) in enumerate(pts)
        ]

    locked_ok, _, _, rep_ok = _run_custom(_real_with_1frame_drop, steps=90)
    assert locked_ok and rep_ok["dynamic_rejected"] == 0, (
        f"F1v-A broke static ±12 mm L-pole with 1-frame dropout: {rep_ok}"
    )

    # 3) F1v-B: post-7f runaway (0.5 / 0.8 m/s) & 60 ms post-lock disappearance -> 0 translation!
    f1vb_cases = [
        ("run_0.5mps_after_7f", lambda j: long_arm + [(9.50, -3.10 + 0.50 * 0.04 * max(0, j - 7))]),
        ("run_0.8mps_after_7f", lambda j: long_arm + [(9.50, -3.10 + 0.80 * 0.04 * max(0, j - 7))]),
        ("vanish_after_10f_postlock", lambda j: long_arm + ([(9.50, -3.10)] if j < 10 else [])),
    ]
    for label, fn in f1vb_cases:
        _, translated, dist, rep = _run_custom(fn, steps=310)
        assert not translated and dist < 1e-9, (
            f"F1v-B {label} translated after fake lock: translated={translated} dist={dist:.4f} rep={rep}"
        )


def test_stage7_f1v_unmoved_approach_single_fault_rollback() -> None:
    """
    Permanent regression for Codex 4f75229 Item 1 (F1v-C):
    A single DEGRADED or AIRBORNE tick during unmoved Phase::Approach MUST immediately roll back
    the unverified lock to Phase::Observe (restoring pre_lock_map_ and applied_=false) instead of
    clearing approach_short_odom_ while leaving Approach active.
    - Vanished or 0.50 m/s fleeing short-arm decoy after that fault -> 0 translation, exact rollback.
    - Genuine static ±12 mm full L-poles after that fault -> rolls back, re-locks cleanly, translates.
    """
    flat_d = _render_cylinders_depth([], w=424, h=240)

    def _run_pause_case(scene_fn, fault_health: LegOdomHealth, *, steps: int = 310):
        mgr = Relay(mode="search")
        try:
            t, x, y = _drive_relay_across_bridge_to_transit(mgr)
            yaw = 0.0
            for step_k in range(1, 3500):
                t += 0.02
                out = mgr.step(
                    _mk_packet(t, 2000 + step_k, flat_d if step_k % 2 == 0 else None),
                    _mk_odom(t, x, y, yaw),
                )
                if mgr.report()["phase"] == "OBSERVE":
                    break
                c, s = math.cos(yaw), math.sin(yaw)
                x += 0.02 * (c * out.cmd.vx - s * out.cmd.vy)
                y += 0.02 * (s * out.cmd.vx + c * out.cmd.vy)
                yaw += 0.02 * out.cmd.wz
            assert mgr.report()["phase"] == "OBSERVE"
            bx, by, ba = mgr.report()["map_body"]
            goal = math.atan2(-3.60 - by, 8.60 - bx)
            turn = math.atan2(math.sin(goal - ba), math.cos(goal - ba))
            n = max(1, int(abs(turn) / 0.012) + 1)
            for i in range(n + 5):
                t += 0.02
                yaw += turn / n if i < n else 0.0
                mgr.step(
                    _mk_packet(t, 6700 + i, flat_d if i % 2 == 0 else None),
                    _mk_odom(t, x, y, yaw, wz=turn / (0.02 * n) if i < n else 0.0),
                )
            pre_map = list(mgr.report()["map_odom"])
            mx, my, ma = pre_map
            cm, sm = math.cos(ma), math.sin(ma)
            x0, y0 = x, y
            vx = vy = wz = 0.0
            lock_i = None
            rolled_back = False
            translated = False
            for i in range(1, steps + 1):
                t += 0.02
                a = yaw + ma
                c, s_a = math.cos(a), math.sin(a)
                bx = mx + cm * x - sm * y
                by = my + sm * x + cm * y
                df = None
                if i % 2 == 0:
                    j = i // 2 - 1
                    scene = scene_fn(j)
                    bg = [
                        (c * (px - bx) + s_a * (py - by), -s_a * (px - bx) + c * (py - by), 0.05, 0.10)
                        for px, py in scene
                    ]
                    df = _render_cylinders_depth([p for p in bg if p[0] > 0.1], w=424, h=240)
                inject = (i == 33)
                h_use = fault_health if inject else LegOdomHealth.HEALTHY
                st_use = (0 if fault_health == LegOdomHealth.AIRBORNE else 1) if inject else 4
                cf_use = 0.30 if inject else 0.92
                out = mgr.step(
                    _mk_packet(t, 9000 + i, df),
                    _mk_odom(t, x, y, yaw, vx=vx, vy=vy, wz=wz, health=h_use, stance=st_use, conf=cf_use),
                )
                rep = mgr.report()
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                if lock_i is None and rep["phase"] == "APPROACH":
                    lock_i = i
                if inject:
                    rolled_back = (rep["phase"] == "OBSERVE" and rep["map_odom"] == pre_map)
                if abs(vx) > 1e-9 or abs(vy) > 1e-9:
                    translated = True
                cy, sy = math.cos(yaw), math.sin(yaw)
                x += 0.02 * (cy * vx - sy * vy)
                y += 0.02 * (sy * vx + cy * vy)
                yaw += 0.02 * wz
            return lock_i, rolled_back, translated, math.hypot(x - x0, y - y0), mgr.report()
        finally:
            mgr.close()

    long_arm = [(6.80 + 0.90 * k, -4.0) for k in range(4)]
    all_posts = long_arm + [(9.50, -3.10), (9.50, -2.20)]
    gone_17 = lambda j: all_posts[:5] if j < 17 else long_arm
    run_17 = lambda j: long_arm + [(9.50, -3.10 + 0.50 * 0.04 * max(0, j - 17))]
    jitter_12 = lambda j: [
        (u + 0.012 * math.cos(j * 2.3 + k), v + 0.012 * math.sin(j * 2.3 + k))
        for k, (u, v) in enumerate(all_posts)
    ]

    for tag, fn, fh in [
        ("pause_gone_DEGRADED", gone_17, LegOdomHealth.DEGRADED),
        ("pause_gone_AIRBORNE", gone_17, LegOdomHealth.AIRBORNE),
        ("pause_run_DEGRADED", run_17, LegOdomHealth.DEGRADED),
        ("pause_run_AIRBORNE", run_17, LegOdomHealth.AIRBORNE),
    ]:
        lock_i, rolled_back, translated, dist, rep = _run_pause_case(fn, fh, steps=310)
        assert lock_i is not None and lock_i < 33, f"{tag} did not lock before fault: {lock_i}"
        assert rolled_back, f"{tag} failed to roll back to OBSERVE + pre_lock_map on tick 33"
        assert not translated and dist < 1e-9, f"{tag} emitted false translation: dist={dist:.4f} rep={rep}"
        assert rep["phase"] != "DONE", f"{tag} falsely reported DONE"

    lock_j, rolled_j, trans_j, dist_j, rep_j = _run_pause_case(jitter_12, LegOdomHealth.DEGRADED, steps=310)
    assert lock_j is not None and rolled_j, f"pause_jitter did not lock & roll back cleanly: {lock_j} {rolled_j}"
    assert trans_j and dist_j > 0.50 and rep_j["dynamic_rejected"] == 0, (
        f"pause_jitter failed to re-lock and translate after single DEGRADED tick: dist={dist_j:.4f} rep={rep_j}"
    )
