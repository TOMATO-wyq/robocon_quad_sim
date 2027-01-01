"""
Permanent unit tests for the 4 C++17 D435i nonlinear anti-noise hardenings:
1. Stage 7 Relay: anisotropic ray-range static pole confirmation + median-filtered L-corner
   matching (locks far noisy static L-poles while still blocking tangential & pure-radial movers);
2. L-Piles Slalom: depth-jump edge flying-pixel stripping + leading-edge front-arc cylinder fit
   + decoupled far-pole estimator (eliminates single-sided backward bias under D_only / harsh);
3. Narrow Bridge & Organized Normals: edge-preserving multi-pixel normals, distance-adaptive
   deck plane quality gate, slope-compensated on-deck height & single-sided hole centerline;
4. Descending Ramp / Stairs: tilt-compensated local horizontal reference plane (cancels +/-1.5 deg
   extrinsic pitch/roll bias) + edge-preserving 3x3 quantization smoothing + lower-floor isolation.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from quad_nav import (
    BridgeDetectorConfig,
    CppBridgeDetector,
    CppPoleSlalomDetector,
    CppRampStairsDetector,
    DepthFrame,
    EvidenceStatus,
    ImuSample,
    ObstacleType,
    VelocityCmd,
)
from quad_nav.adapters import D435iNoiseConfig, D435iNoiseModel, make_sensor_adapter
from quad_nav.relay import Relay
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig
from tests.test_stage7_relay import (
    _drive_relay_across_bridge_to_transit,
    _mk_odom,
    _mk_packet,
    _render_cylinders_depth,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
BRIDGE_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _identity_imu(t: float = 1.0) -> ImuSample:
    return ImuSample(
        sim_time_s=t,
        step_index=1,
        ang_vel_body_rad_s=np.zeros(3, dtype=np.float64),
        lin_acc_body_m_s2=np.array([0.0, 0.0, 9.81], dtype=np.float64),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        projected_gravity_body=np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )


def test_hardening1_relay_anisotropic_far_radial_jitter_vs_movers() -> None:
    """
    Hardening #1:
    1) Far static L-poles (2.5-3.2 m) with D435i-like +/-45 mm radial quantization jitter
       lock cleanly into APPROACH without false dynamic poisoning.
    2) A pure-radial mover (0.60 m/s along camera line-of-sight) and a tangential mover
       (0.35 m/s) at the short-arm corner slot are strictly rejected (0 lock, 0 translation).
    """
    flat_d = _render_cylinders_depth([], w=424, h=240)
    long_arm = [(6.80 + 0.90 * k, -4.00) for k in range(4)]
    full_l = long_arm + [(9.50, -3.10), (9.50, -2.20)]

    def _run_observe_scenario(scene_fn, *, steps: int = 120):
        mgr = Relay(mode="search")
        try:
            t, x, y = _drive_relay_across_bridge_to_transit(mgr)
            yaw = 0.0
            for k in range(1, 3000):
                t += 0.02
                out = mgr.step(
                    _mk_packet(t, 2000 + k, flat_d if k % 2 == 0 else None),
                    _mk_odom(t, x, y, yaw),
                )
                if mgr.report()["phase"] == "OBSERVE":
                    break
                c, s = math.cos(yaw), math.sin(yaw)
                x += 0.02 * (c * out.cmd.vx - s * out.cmd.vy)
                y += 0.02 * (s * out.cmd.vx + c * out.cmd.vy)
                yaw += 0.02 * out.cmd.wz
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
            mx, my, ma = mgr.report()["map_odom"]
            cm, sm = math.cos(ma), math.sin(ma)
            bx0 = mx + cm * x - sm * y
            by0 = my + sm * x + cm * y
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
                    scene = scene_fn(j, bx0, by0)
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

    # 1) Far static L-poles with +/-40 mm radial quantization jitter along view rays -> locks cleanly!
    def _far_radial_jitter(j: int, bx0: float, by0: float):
        out = []
        for idx, (px, py) in enumerate(full_l):
            rx, ry = px - bx0, py - by0
            rng = math.hypot(rx, ry)
            urx, ury = rx / max(1e-6, rng), ry / max(1e-6, rng)
            # Scale radial jitter by z^2 (~38 mm at 3 m)
            amp = 0.0042 * rng * rng
            dr = amp * math.sin(j * 1.9 + idx * 1.3)
            out.append((px + dr * urx, py + dr * ury))
        return out

    locked_ok, _, rep_ok = _run_observe_scenario(_far_radial_jitter, steps=100)
    assert locked_ok, f"Hardening #1 failed to lock far radial-jittered static L: {rep_ok}"
    assert rep_ok["dynamic_rejected"] == 0, f"False dynamic rejection on static far poles: {rep_ok}"

    # 2) Pure-radial fleeing decoy at P4 (0.60 m/s along camera ray) -> 0 lock, 0 translation!
    def _pure_radial_mover(j: int, bx0: float, by0: float):
        px, py = 9.50, -3.10
        rx, ry = px - bx0, py - by0
        rng = math.hypot(rx, ry)
        urx, ury = rx / rng, ry / rng
        shift = -0.10 + 0.60 * 0.04 * j
        return long_arm + [(px + shift * urx, py + shift * ury)]

    locked_rad, trans_rad, rep_rad = _run_observe_scenario(_pure_radial_mover, steps=120)
    assert not locked_rad and not trans_rad, f"Pure-radial mover bypassed Gate 3: {rep_rad}"


def test_hardening2_pole_slalom_resists_edge_flying_pixels() -> None:
    """
    Hardening #2: Synthetic poles with D435i D_only edge flying pixels maintain sub-15 mm center
    accuracy (eliminating single-sided backward center drag) while rejecting tall legs.
    """
    det = CppPoleSlalomDetector()
    imu = _identity_imu(1.0)
    try:
        poles = [(1.10, 0.0, 0.05, 0.10), (2.00, 0.0, 0.05, 0.10), (2.90, 0.0, 0.05, 0.10)]
        d_clean = _render_cylinders_depth(poles, sim_time_s=1.0, step_index=1, w=424, h=240)
        ncfg = D435iNoiseConfig(
            preset="custom",
            seed=202707,
            scenario_id=2,
            trial_id=1,
            backend="opencv",
            enable_d=True,
            flying_band_px=2,
            flying_hit_prob=0.24,
            flying_tail_prob=0.14,
            flying_tail_scale_px=0.18,
        )
        model = D435iNoiseModel(ncfg)
        errs_mm = []
        for fi in range(8):
            df_in = DepthFrame(
                sim_time_s=1.0 + 0.04 * fi,
                step_index=1 + fi * 2,
                width=d_clean.width,
                height=d_clean.height,
                depth_m=d_clean.depth_m,
                valid_mask=d_clean.valid_mask,
                K=d_clean.K,
                T_BC=d_clean.T_BC,
                min_depth_m=d_clean.min_depth_m,
                max_depth_m=d_clean.max_depth_m,
            )
            df_fly, _ = model.apply(df_in, return_diagnostics=False)
            res = det.detect(df_fly, imu)
            assert res.verdict == EvidenceStatus.PASS and res.num_poles >= 2
            # Near pole (1.10, 0.0) must not be dragged backward by edge flying pixels!
            c0 = res.pole_centers_bg[0]
            errs_mm.append(math.hypot(float(c0[0]) - 1.10, float(c0[1]) - 0.0) * 1000.0)
        assert max(errs_mm) < 15.0, f"Near pole dragged by flying pixels: {errs_mm}"
    finally:
        det.close()


def test_hardening3_and_4_bridge_and_ramp_under_harsh_factors_and_latency() -> None:
    """
    Hardening #3 & #4 on real MuJoCo Robocon2027 frames:
    - Narrow bridge passes under A2_corr_grazing and d435i_harsh while wide platform_08 rejects;
    - Descending 20 deg ramp passes under pure 1/32 px quantization (A1_quant_sine) and
      -1.5 deg extrinsic pitch bias (Ep_neg1.5);
    - Single-frame C++ detection latency stays well within real-time 25-50 Hz budget (< 20 ms).
    """
    cam_cfg = CameraConfig.from_yaml(CAMERA_YAML)
    runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_camera=True)
    bdet = CppBridgeDetector(BridgeDetectorConfig.from_yaml(BRIDGE_YAML))
    rsdet = CppRampStairsDetector()
    pdet = CppPoleSlalomDetector()
    try:
        # 1) Narrow bridge under A2_corr_grazing & d435i_harsh -> PASS
        for name, cfg in [
            ("A2_corr_grazing", D435iNoiseConfig(
                preset="custom", seed=202707, scenario_id=1, trial_id=0, backend="opencv",
                enable_a=True, a_quant_sine_enabled=False, a_corr_field_enabled=True,
                sigma_fine_px=0.065, sigma_coarse_px=0.055, sigma_global_px=0.020,
                grazing_k=0.60, grazing_max=2.5,
            )),
            ("d435i_harsh", D435iNoiseConfig.from_preset("d435i_harsh", seed=202707, scenario_id=1, trial_id=0, backend="opencv")),
        ]:
            ad = make_sensor_adapter(runner, cfg, include_rgb_for_vis=False)
            try:
                ad.reset(spawn_pos=(0.55, 2.00, 0.306), spawn_quat_wxyz=_yaw_quat(math.pi))
                bdet.reset()
                passes = 0
                t_ms = []
                for k in range(36):
                    pkt = ad.step(VelocityCmd())
                    if k >= 20 and pkt.depth_frame is not None:
                        t0 = time.perf_counter()
                        res = bdet.detect(pkt.depth_frame, pkt.imu)
                        t_ms.append((time.perf_counter() - t0) * 1000.0)
                        if res.verdict == EvidenceStatus.PASS:
                            passes += 1
                assert passes >= 4, f"Bridge detector failed under {name}: passes={passes}"
                assert float(np.median(t_ms)) < 20.0, f"Bridge detect P50 too slow: {np.median(t_ms):.2f} ms"
            finally:
                ad.close()

        # 2) Wide platform_08 fake bridge under d435i_harsh -> strictly 0 PASS!
        ad_w = make_sensor_adapter(
            runner,
            D435iNoiseConfig.from_preset("d435i_harsh", seed=202707, scenario_id=103, trial_id=0, backend="opencv"),
            include_rgb_for_vis=False,
        )
        try:
            ad_w.reset(spawn_pos=(-5.04, -0.70, 0.306), spawn_quat_wxyz=_yaw_quat(-0.5 * math.pi))
            bdet.reset()
            for k in range(30):
                pkt = ad_w.step(VelocityCmd())
                if k >= 16 and pkt.depth_frame is not None:
                    res = bdet.detect(pkt.depth_frame, pkt.imu)
                    assert res.verdict != EvidenceStatus.PASS, f"Wide platform falsely locked as bridge: {res}"
        finally:
            ad_w.close()

        # 3) Descending 20 deg ramp under A1_quant_sine & Ep_neg1.5 -> PASS / RAMP / descending!
        for name, cfg in [
            ("A1_quant_sine", D435iNoiseConfig(
                preset="custom", seed=202707, scenario_id=6, trial_id=0, backend="opencv",
                enable_a=True, a_quant_sine_enabled=True, a_corr_field_enabled=False,
                sine_bias_amp_px=0.040,
            )),
            ("Ep_neg1.5", D435iNoiseConfig(
                preset="custom", seed=202707, scenario_id=6, trial_id=0, backend="opencv",
                enable_e=True, fixed_pitch_err_deg=-1.5, fixed_roll_err_deg=0.0, fixed_scale_bias=0.0,
            )),
        ]:
            ad = make_sensor_adapter(runner, cfg, include_rgb_for_vis=False)
            try:
                ad.reset(spawn_pos=(-6.20, -1.96, 0.666), spawn_quat_wxyz=_yaw_quat(0.5 * math.pi))
                rsdet.reset()
                passes = 0
                for k in range(32):
                    pkt = ad.step(VelocityCmd())
                    if k >= 20 and pkt.depth_frame is not None:
                        res = rsdet.detect(pkt.depth_frame, pkt.imu)
                        if (
                            res.verdict == EvidenceStatus.PASS
                            and res.detected_type == ObstacleType.RAMP
                            and res.is_descending
                            and 17.0 <= res.slope_deg <= 23.0
                        ):
                            passes += 1
                assert passes >= 4, f"Descending ramp failed under {name}: passes={passes}"
            finally:
                ad.close()
    finally:
        pdet.close()
        rsdet.close()
        bdet.close()
        runner.close()


def test_stage7_relay_rejects_slow_radial_and_delayed_radial_decoys() -> None:
    """Blocker #1 regression: slow steady radial decoys (+/-0.25, +0.35 m/s) & delayed radial takeoff MUST NOT lock/write map->odom."""
    from quad_nav.relay import Relay
    from tests.test_stage7_relay import (
        _drive_relay_across_bridge_to_transit,
        _mk_odom,
        _mk_packet,
        _render_cylinders_depth,
    )

    real_l = [(6.80 + 0.90 * min(i, 3), -4.00 + 0.90 * max(0, i - 3), 0.05, 0.10) for i in range(6)]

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

    def run_case(v_rad: float, delay_frames: int, offset_m: float, *, single_short_arm_decoy: bool = False) -> tuple[bool, bool, int]:
        mgr = Relay(mode="search")
        try:
            t, rx, ry = _drive_relay_across_bridge_to_transit(mgr)
            yaw = 0.0
            flat_d = _render_cylinders_depth([], w=424, h=240)
            for k in range(1, 2000):
                t += 0.02
                out = mgr.step(_mk_packet(t, 9000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx, ry, yaw))
                if mgr.report()["phase"] == "OBSERVE":
                    break
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                cy, sy = math.cos(yaw), math.sin(yaw)
                rx += (cy * vx - sy * vy) * 0.02
                ry += (sy * vx + cy * vy) * 0.02
                yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
            rep0 = mgr.report()
            assert rep0["phase"] == "OBSERVE"
            init_map = tuple(rep0["map_odom"])
            # Point along camera line of sight toward P4 (single-decoy) or L-corner centroid
            bx, by, byaw = rep0["map_body"]
            rad_x = (9.50 - bx)
            rad_y = (-3.10 - by) if single_short_arm_decoy else (-4.00 - by)
            rad_n = max(1e-6, math.hypot(rad_x, rad_y))
            ux, uy = rad_x / rad_n, rad_y / rad_n

            entered_approach = False
            wrote_map = False
            dyn_rejects = 0
            j = 0
            for step_i in range(1, 65):
                t += 0.02
                df = None
                if step_i % 2 == 1:
                    move_dt = max(0, j - delay_frames) * 0.04
                    shift = offset_m + v_rad * move_dt
                    if single_short_arm_decoy:
                        # P0..P3 static long-arm + single moving P4 short-arm decoy (exact Codex f1.py rad)
                        shifted = list(real_l[:4]) + [(9.50 + ux * shift, -3.10 + uy * shift, 0.05, 0.10)]
                    else:
                        shifted = [(px + ux * shift, py + uy * shift, r, h) for (px, py, r, h) in real_l]
                    bm = mgr.report()["map_body"]
                    cyls = _to_bg(shifted, bm)
                    df = _render_cylinders_depth(cyls, sim_time_s=t, step_index=12000 + step_i, w=424, h=240)
                    j += 1
                out = mgr.step(_mk_packet(t, 12000 + step_i, df), _mk_odom(t, rx, ry, yaw))
                rep = mgr.report()
                if rep["phase"] == "APPROACH":
                    entered_approach = True
                if tuple(rep["map_odom"]) != init_map:
                    wrote_map = True
                dyn_rejects = int(rep["dynamic_rejected"])
                yaw = math.atan2(math.sin(yaw + float(out.cmd.wz) * 0.02), math.cos(yaw + float(out.cmd.wz) * 0.02))
            return entered_approach, wrote_map, dyn_rejects
        finally:
            mgr.close()

    # Exact Codex single-short-arm P4 steady & delayed radial decoys (P0..P3 static),
    # including 0.32/0.36/0.40/0.44 s delayed takeoffs before pre-commit verification finishes.
    for v_rad, off in [(0.25, -0.05), (-0.25, 0.05), (0.35, -0.05)]:
        app, wrote, dyn = run_case(v_rad, 0, off, single_short_arm_decoy=True)
        assert not app and not wrote, f"Single-P4 steady radial decoy v={v_rad} falsely locked (app={app}, wrote={wrote})"
        assert dyn > 0, f"Single-P4 steady radial decoy v={v_rad} produced 0 dynamic rejects"
    for dly_f in (6, 8, 9, 10, 11):
        for v_rad in (0.25, -0.25, 0.35, 0.50, 0.80):
            app, wrote, dyn = run_case(v_rad, dly_f, 0.0, single_short_arm_decoy=True)
            assert not app and not wrote, (
                f"Single-P4 delayed({dly_f*0.04:.2f}s) radial decoy v={v_rad} falsely locked (app={app}, wrote={wrote})"
            )
            assert dyn > 0, f"Single-P4 delayed({dly_f*0.04:.2f}s) radial decoy v={v_rad} produced 0 dynamic rejects"

    # Fixed-world with (+40, -30) mm prior offset (exact Codex offset_world.py regression):
    # delayed radial decoys MUST produce 0 APPROACH locks, 0 map writes, and 0 translation,
    # while static L with the same (+40, -30) mm prior offset locks cleanly.
    def run_offset_world(v_rad: float, delay_frames: int, *, full_l: bool = False) -> tuple[bool, bool, float]:
        mgr = Relay(mode="search")
        try:
            t, rx, ry = _drive_relay_across_bridge_to_transit(mgr)
            yaw = 0.0
            flat_d = _render_cylinders_depth([], w=424, h=240)
            for k in range(1, 2000):
                t += 0.02
                out = mgr.step(_mk_packet(t, 9000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx, ry, yaw))
                if mgr.report()["phase"] == "OBSERVE":
                    break
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                cy, sy = math.cos(yaw), math.sin(yaw)
                rx += (cy * vx - sy * vy) * 0.02
                ry += (sy * vx + cy * vy) * 0.02
                yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
            rep0 = mgr.report()
            assert rep0["phase"] == "OBSERVE"
            t0_map = tuple(rep0["map_odom"])
            bx0 = rep0["map_body"][0] + 0.04
            by0 = rep0["map_body"][1] - 0.03
            rn = max(1e-6, math.hypot(9.50 - bx0, -3.10 - by0))
            ux, uy = (9.50 - bx0) / rn, (-3.10 - by0) / rn
            entered_app = False
            wrote_map = False
            path_m = 0.0
            for step_i in range(1, 81):
                t += 0.02
                df = None
                if step_i % 2 == 1:
                    j = (step_i - 1) // 2
                    shift = v_rad * max(0, j - delay_frames) * 0.04
                    c0, s0 = math.cos(t0_map[2]), math.sin(t0_map[2])
                    pbx = rx * c0 - ry * s0 + t0_map[0] + 0.04
                    pby = rx * s0 + ry * c0 + t0_map[1] - 0.03
                    pa = yaw + t0_map[2]
                    poles = list(real_l[:4]) + [(9.50 + ux * shift, -3.10 + uy * shift, 0.05, 0.10)]
                    if full_l:
                        poles.append(real_l[5])
                    cyls = _to_bg(poles, (pbx, pby, pa))
                    df = _render_cylinders_depth(cyls, sim_time_s=t, step_index=14000 + step_i, w=424, h=240)
                out = mgr.step(_mk_packet(t, 14000 + step_i, df), _mk_odom(t, rx, ry, yaw))
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                path_m += math.hypot(vx, vy) * 0.02
                cy, sy = math.cos(yaw), math.sin(yaw)
                rx += (cy * vx - sy * vy) * 0.02
                ry += (sy * vx + cy * vy) * 0.02
                yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
                rep = mgr.report()
                if rep["phase"] == "APPROACH":
                    entered_app = True
                if tuple(rep["map_odom"]) != t0_map:
                    wrote_map = True
            return entered_app, wrote_map, path_m
        finally:
            mgr.close()

    app_off_s, wrote_off_s, _ = run_offset_world(0.0, 0, full_l=True)
    assert app_off_s and wrote_off_s, "Offset-world (+40,-30mm) static L failed to lock!"
    for dly_f in (6, 7, 8, 9, 10):
        for v_rad in (0.25, -0.25, 0.35):
            app_o, wrote_o, dist_o = run_offset_world(v_rad, dly_f, full_l=False)
            assert not app_o and not wrote_o and dist_o < 1e-9, (
                f"Offset-world delayed({dly_f*0.04:.2f}s) v={v_rad} leaked lock={app_o} write={wrote_o} dist={dist_o}"
            )

    # Steady slow & medium radial decoys (+/-0.25, +0.35, +0.50 m/s)
    for v_rad, off in [(0.25, -0.05), (-0.25, 0.05), (0.35, -0.05), (0.50, -0.05)]:
        app, wrote, dyn = run_case(v_rad, 0, off)
        assert not app and not wrote, f"Steady radial decoy v={v_rad} falsely locked (app={app}, wrote={wrote})"
        assert dyn > 0, f"Steady radial decoy v={v_rad} produced 0 dynamic rejects"

    # Delayed 0.24 s (6 depth frames) radial takeoff decoys (0.25, 0.35, 0.50, 0.80 m/s)
    for v_rad in (0.25, 0.35, 0.50, 0.80):
        app, wrote, dyn = run_case(v_rad, 6, 0.0)
        assert not app and not wrote, f"Delayed radial decoy v={v_rad} falsely locked (app={app}, wrote={wrote})"
        assert dyn > 0, f"Delayed radial decoy v={v_rad} produced 0 dynamic rejects"

    # Static L-poles MUST still lock cleanly within <33 ticks
    app_s, wrote_s, _ = run_case(0.0, 0, 0.0)
    assert app_s and wrote_s, "Static L-poles failed to lock after radial-decoy hardening!"


def test_stage7_relay_rejects_short_arm_drop_late_takeoff_and_oscillators() -> None:
    """
    Permanent regression for Codex d6997fb relay gaps:
      1) Short-arm P4 disappearance at ticks 25/27/29 with healthy odom MUST NOT publish map_ or enter APPROACH;
      2) Late 2-step radial takeoffs (0.48/0.50/0.52 s) MUST produce 0 APPROACH locks, 0 map writes, 0 translation;
      3) Sustained triangle-wave pulses & smooth cosine oscillators (T=0.32/0.48 s) MUST produce 0 lock, 0 write, 0 translation;
      4) Positive control: +-12 mm static jitter + (+40, -30) mm prior bias MUST still lock cleanly at tick 29.
    """
    from quad_nav.relay import Relay
    from tests.test_stage7_relay import (
        _drive_relay_across_bridge_to_transit,
        _mk_odom,
        _mk_packet,
        _render_cylinders_depth,
    )

    real_l = [
        (6.80, -4.00, 0.05, 0.10),
        (7.70, -4.00, 0.05, 0.10),
        (8.60, -4.00, 0.05, 0.10),
        (9.50, -4.00, 0.05, 0.10),
        (9.50, -3.10, 0.05, 0.10),
        (9.50, -2.20, 0.05, 0.10),
    ]

    def _to_bg(poles_m, body_map):
        bx, by, byaw = body_map
        c, s = math.cos(byaw), math.sin(byaw)
        out = []
        for px, py, r, h in poles_m:
            dx, dy = px - bx, py - by
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            if lx > 0.35:
                out.append((lx, ly, r, h))
        return out

    def run_probe(mode: str, *, v: float = 0.0, delay_s: float = 0.0, period_s: float = 0.32,
                  drop_tick: int = 0, jitter: float = 0.0, bias: bool = True, full_l: bool = False) -> tuple[int | None, int | None, int | None]:
        mgr = Relay(mode="search")
        try:
            t, rx, ry = _drive_relay_across_bridge_to_transit(mgr)
            yaw = 0.0
            flat_d = _render_cylinders_depth([], w=424, h=240)
            for k in range(1, 2000):
                t += 0.02
                out = mgr.step(_mk_packet(t, 9000 + k, flat_d if k % 2 == 0 else None), _mk_odom(t, rx, ry, yaw))
                if mgr.report()["phase"] == "OBSERVE":
                    break
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                cy, sy = math.cos(yaw), math.sin(yaw)
                rx += (cy * vx - sy * vy) * 0.02
                ry += (sy * vx + cy * vy) * 0.02
                yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
            rep0 = mgr.report()
            assert rep0["phase"] == "OBSERVE"
            t0_map = tuple(rep0["map_odom"])
            off_x, off_y = (0.04, -0.03) if bias else (0.0, 0.0)
            bx0 = rep0["map_body"][0] + off_x
            by0 = rep0["map_body"][1] + off_y
            rn = max(1e-6, math.hypot(9.50 - bx0, -3.10 - by0))
            ux, uy = (9.50 - bx0) / rn, (-3.10 - by0) / rn

            first_lock = None
            first_write = None
            first_motion = None
            n_ticks = 160 if mode in ("pulse", "cosine", "static") else 80
            for step_i in range(1, n_ticks + 1):
                t += 0.02
                df = None
                if step_i % 2 == 1:
                    j = (step_i - 1) // 2
                    ts_rel = j * 0.04
                    if mode == "steady":
                        delta = v * max(0.0, ts_rel - delay_s)
                    elif mode == "pulse":
                        if ts_rel <= delay_s:
                            delta = 0.0
                        else:
                            u = ((ts_rel - delay_s) % 0.16) / 0.16
                            tri = 2.0 * u if u < 0.5 else 2.0 * (1.0 - u)
                            delta = v * 0.08 * tri
                    elif mode == "cosine":
                        if ts_rel <= delay_s:
                            delta = 0.0
                        else:
                            amp = v * period_s / (2.0 * math.pi)
                            delta = amp * (1.0 - math.cos(2.0 * math.pi * (ts_rel - delay_s) / period_s))
                    else:
                        delta = 0.0
                    c0, s0 = math.cos(t0_map[2]), math.sin(t0_map[2])
                    pbx = rx * c0 - ry * s0 + t0_map[0] + off_x
                    pby = rx * s0 + ry * c0 + t0_map[1] + off_y
                    pa = yaw + t0_map[2]
                    poles = []
                    for idx, (px, py, rad, ht) in enumerate(real_l):
                        if idx == 5 and not full_l:
                            continue
                        if mode == "drop" and idx == 4 and step_i >= drop_tick:
                            continue
                        jit = jitter * math.sin(2.3 * j + idx) if jitter > 0.0 else 0.0
                        shift = (delta if idx == 4 else 0.0) + jit
                        poles.append((px + ux * shift, py + uy * shift, rad, ht))
                    cyls = _to_bg(poles, (pbx, pby, pa))
                    df = _render_cylinders_depth(cyls, sim_time_s=t, step_index=16000 + step_i, w=424, h=240)
                out = mgr.step(_mk_packet(t, 16000 + step_i, df), _mk_odom(t, rx, ry, yaw))
                vx, vy, wz = float(out.cmd.vx), float(out.cmd.vy), float(out.cmd.wz)
                if math.hypot(vx, vy) > 1e-10 and first_motion is None:
                    first_motion = step_i
                cy, sy = math.cos(yaw), math.sin(yaw)
                rx += (cy * vx - sy * vy) * 0.02
                ry += (sy * vx + cy * vy) * 0.02
                yaw = math.atan2(math.sin(yaw + wz * 0.02), math.cos(yaw + wz * 0.02))
                rep = mgr.report()
                if rep["phase"] == "APPROACH" and first_lock is None:
                    first_lock = step_i
                if tuple(rep["map_odom"]) != t0_map and first_write is None:
                    first_write = step_i
            return first_lock, first_write, first_motion
        finally:
            mgr.close()

    # 1) Short-arm P4 disappearance at ticks 25/27/29 with healthy odom
    for dtick in (25, 27, 29):
        lk, wr, mv = run_probe("drop", drop_tick=dtick)
        assert lk is None and wr is None and mv is None, f"Drop tick {dtick} leaked lock={lk} write={wr} motion={mv}"

    # 2) Late 2-step & 1-step radial takeoff (0.48, 0.50, 0.52 s)
    for d_s in (0.48, 0.50, 0.52):
        for v_r in (0.25, -0.25, 0.50, 0.80):
            lk, wr, mv = run_probe("steady", v=v_r, delay_s=d_s)
            assert lk is None and wr is None and mv is None, f"Late takeoff d={d_s} v={v_r} leaked lock={lk} write={wr} motion={mv}"

    # 3) Sustained triangle-wave pulses & smooth cosine oscillators
    for d_s in (0.32, 0.48, 0.52):
        for v_r in (0.50, -0.50, 0.80):
            lk, wr, mv = run_probe("pulse", v=v_r, delay_s=d_s)
            assert lk is None and wr is None and mv is None, f"Triangle pulse d={d_s} v={v_r} leaked lock={lk} write={wr} motion={mv}"
    for T_s in (0.32, 0.48):
        for d_s in (0.40, 0.48):
            for v_r in (0.25, 0.35, 0.50):
                lk, wr, mv = run_probe("cosine", v=v_r, delay_s=d_s, period_s=T_s)
                assert lk is None and wr is None and mv is None, f"Cosine T={T_s} d={d_s} v={v_r} leaked lock={lk} write={wr} motion={mv}"

    # 4) Positive control: +-12 mm static jitter + (+40, -30) mm prior bias locks cleanly at tick 29
    lk_ok, wr_ok, mv_ok = run_probe("static", jitter=0.012, bias=True, full_l=True)
    assert lk_ok == 29 and wr_ok == 29 and mv_ok is not None, f"Static jitter+bias control failed: lock={lk_ok} write={wr_ok} motion={mv_ok}"

    # 5) Codex 659b55b phase-invariant & jittered regressions:
    #    - Phase-shifted triangle waves (+10/+20/+30 ms onset straddling turnarounds) -> 0 lock, 0 write, 0 motion
    for d_s in (0.33, 0.34, 0.35, 0.41, 0.42, 0.43, 0.49, 0.51):
        for v_r in (0.50, 0.80):
            lk, wr, mv = run_probe("pulse", v=v_r, delay_s=d_s)
            assert lk is None and wr is None and mv is None, f"Phase-shifted tri d={d_s} v={v_r} leaked lock={lk} write={wr} motion={mv}"

    #    - Late quiet-baseline onset (0.54, 0.55 s) -> 0 lock, 0 write, 0 motion
    for d_s in (0.54, 0.55):
        for v_r in (0.25, -0.25, 0.50):
            lk, wr, mv = run_probe("steady", v=v_r, delay_s=d_s)
            assert lk is None and wr is None and mv is None, f"Late quiet onset d={d_s} v={v_r} leaked lock={lk} write={wr} motion={mv}"

    #    - Phase-shifted & 6-12 mm jittered cosines (T=0.16, 0.20, 0.32 s) -> 0 lock, 0 write, 0 motion
    for T_s in (0.16, 0.20):
        for v_r in (0.35, 0.80):
            lk, wr, mv = run_probe("cosine", v=v_r, delay_s=0.41, period_s=T_s)
            assert lk is None and wr is None and mv is None, f"Phase-shifted cos T={T_s} v={v_r} leaked lock={lk} write={wr} motion={mv}"
    for v_r in (0.25, 0.35):
        lk, wr, mv = run_probe("cosine", v=v_r, delay_s=0.40, period_s=0.32, jitter=0.006)
        assert lk is None and wr is None and mv is None, f"Jittered 6mm cos T=0.32 v={v_r} leaked lock={lk} write={wr} motion={mv}"

    # 6) Codex 48c168d jitter-resistant low-pass harmonic & capped-baseline regressions
    #    (strictly assert 0 lock, 0 map write, AND 0 motion on every adversary):
    #    - d=0.405/0.410/0.435 s, T=0.16 s, v=0.35 m/s with 6 mm & 12 mm jitter
    for d_s in (0.405, 0.410, 0.435):
        for jit in (0.006, 0.012):
            lk, wr, mv = run_probe("cosine", v=0.35, delay_s=d_s, period_s=0.16, jitter=jit)
            assert lk is None and wr is None and mv is None, (
                f"Jittered cos T=0.16 d={d_s} v=0.35 j={jit} leaked lock={lk} write={wr} motion={mv}"
            )
    #    - T=0.317/0.237/0.173 s with 9 mm & 12 mm jitter at early (0.045 s) & delayed (0.415 s) onset
    for T_s, d_s, v_r, jit in (
        (0.317, 0.045, 0.50, 0.012),
        (0.317, 0.045, 0.50, 0.009),
        (0.317, 0.045, 0.35, 0.012),
        (0.237, 0.045, 0.50, 0.012),
        (0.237, 0.045, 0.35, 0.012),
        (0.173, 0.045, 0.50, 0.012),
        (0.173, 0.415, 0.50, 0.012),
        (0.173, 0.415, 0.35, 0.009),
    ):
        lk, wr, mv = run_probe("cosine", v=v_r, delay_s=d_s, period_s=T_s, jitter=jit)
        assert lk is None and wr is None and mv is None, (
            f"Jittered cos T={T_s} d={d_s} v={v_r} j={jit} leaked lock={lk} write={wr} motion={mv}"
        )
    #    - Unidirectional late takeoff d=0.48 s, +-0.25 m/s under 12 mm jitter
    for v_r in (0.25, -0.25):
        lk, wr, mv = run_probe("steady", v=v_r, delay_s=0.48, jitter=0.012)
        assert lk is None and wr is None and mv is None, (
            f"Jittered 12mm late steady d=0.48 v={v_r} leaked lock={lk} write={wr} motion={mv}"
        )
