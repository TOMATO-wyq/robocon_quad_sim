"""Unit tests & vectorization performance benchmarks for the D435i physical depth noise model."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from quad_nav.adapters import (
    CauseCode,
    D435iDebugSink,
    D435iNoiseConfig,
    D435iNoiseModel,
    PerturbationConfig,
    PerturbedSensorAdapter,
    SimSensorAdapter,
    make_sensor_adapter,
)
from quad_nav.types import DepthFrame, ImuSample, JointSample, SensorPacket, VelocityCmd, make_readonly_copy
from quad_sim.vision import CameraConfig, CameraExtrinsics, CameraIntrinsics


def _make_d435i_frame(
    depth_m: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    sim_time_s: float = 0.04,
    step_index: int = 2,
    min_depth_m: float = 0.28,
    max_depth_m: float = 3.50,
) -> DepthFrame:
    h, w = depth_m.shape
    intr = CameraIntrinsics.from_fovy(w, h, 58.0)
    ext = CameraExtrinsics()
    depth_f32 = np.asarray(depth_m, dtype=np.float32)
    if valid_mask is None:
        valid_mask = np.isfinite(depth_f32) & (depth_f32 >= min_depth_m) & (depth_f32 <= max_depth_m)
    return DepthFrame(
        sim_time_s=float(sim_time_s),
        step_index=int(step_index),
        width=w,
        height=h,
        depth_m=make_readonly_copy(depth_f32, np.float32),
        valid_mask=make_readonly_copy(valid_mask, np.bool_),
        K=make_readonly_copy(intr.K, np.float64),
        T_BC=make_readonly_copy(ext.T_body_optical, np.float64),
        min_depth_m=float(min_depth_m),
        max_depth_m=float(max_depth_m),
        rgb=None,
    )


class _DummyBaseAdapter:
    """Lightweight mock SimSensorAdapter for fast deterministic queue/delay/reset testing."""

    def __init__(self, depth_fn=None) -> None:
        self.control_dt = 0.02
        self.policy_hz = 50.0
        self._tick = 0
        self._depth_fn = depth_fn

    def reset(self, spawn_pos=None, spawn_quat_wxyz=None, *, clear_command: bool = True) -> None:
        self._tick = 0

    def step(self, cmd, *, capture_camera_override=None) -> SensorPacket:
        self._tick += 1
        t = self._tick * self.control_dt
        imu = ImuSample(
            sim_time_s=t,
            step_index=self._tick * 4,
            ang_vel_body_rad_s=make_readonly_copy(np.zeros(3), np.float64),
            lin_acc_body_m_s2=make_readonly_copy(np.array([0.0, 0.0, 9.81]), np.float64),
            quat_wxyz=make_readonly_copy(np.array([1.0, 0.0, 0.0, 0.0]), np.float64),
            projected_gravity_body=make_readonly_copy(np.array([0.0, 0.0, -1.0]), np.float64),
        )
        joints = JointSample(
            sim_time_s=t,
            step_index=self._tick * 4,
            joint_names=tuple(f"j{i}" for i in range(12)),
            q=make_readonly_copy(np.zeros(12), np.float64),
            dq=make_readonly_copy(np.zeros(12), np.float64),
        )
        capture = (self._tick % 2 == 0) if capture_camera_override is None else bool(capture_camera_override)
        df = None
        if capture:
            z = self._depth_fn(self._tick) if self._depth_fn else np.full((240, 424), 1.5, dtype=np.float32)
            df = _make_d435i_frame(z, sim_time_s=t, step_index=self._tick * 4)
        return SensorPacket(
            sim_time_s=t,
            control_step=self._tick,
            physics_step=self._tick * 4,
            imu=imu,
            joints=joints,
            depth_frame=df,
        )

    def close(self) -> None:
        pass


@pytest.mark.parametrize("preset", ["d435i_nominal", "d435i_harsh", "white_gaussian_matched", "random_nan_matched"])
@pytest.mark.parametrize("backend", ["opencv", "numpy"])
def test_reproducibility_same_seed_bit_exact(preset: str, backend: str) -> None:
    z = np.full((240, 424), 2.0, dtype=np.float32)
    z[:, 212:] = 1.0
    cfg = D435iNoiseConfig.from_preset(preset, seed=202707, scenario_id=3, trial_id=7, backend=backend)
    m1 = D435iNoiseModel(cfg)
    m2 = D435iNoiseModel(cfg)

    for k in range(1, 12):
        fr = _make_d435i_frame(z, sim_time_s=0.04 * k, step_index=2 * k)
        out1, d1 = m1.apply(fr, return_diagnostics=True)
        out2, d2 = m2.apply(fr, return_diagnostics=True)
        assert np.array_equal(out1.valid_mask, out2.valid_mask)
        assert np.array_equal(out1.depth_m, out2.depth_m, equal_nan=True)
        assert np.array_equal(out1.T_BC, out2.T_BC)
        assert np.array_equal(d1.cause_mask, d2.cause_mask)
        assert np.array_equal(out1.valid_mask, np.isfinite(out1.depth_m))


def test_ideal_passthrough_hash_exact() -> None:
    base1 = _DummyBaseAdapter()
    base2 = _DummyBaseAdapter()
    cfg_ideal = D435iNoiseConfig.from_preset("ideal")
    assert cfg_ideal.is_passthrough
    sink = D435iDebugSink()
    wrapped = PerturbedSensorAdapter(base2, PerturbationConfig(d435i_noise=cfg_ideal), debug_sink=sink)

    for _ in range(10):
        p1 = base1.step(VelocityCmd(0.2, 0.0, 0.0))
        p2 = wrapped.step(VelocityCmd(0.2, 0.0, 0.0))
        assert p1.digest_bytes() == p2.digest_bytes()
    assert sink.latest is not None
    assert sink.latest.diagnostics is not None
    assert sink.latest.diagnostics.loss_occlusion_frac == 0.0


def test_extreme_inputs_safety_and_no_hole_resurrection() -> None:
    cfg = D435iNoiseConfig.from_preset("d435i_harsh", seed=99)
    model = D435iNoiseModel(cfg)

    cases = [
        np.full((240, 424), np.nan, dtype=np.float32),
        np.zeros((240, 424), dtype=np.float32),
        np.full((240, 424), np.inf, dtype=np.float32),
        np.full((240, 424), -np.inf, dtype=np.float32),
    ]
    # Isolated single valid pixel + border pixels
    iso = np.full((240, 424), np.nan, dtype=np.float32)
    iso[120, 212] = 1.2
    iso[0, 0] = 1.0
    iso[0, 423] = 1.0
    iso[239, 0] = 1.0
    iso[239, 423] = 1.0
    cases.append(iso)

    for idx, arr in enumerate(cases, start=1):
        fr = _make_d435i_frame(arr, sim_time_s=0.04 * idx, step_index=idx * 2)
        out, diag = model.apply(fr, return_diagnostics=True)
        assert out.depth_m.shape == (240, 424)
        assert out.valid_mask.shape == (240, 424)
        assert np.array_equal(out.valid_mask, np.isfinite(out.depth_m))
        # Originally invalid pixels MUST NEVER be resurrected!
        assert not np.any(out.valid_mask & (~fr.valid_mask))
        assert diag is not None


def test_unilateral_stereo_occlusion_geometry_and_left_fov() -> None:
    # Left 2.0 m, Right 1.0 m at center col 212: F ≈ 10.824, Δd = F*(1 - 0.5) ≈ 5.412 -> ~5 px shadow on left
    z_lr = np.full((240, 424), 2.0, dtype=np.float32)
    z_lr[:, 212:] = 1.0
    cfg_b_nom = D435iNoiseConfig(preset="custom", enable_b=True, b_occlusion_enabled=True, b_left_fov_enabled=True, b_match_margin_px=0)
    out_lr, d_lr = D435iNoiseModel(cfg_b_nom).apply(_make_d435i_frame(z_lr), return_diagnostics=True)

    # Shadow strictly on cols [207..211] (5 px) on left side of col 212
    row = 120
    occ_cols = np.flatnonzero(d_lr.cause_mask[row] == CauseCode.STEREO_OCCLUSION)
    assert len(occ_cols) == 5
    assert occ_cols.tolist() == [207, 208, 209, 210, 211]
    assert not np.any(out_lr.valid_mask[row, 207:212])
    assert out_lr.valid_mask[row, 212]  # Foreground edge intact

    # With m=1 (harsh), background shadow extends 1 px further left -> 6 px [206..211]
    cfg_b_harsh = D435iNoiseConfig(preset="custom", enable_b=True, b_occlusion_enabled=True, b_left_fov_enabled=True, b_match_margin_px=1)
    _, d_lr_h = D435iNoiseModel(cfg_b_harsh).apply(_make_d435i_frame(z_lr), return_diagnostics=True)
    occ_cols_h = np.flatnonzero(d_lr_h.cause_mask[row] == CauseCode.STEREO_OCCLUSION)
    assert occ_cols_h.tolist() == [206, 207, 208, 209, 210, 211]

    # Reversed: Left 1.0 m, Right 2.0 m -> ZERO internal occlusion!
    z_rl = np.full((240, 424), 1.0, dtype=np.float32)
    z_rl[:, 212:] = 2.0
    _, d_rl = D435iNoiseModel(cfg_b_nom).apply(_make_d435i_frame(z_rl), return_diagnostics=True)
    assert int(np.sum(d_rl.cause_mask == CauseCode.STEREO_OCCLUSION)) == 0

    # Horizontal step (top 2.0 m, bottom 1.0 m) -> ZERO vertical occlusion!
    z_tb = np.full((240, 424), 2.0, dtype=np.float32)
    z_tb[120:, :] = 1.0
    _, d_tb = D435iNoiseModel(cfg_b_nom).apply(_make_d435i_frame(z_tb), return_diagnostics=True)
    assert int(np.sum(d_tb.cause_mask == CauseCode.STEREO_OCCLUSION)) == 0

    # 1.0 m flat wall -> Left FOV invalid band ≈ 11 px (u < F/1.0 ≈ 10.824 -> cols 0..10)
    z_wall = np.full((240, 424), 1.0, dtype=np.float32)
    _, d_wall = D435iNoiseModel(cfg_b_nom).apply(_make_d435i_frame(z_wall), return_diagnostics=True)
    fov_cols = np.flatnonzero(d_wall.cause_mask[120] == CauseCode.LEFT_FOV_INVALID)
    assert len(fov_cols) == 11
    assert fov_cols.tolist() == list(range(11))

    # Narrow foreground (2-px wide pole at 1.0 m in front of 2.0 m wall) -> right-eye overlap caps shadow to 2 px
    z_narrow = np.full((240, 424), 2.0, dtype=np.float32)
    z_narrow[:, 212:214] = 1.0
    _, d_nar = D435iNoiseModel(cfg_b_nom).apply(_make_d435i_frame(z_narrow), return_diagnostics=True)
    nar_occ = np.flatnonzero(d_nar.cause_mask[120] == CauseCode.STEREO_OCCLUSION)
    assert len(nar_occ) <= 2

    # NaN band must NOT act as zero depth to trigger occlusion
    z_nan_band = np.full((240, 424), 1.5, dtype=np.float32)
    z_nan_band[:, 180:200] = np.nan
    _, d_nb = D435iNoiseModel(cfg_b_nom).apply(_make_d435i_frame(z_nan_band), return_diagnostics=True)
    assert int(np.sum(d_nb.cause_mask == CauseCode.STEREO_OCCLUSION)) == 0


def test_continuous_grazing_slope_no_false_jump_artifacts() -> None:
    # Synthesize a continuous sloped floor viewed at 20 deg pitch down (z smoothly varies 0.7..3.2 m)
    h, w = 240, 424
    v = np.arange(h, dtype=np.float32)[:, None]
    z_slope = np.broadcast_to(0.75 + 2.40 * ((h - 1 - v) / float(h - 1)), (h, w)).copy()
    cfg = D435iNoiseConfig.from_preset("d435i_harsh", enable_a=False, enable_c=False, enable_e=False)
    _, diag = D435iNoiseModel(cfg).apply(_make_d435i_frame(z_slope), return_diagnostics=True)
    # Continuous slope must trigger ZERO internal occlusion and ZERO flying pixels
    assert diag.loss_occlusion_frac == 0.0
    assert diag.flying_candidates == 0


def test_depth_noise_z_squared_scaling_and_ar_correlation() -> None:
    # Test pure A correlated field (no quantization) across 1 m, 2 m, 3 m fronto-parallel planes
    cfg = D435iNoiseConfig(
        preset="custom",
        seed=1234,
        enable_a=True,
        a_quant_sine_enabled=False,
        a_corr_field_enabled=True,
        sigma_fine_px=0.038,
        sigma_coarse_px=0.026,
        sigma_global_px=0.0,
        grid_fine_px=4.0,
        grid_coarse_px=24.0,
        tau_fine_s=0.10,
        tau_coarse_s=0.50,
        grazing_k=0.0,
    )
    stds = {}
    for z_val in (1.0, 2.0, 3.0):
        model = D435iNoiseModel(cfg)
        z_plane = np.full((240, 424), z_val, dtype=np.float32)
        errs = []
        for k in range(1, 41):
            out, _ = model.apply(_make_d435i_frame(z_plane, sim_time_s=0.40 * k, step_index=k))
            errs.append(out.depth_m[40:200, 60:364] - z_val)
        stds[z_val] = float(np.std(np.concatenate([e.ravel() for e in errs])))

    # Expected ratio σ(2m)/σ(1m) ≈ 4.0, σ(3m)/σ(1m) ≈ 9.0
    assert 3.4 < stds[2.0] / stds[1.0] < 4.6
    assert 7.5 < stds[3.0] / stds[1.0] < 10.5

    # Verify variance uniformity (no grid-center variance collapse) & temporal correlation at 25 Hz (dt=0.04s)
    cfg_t = D435iNoiseConfig(
        preset="custom",
        seed=5678,
        enable_a=True,
        a_quant_sine_enabled=False,
        a_corr_field_enabled=True,
        sigma_fine_px=0.0,
        sigma_coarse_px=0.050,
        sigma_global_px=0.0,
        grid_coarse_px=24.0,
        tau_coarse_s=0.50,
        grazing_k=0.0,
    )
    model_t = D435iNoiseModel(cfg_t)
    z2 = np.full((240, 424), 2.0, dtype=np.float32)
    frames_err = []
    for k in range(1, 80):
        out, _ = model_t.apply(_make_d435i_frame(z2, sim_time_s=0.04 * k, step_index=k))
        frames_err.append(out.depth_m - 2.0)
    stack = np.stack(frames_err, axis=0)  # [T, H, W]
    # Spatial variance uniformity (no grid-center variance collapse) across all nodes vs cell centers
    std_nodes = float(np.std(stack[:, 24:216:24, 24:384:24]))
    std_centers = float(np.std(stack[:, 36:216:24, 36:384:24]))
    assert 0.80 < (std_centers / max(1e-6, std_nodes)) < 1.25
    # Lag-1 autocorrelation at dt=0.04s, tau=0.50s -> exp(-0.08) ≈ 0.923
    c_lag1 = float(np.corrcoef(stack[:-1].ravel(), stack[1:].ravel())[0, 1])
    assert 0.80 < c_lag1 < 0.98


def test_connected_holes_vs_random_nan_and_flying_pixels_no_resurrection() -> None:
    z = np.full((240, 424), 2.2, dtype=np.float32)
    z[:, 212:] = 1.1

    cfg_c = D435iNoiseConfig.from_preset("d435i_harsh", enable_a=False, enable_b=False, enable_d=False, enable_e=False)
    out_c, d_c = D435iNoiseModel(cfg_c).apply(_make_d435i_frame(z), return_diagnostics=True)
    holes_c = (d_c.cause_mask == CauseCode.CONNECTED_HOLE).astype(np.uint8)
    n_labels_c, _, stats_c, _ = cv2.connectedComponentsWithStats(holes_c, connectivity=8)
    max_area_c = int(stats_c[1:, cv2.CC_STAT_AREA].max()) if n_labels_c > 1 else 0

    cfg_r = D435iNoiseConfig.from_preset("random_nan_matched", random_nan_prob=max(0.02, d_c.loss_connected_hole_frac))
    out_r, _ = D435iNoiseModel(cfg_r).apply(_make_d435i_frame(z), return_diagnostics=True)
    holes_r = (~out_r.valid_mask).astype(np.uint8)
    n_labels_r, _, stats_r, _ = cv2.connectedComponentsWithStats(holes_r, connectivity=8)
    max_area_r = int(stats_r[1:, cv2.CC_STAT_AREA].max()) if n_labels_r > 1 else 0
    # Connected AR hole field produces substantially larger connected holes than independent random NaN
    assert max_area_c > max_area_r * 3

    # Full harsh (B + C + D): flying pixels MUST NOT resurrect B or C holes
    cfg_bcd = D435iNoiseConfig.from_preset("d435i_harsh", enable_a=False, enable_e=False)
    out_bcd, d_bcd = D435iNoiseModel(cfg_bcd).apply(_make_d435i_frame(z), return_diagnostics=True)
    assert d_bcd.flying_hits > 0
    occ_or_hole = (d_bcd.cause_mask == CauseCode.STEREO_OCCLUSION) | (d_bcd.cause_mask == CauseCode.CONNECTED_HOLE)
    assert not np.any(out_bcd.valid_mask & occ_or_hole)


def test_extrinsics_scale_and_delay_queue_timing() -> None:
    # Verify E pitch/roll perturbation keeps translation untouched & scale shifts depth
    cfg_e = D435iNoiseConfig(
        preset="custom",
        enable_e=True,
        fixed_pitch_err_deg=1.5,
        fixed_roll_err_deg=-1.2,
        fixed_scale_bias=0.02,
        delivery_delay_s=0.080,
    )
    fr = _make_d435i_frame(np.full((240, 424), 2.0, dtype=np.float32), sim_time_s=0.04)
    out, diag = D435iNoiseModel(cfg_e).apply(fr, return_diagnostics=True)
    assert np.allclose(out.T_BC[:3, 3], fr.T_BC[:3, 3])
    assert not np.allclose(out.T_BC[:3, :3], fr.T_BC[:3, :3])
    assert math.isclose(float(np.nanmean(out.depth_m)), 2.04, rel_tol=1e-4)
    assert math.isclose(diag.pitch_err_deg, 1.5, abs_tol=1e-6)
    assert math.isclose(diag.roll_err_deg, -1.2, abs_tol=1e-6)

    # Verify delivery delay queue at 0 / 20 / 80 / 120 ms and reset clears stale frames
    for delay_ms in (0, 20, 80, 120):
        base = _DummyBaseAdapter()
        cfg = D435iNoiseConfig(preset="custom", enable_e=True, delivery_delay_s=delay_ms / 1000.0)
        adapter = PerturbedSensorAdapter(base, PerturbationConfig(d435i_noise=cfg))
        first_delivery = None
        last_cap = -1.0
        for _ in range(15):
            pkt = adapter.step(VelocityCmd())
            if pkt.depth_frame is not None:
                if first_delivery is None:
                    first_delivery = (pkt.sim_time_s, pkt.depth_frame.sim_time_s)
                assert pkt.depth_frame.sim_time_s > last_cap
                last_cap = pkt.depth_frame.sim_time_s
                assert pkt.sim_time_s - pkt.depth_frame.sim_time_s >= delay_ms / 1000.0 - 1e-6
        assert first_delivery is not None
        # First capture is at tick 2 -> t_capture = 0.04 s; first delivery is at 0.04 + delay_s
        assert math.isclose(first_delivery[1], 0.04, abs_tol=1e-6)
        assert math.isclose(first_delivery[0], 0.04 + delay_ms / 1000.0, abs_tol=1e-6)

        # Reset must clear any queued frames from the previous episode
        adapter.reset()
        pkt1 = adapter.step(VelocityCmd())
        assert pkt1.depth_frame is None  # tick 1 has no capture and no stale frame from before reset!


def test_legacy_and_d435i_mutual_exclusion() -> None:
    cfg_harsh = D435iNoiseConfig.from_preset("d435i_harsh")
    with pytest.raises(ValueError):
        PerturbationConfig(hole_block_count=2, d435i_noise=cfg_harsh)
    with pytest.raises(ValueError):
        PerturbationConfig(vision_delay_s=0.04, d435i_noise=cfg_harsh)


@pytest.mark.parametrize("backend", ["opencv", "numpy"])
def test_vectorized_performance_1000_frames(backend: str) -> None:
    cv2.setNumThreads(1)
    # Build a rich multi-edge synthetic scene (poles + step + grazing floor)
    h, w = 240, 424
    v = np.arange(h, dtype=np.float32)[:, None]
    z = np.broadcast_to(0.8 + 2.4 * ((h - 1 - v) / float(h - 1)), (h, w)).copy()
    # Add 6 vertical poles (100mm diameter ~8 px wide) and a bridge slab
    for col in (80, 130, 180, 230, 280, 330):
        z[60:170, col : col + 8] = 1.6
    z[130:220, 150:270] = 1.15

    cfg = D435iNoiseConfig.from_preset("d435i_harsh", seed=202707, backend=backend)
    model = D435iNoiseModel(cfg)
    base_fr = _make_d435i_frame(z, sim_time_s=0.0)

    # Warmup 100 frames
    for k in range(1, 101):
        fr = DepthFrame(
            sim_time_s=0.04 * k,
            step_index=k * 2,
            width=w,
            height=h,
            depth_m=base_fr.depth_m,
            valid_mask=base_fr.valid_mask,
            K=base_fr.K,
            T_BC=base_fr.T_BC,
            min_depth_m=base_fr.min_depth_m,
            max_depth_m=base_fr.max_depth_m,
        )
        model.apply(fr, return_diagnostics=False)

    times_ms = np.empty(1000, dtype=np.float64)
    for idx in range(1000):
        k = 101 + idx
        fr = DepthFrame(
            sim_time_s=0.04 * k,
            step_index=k * 2,
            width=w,
            height=h,
            depth_m=base_fr.depth_m,
            valid_mask=base_fr.valid_mask,
            K=base_fr.K,
            T_BC=base_fr.T_BC,
            min_depth_m=base_fr.min_depth_m,
            max_depth_m=base_fr.max_depth_m,
        )
        t0 = time.perf_counter()
        model.apply(fr, return_diagnostics=False)
        times_ms[idx] = (time.perf_counter() - t0) * 1e3

    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    p99 = float(np.percentile(times_ms, 99))
    worst = float(np.max(times_ms))
    print(f"\n[PERF backend={backend}] P50={p50:.3f}ms P95={p95:.3f}ms P99={p99:.3f}ms max={worst:.3f}ms")
    # Budget target: OpenCV backend P50 <= 2.0 ms, P95 <= 3.0 ms; pure NumPy <= 3.5 ms
    if backend == "opencv":
        assert p50 <= 2.0, f"OpenCV backend too slow: P50={p50:.3f} ms"
        assert p95 <= 3.0, f"OpenCV backend too slow: P95={p95:.3f} ms"
    else:
        assert p50 <= 3.5, f"NumPy backend too slow: P50={p50:.3f} ms"


def test_d435i_noise_fixed_seed_bit_exact_regression() -> None:
    """Blocker #7 regression: verify fixed-seed bit-exact output SHA-256 invariance across nominal & harsh (opencv & numpy)."""
    import hashlib

    cv2.setNumThreads(1)
    h, w = 240, 424
    v = np.arange(h, dtype=np.float32)[:, None]
    z = np.broadcast_to(0.8 + 2.4 * ((h - 1 - v) / float(h - 1)), (h, w)).copy()
    for col in (80, 130, 180, 230, 280, 330):
        z[60:170, col : col + 8] = 1.6
    z[130:220, 150:270] = 1.15
    base_fr = _make_d435i_frame(z, sim_time_s=0.0)

    expected = {
        ("d435i_nominal", "opencv"): ("7150a1b7f81d490b", "d45dc0239bd171ce", "b488a7951edd1be8", "8d2c549d892e9945"),
        ("d435i_nominal", "numpy"):  ("18734df3adeb1d68", "d97cce443b48d547", "fd4619af055b4b1f", "8d2c549d892e9945"),
        ("d435i_harsh",   "opencv"): ("b88f7b83326e7a7e", "3183a5f43547420b", "e7b22e2496e66b6d", "6810e9241d765dbe"),
        ("d435i_harsh",   "numpy"):  ("ae04a7514d0e52fd", "e7309743d63a2f42", "1a2906c006425c78", "6810e9241d765dbe"),
    }
    for (preset, backend), exp in expected.items():
        cfg = D435iNoiseConfig.from_preset(preset, seed=202707, backend=backend)
        m = D435iNoiseModel(cfg)
        hd, hv, hc, ht = hashlib.sha256(), hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        for k in range(1, 21):
            fr = DepthFrame(
                0.04 * k, k * 2, w, h,
                base_fr.depth_m, base_fr.valid_mask, base_fr.K, base_fr.T_BC,
                base_fr.min_depth_m, base_fr.max_depth_m,
            )
            out, diag = m.apply(fr, return_diagnostics=True)
            assert diag is not None
            hd.update(out.depth_m.tobytes())
            hv.update(out.valid_mask.tobytes())
            hc.update(diag.cause_mask.tobytes())
            ht.update(out.T_BC.tobytes())
        got = (hd.hexdigest()[:16], hv.hexdigest()[:16], hc.hexdigest()[:16], ht.hexdigest()[:16])
        assert got == exp, f"Bit-exact mismatch for {preset}/{backend}: got {got}, expected {exp}"
