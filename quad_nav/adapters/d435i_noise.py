"""
真实非线性 Intel RealSense D435i 物理深度退化模型（纯白名单外置模块）。

严格遵循架构约束：
- 仅操作白名单 DepthFrame（depth_m, valid_mask, K, T_BC, min/max_depth_m, sim_time_s, step_index）；
- 绝不修改 SensorPacket 字段结构，绝不接触仿真真值或修改任何感知/控制算法；
- 诊断成因掩码（cause_mask）与统计指标仅通过可选旁路 D435iDiagnostics / D435iDebugSink 输出；
- 支持五类物理退化模块（A/B/C/D/E）独立开关、精确 SeedSequence 复现与纯 NumPy / OpenCV 双后端。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import IntEnum
import math
from statistics import NormalDist
import time
from typing import Literal

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from ..types import DepthFrame, make_readonly_copy


# 光学相机系 (+X 右, +Y 下, +Z 前) -> 水平机身安装系 (+X 前, +Y 左, +Z 上)
_R_MOUNT_FROM_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# 1024-entry LUT for sin(2 * pi * frac(d))
_SIN_LUT_SIZE = 1024
_SIN_LUT = np.sin(
    (2.0 * math.pi / _SIN_LUT_SIZE) * np.arange(_SIN_LUT_SIZE, dtype=np.float32)
).astype(np.float32)


class CauseCode(IntEnum):
    """每像素离散退化原因码（仅用于旁路可视化与诊断，严禁送入感知检测器）。"""

    VALID_CLEAN = 0            # 有效且未命中飞点
    ORIG_INVALID = 1           # 输入原始无效 / 超量程
    LEFT_FOV_INVALID = 2       # B: 左目参考左界 u - d < 0 无效带
    STEREO_OCCLUSION = 3       # B: 左目单向双目遮挡阴影（含可选匹配外扩）
    CONNECTED_HOLE = 4         # C: 时空粘连低纹理/反光/弱投影连通空洞
    FLYING_PIXEL = 5           # D: 边缘重尾混合飞点（有效但被边混合污染）
    RANGE_OR_QUANT_INVALID = 6 # A/D/E 量化/尺度越界或对照随机丢点导致的无效


def _euler_zyx_to_rot(roll_rad: float, pitch_down_rad: float, yaw_rad: float) -> np.ndarray:
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_down_rad), math.sin(pitch_down_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _rot_to_euler_zyx(R_bm: np.ndarray) -> tuple[float, float, float]:
    """从 Rz(yaw) @ Ry(pitch_down) @ Rx(roll) 恢复 (roll, pitch_down, yaw)。"""
    sp = max(-1.0, min(1.0, -float(R_bm[2, 0])))
    pitch = math.asin(sp)
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(float(R_bm[2, 1]), float(R_bm[2, 2]))
        yaw = math.atan2(float(R_bm[1, 0]), float(R_bm[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(-float(R_bm[0, 1]), float(R_bm[1, 1]))
    return roll, pitch, yaw


@dataclass(frozen=True)
class D435iNoiseConfig:
    """
    真实非线性 D435i 深度退化配置（所有模块与子项均可独立开关）。

    preset 取值:
    - "ideal": 直通无损（零量化、零延迟、零噪声）
    - "d435i_nominal": 标准实机档
    - "d435i_harsh": 恶劣场馆档
    - "white_gaussian_matched": 线性/逐帧独立同距离匹配方差高斯白噪对照（无洞）
    - "random_nan_matched": 逐像素独立随机 NaN 对照（无相关噪声/无单侧遮挡）
    - "custom": 自定义开关组合
    """

    preset: str = "ideal"
    seed: int = 202707
    scenario_id: int = 0
    trial_id: int = 0
    baseline_m: float = 0.050
    backend: Literal["auto", "opencv", "numpy"] = "auto"

    # 模块总开关
    enable_a: bool = False
    enable_b: bool = False
    enable_c: bool = False
    enable_d: bool = False
    enable_e: bool = False

    # A: 相关视差、掠射角与慢漂（支持 A1/A2/A3 消融子开关）
    a_quant_sine_enabled: bool = True
    a_corr_field_enabled: bool = True
    a_temporal_corr_enabled: bool = True
    disparity_step_px: float = 1.0 / 32.0
    depth_unit_m: float = 0.001
    sine_bias_amp_px: float = 0.015
    sigma_fine_px: float = 0.038
    sigma_coarse_px: float = 0.026
    sigma_global_px: float = 0.008
    grid_fine_px: float = 4.0
    grid_coarse_px: float = 24.0
    tau_fine_s: float = 0.10
    tau_coarse_s: float = 0.50
    tau_global_s: float = 2.0
    grazing_k: float = 0.35
    grazing_max: float = 1.8

    # B: 左目单向双目遮挡
    b_occlusion_enabled: bool = True
    b_left_fov_enabled: bool = True
    b_match_margin_px: int = 0

    # C: 时空粘连连通块空洞
    grid_hole_px: float = 16.0
    tau_hole_s: float = 0.40
    hole_thresh_T: float = 2.58
    hole_weak_beta: float = 0.65
    # 可选弱信号图像椭圆代理: (cx_norm, cy_norm, rx_norm, ry_norm, M_val)
    weak_signal_ellipse: tuple[float, float, float, float, float] | None = None

    # D: 边缘重尾混合飞点
    flying_band_px: int = 1
    flying_hit_prob: float = 0.10
    flying_tail_prob: float = 0.06
    grid_flying_px: float = 3.0
    tau_flying_s: float = 0.10
    flying_tail_scale_px: float = 0.08

    # E: 系统偏差与交付时间
    # 当 fixed_*_deg 为 None 时从 [min, max] 独立随机正负号抽样；若指定实数则固定为该值（用于单因素消融）
    fixed_pitch_err_deg: float | None = 0.0
    fixed_roll_err_deg: float | None = 0.0
    fixed_scale_bias: float | None = 0.0
    pitch_err_range_deg: tuple[float, float] = (0.0, 0.0)
    roll_err_range_deg: tuple[float, float] = (0.0, 0.0)
    scale_bias_range: tuple[float, float] = (0.0, 0.0)
    vib_pitch_amp_deg: float = 0.0
    vib_roll_amp_deg: float = 0.0
    vib_pitch_hz: float = 17.0
    vib_roll_hz: float = 23.0
    delivery_delay_s: float = 0.0
    extrinsic_mode: Literal["fast", "high_fidelity"] = "fast"

    # 科学对照组参数（与 A/B/C/D 互斥使用）
    white_gaussian_sigma_px: float = 0.0
    white_gaussian_grazing: bool = False
    random_nan_prob: float = 0.0

    @property
    def is_passthrough(self) -> bool:
        return (
            self.preset == "ideal"
            and not (self.enable_a or self.enable_b or self.enable_c or self.enable_d or self.enable_e)
            and self.white_gaussian_sigma_px <= 0.0
            and self.random_nan_prob <= 0.0
            and self.delivery_delay_s <= 0.0
        )

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        seed: int = 202707,
        scenario_id: int = 0,
        trial_id: int = 0,
        backend: Literal["auto", "opencv", "numpy"] = "auto",
        **overrides,
    ) -> "D435iNoiseConfig":
        key = str(preset).strip().lower()
        common = dict(seed=int(seed), scenario_id=int(scenario_id), trial_id=int(trial_id), backend=backend)
        if key == "ideal":
            base = cls(preset="ideal", **common)
        elif key == "d435i_nominal":
            base = cls(
                preset="d435i_nominal",
                enable_a=True,
                enable_b=True,
                enable_c=True,
                enable_d=True,
                enable_e=True,
                disparity_step_px=1.0 / 32.0,
                depth_unit_m=0.001,
                sine_bias_amp_px=0.015,
                sigma_fine_px=0.038,
                sigma_coarse_px=0.026,
                sigma_global_px=0.008,
                grid_fine_px=4.0,
                grid_coarse_px=24.0,
                tau_fine_s=0.10,
                tau_coarse_s=0.50,
                tau_global_s=2.0,
                grazing_k=0.35,
                grazing_max=1.8,
                b_occlusion_enabled=True,
                b_left_fov_enabled=True,
                b_match_margin_px=0,
                grid_hole_px=16.0,
                tau_hole_s=0.40,
                hole_thresh_T=2.58,
                hole_weak_beta=0.65,
                flying_band_px=1,
                flying_hit_prob=0.10,
                flying_tail_prob=0.06,
                grid_flying_px=3.0,
                tau_flying_s=0.10,
                flying_tail_scale_px=0.08,
                fixed_pitch_err_deg=0.0,
                fixed_roll_err_deg=0.0,
                fixed_scale_bias=0.0,
                pitch_err_range_deg=(0.0, 0.0),
                roll_err_range_deg=(0.0, 0.0),
                scale_bias_range=(0.0, 0.0),
                vib_pitch_amp_deg=0.0,
                vib_roll_amp_deg=0.0,
                delivery_delay_s=0.020,
                **common,
            )
        elif key == "d435i_harsh":
            base = cls(
                preset="d435i_harsh",
                enable_a=True,
                enable_b=True,
                enable_c=True,
                enable_d=True,
                enable_e=True,
                disparity_step_px=1.0 / 32.0,
                depth_unit_m=0.001,
                sine_bias_amp_px=0.040,
                sigma_fine_px=0.065,
                sigma_coarse_px=0.055,
                sigma_global_px=0.020,
                grid_fine_px=4.0,
                grid_coarse_px=32.0,
                tau_fine_s=0.18,
                tau_coarse_s=0.90,
                tau_global_s=3.0,
                grazing_k=0.60,
                grazing_max=2.5,
                b_occlusion_enabled=True,
                b_left_fov_enabled=True,
                b_match_margin_px=1,
                grid_hole_px=28.0,
                tau_hole_s=0.90,
                hole_thresh_T=1.96,
                hole_weak_beta=0.95,
                flying_band_px=2,
                flying_hit_prob=0.24,
                flying_tail_prob=0.14,
                grid_flying_px=4.0,
                tau_flying_s=0.18,
                flying_tail_scale_px=0.18,
                fixed_pitch_err_deg=None,
                fixed_roll_err_deg=None,
                fixed_scale_bias=None,
                pitch_err_range_deg=(1.0, 1.5),
                roll_err_range_deg=(1.0, 1.5),
                scale_bias_range=(0.01, 0.02),
                vib_pitch_amp_deg=0.20,
                vib_roll_amp_deg=0.12,
                vib_pitch_hz=17.0,
                vib_roll_hz=23.0,
                delivery_delay_s=0.080,
                **common,
            )
        elif key == "white_gaussian_matched":
            sigma_harsh = math.sqrt(0.065 ** 2 + 0.055 ** 2 + 0.020 ** 2)
            base = cls(
                preset="white_gaussian_matched",
                white_gaussian_sigma_px=sigma_harsh,
                white_gaussian_grazing=True,
                grazing_k=0.60,
                grazing_max=2.5,
                **common,
            )
        elif key == "white_gaussian_nominal":
            sigma_nom = math.sqrt(0.038 ** 2 + 0.026 ** 2 + 0.008 ** 2)
            base = cls(
                preset="white_gaussian_nominal",
                white_gaussian_sigma_px=sigma_nom,
                white_gaussian_grazing=True,
                grazing_k=0.35,
                grazing_max=1.8,
                **common,
            )
        elif key == "random_nan_matched":
            base = cls(
                preset="random_nan_matched",
                random_nan_prob=0.10,
                **common,
            )
        else:
            raise ValueError(
                f"未知 D435i 噪声预设: {preset!r}，可选: ideal, d435i_nominal, d435i_harsh, "
                "white_gaussian_matched, white_gaussian_nominal, random_nan_matched"
            )
        if overrides:
            base = replace(base, **overrides)
        return base


@dataclass(frozen=True)
class D435iDiagnostics:
    """单帧旁路诊断数据（严格隔离于 SensorPacket 之外）。"""

    episode_id: int
    exposure_index: int
    sim_time_s: float
    step_index: int
    cause_mask: np.ndarray            # uint8 [H, W], CauseCode values, read-only
    valid_count_in: int
    valid_count_out: int
    valid_ratio_in: float
    valid_ratio_out: float
    loss_left_fov_frac: float         # relative to valid_count_in
    loss_occlusion_frac: float        # relative to valid_count_in
    loss_connected_hole_frac: float   # relative to valid_count_in
    loss_range_invalid_frac: float    # relative to valid_count_in
    flying_candidates: int
    flying_hits: int
    flying_hit_rate: float
    flying_oob_rate: float
    pitch_err_deg: float
    roll_err_deg: float
    scale_bias: float
    apply_ms: float


@dataclass(frozen=True)
class D435iDebugRecord:
    """旁路调试记录：按 (episode_id, step_index, t_capture) 对齐干净帧、退化帧与原因图。"""

    episode_id: int
    step_index: int
    t_capture_s: float
    clean_frame: DepthFrame
    noisy_frame: DepthFrame
    diagnostics: D435iDiagnostics | None


class D435iDebugSink:
    """限长异步旁听缓存（默认保留最近 8 帧），供 Web 工作台与对照视频渲染消费。"""

    def __init__(self, maxlen: int = 8) -> None:
        self._buf: deque[D435iDebugRecord] = deque(maxlen=max(1, int(maxlen)))
        self.overwritten_deliveries: int = 0
        self.dropped_transport_frames: int = 0

    def cache(
        self,
        clean_frame: DepthFrame,
        noisy_frame: DepthFrame,
        diagnostics: D435iDiagnostics | None,
        *,
        episode_id: int = 0,
    ) -> None:
        self._buf.append(
            D435iDebugRecord(
                episode_id=int(episode_id),
                step_index=int(clean_frame.step_index),
                t_capture_s=float(clean_frame.sim_time_s),
                clean_frame=clean_frame,
                noisy_frame=noisy_frame,
                diagnostics=diagnostics,
            )
        )

    @property
    def latest(self) -> D435iDebugRecord | None:
        return self._buf[-1] if self._buf else None

    def history(self) -> list[D435iDebugRecord]:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()
        self.overwritten_deliveries = 0
        self.dropped_transport_frames = 0


class _NormalizedARField:
    """
    低分辨率带边 AR(1) 高斯场，支持方差归一化的双线性全图展开与稀疏点采样。

    - 全图展开保证每个像素边际分布均为 N(0, 1)，无格心方差塌陷；
    - OpenCV 后端使用 SIMD 分离核 `cv2.resize(INTER_LINEAR)` 配合其精确半像素采样位置预计算方差归一权重；
    - 纯 NumPy 后端使用两次 1D 可分离双线性插值（归一化权重已融合进 1D 权重）。
    """

    def __init__(
        self,
        height: int,
        width: int,
        spacing_px: float,
        tau_s: float,
        rng: np.random.Generator,
        use_opencv: bool,
        temporal_corr: bool = True,
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.spacing = max(1.0, float(spacing_px))
        self.tau_s = float(tau_s)
        self.temporal_corr = bool(temporal_corr)
        self.rng = rng
        self.use_opencv = bool(use_opencv and cv2 is not None)

        if self.use_opencv:
            self.gw = max(2, int(round(self.width / self.spacing)))
            self.gh = max(2, int(round(self.height / self.spacing)))
        else:
            self.gw = int((self.width - 1) // self.spacing) + 3
            self.gh = int((self.height - 1) // self.spacing) + 3
        self.grid = np.zeros((self.gh, self.gw), dtype=np.float32)
        self._initialized = False

        if self.use_opencv:
            # 按 cv2.resize(INTER_LINEAR) 的精确半像素采样位置预计算归一化因子
            sx = (np.arange(self.width, dtype=np.float32) + 0.5) * (self.gw / float(self.width)) - 0.5
            sy = (np.arange(self.height, dtype=np.float32) + 0.5) * (self.gh / float(self.height)) - 0.5
            sx_c = np.clip(sx, 0.0, float(self.gw - 1))
            sy_c = np.clip(sy, 0.0, float(self.gh - 1))
            self._ix0 = np.floor(sx_c).astype(np.int32)
            self._ix1 = np.minimum(self._ix0 + 1, self.gw - 1)
            ax = np.where(self._ix0 == self._ix1, np.float32(0.0), sx_c - self._ix0).astype(np.float32)
            nx = np.sqrt((1.0 - ax) ** 2 + ax ** 2).astype(np.float32)
            self._wx0 = ((1.0 - ax) / nx).astype(np.float32)
            self._wx1 = (ax / nx).astype(np.float32)

            self._iy0 = np.floor(sy_c).astype(np.int32)
            self._iy1 = np.minimum(self._iy0 + 1, self.gh - 1)
            ay = np.where(self._iy0 == self._iy1, np.float32(0.0), sy_c - self._iy0).astype(np.float32)
            ny = np.sqrt((1.0 - ay) ** 2 + ay ** 2).astype(np.float32)
            self._wy0 = ((1.0 - ay) / ny).astype(np.float32)
            self._wy1 = (ay / ny).astype(np.float32)

            self._cv_inv_norm = np.ascontiguousarray(
                (1.0 / ny)[:, None] * (1.0 / nx)[None, :], dtype=np.float32
            )
            self._out_buf = np.empty((self.height, self.width), dtype=np.float32)
            self._tmp_row = None
        else:
            u_f = np.arange(self.width, dtype=np.float32) / np.float32(self.spacing)
            v_f = np.arange(self.height, dtype=np.float32) / np.float32(self.spacing)
            self._ix0 = np.floor(u_f).astype(np.int32)
            self._ix1 = self._ix0 + 1
            ax = u_f - self._ix0
            nx = np.sqrt((1.0 - ax) ** 2 + ax ** 2).astype(np.float32)
            self._wx0 = ((1.0 - ax) / nx).astype(np.float32)
            self._wx1 = (ax / nx).astype(np.float32)

            self._iy0 = np.floor(v_f).astype(np.int32)
            self._iy1 = self._iy0 + 1
            ay = v_f - self._iy0
            ny = np.sqrt((1.0 - ay) ** 2 + ay ** 2).astype(np.float32)
            self._wy0 = ((1.0 - ay) / ny).astype(np.float32)
            self._wy1 = (ay / ny).astype(np.float32)

            self._tmp_row = np.empty((self.gh, self.width), dtype=np.float32)
            self._out_buf = np.empty((self.height, self.width), dtype=np.float32)
            self._cv_inv_norm = None

    def step(self, dt_s: float | None) -> None:
        eps = self.rng.standard_normal((self.gh, self.gw), dtype=np.float32)
        if not self._initialized or not self.temporal_corr or self.tau_s <= 0.0 or dt_s is None:
            self.grid[:] = eps
            self._initialized = True
            return
        dt = max(0.0, float(dt_s))
        rho = math.exp(-dt / self.tau_s)
        scale = math.sqrt(max(0.0, 1.0 - rho * rho))
        self.grid *= np.float32(rho)
        self.grid += np.float32(scale) * eps

    def expand_full(self) -> np.ndarray:
        """返回 (H, W) float32 方差归一化双线性展开视图（复用缓冲，勿直接对外暴露）。"""
        if self.use_opencv:
            cv2.resize(
                self.grid,
                (self.width, self.height),
                dst=self._out_buf,
                interpolation=cv2.INTER_LINEAR,
            )
            np.multiply(self._out_buf, self._cv_inv_norm, out=self._out_buf)
            return self._out_buf

        np.multiply(self.grid[:, self._ix0], self._wx0[None, :], out=self._tmp_row)
        self._tmp_row += self.grid[:, self._ix1] * self._wx1[None, :]
        np.multiply(self._tmp_row[self._iy0, :], self._wy0[:, None], out=self._out_buf)
        self._out_buf += self._tmp_row[self._iy1, :] * self._wy1[:, None]
        return self._out_buf

    def sample_sparse(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """仅在稀疏像素坐标 (rows, cols) 上采样方差归一化双线性值，避免全图展开。"""
        if rows.size == 0:
            return np.empty(0, dtype=np.float32)
        iy0 = self._iy0[rows]
        iy1 = self._iy1[rows]
        ix0 = self._ix0[cols]
        ix1 = self._ix1[cols]
        wy0 = self._wy0[rows]
        wy1 = self._wy1[rows]
        wx0 = self._wx0[cols]
        wx1 = self._wx1[cols]
        g = self.grid
        v0 = g[iy0, ix0] * wx0 + g[iy0, ix1] * wx1
        v1 = g[iy1, ix0] * wx0 + g[iy1, ix1] * wx1
        return (v0 * wy0 + v1 * wy1).astype(np.float32, copy=False)


class D435iNoiseModel:
    """
    每相机独立、有状态的真实非线性 D435i 物理深度退化引擎。

    按固定次序作用于每次新曝光：
    E 几何 -> 干净 V/d/掠射角/跳变边 -> B 单向遮挡 & 左界 -> C 连通块空洞
    -> D 边缘重尾混合飞点 -> A 相关视差/正弦/量化 + E 尺度/1mm量化 -> 掩码合并。
    """

    def __init__(self, cfg: D435iNoiseConfig) -> None:
        self.cfg = cfg
        self._use_opencv = (cfg.backend == "opencv") or (cfg.backend == "auto" and cv2 is not None)
        if cfg.backend == "opencv" and cv2 is None:
            raise RuntimeError("配置要求 backend='opencv'，但当前环境未安装 cv2")

        self._episode_id: int = 0
        self._exposure_idx: int = 0
        self._last_capture_s: float | None = None
        self._shape_key: tuple[int, int, float, float, float, float] | None = None

        self.sampled_pitch_err_deg: float = 0.0
        self.sampled_roll_err_deg: float = 0.0
        self.sampled_scale_bias: float = 0.0
        self._vib_phi_p: float = 0.0
        self._vib_phi_r: float = 0.0

        self._rng_fine: np.random.Generator | None = None
        self._rng_coarse: np.random.Generator | None = None
        self._rng_global: np.random.Generator | None = None
        self._rng_hole: np.random.Generator | None = None
        self._rng_fly_field: np.random.Generator | None = None
        self._rng_ctrl: np.random.Generator | None = None

        self._field_fine: _NormalizedARField | None = None
        self._field_coarse: _NormalizedARField | None = None
        self._field_hole: _NormalizedARField | None = None
        self._field_fly: _NormalizedARField | None = None
        self._global_b: float = 0.0
        self._global_b_init: bool = False

        # 预计算飞行点距边阈值 Φ⁻¹(1 - p * 0.5^j)
        nd = NormalDist()
        r_max = max(1, int(cfg.flying_band_px))
        self._fly_thresh = np.array(
            [
                nd.inv_cdf(max(1e-7, min(1.0 - 1e-7, 1.0 - float(cfg.flying_hit_prob) * (0.5 ** j))))
                for j in range(r_max)
            ],
            dtype=np.float32,
        )

        self.reset(episode_id=0)

    def _make_rng(self, component_id: int) -> np.random.Generator:
        ss = np.random.SeedSequence(
            [int(self.cfg.seed), int(self.cfg.scenario_id), int(self.cfg.trial_id), int(component_id)]
        )
        return np.random.default_rng(ss)

    def reset(self, *, episode_id: int | None = None) -> None:
        if episode_id is not None:
            self._episode_id = int(episode_id)
        else:
            self._episode_id += 1
        self._exposure_idx = 0
        self._last_capture_s = None
        self._shape_key = None

        self._rng_fine = self._make_rng(1)
        self._rng_coarse = self._make_rng(2)
        self._rng_global = self._make_rng(3)
        self._rng_hole = self._make_rng(4)
        self._rng_fly_field = self._make_rng(5)
        self._rng_fly_hit = self._make_rng(6)
        rng_e = self._make_rng(7)
        self._rng_ctrl = self._make_rng(8)

        self._field_fine = None
        self._field_coarse = None
        self._field_hole = None
        self._field_fly = None
        self._global_b = 0.0
        self._global_b_init = False

        if self.cfg.enable_e:
            self.sampled_pitch_err_deg = self._sample_signed_param(
                rng_e, self.cfg.fixed_pitch_err_deg, self.cfg.pitch_err_range_deg
            )
            self.sampled_roll_err_deg = self._sample_signed_param(
                rng_e, self.cfg.fixed_roll_err_deg, self.cfg.roll_err_range_deg
            )
            self.sampled_scale_bias = self._sample_signed_param(
                rng_e, self.cfg.fixed_scale_bias, self.cfg.scale_bias_range
            )
            self._vib_phi_p = float(rng_e.uniform(0.0, 2.0 * math.pi))
            self._vib_phi_r = float(rng_e.uniform(0.0, 2.0 * math.pi))
        else:
            self.sampled_pitch_err_deg = 0.0
            self.sampled_roll_err_deg = 0.0
            self.sampled_scale_bias = 0.0
            self._vib_phi_p = 0.0
            self._vib_phi_r = 0.0

    @staticmethod
    def _sample_signed_param(
        rng: np.random.Generator,
        fixed_val: float | None,
        mag_range: tuple[float, float],
    ) -> float:
        if fixed_val is not None:
            return float(fixed_val)
        lo, hi = float(mag_range[0]), float(mag_range[1])
        if hi <= 0.0:
            return 0.0
        sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
        mag = lo if hi <= lo else float(rng.uniform(lo, hi))
        return sign * mag

    def _init_geometry_cache(self, h: int, w: int, K: np.ndarray) -> None:
        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])
        self._H = h
        self._W = w
        self._fx = np.float32(fx)
        self._fy = np.float32(fy)
        self._cx = np.float32(cx)
        self._cy = np.float32(cy)
        self._F = np.float32(fx * float(self.cfg.baseline_m))
        self._shape_key = (h, w, round(fx, 4), round(fy, 4), round(cx, 4), round(cy, 4))

        self._u_row = np.arange(w, dtype=np.float32)[None, :]
        self._v_col = np.arange(h, dtype=np.float32)[:, None]

        # 粗网格 (每 4 px 零拷贝切片): 中心在 0, 4, 8, ...；+2 邻点在 2, 6, 10, ...
        self._gW = (w + 3) // 4
        self._gH = (h + 3) // 4
        uc = (np.arange(self._gW, dtype=np.float32) * 4.0)[None, :]
        vc = (np.arange(self._gH, dtype=np.float32) * 4.0)[:, None]
        self._du_cx = (uc - self._cx).astype(np.float32)
        self._dv_cy = (vc - self._cy).astype(np.float32)
        r0x = self._du_cx / self._fx
        r0y = self._dv_cy / self._fy
        self._r0_norm = np.sqrt(r0x * r0x + r0y * r0y + 1.0).astype(np.float32)

        # 粗网格 -> 全图双线性放大缓存
        if not self._use_opencv:
            u_g = np.clip(np.arange(w, dtype=np.float32) * 0.25, 0.0, float(self._gW - 1))
            v_g = np.clip(np.arange(h, dtype=np.float32) * 0.25, 0.0, float(self._gH - 1))
            self._mu_ix0 = np.minimum(np.floor(u_g).astype(np.int32), self._gW - 1)
            self._mu_ix1 = np.minimum(self._mu_ix0 + 1, self._gW - 1)
            self._mu_ax = (u_g - self._mu_ix0).astype(np.float32)
            self._mu_iy0 = np.minimum(np.floor(v_g).astype(np.int32), self._gH - 1)
            self._mu_iy1 = np.minimum(self._mu_iy0 + 1, self._gH - 1)
            self._mu_ay = (v_g - self._mu_iy0).astype(np.float32)
            self._mu_tmp = np.empty((self._gH, w), dtype=np.float32)

        # C 可选弱信号椭圆掩码 M_map
        if self.cfg.weak_signal_ellipse is not None:
            ecx, ecy, erx, ery, m_val = self.cfg.weak_signal_ellipse
            u_n = (self._u_row / float(w) - float(ecx)) / max(1e-6, float(erx))
            v_n = (self._v_col / float(h) - float(ecy)) / max(1e-6, float(ery))
            self._M_map = np.where((u_n * u_n + v_n * v_n) <= 1.0, np.float32(m_val), np.float32(0.0)).astype(np.float32)
        else:
            self._M_map = None

        # 可复用工作区缓冲（零每帧大分配）
        self._z_safe = np.zeros((h, w), dtype=np.float32)
        self._d_clean = np.zeros((h, w), dtype=np.float32)
        self._d_work = np.zeros((h, w), dtype=np.float32)
        self._z_out = np.empty((h, w), dtype=np.float32)
        self._mu_full = np.empty((h, w), dtype=np.float32)
        self._g_full = np.empty((h, w), dtype=np.float32)
        self._tmp_full = np.empty((h, w), dtype=np.float32)
        self._b_occ = np.zeros((h, w), dtype=np.bool_)
        self._cause = np.zeros((h, w), dtype=np.uint8)
        self._dd_h_buf = np.empty((h, max(1, w - 1)), dtype=np.float32)
        self._ad_h_buf = np.empty((h, max(1, w - 1)), dtype=np.float32)
        self._dd_v_buf = np.empty((max(1, h - 1), w), dtype=np.float32)
        self._ad_v_buf = np.empty((max(1, h - 1), w), dtype=np.float32)

        # 重建 AR 场（与分辨率绑定）
        if self.cfg.enable_a and self.cfg.a_corr_field_enabled:
            self._field_fine = _NormalizedARField(
                h, w, self.cfg.grid_fine_px, self.cfg.tau_fine_s, self._rng_fine,
                self._use_opencv, temporal_corr=self.cfg.a_temporal_corr_enabled,
            )
            self._field_coarse = _NormalizedARField(
                h, w, self.cfg.grid_coarse_px, self.cfg.tau_coarse_s, self._rng_coarse,
                self._use_opencv, temporal_corr=self.cfg.a_temporal_corr_enabled,
            )
        if self.cfg.enable_c:
            self._field_hole = _NormalizedARField(
                h, w, self.cfg.grid_hole_px, self.cfg.tau_hole_s, self._rng_hole,
                self._use_opencv, temporal_corr=True,
            )
        if self.cfg.enable_d:
            self._field_fly = _NormalizedARField(
                h, w, self.cfg.grid_flying_px, self.cfg.tau_flying_s, self._rng_fly_field,
                self._use_opencv, temporal_corr=True,
            )

    def _upsample_coarse(self, arr_coarse: np.ndarray, out: np.ndarray) -> np.ndarray:
        if self._use_opencv:
            cv2.resize(
                arr_coarse,
                (self._W, self._H),
                dst=out,
                interpolation=cv2.INTER_LINEAR,
            )
            return out
        ax = self._mu_ax[None, :]
        np.multiply(arr_coarse[:, self._mu_ix0], 1.0 - ax, out=self._mu_tmp)
        self._mu_tmp += arr_coarse[:, self._mu_ix1] * ax
        ay = self._mu_ay[:, None]
        np.multiply(self._mu_tmp[self._mu_iy0, :], 1.0 - ay, out=out)
        out += self._mu_tmp[self._mu_iy1, :] * ay
        return out

    def _compute_grazing_mu_coarse(self, z_safe: np.ndarray, d: np.ndarray, V: np.ndarray) -> np.ndarray:
        """在 4 px 零拷贝切片粗网格上用相距 2 px 邻点计算视线余弦 μ ∈ [0, 1]。"""
        gH, gW = self._gH, self._gW
        vc = V[::4, ::4]
        dc = d[::4, ::4]
        zc = z_safe[::4, ::4]

        # 水平 +2 px 邻点切片 (cols 2, 6, 10, ...)
        v_p2x = V[::4, 2::4]
        d_p2x = d[::4, 2::4]
        z_p2x = z_safe[::4, 2::4]
        n_rx = v_p2x.shape[1]

        ok_r = np.zeros((gH, gW), dtype=np.bool_)
        ok_l = np.zeros((gH, gW), dtype=np.bool_)
        dr = np.zeros((gH, gW), dtype=np.float32)
        dl = np.zeros((gH, gW), dtype=np.float32)

        if n_rx > 0:
            dc_r = dc[:, :n_rx]
            zc_r = zc[:, :n_rx]
            jr = (np.abs(z_p2x - zc_r) > np.maximum(np.float32(0.08), np.float32(0.04) * np.minimum(z_p2x, zc_r))) & (
                np.abs(d_p2x - dc_r) > np.float32(0.60)
            )
            ok_r[:, :n_rx] = vc[:, :n_rx] & v_p2x & (~jr)
            dr[:, :n_rx] = d_p2x

            # 左侧 -2 px 邻点是上一格的 +2 px 邻点 (index 1..gW-1 对应 v_p2x[:, :gW-1])
            n_lx = min(gW - 1, n_rx)
            if n_lx > 0:
                dc_l = dc[:, 1 : 1 + n_lx]
                zc_l = zc[:, 1 : 1 + n_lx]
                zl_s = z_p2x[:, :n_lx]
                dl_s = d_p2x[:, :n_lx]
                jl = (np.abs(zc_l - zl_s) > np.maximum(np.float32(0.08), np.float32(0.04) * np.minimum(zc_l, zl_s))) & (
                    np.abs(dc_l - dl_s) > np.float32(0.60)
                )
                ok_l[:, 1 : 1 + n_lx] = vc[:, 1 : 1 + n_lx] & v_p2x[:, :n_lx] & (~jl)
                dl[:, 1 : 1 + n_lx] = dl_s

        du = np.where(
            ok_l & ok_r,
            (dr - dl) * np.float32(0.25),
            np.where(ok_r, (dr - dc) * np.float32(0.5), np.where(ok_l, (dc - dl) * np.float32(0.5), np.float32(0.0))),
        )
        has_du = ok_l | ok_r

        # 垂直 +2 px 邻点切片 (rows 2, 6, 10, ...)
        v_p2y = V[2::4, ::4]
        d_p2y = d[2::4, ::4]
        z_p2y = z_safe[2::4, ::4]
        n_by = v_p2y.shape[0]

        ok_b = np.zeros((gH, gW), dtype=np.bool_)
        ok_t = np.zeros((gH, gW), dtype=np.bool_)
        db = np.zeros((gH, gW), dtype=np.float32)
        dt_v = np.zeros((gH, gW), dtype=np.float32)

        if n_by > 0:
            dc_b = dc[:n_by, :]
            zc_b = zc[:n_by, :]
            jb = (np.abs(z_p2y - zc_b) > np.maximum(np.float32(0.08), np.float32(0.04) * np.minimum(z_p2y, zc_b))) & (
                np.abs(d_p2y - dc_b) > np.float32(0.60)
            )
            ok_b[:n_by, :] = vc[:n_by, :] & v_p2y & (~jb)
            db[:n_by, :] = d_p2y

            n_ty = min(gH - 1, n_by)
            if n_ty > 0:
                dc_t = dc[1 : 1 + n_ty, :]
                zc_t = zc[1 : 1 + n_ty, :]
                zt_s = z_p2y[:n_ty, :]
                dt_s = d_p2y[:n_ty, :]
                jt = (np.abs(zc_t - zt_s) > np.maximum(np.float32(0.08), np.float32(0.04) * np.minimum(zc_t, zt_s))) & (
                    np.abs(dc_t - dt_s) > np.float32(0.60)
                )
                ok_t[1 : 1 + n_ty, :] = vc[1 : 1 + n_ty, :] & v_p2y[:n_ty, :] & (~jt)
                dt_v[1 : 1 + n_ty, :] = dt_s

        dv = np.where(
            ok_t & ok_b,
            (db - dt_v) * np.float32(0.25),
            np.where(ok_b, (db - dc) * np.float32(0.5), np.where(ok_t, (dc - dt_v) * np.float32(0.5), np.float32(0.0))),
        )
        has_dv = ok_t | ok_b

        nx = self._fx * du
        ny = self._fy * dv
        nz = dc - self._du_cx * du - self._dv_cy * dv
        denom = np.sqrt(nx * nx + ny * ny + nz * nz) * self._r0_norm
        solved = has_du & has_dv & (denom > np.float32(1e-6))
        mu_raw = np.abs(dc) / np.maximum(denom, np.float32(1e-6))
        np.minimum(mu_raw, np.float32(1.0), out=mu_raw)
        return np.where(solved, mu_raw, np.float32(0.50)).astype(np.float32, copy=False)

    def _detect_jumps_sparse(
        self,
        z_safe: np.ndarray,
        d: np.ndarray,
        V: np.ndarray,
        axis: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        沿 axis (1=水平, 0=垂直) 稀疏提取 B/D 共享跳变边，返回 (rows, cols, dd_vals)。
        仅对满足 both_valid & |Δd| > 0.30 px 的稀疏候选评估外侧差与米制跳变，比全图评估快 ~6x。
        """
        if axis == 1:
            if self._W < 2:
                e = np.empty(0, dtype=np.int32)
                return e, e, np.empty(0, dtype=np.float32)
            dd = self._dd_h_buf
            ad = self._ad_h_buf
            np.subtract(d[:, 1:], d[:, :-1], out=dd)
            np.abs(dd, out=ad)
            both = V[:, :-1] & V[:, 1:]
            cand = both & (ad > np.float32(0.30))
            if self._use_opencv:
                pts = cv2.findNonZero(cand.view(np.uint8))
                if pts is None:
                    e = np.empty(0, dtype=np.int32)
                    return e, e, np.empty(0, dtype=np.float32)
                pts2 = pts.reshape(-1, 2)
                c = pts2[:, 0]
                r = pts2[:, 1]
            else:
                r, c = np.nonzero(cand)
                if r.size == 0:
                    return r.astype(np.int32), c.astype(np.int32), np.empty(0, dtype=np.float32)

            z0 = z_safe[r, c]
            z1 = z_safe[r, c + 1]
            dz = np.abs(z1 - z0)
            z_near = np.minimum(z0, z1)
            ok = dz > np.maximum(np.float32(0.04), np.float32(0.02) * z_near)

            # 外侧相邻差判据（绝不把无效像素填零参与差分）
            wm1 = self._W - 1
            has_p = (c > 0)
            cp = np.maximum(c - 1, 0)
            has_p &= both[r, cp]
            has_n = (c + 1 < wm1)
            cn = np.minimum(c + 1, wm1 - 1)
            has_n &= both[r, cn]

            ad_p = np.where(has_p, ad[r, cp], np.float32(np.inf))
            ad_n = np.where(has_n, ad[r, cn], np.float32(np.inf))
            min_outer = np.where(has_p | has_n, np.minimum(ad_p, ad_n), np.float32(0.0))
            ad_c = ad[r, c]
            ok &= ad_c > (np.float32(3.0) * min_outer + np.float32(0.10))
            return r[ok].astype(np.int32, copy=False), c[ok].astype(np.int32, copy=False), dd[r[ok], c[ok]]

        if self._H < 2:
            e = np.empty(0, dtype=np.int32)
            return e, e, np.empty(0, dtype=np.float32)
        dd = self._dd_v_buf
        ad = self._ad_v_buf
        np.subtract(d[1:, :], d[:-1, :], out=dd)
        np.abs(dd, out=ad)
        both = V[:-1, :] & V[1:, :]
        cand = both & (ad > np.float32(0.30))
        if self._use_opencv:
            pts = cv2.findNonZero(cand.view(np.uint8))
            if pts is None:
                e = np.empty(0, dtype=np.int32)
                return e, e, np.empty(0, dtype=np.float32)
            pts2 = pts.reshape(-1, 2)
            c = pts2[:, 0]
            r = pts2[:, 1]
        else:
            r, c = np.nonzero(cand)
            if r.size == 0:
                return r.astype(np.int32), c.astype(np.int32), np.empty(0, dtype=np.float32)

        z0 = z_safe[r, c]
        z1 = z_safe[r + 1, c]
        dz = np.abs(z1 - z0)
        z_near = np.minimum(z0, z1)
        ok = dz > np.maximum(np.float32(0.04), np.float32(0.02) * z_near)

        hm1 = self._H - 1
        has_p = (r > 0)
        rp = np.maximum(r - 1, 0)
        has_p &= both[rp, c]
        has_n = (r + 1 < hm1)
        rn = np.minimum(r + 1, hm1 - 1)
        has_n &= both[rn, c]

        ad_p = np.where(has_p, ad[rp, c], np.float32(np.inf))
        ad_n = np.where(has_n, ad[rn, c], np.float32(np.inf))
        min_outer = np.where(has_p | has_n, np.minimum(ad_p, ad_n), np.float32(0.0))
        ad_c = ad[r, c]
        ok &= ad_c > (np.float32(3.0) * min_outer + np.float32(0.10))
        return r[ok].astype(np.int32, copy=False), c[ok].astype(np.int32, copy=False), dd[r[ok], c[ok]]

    def _compute_stereo_occlusion(
        self,
        d: np.ndarray,
        V: np.ndarray,
        rh: np.ndarray,
        ch: np.ndarray,
        dd_h_vals: np.ndarray,
        lo: float,
    ) -> np.ndarray:
        """
        B: 左目单向双目遮挡（uR = uL - d）。
        仅左远右近（dd_h > 0）在左侧远背景拉出 round(Δd) 阴影带，含窄前景右目重叠复核与可选背景外扩 m。
        """
        b_occ = self._b_occ
        b_occ.fill(False)
        if rh.size == 0:
            return b_occ
        pos = dd_h_vals > np.float32(0.0)
        if not np.any(pos):
            return b_occ
        r_all = rh[pos]
        c_all = ch[pos]
        dd_all = dd_h_vals[pos]
        n_edges = r_all.size

        w = self._W
        extra_m = max(0, int(self.cfg.b_match_margin_px))
        max_shift_cap = int(math.ceil(float(self._F) / max(float(lo), 1e-3))) + extra_m
        chunk_size = 2048

        for start in range(0, n_edges, chunk_size):
            end = min(start + chunk_size, n_edges)
            r = r_all[start:end]
            c = c_all[start:end]
            i = c + 1  # 近物体首列
            widths = np.rint(dd_all[start:end]).astype(np.int32)
            max_w = min(max_shift_cap, int(widths.max()))
            if max_w <= 0:
                continue

            d_near = d[r, i]
            j = np.arange(1, max_w + 1, dtype=np.int32)[None, :]
            col = i[:, None] - j
            in_b = (j <= widths[:, None]) & (col >= 0)
            col_safe = np.maximum(col, 0)
            rr = r[:, None]

            d_bg = d[rr, col_safe]
            ok = in_b & V[rr, col_safe] & (d_bg < (d_near[:, None] - np.float32(0.30)))

            # 窄前景右目重叠复核: k = round((i - j) - d[i - j] + d[i])
            k = np.rint(col_safe.astype(np.float32) - d_bg + d_near[:, None]).astype(np.int32)
            k_in = (k >= i[:, None]) & (k < w)
            k_safe = np.clip(k, 0, w - 1)
            ok &= k_in & V[rr, k_safe] & (np.abs(d[rr, k_safe] - d_near[:, None]) <= np.float32(0.30))

            if np.any(ok):
                ok_r, ok_j = np.nonzero(ok)
                b_occ[r[ok_r], col_safe[ok_r, ok_j]] = True

                if extra_m > 0:
                    has_any = np.any(ok, axis=1)
                    if np.any(has_any):
                        r_ext = r[has_any]
                        i_ext = i[has_any]
                        d_near_ext = d_near[has_any]
                        ok_sub = ok[has_any]
                        j_max = max_w - np.argmax(ok_sub[:, ::-1], axis=1)
                        c_anchor = i_ext - j_max
                        d_anchor = d[r_ext, c_anchor]
                        for step_m in range(1, extra_m + 1):
                            c_new = c_anchor - step_m
                            valid_m = c_new >= 0
                            c_new_s = np.maximum(c_new, 0)
                            valid_m &= (
                                V[r_ext, c_new_s]
                                & (d[r_ext, c_new_s] < (d_near_ext - np.float32(0.30)))
                                & (np.abs(d[r_ext, c_new_s] - d_anchor) <= np.float32(0.30))
                            )
                            if np.any(valid_m):
                                b_occ[r_ext[valid_m], c_new_s[valid_m]] = True
        return b_occ

    def _apply_flying_pixels(
        self,
        d_clean: np.ndarray,
        d_work: np.ndarray,
        V_bc: np.ndarray,
        rh: np.ndarray,
        ch: np.ndarray,
        dd_h_vals: np.ndarray,
        rv: np.ndarray,
        cv: np.ndarray,
        dd_v_vals: np.ndarray,
    ) -> tuple[int, int, np.ndarray, np.ndarray]:
        """
        D: 边缘重尾混合飞点（仅在 B/C 后仍有效的跳变边两侧候选上稀疏采样）。
        返回 (n_candidates, n_hits, hit_rows, hit_cols)。
        """
        r_band = max(1, int(self.cfg.flying_band_px))
        h, w = self._H, self._W

        flat_list: list[np.ndarray] = []
        ad_list: list[np.ndarray] = []
        j_list: list[np.ndarray] = []
        d_other_list: list[np.ndarray] = []
        order_list: list[np.ndarray] = []

        if rh.size > 0:
            d_left = d_clean[rh, ch]
            d_right = d_clean[rh, ch + 1]
            ad_h = np.abs(dd_h_vals)
            base_ord_h = (rh * w + ch) * 2
            for j in range(r_band):
                c_l = ch - j
                ok_l = c_l >= 0
                c_ls = np.maximum(c_l, 0)
                ok_l &= V_bc[rh, c_ls] & (np.abs(d_clean[rh, c_ls] - d_left) <= np.float32(0.30))
                if np.any(ok_l):
                    flat_list.append(rh[ok_l] * w + c_ls[ok_l])
                    ad_list.append(ad_h[ok_l])
                    j_list.append(np.full(int(ok_l.sum()), j, dtype=np.int32))
                    d_other_list.append(d_right[ok_l])
                    order_list.append(base_ord_h[ok_l])

                c_r = ch + 1 + j
                ok_r = c_r < w
                c_rs = np.minimum(c_r, w - 1)
                ok_r &= V_bc[rh, c_rs] & (np.abs(d_clean[rh, c_rs] - d_right) <= np.float32(0.30))
                if np.any(ok_r):
                    flat_list.append(rh[ok_r] * w + c_rs[ok_r])
                    ad_list.append(ad_h[ok_r])
                    j_list.append(np.full(int(ok_r.sum()), j, dtype=np.int32))
                    d_other_list.append(d_left[ok_r])
                    order_list.append(base_ord_h[ok_r])

        if rv.size > 0:
            d_top = d_clean[rv, cv]
            d_bot = d_clean[rv + 1, cv]
            ad_v = np.abs(dd_v_vals)
            base_ord_v = (rv * w + cv) * 2 + 1
            for j in range(r_band):
                r_t = rv - j
                ok_t = r_t >= 0
                r_ts = np.maximum(r_t, 0)
                ok_t &= V_bc[r_ts, cv] & (np.abs(d_clean[r_ts, cv] - d_top) <= np.float32(0.30))
                if np.any(ok_t):
                    flat_list.append(r_ts[ok_t] * w + cv[ok_t])
                    ad_list.append(ad_v[ok_t])
                    j_list.append(np.full(int(ok_t.sum()), j, dtype=np.int32))
                    d_other_list.append(d_bot[ok_t])
                    order_list.append(base_ord_v[ok_t])

                r_b = rv + 1 + j
                ok_b = r_b < h
                r_bs = np.minimum(r_b, h - 1)
                ok_b &= V_bc[r_bs, cv] & (np.abs(d_clean[r_bs, cv] - d_bot) <= np.float32(0.30))
                if np.any(ok_b):
                    flat_list.append(r_bs[ok_b] * w + cv[ok_b])
                    ad_list.append(ad_v[ok_b])
                    j_list.append(np.full(int(ok_b.sum()), j, dtype=np.int32))
                    d_other_list.append(d_top[ok_b])
                    order_list.append(base_ord_v[ok_b])

        if not flat_list:
            return 0, 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        flat_all = np.concatenate(flat_list)
        ad_all = np.concatenate(ad_list)
        j_all = np.concatenate(j_list)
        d_other_all = np.concatenate(d_other_list)
        ord_all = np.concatenate(order_list)

        # 单一 uint64 复合键排序，等价于 (flat_all asc, ad_all desc, ord_all asc)，比 lexsort 快 ~4x
        # flat_all < 2^19 (支持高达 512k px), inv_ad_q in [0, 2^22-1], ord_all < 2^21
        ad_q = np.clip((ad_all * np.float32(1024.0)).astype(np.uint64), 0, (1 << 22) - 1)
        inv_ad_q = np.uint64((1 << 22) - 1) - ad_q
        key = (flat_all.astype(np.uint64) << np.uint64(43)) | (inv_ad_q << np.uint64(21)) | (ord_all.astype(np.uint64) & np.uint64((1 << 21) - 1))
        perm = np.argsort(key)
        flat_s = flat_all[perm]
        keep = np.empty(flat_s.size, dtype=np.bool_)
        keep[0] = True
        keep[1:] = flat_s[1:] != flat_s[:-1]
        sel = perm[keep]

        u_flat = flat_all[sel]
        u_ad = ad_all[sel]
        u_j = j_all[sel]
        u_other = d_other_all[sel]
        n_cand = int(u_flat.size)

        cand_r = (u_flat // w).astype(np.int32)
        cand_c = (u_flat % w).astype(np.int32)

        if self._use_opencv:
            e_full = self._field_fly.expand_full()
            e_vals = e_full[cand_r, cand_c]
        else:
            e_vals = self._field_fly.sample_sparse(cand_r, cand_c)
        hit_mask = e_vals > self._fly_thresh[u_j]
        n_hits = int(hit_mask.sum())
        if n_hits == 0:
            return n_cand, 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        hit_r = cand_r[hit_mask]
        hit_c = cand_c[hit_mask]
        d_self_h = d_clean[hit_r, hit_c]
        d_other_h = u_other[hit_mask]
        ad_h_sel = u_ad[hit_mask]

        rng_hit = self._rng_fly_hit
        u_mix = rng_hit.random(n_hits, dtype=np.float32)
        lam = np.float32(0.10) + np.float32(0.80) * (u_mix * u_mix)
        d_mix = (np.float32(1.0) - lam) * d_self_h + lam * d_other_h

        eta = float(self.cfg.flying_tail_prob)
        if eta > 0.0 and self.cfg.flying_tail_scale_px > 0.0:
            tail_sel = rng_hit.random(n_hits, dtype=np.float32) < np.float32(eta)
            n_tail = int(tail_sel.sum())
            if n_tail > 0:
                t3 = rng_hit.standard_t(3.0, size=n_tail).astype(np.float32)
                half_ad = np.float32(0.5) * ad_h_sel[tail_sel]
                d_mix[tail_sel] += np.maximum(
                    -half_ad, np.minimum(half_ad, np.float32(self.cfg.flying_tail_scale_px) * t3)
                )

        d_work[hit_r, hit_c] = d_mix
        return n_cand, n_hits, hit_r, hit_c

    def _compute_perturbed_t_bc(self, T_bc_nom: np.ndarray, t_capture_s: float) -> tuple[np.ndarray, float, float]:
        """E: 计算当前曝光时刻的俯仰/横滚角扰动与对应 T_BC（不动光心）。"""
        dp_deg = float(self.sampled_pitch_err_deg)
        dr_deg = float(self.sampled_roll_err_deg)
        if self.cfg.vib_pitch_amp_deg > 0.0:
            dp_deg += float(self.cfg.vib_pitch_amp_deg) * math.sin(
                2.0 * math.pi * float(self.cfg.vib_pitch_hz) * t_capture_s + self._vib_phi_p
            )
        if self.cfg.vib_roll_amp_deg > 0.0:
            dr_deg += float(self.cfg.vib_roll_amp_deg) * math.sin(
                2.0 * math.pi * float(self.cfg.vib_roll_hz) * t_capture_s + self._vib_phi_r
            )

        if abs(dp_deg) < 1e-12 and abs(dr_deg) < 1e-12:
            return T_bc_nom, dp_deg, dr_deg
        if self.cfg.extrinsic_mode != "fast":
            return T_bc_nom, dp_deg, dr_deg

        R_bm = T_bc_nom[:3, :3] @ _R_MOUNT_FROM_OPTICAL.T
        roll0, pitch0, yaw0 = _rot_to_euler_zyx(R_bm)
        R_bm_new = _euler_zyx_to_rot(
            roll0 + math.radians(dr_deg),
            pitch0 + math.radians(dp_deg),
            yaw0,
        )
        T_new = np.array(T_bc_nom, dtype=np.float64, copy=True)
        T_new[:3, :3] = R_bm_new @ _R_MOUNT_FROM_OPTICAL
        T_new.flags.writeable = False
        return T_new, dp_deg, dr_deg

    def apply(
        self,
        frame: DepthFrame,
        *,
        return_diagnostics: bool = False,
    ) -> tuple[DepthFrame, D435iDiagnostics | None]:
        """对单次新曝光 DepthFrame 施加物理退化，返回只读新帧与可选旁路诊断。"""
        if self.cfg.is_passthrough:
            if not return_diagnostics:
                return frame, None
            h, w = frame.depth_m.shape
            V_in = (
                frame.valid_mask
                & np.isfinite(frame.depth_m)
                & (frame.depth_m >= frame.min_depth_m)
                & (frame.depth_m <= frame.max_depth_m)
            )
            cause = np.where(V_in, CauseCode.VALID_CLEAN, CauseCode.ORIG_INVALID).astype(np.uint8)
            cause.flags.writeable = False
            vc = int(V_in.sum())
            diag = D435iDiagnostics(
                episode_id=self._episode_id,
                exposure_index=self._exposure_idx,
                sim_time_s=float(frame.sim_time_s),
                step_index=int(frame.step_index),
                cause_mask=cause,
                valid_count_in=vc,
                valid_count_out=vc,
                valid_ratio_in=vc / float(h * w),
                valid_ratio_out=vc / float(h * w),
                loss_left_fov_frac=0.0,
                loss_occlusion_frac=0.0,
                loss_connected_hole_frac=0.0,
                loss_range_invalid_frac=0.0,
                flying_candidates=0,
                flying_hits=0,
                flying_hit_rate=0.0,
                flying_oob_rate=0.0,
                pitch_err_deg=0.0,
                roll_err_deg=0.0,
                scale_bias=0.0,
                apply_ms=0.0,
            )
            return frame, diag

        t0 = time.perf_counter()
        z_in = np.asarray(frame.depth_m, dtype=np.float32)
        h, w = z_in.shape
        K = np.asarray(frame.K, dtype=np.float64)
        skey = (h, w, round(float(K[0, 0]), 4), round(float(K[1, 1]), 4), round(float(K[0, 2]), 4), round(float(K[1, 2]), 4))
        if self._shape_key != skey:
            self._init_geometry_cache(h, w, K)

        t_cap = float(frame.sim_time_s)
        dt_s = None if self._last_capture_s is None else max(0.0, t_cap - self._last_capture_s)
        self._last_capture_s = t_cap
        lo = np.float32(frame.min_depth_m)
        hi = np.float32(frame.max_depth_m)

        # 1. E 几何外参
        if self.cfg.enable_e:
            T_bc_out, dp_deg, dr_deg = self._compute_perturbed_t_bc(frame.T_BC, t_cap)
            scale_factor = np.float32(1.0 + float(self.sampled_scale_bias))
        else:
            T_bc_out, dp_deg, dr_deg = frame.T_BC, 0.0, 0.0
            scale_factor = np.float32(1.0)

        # 2. 干净有效掩码 V、无 NaN/Inf 的安全副本 z_safe 与 AVX2 向量化视差 d
        V = np.asarray(frame.valid_mask, dtype=np.bool_) & np.isfinite(z_in) & (z_in >= lo) & (z_in <= hi)
        z_safe = self._z_safe
        z_safe.fill(np.float32(1.0))
        np.copyto(z_safe, z_in, where=V)
        d_clean = self._d_clean
        np.divide(self._F, z_safe, out=d_clean)
        np.multiply(d_clean, V, out=d_clean)
        np.multiply(z_safe, V, out=z_safe)

        valid_in_cnt = int(V.sum()) if (return_diagnostics or self.cfg.white_gaussian_sigma_px > 0.0 or self.cfg.random_nan_prob > 0.0) else 0
        cause = self._cause
        if return_diagnostics:
            cause.fill(CauseCode.ORIG_INVALID)
            cause[V] = CauseCode.VALID_CLEAN

        # 快速分支：科学对照组（white_gaussian_matched / random_nan_matched）
        if self.cfg.white_gaussian_sigma_px > 0.0 or self.cfg.random_nan_prob > 0.0:
            z_out = self._z_out
            z_out.fill(np.nan)
            V_out = V.copy()

            if self.cfg.random_nan_prob > 0.0 and valid_in_cnt > 0:
                drop = V & (self._rng_ctrl.random((h, w), dtype=np.float32) < np.float32(self.cfg.random_nan_prob))
                V_out &= ~drop
                if return_diagnostics:
                    cause[drop] = CauseCode.RANGE_OR_QUANT_INVALID

            if self.cfg.white_gaussian_sigma_px > 0.0 and valid_in_cnt > 0:
                if self.cfg.white_gaussian_grazing:
                    mu_c = self._compute_grazing_mu_coarse(z_safe, d_clean, V)
                    g_c = np.minimum(
                        np.float32(self.cfg.grazing_max),
                        np.float32(1.0) + np.float32(self.cfg.grazing_k) * (np.float32(1.0) / np.maximum(mu_c, np.float32(0.15)) - np.float32(1.0)),
                    )
                    g_full = self._upsample_coarse(g_c, self._g_full)
                else:
                    g_full = np.float32(1.0)
                eps = self._rng_ctrl.standard_normal((h, w), dtype=np.float32)
                sigma_z = (z_safe * z_safe / self._F) * g_full * np.float32(self.cfg.white_gaussian_sigma_px)
                z_noisy = z_safe + sigma_z * eps
                V_out &= np.isfinite(z_noisy) & (z_noisy >= lo) & (z_noisy <= hi)
                np.copyto(z_out, z_noisy, where=V_out)
                if return_diagnostics:
                    cause[V & (~V_out)] = CauseCode.RANGE_OR_QUANT_INVALID
            else:
                np.copyto(z_out, z_safe, where=V_out)

            out_frame = replace(
                frame,
                depth_m=make_readonly_copy(z_out, np.float32),
                valid_mask=make_readonly_copy(V_out, np.bool_),
                T_BC=T_bc_out,
            )
            self._exposure_idx += 1
            if not return_diagnostics:
                return out_frame, None
            valid_out_cnt = int(V_out.sum())
            denom_v = float(max(1, valid_in_cnt))
            diag = D435iDiagnostics(
                episode_id=self._episode_id,
                exposure_index=self._exposure_idx - 1,
                sim_time_s=t_cap,
                step_index=int(frame.step_index),
                cause_mask=make_readonly_copy(cause, np.uint8),
                valid_count_in=valid_in_cnt,
                valid_count_out=valid_out_cnt,
                valid_ratio_in=valid_in_cnt / float(h * w),
                valid_ratio_out=valid_out_cnt / float(h * w),
                loss_left_fov_frac=0.0,
                loss_occlusion_frac=0.0,
                loss_connected_hole_frac=0.0,
                loss_range_invalid_frac=max(0, valid_in_cnt - valid_out_cnt) / denom_v,
                flying_candidates=0,
                flying_hits=0,
                flying_hit_rate=0.0,
                flying_oob_rate=0.0,
                pitch_err_deg=dp_deg,
                roll_err_deg=dr_deg,
                scale_bias=float(self.sampled_scale_bias),
                apply_ms=(time.perf_counter() - t0) * 1e3,
            )
            return out_frame, diag

        # 3. 推进所有启用的 AR(1) 场（仅在新曝光推进）
        if self.cfg.enable_a and self.cfg.a_corr_field_enabled:
            self._field_fine.step(dt_s)
            self._field_coarse.step(dt_s)
            eps_b = float(self._rng_global.standard_normal())
            if not self._global_b_init or not self.cfg.a_temporal_corr_enabled or self.cfg.tau_global_s <= 0.0 or dt_s is None:
                self._global_b = eps_b
                self._global_b_init = True
            else:
                rho_b = math.exp(-dt_s / float(self.cfg.tau_global_s))
                self._global_b = rho_b * self._global_b + math.sqrt(max(0.0, 1.0 - rho_b * rho_b)) * eps_b
        if self.cfg.enable_c:
            self._field_hole.step(dt_s)
        if self.cfg.enable_d:
            self._field_fly.step(dt_s)

        # 4. 掠射角 μ（4 px 零拷贝切片粗网格）
        need_mu = (self.cfg.enable_a and self.cfg.a_corr_field_enabled) or self.cfg.enable_c
        mu_coarse = self._compute_grazing_mu_coarse(z_safe, d_clean, V) if need_mu else None

        # 5. B/D 共享稀疏跳变边
        need_jump_h = (self.cfg.enable_b and self.cfg.b_occlusion_enabled) or self.cfg.enable_d
        need_jump_v = self.cfg.enable_d
        rh = ch = dd_h_vals = None
        rv = cv = dd_v_vals = None
        if need_jump_h:
            rh, ch, dd_h_vals = self._detect_jumps_sparse(z_safe, d_clean, V, axis=1)
        if need_jump_v:
            rv, cv, dd_v_vals = self._detect_jumps_sparse(z_safe, d_clean, V, axis=0)

        # 6. B: 左目左界与单向双目遮挡
        V_bc = V.copy()
        cnt_fov = 0
        cnt_occ = 0
        if self.cfg.enable_b:
            if self.cfg.b_left_fov_enabled:
                b_fov = V_bc & (self._u_row < d_clean)
                if return_diagnostics:
                    cnt_fov = int(b_fov.sum())
                    cause[b_fov] = CauseCode.LEFT_FOV_INVALID
                V_bc &= ~b_fov
            if self.cfg.b_occlusion_enabled:
                b_occ = self._compute_stereo_occlusion(d_clean, V, rh, ch, dd_h_vals, float(lo))
                if return_diagnostics:
                    occ_new = V_bc & b_occ
                    cnt_occ = int(occ_new.sum())
                    cause[occ_new] = CauseCode.STEREO_OCCLUSION
                V_bc &= ~b_occ

        # 7. C: 时空粘连连通块空洞
        cnt_hole = 0
        if self.cfg.enable_c:
            mu_full = self._upsample_coarse(mu_coarse, self._mu_full)
            h_full = self._field_hole.expand_full()
            w_field = self._tmp_full
            np.subtract(z_safe, np.float32(1.5), out=w_field)
            w_field *= np.float32(0.5)
            np.maximum(w_field, np.float32(0.0), out=w_field)
            np.minimum(w_field, np.float32(1.0), out=w_field)
            w_field *= np.float32(0.55)
            w_field += np.float32(0.70)
            w_field -= np.float32(0.70) * mu_full
            if self._M_map is not None:
                w_field += self._M_map
            np.maximum(w_field, np.float32(0.0), out=w_field)
            np.minimum(w_field, np.float32(1.0), out=w_field)
            w_field *= np.float32(-self.cfg.hole_weak_beta)
            w_field += np.float32(self.cfg.hole_thresh_T)
            c_hole = V_bc & (h_full > w_field)
            if return_diagnostics:
                cnt_hole = int(c_hole.sum())
                cause[c_hole] = CauseCode.CONNECTED_HOLE
            V_bc &= ~c_hole

        # 8. D: 边缘重尾混合飞点（生成 d*，绝不补洞）
        d_work = self._d_work
        np.copyto(d_work, d_clean)
        n_fly_cand = 0
        n_fly_hits = 0
        hit_r = hit_c = np.empty(0, dtype=np.int32)
        if self.cfg.enable_d:
            n_fly_cand, n_fly_hits, hit_r, hit_c = self._apply_flying_pixels(
                d_clean, d_work, V_bc, rh, ch, dd_h_vals, rv, cv, dd_v_vals
            )
            if return_diagnostics and n_fly_hits > 0:
                cause[hit_r, hit_c] = CauseCode.FLYING_PIXEL

        # 9. A + E 尺度与 1 mm 深度量化（全程原位 ufunc 避免中间分配）
        z_out = self._z_out
        if self.cfg.enable_a:
            if self.cfg.a_quant_sine_enabled and self.cfg.sine_bias_amp_px != 0.0:
                tmp = self._tmp_full
                np.multiply(d_work, np.float32(2.0 * math.pi), out=tmp)
                np.sin(tmp, out=tmp)
                tmp *= np.float32(self.cfg.sine_bias_amp_px)
                d_work += tmp

            if self.cfg.a_corr_field_enabled:
                g_coarse = np.minimum(
                    np.float32(self.cfg.grazing_max),
                    np.float32(1.0)
                    + np.float32(self.cfg.grazing_k)
                    * (np.float32(1.0) / np.maximum(mu_coarse, np.float32(0.15)) - np.float32(1.0)),
                )
                g_full = self._upsample_coarse(g_coarse, self._g_full)
                xf = self._field_fine.expand_full()
                xc = self._field_coarse.expand_full()
                tmp = self._tmp_full
                np.multiply(xf, np.float32(self.cfg.sigma_fine_px), out=tmp)
                tmp += np.float32(self.cfg.sigma_coarse_px) * xc
                tmp *= g_full
                d_work += tmp
                if self.cfg.sigma_global_px != 0.0:
                    d_work += np.float32(self.cfg.sigma_global_px * self._global_b)

            if self.cfg.a_quant_sine_enabled and self.cfg.disparity_step_px > 0.0:
                q = np.float32(self.cfg.disparity_step_px)
                inv_q = np.float32(1.0 / float(self.cfg.disparity_step_px))
                d_work *= inv_q
                np.rint(d_work, out=d_work)
                d_work *= q

            V_pos = V_bc & np.isfinite(d_work) & (d_work > np.float32(0.0))
            tmp = self._tmp_full
            np.maximum(d_work, np.float32(1e-3), out=tmp)
            np.divide(scale_factor * self._F, tmp, out=z_out)

            if self.cfg.a_quant_sine_enabled and self.cfg.depth_unit_m > 0.0:
                unit = np.float32(self.cfg.depth_unit_m)
                inv_unit = np.float32(1.0 / float(self.cfg.depth_unit_m))
                z_out *= inv_unit
                np.rint(z_out, out=z_out)
                z_out *= unit

            V_out = V_pos & (z_out >= lo) & (z_out <= hi)
            z_out[~V_out] = np.nan
        else:
            z_out.fill(np.nan)
            if self.cfg.enable_d and n_fly_hits > 0:
                np.multiply(z_safe, scale_factor, out=self._tmp_full)
                np.copyto(z_out, self._tmp_full, where=V_bc)
                d_h = d_work[hit_r, hit_c]
                ok_h = np.isfinite(d_h) & (d_h > np.float32(0.0))
                z_h = np.full(n_fly_hits, np.nan, dtype=np.float32)
                z_h[ok_h] = (scale_factor * self._F) / d_h[ok_h]
                z_out[hit_r, hit_c] = z_h
            else:
                np.multiply(z_safe, scale_factor, out=self._tmp_full)
                np.copyto(z_out, self._tmp_full, where=V_bc)
            V_out = V_bc & np.isfinite(z_out) & (z_out >= lo) & (z_out <= hi)
            z_out[~V_out] = np.nan

        fly_oob_rate = 0.0
        if return_diagnostics:
            range_inv = V_bc & (~V_out)
            cnt_range_inv = int(range_inv.sum())
            cause[range_inv] = CauseCode.RANGE_OR_QUANT_INVALID
            if n_fly_hits > 0:
                fly_oob = int((~V_out[hit_r, hit_c]).sum())
                fly_oob_rate = fly_oob / float(n_fly_hits)
        else:
            cnt_range_inv = 0

        z_ro = z_out.copy()
        z_ro.flags.writeable = False
        m_ro = V_out.copy()
        m_ro.flags.writeable = False
        out_frame = replace(
            frame,
            depth_m=z_ro,
            valid_mask=m_ro,
            T_BC=T_bc_out,
        )
        self._exposure_idx += 1

        if not return_diagnostics:
            return out_frame, None

        valid_out_cnt = int(V_out.sum())
        denom_v = float(max(1, valid_in_cnt))
        diag = D435iDiagnostics(
            episode_id=self._episode_id,
            exposure_index=self._exposure_idx - 1,
            sim_time_s=t_cap,
            step_index=int(frame.step_index),
            cause_mask=make_readonly_copy(cause, np.uint8),
            valid_count_in=valid_in_cnt,
            valid_count_out=valid_out_cnt,
            valid_ratio_in=valid_in_cnt / float(h * w),
            valid_ratio_out=valid_out_cnt / float(h * w),
            loss_left_fov_frac=cnt_fov / denom_v,
            loss_occlusion_frac=cnt_occ / denom_v,
            loss_connected_hole_frac=cnt_hole / denom_v,
            loss_range_invalid_frac=cnt_range_inv / denom_v,
            flying_candidates=n_fly_cand,
            flying_hits=n_fly_hits,
            flying_hit_rate=(n_fly_hits / float(n_fly_cand)) if n_fly_cand > 0 else 0.0,
            flying_oob_rate=fly_oob_rate,
            pitch_err_deg=dp_deg,
            roll_err_deg=dr_deg,
            scale_bias=float(self.sampled_scale_bias),
            apply_ms=(time.perf_counter() - t0) * 1e3,
        )
        return out_frame, diag
