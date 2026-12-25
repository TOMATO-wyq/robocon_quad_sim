"""
阶段 4 独木桥几何检测与防混淆校验 Python 绑定（直连纯 C++17 核心库）。

严格白名单红线：
- detect() 仅消费阶段 1 白名单 DepthFrame + 消偏航机载 IMU 倾角四元数 quat_wxyz；
- 严禁读取任何 sim 对象、世界位姿、场地 XML 坐标、接触真值或 gt_eval。
"""
from __future__ import annotations

import ctypes
import enum
import hashlib
import math
import struct
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from .core_bindings import (
    _QncBridgeDetection,
    _QncBridgeDetectorConfig,
    _check_status,
    get_core_lib,
)
from .types import DepthFrame, ImuSample, make_readonly_copy


class EvidenceStatus(enum.IntEnum):
    UNKNOWN = 0
    PASS = 1
    REJECT = 2


class BridgeRejectReason(enum.IntEnum):
    NONE = 0
    DUPLICATE_FRAME = 1
    INSUFFICIENT_VALID_POINTS = 2
    NO_GROUND_REFERENCE = 3
    NO_ELEVATED_COMPONENT = 4
    PLANE_QUALITY_FAILED = 5
    HEIGHT_OUT_OF_RANGE = 6
    COVISIBLE_LENGTH_TOO_SHORT = 7
    EDGES_NOT_PARALLEL = 8
    WIDTH_OUT_OF_RANGE = 9
    WIDTH_FLUCTUATION_TOO_HIGH = 10
    LENGTH_OUT_OF_RANGE = 11
    ORIENTATION_AMBIGUOUS = 12
    BRIDGE_VS_PLATFORM_FAILED = 13
    BRIDGE_VS_PLATFORM_UNKNOWN = 14


@dataclass(frozen=True)
class BridgeDetectorConfig:
    """C++17 统一几何校验与独木桥检测器配置（与 C++ BridgeDetectorConfig 一一对应）。"""

    min_depth_m: float = 0.28
    max_depth_m: float = 3.50
    enable_self_mask: bool = True
    self_mask_min: tuple[float, float, float] = (-0.30, -0.22, -0.35)
    self_mask_max: tuple[float, float, float] = (0.26, 0.22, 0.14)

    foot_support_z_bg_m: float = -0.303
    foot_support_window_m: float = 0.10
    max_ground_tilt_deg: float = 6.0
    ground_ransac_thresh_m: float = 0.015
    ground_ransac_iters: int = 80
    min_ground_inliers: int = 120
    max_plane_layers: int = 4

    roi_x_min_m: float = 0.45
    roi_x_max_m: float = 3.35
    roi_y_abs_max_m: float = 0.95
    roi_h_min_m: float = -0.20
    roi_h_max_m: float = 0.22

    nominal_width_m: float = 0.40
    width_min_m: float = 0.35
    width_max_m: float = 0.45
    nominal_height_m: float = 0.10
    height_min_m: float = 0.07
    height_max_m: float = 0.13
    length_min_m: float = 0.80
    length_max_m: float = 3.60

    min_covisible_length_m: float = 0.50
    max_edge_parallel_err_deg: float = 5.0
    max_width_fluctuation_m: float = 0.04

    min_component_points: int = 120
    min_visible_area_m2: float = 0.14
    max_plane_tilt_deg: float = 5.0
    max_plane_rms_m: float = 0.008
    min_plane_inlier_ratio: float = 0.85
    pixel_normal_max_tilt_deg: float = 16.0
    slice_step_m: float = 0.04

    dropoff_min_height_diff_m: float = 0.05
    dropoff_strip_inner_m: float = 0.05
    dropoff_strip_outer_m: float = 0.30
    min_side_dropoff_ratio: float = 0.55
    min_side_dropoff_slices: int = 4
    max_side_high_cont_ratio: float = 0.12

    approach_corridor_min_m: float = 0.05
    approach_corridor_max_m: float = 0.40
    min_approach_ground_points: int = 15
    min_interior_continuity_ratio: float = 0.78

    exit_range_margin_m: float = 0.22
    exit_fov_margin_px: int = 10
    exit_check_dist_m: float = 0.28
    min_exit_ground_points: int = 15

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        preset: str | None = None,
    ) -> "BridgeDetectorConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        sec = dict(raw.get("detector", raw))
        if preset is not None and preset in raw and isinstance(raw[preset], dict):
            sec.update(raw[preset])

        int_fields = {
            "ground_ransac_iters",
            "min_ground_inliers",
            "max_plane_layers",
            "min_component_points",
            "min_side_dropoff_slices",
            "min_approach_ground_points",
            "exit_fov_margin_px",
            "min_exit_ground_points",
        }
        bool_fields = {"enable_self_mask"}
        vec3_fields = {"self_mask_min", "self_mask_max"}
        valid_keys = {f.name for f in fields(cls)}

        kwargs = {}
        for k, v in sec.items():
            if k not in valid_keys:
                continue
            if k in int_fields:
                kwargs[k] = int(v)
            elif k in bool_fields:
                kwargs[k] = bool(v)
            elif k in vec3_fields:
                if len(v) != 3:
                    raise ValueError(f"{k} 必须包含 3 个数值: {v}")
                kwargs[k] = (float(v[0]), float(v[1]), float(v[2]))
            else:
                kwargs[k] = float(v)
        return cls(**kwargs)


@dataclass(frozen=True)
class BridgeDetectionResult:
    """单帧独木桥几何校验与拟合输出（B_g 重力对齐机体系，缺测长度严格为 None）。"""

    sim_time_s: float
    is_duplicate_frame: bool
    verdict: EvidenceStatus
    bridge_vs_platform_status: EvidenceStatus
    reject_reason: BridgeRejectReason

    entrance_bg: np.ndarray        # float64 [3], read-only
    axis_yaw_bg: float
    R_bg_b: np.ndarray             # float64 [3, 3], read-only

    width_m: float
    height_m: float
    length_known: bool
    length_m: float | None         # None when length_known == False (never fabricated!)
    covisible_length_m: float

    plane_rms_m: float
    plane_inlier_ratio: float
    plane_tilt_deg: float
    edge_parallel_err_deg: float
    width_fluctuation_m: float
    visible_area_m2: float
    inlier_point_count: int

    left_dropoff_ratio: float
    right_dropoff_ratio: float
    left_high_cont_ratio: float
    right_high_cont_ratio: float
    approach_ground_ratio: float
    interior_continuity_ratio: float
    confidence: float

    has_ground_plane: bool
    ground_z_bg: float
    ground_tilt_deg: float
    negative_height_points: int

    left_edge_start_bg: np.ndarray   # float64 [2], read-only
    left_edge_end_bg: np.ndarray     # float64 [2], read-only
    right_edge_start_bg: np.ndarray  # float64 [2], read-only
    right_edge_end_bg: np.ndarray    # float64 [2], read-only
    entrance_left_bg: np.ndarray     # float64 [2], read-only
    entrance_right_bg: np.ndarray    # float64 [2], read-only

    def digest_bytes(self) -> bytes:
        h = hashlib.sha256()
        len_val = float(self.length_m) if (self.length_known and self.length_m is not None) else -1.0
        h.update(struct.pack(
            "<diiiiidddddddddidddddddidii",
            self.sim_time_s,
            1 if self.is_duplicate_frame else 0,
            int(self.verdict),
            int(self.bridge_vs_platform_status),
            int(self.reject_reason),
            1 if self.length_known else 0,
            self.axis_yaw_bg,
            self.width_m,
            self.height_m,
            len_val,
            self.covisible_length_m,
            self.plane_rms_m,
            self.plane_inlier_ratio,
            self.plane_tilt_deg,
            self.edge_parallel_err_deg,
            self.inlier_point_count,
            self.width_fluctuation_m,
            self.visible_area_m2,
            self.left_dropoff_ratio,
            self.right_dropoff_ratio,
            self.left_high_cont_ratio,
            self.right_high_cont_ratio,
            self.confidence,
            1 if self.has_ground_plane else 0,
            self.ground_z_bg,
            self.negative_height_points,
            0,
        ))
        h.update(self.entrance_bg.tobytes())
        h.update(self.R_bg_b.tobytes())
        return h.digest()


def _to_c_bridge_config(cfg: BridgeDetectorConfig) -> _QncBridgeDetectorConfig:
    c = _QncBridgeDetectorConfig()
    c.struct_size = ctypes.sizeof(_QncBridgeDetectorConfig)
    c.min_depth_m = float(cfg.min_depth_m)
    c.max_depth_m = float(cfg.max_depth_m)
    c.enable_self_mask = 1 if cfg.enable_self_mask else 0
    for i in range(3):
        c.self_mask_min[i] = float(cfg.self_mask_min[i])
        c.self_mask_max[i] = float(cfg.self_mask_max[i])
    c.foot_support_z_bg_m = float(cfg.foot_support_z_bg_m)
    c.foot_support_window_m = float(cfg.foot_support_window_m)
    c.max_ground_tilt_deg = float(cfg.max_ground_tilt_deg)
    c.ground_ransac_thresh_m = float(cfg.ground_ransac_thresh_m)
    c.ground_ransac_iters = int(cfg.ground_ransac_iters)
    c.min_ground_inliers = int(cfg.min_ground_inliers)
    c.max_plane_layers = int(cfg.max_plane_layers)
    c.roi_x_min_m = float(cfg.roi_x_min_m)
    c.roi_x_max_m = float(cfg.roi_x_max_m)
    c.roi_y_abs_max_m = float(cfg.roi_y_abs_max_m)
    c.roi_h_min_m = float(cfg.roi_h_min_m)
    c.roi_h_max_m = float(cfg.roi_h_max_m)
    c.nominal_width_m = float(cfg.nominal_width_m)
    c.width_min_m = float(cfg.width_min_m)
    c.width_max_m = float(cfg.width_max_m)
    c.nominal_height_m = float(cfg.nominal_height_m)
    c.height_min_m = float(cfg.height_min_m)
    c.height_max_m = float(cfg.height_max_m)
    c.length_min_m = float(cfg.length_min_m)
    c.length_max_m = float(cfg.length_max_m)
    c.min_covisible_length_m = float(cfg.min_covisible_length_m)
    c.max_edge_parallel_err_deg = float(cfg.max_edge_parallel_err_deg)
    c.max_width_fluctuation_m = float(cfg.max_width_fluctuation_m)
    c.min_component_points = int(cfg.min_component_points)
    c.min_visible_area_m2 = float(cfg.min_visible_area_m2)
    c.max_plane_tilt_deg = float(cfg.max_plane_tilt_deg)
    c.max_plane_rms_m = float(cfg.max_plane_rms_m)
    c.min_plane_inlier_ratio = float(cfg.min_plane_inlier_ratio)
    c.pixel_normal_max_tilt_deg = float(cfg.pixel_normal_max_tilt_deg)
    c.slice_step_m = float(cfg.slice_step_m)
    c.dropoff_min_height_diff_m = float(cfg.dropoff_min_height_diff_m)
    c.dropoff_strip_inner_m = float(cfg.dropoff_strip_inner_m)
    c.dropoff_strip_outer_m = float(cfg.dropoff_strip_outer_m)
    c.min_side_dropoff_ratio = float(cfg.min_side_dropoff_ratio)
    c.min_side_dropoff_slices = int(cfg.min_side_dropoff_slices)
    c.max_side_high_cont_ratio = float(cfg.max_side_high_cont_ratio)
    c.approach_corridor_min_m = float(cfg.approach_corridor_min_m)
    c.approach_corridor_max_m = float(cfg.approach_corridor_max_m)
    c.min_approach_ground_points = int(cfg.min_approach_ground_points)
    c.min_interior_continuity_ratio = float(cfg.min_interior_continuity_ratio)
    c.exit_range_margin_m = float(cfg.exit_range_margin_m)
    c.exit_fov_margin_px = int(cfg.exit_fov_margin_px)
    c.exit_check_dist_m = float(cfg.exit_check_dist_m)
    c.min_exit_ground_points = int(cfg.min_exit_ground_points)
    return c


def _from_c_bridge_detection(cd: _QncBridgeDetection) -> BridgeDetectionResult:
    len_known = bool(cd.length_known) and math.isfinite(float(cd.length_m))
    return BridgeDetectionResult(
        sim_time_s=float(cd.sim_time_s),
        is_duplicate_frame=bool(cd.is_duplicate_frame),
        verdict=EvidenceStatus(int(cd.verdict)),
        bridge_vs_platform_status=EvidenceStatus(int(cd.bridge_vs_platform_status)),
        reject_reason=BridgeRejectReason(int(cd.reject_reason)),
        entrance_bg=make_readonly_copy(np.ctypeslib.as_array(cd.entrance_bg), np.float64),
        axis_yaw_bg=float(cd.axis_yaw_bg),
        R_bg_b=make_readonly_copy(np.ctypeslib.as_array(cd.R_bg_b).reshape(3, 3), np.float64),
        width_m=float(cd.width_m),
        height_m=float(cd.height_m),
        length_known=len_known,
        length_m=float(cd.length_m) if len_known else None,
        covisible_length_m=float(cd.covisible_length_m),
        plane_rms_m=float(cd.plane_rms_m),
        plane_inlier_ratio=float(cd.plane_inlier_ratio),
        plane_tilt_deg=float(cd.plane_tilt_deg),
        edge_parallel_err_deg=float(cd.edge_parallel_err_deg),
        width_fluctuation_m=float(cd.width_fluctuation_m),
        visible_area_m2=float(cd.visible_area_m2),
        inlier_point_count=int(cd.inlier_point_count),
        left_dropoff_ratio=float(cd.left_dropoff_ratio),
        right_dropoff_ratio=float(cd.right_dropoff_ratio),
        left_high_cont_ratio=float(cd.left_high_cont_ratio),
        right_high_cont_ratio=float(cd.right_high_cont_ratio),
        approach_ground_ratio=float(cd.approach_ground_ratio),
        interior_continuity_ratio=float(cd.interior_continuity_ratio),
        confidence=float(cd.confidence),
        has_ground_plane=bool(cd.has_ground_plane),
        ground_z_bg=float(cd.ground_z_bg),
        ground_tilt_deg=float(cd.ground_tilt_deg),
        negative_height_points=int(cd.negative_height_points),
        left_edge_start_bg=make_readonly_copy(np.ctypeslib.as_array(cd.left_edge_start_bg), np.float64),
        left_edge_end_bg=make_readonly_copy(np.ctypeslib.as_array(cd.left_edge_end_bg), np.float64),
        right_edge_start_bg=make_readonly_copy(np.ctypeslib.as_array(cd.right_edge_start_bg), np.float64),
        right_edge_end_bg=make_readonly_copy(np.ctypeslib.as_array(cd.right_edge_end_bg), np.float64),
        entrance_left_bg=make_readonly_copy(np.ctypeslib.as_array(cd.entrance_left_bg), np.float64),
        entrance_right_bg=make_readonly_copy(np.ctypeslib.as_array(cd.entrance_right_bg), np.float64),
    )


def _fill_c_bridge_detection(det: BridgeDetectionResult, cd: _QncBridgeDetection) -> None:
    cd.struct_size = ctypes.sizeof(_QncBridgeDetection)
    cd.sim_time_s = float(det.sim_time_s)
    cd.is_duplicate_frame = 1 if det.is_duplicate_frame else 0
    cd.verdict = int(det.verdict)
    cd.bridge_vs_platform_status = int(det.bridge_vs_platform_status)
    cd.reject_reason = int(det.reject_reason)
    e = np.ascontiguousarray(det.entrance_bg, dtype=np.float64).reshape(3)
    r = np.ascontiguousarray(det.R_bg_b, dtype=np.float64).reshape(9)
    ctypes.memmove(cd.entrance_bg, e.ctypes.data, 24)
    cd.axis_yaw_bg = float(det.axis_yaw_bg)
    ctypes.memmove(cd.R_bg_b, r.ctypes.data, 72)
    cd.width_m = float(det.width_m)
    cd.height_m = float(det.height_m)
    cd.length_known = 1 if (det.length_known and det.length_m is not None) else 0
    cd.length_m = float(det.length_m) if (det.length_known and det.length_m is not None) else float("nan")
    cd.covisible_length_m = float(det.covisible_length_m)
    cd.plane_rms_m = float(det.plane_rms_m)
    cd.plane_inlier_ratio = float(det.plane_inlier_ratio)
    cd.plane_tilt_deg = float(det.plane_tilt_deg)
    cd.edge_parallel_err_deg = float(det.edge_parallel_err_deg)
    cd.width_fluctuation_m = float(det.width_fluctuation_m)
    cd.visible_area_m2 = float(det.visible_area_m2)
    cd.inlier_point_count = int(det.inlier_point_count)
    cd.left_dropoff_ratio = float(det.left_dropoff_ratio)
    cd.right_dropoff_ratio = float(det.right_dropoff_ratio)
    cd.left_high_cont_ratio = float(det.left_high_cont_ratio)
    cd.right_high_cont_ratio = float(det.right_high_cont_ratio)
    cd.approach_ground_ratio = float(det.approach_ground_ratio)
    cd.interior_continuity_ratio = float(det.interior_continuity_ratio)
    cd.confidence = float(det.confidence)
    cd.has_ground_plane = 1 if det.has_ground_plane else 0
    cd.ground_z_bg = float(det.ground_z_bg)
    cd.ground_tilt_deg = float(det.ground_tilt_deg)
    cd.negative_height_points = int(det.negative_height_points)
    for attr, arr in (
        ("left_edge_start_bg", det.left_edge_start_bg),
        ("left_edge_end_bg", det.left_edge_end_bg),
        ("right_edge_start_bg", det.right_edge_start_bg),
        ("right_edge_end_bg", det.right_edge_end_bg),
        ("entrance_left_bg", det.entrance_left_bg),
        ("entrance_right_bg", det.entrance_right_bg),
    ):
        a2 = np.ascontiguousarray(arr, dtype=np.float64).reshape(2)
        ctypes.memmove(getattr(cd, attr), a2.ctypes.data, 16)


class CppBridgeDetector:
    """封装 C++17 统一几何校验与独木桥深度检测器（仅消费白名单 DepthFrame + ImuSample）。"""

    def __init__(self, cfg: BridgeDetectorConfig | None = None) -> None:
        self._lib = get_core_lib()
        if cfg is None:
            self._handle = self._lib.qnc_bridge_detector_create(None)
        else:
            c_cfg = _to_c_bridge_config(cfg)
            self._handle = self._lib.qnc_bridge_detector_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 C++ BridgeDetector（配置非法或内存不足）")
        self._c_det = _QncBridgeDetection()
        self._c_det.struct_size = ctypes.sizeof(_QncBridgeDetection)

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_bridge_detector_reset(self._handle)

    def configure(self, cfg: BridgeDetectorConfig) -> None:
        c_cfg = _to_c_bridge_config(cfg)
        rc = self._lib.qnc_bridge_detector_configure(self._handle, ctypes.byref(c_cfg))
        _check_status(self._lib, rc, "BridgeDetector.configure")

    def detect(
        self,
        depth_frame: DepthFrame,
        imu_or_quat: ImuSample | np.ndarray,
        *,
        foot_support_z_bg_override: float | None = None,
    ) -> BridgeDetectionResult:
        """
        执行 6 步统一校验框架的前 5 步（重复帧门控、反投影、支承面分割、ROI 裁剪、
        独木桥拟合与 bridge_vs_platform 正证据校验）。

        注意：重复时间戳帧会返回 is_duplicate_frame=True（不会抛异常，便于下游跳过投票）。
        非法参数（NaN/Inf、零/负时间戳、非法内参或变换）抛出 ValueError。
        """
        if not isinstance(depth_frame, DepthFrame):
            raise TypeError(f"BridgeDetector.detect 仅接受白名单 DepthFrame，收到: {type(depth_frame).__name__}")
        if isinstance(imu_or_quat, ImuSample):
            q_arr = np.ascontiguousarray(imu_or_quat.quat_wxyz, dtype=np.float64).reshape(4)
        else:
            q_arr = np.ascontiguousarray(imu_or_quat, dtype=np.float64).reshape(4)

        depth = np.ascontiguousarray(depth_frame.depth_m, dtype=np.float32)
        if depth.shape != (depth_frame.height, depth_frame.width):
            raise ValueError(
                f"depth_m 形状 {depth.shape} 与 ({depth_frame.height}, {depth_frame.width}) 不一致"
            )
        mask_u8 = np.ascontiguousarray(depth_frame.valid_mask, dtype=np.uint8)
        if mask_u8.shape != (depth_frame.height, depth_frame.width):
            raise ValueError(
                f"valid_mask 形状 {mask_u8.shape} 与 ({depth_frame.height}, {depth_frame.width}) 不一致"
            )
        K = np.ascontiguousarray(depth_frame.K, dtype=np.float64).reshape(9)
        T_bc = np.ascontiguousarray(depth_frame.T_BC, dtype=np.float64).reshape(16)

        foot_override = float("nan") if foot_support_z_bg_override is None else float(foot_support_z_bg_override)
        self._c_det.struct_size = ctypes.sizeof(_QncBridgeDetection)
        rc = self._lib.qnc_bridge_detector_detect(
            self._handle,
            float(depth_frame.sim_time_s),
            int(depth_frame.step_index),
            depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(depth_frame.width),
            int(depth_frame.height),
            K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_bc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            foot_override,
            ctypes.byref(self._c_det),
        )
        # Status::kDuplicateDepthTimestamp == 8 -> gracefully return duplicate result (never votes!)
        if rc == 8:
            return _from_c_bridge_detection(self._c_det)
        _check_status(self._lib, rc, "BridgeDetector.detect")
        return _from_c_bridge_detection(self._c_det)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_bridge_detector_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
