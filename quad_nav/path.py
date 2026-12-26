"""
阶段 3 几何路径生成 Python 绑定（直连纯 C++17 核心库 libquad_nav_core_c.so，零逻辑重复）。

支持：
1. 直线段路径（起终点 / 方向 + 长度）；
2. 五次多项式平滑 S 曲线（起终点 1/2 阶导严格为 0，默认保持车身朝向正前，解析校验峰值横速）；
3. 通用 Catmull-Rom 样条路径（向心参数化 alpha=0.5）。
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .core_bindings import (
    _QncPathPoint2D,
    _QncQuinticSCurveConfig,
    _check_status,
    get_core_lib,
)
from .types import make_readonly_copy


@dataclass(frozen=True)
class PathPoint2D:
    """O 系二维参考路径采样点。"""

    x: float
    y: float
    s: float
    tangent_yaw: float
    heading_yaw: float
    curvature: float


@dataclass(frozen=True)
class Path2D:
    """O 系通用二维参考路径（只读深拷贝，所有字段均为有限实数）。"""

    points: tuple[PathPoint2D, ...]
    xy: np.ndarray            # float64 [N, 2], read-only
    s: np.ndarray             # float64 [N], read-only
    tangent_yaw: np.ndarray   # float64 [N], read-only
    heading_yaw: np.ndarray   # float64 [N], read-only
    curvature: np.ndarray     # float64 [N], read-only
    total_length: float
    max_abs_curvature: float

    @property
    def num_points(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class QuinticSCurveConfig:
    """五次多项式 S 曲线生成配置（与 C++ QuinticSCurveConfig 一一对应）。"""

    start_x: float = 0.0
    start_y: float = 0.0
    longitudinal_length_m: float = 2.0
    lateral_offset_m: float = 0.20
    frame_yaw_rad: float = 0.0
    ds_m: float = 0.02
    nominal_vx_m_s: float = 0.40
    max_lateral_vel_m_s: float = 0.35
    keep_heading_aligned_to_frame: bool = True
    start_heading_rad: float = 0.0
    end_heading_rad: float = 0.0


def _alloc_c_path_buffer(count: int) -> ctypes.Array:
    buf = (_QncPathPoint2D * count)()
    sz = ctypes.sizeof(_QncPathPoint2D)
    for i in range(count):
        buf[i].struct_size = sz
    return buf


def _c_buffer_to_path2d(buf: ctypes.Array, count: int, total_length: float) -> Path2D:
    pts: list[PathPoint2D] = []
    xy = np.empty((count, 2), dtype=np.float64)
    s_arr = np.empty(count, dtype=np.float64)
    ty_arr = np.empty(count, dtype=np.float64)
    hy_arr = np.empty(count, dtype=np.float64)
    k_arr = np.empty(count, dtype=np.float64)
    for i in range(count):
        p = buf[i]
        pts.append(PathPoint2D(
            x=float(p.x),
            y=float(p.y),
            s=float(p.s),
            tangent_yaw=float(p.tangent_yaw),
            heading_yaw=float(p.heading_yaw),
            curvature=float(p.curvature),
        ))
        xy[i, 0] = p.x
        xy[i, 1] = p.y
        s_arr[i] = p.s
        ty_arr[i] = p.tangent_yaw
        hy_arr[i] = p.heading_yaw
        k_arr[i] = p.curvature
    return Path2D(
        points=tuple(pts),
        xy=make_readonly_copy(xy, np.float64),
        s=make_readonly_copy(s_arr, np.float64),
        tangent_yaw=make_readonly_copy(ty_arr, np.float64),
        heading_yaw=make_readonly_copy(hy_arr, np.float64),
        curvature=make_readonly_copy(k_arr, np.float64),
        total_length=float(total_length),
        max_abs_curvature=float(np.max(np.abs(k_arr))) if count > 0 else 0.0,
    )


def compute_quintic_scurve_peak_vy(
    longitudinal_length_m: float,
    lateral_offset_m: float,
    nominal_vx_m_s: float,
) -> float:
    """调用 C++ 核心计算五次多项式 S 曲线解析峰值横向速度 v_y_peak = 1.875 * |Δy| * vx / S。"""
    lib = get_core_lib()
    val = float(lib.qnc_compute_quintic_scurve_peak_vy(
        float(longitudinal_length_m),
        float(lateral_offset_m),
        float(nominal_vx_m_s),
    ))
    if not math.isfinite(val):
        raise ValueError(
            f"五次 S 曲线峰值横速参数非法: S={longitudinal_length_m}, dy={lateral_offset_m}, vx={nominal_vx_m_s}"
        )
    return val


def generate_straight_path(
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    ds_m: float = 0.02,
    *,
    use_custom_heading: bool = False,
    start_heading_rad: float = 0.0,
    end_heading_rad: float = 0.0,
) -> Path2D:
    """调用 C++17 核心生成直线段 Path2D。"""
    if len(start_xy) != 2 or len(end_xy) != 2:
        raise ValueError("start_xy 与 end_xy 必须为长度 2 的二维坐标")
    lib = get_core_lib()
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1, y1 = float(end_xy[0]), float(end_xy[1])
    count = ctypes.c_uint64(0)
    total_len = ctypes.c_double(0.0)
    null_ptr = ctypes.POINTER(_QncPathPoint2D)()

    rc = lib.qnc_generate_straight_path(
        x0, y0, x1, y1, float(ds_m),
        1 if use_custom_heading else 0,
        float(start_heading_rad),
        float(end_heading_rad),
        null_ptr, 0, ctypes.byref(count), ctypes.byref(total_len),
    )
    _check_status(lib, rc, "generate_straight_path(query)")
    n = int(count.value)
    buf = _alloc_c_path_buffer(n)
    rc = lib.qnc_generate_straight_path(
        x0, y0, x1, y1, float(ds_m),
        1 if use_custom_heading else 0,
        float(start_heading_rad),
        float(end_heading_rad),
        buf, n, ctypes.byref(count), ctypes.byref(total_len),
    )
    _check_status(lib, rc, "generate_straight_path")
    return _c_buffer_to_path2d(buf, int(count.value), float(total_len.value))


def generate_straight_path_from_heading(
    start_xy: Sequence[float],
    direction_yaw_rad: float,
    length_m: float,
    ds_m: float = 0.02,
    *,
    keep_heading_along_dir: bool = True,
    fixed_heading_rad: float = 0.0,
) -> Path2D:
    """调用 C++17 核心按起点、方向角与长度生成直线段 Path2D。"""
    if len(start_xy) != 2:
        raise ValueError("start_xy 必须为长度 2 的二维坐标")
    if not math.isfinite(length_m) or length_m <= 0.0 or not math.isfinite(direction_yaw_rad):
        raise ValueError(f"直线长度与方向角必须为合法有限实数: length={length_m}, dir={direction_yaw_rad}")
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1 = x0 + float(length_m) * math.cos(float(direction_yaw_rad))
    y1 = y0 + float(length_m) * math.sin(float(direction_yaw_rad))
    return generate_straight_path(
        (x0, y0),
        (x1, y1),
        ds_m=ds_m,
        use_custom_heading=(not keep_heading_along_dir),
        start_heading_rad=fixed_heading_rad,
        end_heading_rad=fixed_heading_rad,
    )


def generate_quintic_scurve_path(cfg: QuinticSCurveConfig) -> Path2D:
    """调用 C++17 核心生成五次多项式平滑 S 曲线 Path2D（起终点一/二阶导严格为 0）。"""
    lib = get_core_lib()
    c_cfg = _QncQuinticSCurveConfig()
    c_cfg.struct_size = ctypes.sizeof(_QncQuinticSCurveConfig)
    c_cfg.start_x = float(cfg.start_x)
    c_cfg.start_y = float(cfg.start_y)
    c_cfg.longitudinal_length_m = float(cfg.longitudinal_length_m)
    c_cfg.lateral_offset_m = float(cfg.lateral_offset_m)
    c_cfg.frame_yaw_rad = float(cfg.frame_yaw_rad)
    c_cfg.ds_m = float(cfg.ds_m)
    c_cfg.nominal_vx_m_s = float(cfg.nominal_vx_m_s)
    c_cfg.max_lateral_vel_m_s = float(cfg.max_lateral_vel_m_s)
    c_cfg.keep_heading_aligned_to_frame = 1 if cfg.keep_heading_aligned_to_frame else 0
    c_cfg.start_heading_rad = float(cfg.start_heading_rad)
    c_cfg.end_heading_rad = float(cfg.end_heading_rad)

    count = ctypes.c_uint64(0)
    total_len = ctypes.c_double(0.0)
    null_ptr = ctypes.POINTER(_QncPathPoint2D)()

    rc = lib.qnc_generate_quintic_scurve_path(
        ctypes.byref(c_cfg), null_ptr, 0, ctypes.byref(count), ctypes.byref(total_len)
    )
    _check_status(lib, rc, "generate_quintic_scurve_path(query)")
    n = int(count.value)
    buf = _alloc_c_path_buffer(n)
    rc = lib.qnc_generate_quintic_scurve_path(
        ctypes.byref(c_cfg), buf, n, ctypes.byref(count), ctypes.byref(total_len)
    )
    _check_status(lib, rc, "generate_quintic_scurve_path")
    return _c_buffer_to_path2d(buf, int(count.value), float(total_len.value))


def generate_catmull_rom_path(
    waypoints_xy: Sequence[Sequence[float]] | np.ndarray,
    ds_m: float = 0.02,
    *,
    heading_follow_tangent: bool = True,
    fixed_heading_rad: float = 0.0,
    alpha: float = 0.5,
) -> Path2D:
    """调用 C++17 核心生成向心 Catmull-Rom 样条路径 Path2D。"""
    arr = np.ascontiguousarray(waypoints_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
        raise ValueError(f"waypoints_xy 必须为 [N, 2] 且 N >= 2，收到 shape={arr.shape}")
    lib = get_core_lib()
    c_dp = ctypes.POINTER(ctypes.c_double)
    count = ctypes.c_uint64(0)
    total_len = ctypes.c_double(0.0)
    null_ptr = ctypes.POINTER(_QncPathPoint2D)()

    rc = lib.qnc_generate_catmull_rom_path(
        arr.ctypes.data_as(c_dp),
        int(arr.shape[0]),
        float(ds_m),
        1 if heading_follow_tangent else 0,
        float(fixed_heading_rad),
        float(alpha),
        null_ptr,
        0,
        ctypes.byref(count),
        ctypes.byref(total_len),
    )
    _check_status(lib, rc, "generate_catmull_rom_path(query)")
    n = int(count.value)
    buf = _alloc_c_path_buffer(n)
    rc = lib.qnc_generate_catmull_rom_path(
        arr.ctypes.data_as(c_dp),
        int(arr.shape[0]),
        float(ds_m),
        1 if heading_follow_tangent else 0,
        float(fixed_heading_rad),
        float(alpha),
        buf,
        n,
        ctypes.byref(count),
        ctypes.byref(total_len),
    )
    _check_status(lib, rc, "generate_catmull_rom_path")
    return _c_buffer_to_path2d(buf, int(count.value), float(total_len.value))
