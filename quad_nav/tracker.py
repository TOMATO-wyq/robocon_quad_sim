"""
阶段 3 50 Hz 全向解耦路径跟踪控制器 Python 绑定（直连纯 C++17 核心库）。

严格白名单红线：
- track() 仅接受阶段 2 白名单 LegOdomState 与 O 系参考路径 Path2D；
- 严禁读取任何 sim 对象、世界真值位姿/速度、MuJoCo 接触或 gt_eval。
"""
from __future__ import annotations

import ctypes
import enum
import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from .core_bindings import (
    _QncLegOdomState,
    _QncPathPoint2D,
    _QncPathTrackerConfig,
    _QncTrackerOutput,
    _check_status,
    get_core_lib,
)
from .path import Path2D
from .types import LegOdomState, VelocityCmd


class TrackerStatus(enum.IntEnum):
    TRACKING = 0
    REACHED = 1
    NO_PATH = 2
    SAFETY_STOP_LOW_CONFIDENCE = 3
    SAFETY_STOP_TIMEOUT = 4
    SAFETY_STOP_INVALID_INPUT = 5
    SAFETY_STOP_TILT = 6


@dataclass(frozen=True)
class PathTrackerConfig:
    """C++17 全向解耦路径跟踪控制器配置（与 C++ PathTrackerConfig 一一对应）。"""

    cruise_speed_m_s: float = 0.38
    min_approach_speed_m_s: float = 0.125
    decel_m_s2: float = 0.30
    max_lat_accel_m_s2: float = 0.30
    max_vy_ff_m_s: float = 0.24
    lookahead_min_m: float = 0.04
    lookahead_max_m: float = 0.09
    lookahead_vel_gain_s: float = 0.12
    proj_search_window_m: float = 0.80

    kp_xy: float = 2.6
    kd_xy: float = 0.15
    ki_xy: float = 0.45
    max_int_xy_m_s: float = 0.08

    kp_yaw: float = 4.2
    kd_yaw: float = 0.15
    ki_yaw: float = 0.60
    max_int_yaw_rad_s: float = 0.12

    vx_bias_comp_m_s: float = 0.0
    vy_bias_comp_m_s: float = -0.005
    wz_bias_comp_rad_s: float = 0.0
    min_active_cmd_norm: float = 0.115

    max_vx_fwd_m_s: float = 0.55
    max_vx_bwd_m_s: float = 0.30
    max_vy_m_s: float = 0.30
    max_wz_rad_s: float = 0.55
    max_ax_m_s2: float = 1.20
    max_ay_m_s2: float = 1.00
    max_awz_rad_s2: float = 1.80

    goal_pos_tol_m: float = 0.022
    goal_yaw_tol_rad: float = 0.030
    brake_lead_time_s: float = 0.12

    min_confidence: float = 0.25
    odom_timeout_s: float = 0.15
    max_dt_s: float = 0.25
    max_tilt_slow_rad: float = 0.24
    max_tilt_stop_rad: float = 0.45
    # 可配置高速快步态短腾空去抖：
    # - 默认 0（严格关闭），完整保留阶段 3「零支撑当拍停车」安全契约；
    # - 仅在显式配置（1..3，推荐 2 拍=40 ms）且高速巡航、姿态正常、非真悬空时容忍自然短腾空，
    #   超出拍数、低速、倾角异常或真悬空（confidence < max(min_confidence, 0.15)）立刻刹停。
    brief_flight_max_ticks: int = 0
    brief_flight_min_speed_m_s: float = 0.45

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "PathTrackerConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        sec = raw.get("tracker", raw)
        int_fields = {"brief_flight_max_ticks"}
        valid_keys = {f.name for f in fields(cls)}
        kwargs = {
            k: (int(v) if k in int_fields else float(v))
            for k, v in sec.items()
            if k in valid_keys
        }
        return cls(**kwargs)


@dataclass(frozen=True)
class TrackerOutput:
    """单拍全向路径跟踪器输出（可直接转换为 VelocityCmd）。"""

    vx_cmd: float
    vy_cmd: float
    wz_cmd: float
    reached: bool
    saturated: bool
    tracker_status: TrackerStatus
    s_proj: float
    s_remaining: float
    cross_track_error_m: float
    heading_error_rad: float
    dist_to_goal_m: float
    ref_x: float
    ref_y: float
    ref_heading_rad: float
    ref_speed_m_s: float

    @property
    def cmd(self) -> VelocityCmd:
        return VelocityCmd(self.vx_cmd, self.vy_cmd, self.wz_cmd)


def _to_c_tracker_config(cfg: PathTrackerConfig) -> _QncPathTrackerConfig:
    c = _QncPathTrackerConfig()
    c.struct_size = ctypes.sizeof(_QncPathTrackerConfig)
    int_fields = {"brief_flight_max_ticks"}
    for f in fields(PathTrackerConfig):
        val = getattr(cfg, f.name)
        setattr(c, f.name, int(val) if f.name in int_fields else float(val))
    return c


def _fill_c_odom_state(st: LegOdomState, c: _QncLegOdomState) -> None:
    c.struct_size = ctypes.sizeof(_QncLegOdomState)
    c.sim_time_s = float(st.sim_time_s)
    c.initialized = 1 if st.initialized else 0
    c.health = int(st.health)
    c.confidence = float(st.confidence)

    pos = np.ascontiguousarray(st.pos_odom, dtype=np.float64).reshape(3)
    quat = np.ascontiguousarray(st.quat_odom_body_wxyz, dtype=np.float64).reshape(4)
    vo = np.ascontiguousarray(st.vel_odom, dtype=np.float64).reshape(3)
    vb = np.ascontiguousarray(st.vel_body, dtype=np.float64).reshape(3)
    wb = np.ascontiguousarray(st.ang_vel_body, dtype=np.float64).reshape(3)
    ctypes.memmove(c.pos_odom, pos.ctypes.data, 24)
    ctypes.memmove(c.quat_odom_body_wxyz, quat.ctypes.data, 32)
    ctypes.memmove(c.vel_odom, vo.ctypes.data, 24)
    ctypes.memmove(c.vel_body, vb.ctypes.data, 24)
    ctypes.memmove(c.ang_vel_body, wb.ctypes.data, 24)
    for name in ("gyro_bias", "acc_bias", "pose_cov_6x6", "twist_cov_6x6", "stance_prob"):
        target = getattr(c, name)
        values = np.ascontiguousarray(getattr(st, name), dtype=np.float64).reshape(len(target))
        ctypes.memmove(target, values.ctypes.data, values.nbytes)
    c.active_stance_legs = int(st.active_stance_legs)
    c.zupt_active = 1 if st.zupt_active else 0


class CppPathTracker:
    """封装 C++17 50 Hz 全向解耦路径跟踪控制器（严格白名单 LegOdomState + Path2D）。"""

    def __init__(self, cfg: PathTrackerConfig | None = None) -> None:
        self._lib = get_core_lib()
        if cfg is None:
            self._handle = self._lib.qnc_path_tracker_create(None)
        else:
            c_cfg = _to_c_tracker_config(cfg)
            self._handle = self._lib.qnc_path_tracker_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 C++ PathTracker（配置非法或内存不足）")
        self._c_odom = _QncLegOdomState()
        self._c_odom.struct_size = ctypes.sizeof(_QncLegOdomState)
        self._c_out = _QncTrackerOutput()
        self._c_out.struct_size = ctypes.sizeof(_QncTrackerOutput)
        self._bound_path_id: int | None = None
        self._bound_path_ref: Path2D | None = None

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_path_tracker_reset(self._handle)

    def configure(self, cfg: PathTrackerConfig) -> None:
        c_cfg = _to_c_tracker_config(cfg)
        rc = self._lib.qnc_path_tracker_configure(self._handle, ctypes.byref(c_cfg))
        _check_status(self._lib, rc, "PathTracker.configure")

    def _make_zero_output(self, status: TrackerStatus) -> TrackerOutput:
        return TrackerOutput(
            vx_cmd=0.0,
            vy_cmd=0.0,
            wz_cmd=0.0,
            reached=False,
            saturated=False,
            tracker_status=status,
            s_proj=0.0,
            s_remaining=0.0,
            cross_track_error_m=0.0,
            heading_error_rad=0.0,
            dist_to_goal_m=0.0,
            ref_x=0.0,
            ref_y=0.0,
            ref_heading_rad=0.0,
            ref_speed_m_s=0.0,
        )

    def _clear_active_path(self) -> None:
        if self._handle:
            self._lib.qnc_path_tracker_reset(self._handle)
        self._bound_path_id = None
        self._bound_path_ref = None

    def set_path(self, path: Path2D) -> TrackerStatus:
        """
        安装参考路径；若传入空路径（<2 点）或含 NaN/Inf 的非法路径，
        与 C++ 核心一致清除当前激活路径并返回明确安全状态码（不再抛 ValueError）。
        """
        if not isinstance(path, Path2D):
            raise TypeError(f"PathTracker.set_path 仅接受 Path2D，收到: {type(path).__name__}")
        n = path.num_points
        if n < 2:
            self._clear_active_path()
            return TrackerStatus.NO_PATH
        if (
            not math.isfinite(path.total_length)
            or path.total_length <= 0.0
            or not math.isfinite(path.max_abs_curvature)
            or path.max_abs_curvature < 0.0
        ):
            self._clear_active_path()
            return TrackerStatus.SAFETY_STOP_INVALID_INPUT
        buf = (_QncPathPoint2D * n)()
        sz = ctypes.sizeof(_QncPathPoint2D)
        for i, pt in enumerate(path.points):
            if not (
                np.isfinite(pt.x)
                and np.isfinite(pt.y)
                and np.isfinite(pt.s)
                and np.isfinite(pt.tangent_yaw)
                and np.isfinite(pt.heading_yaw)
                and np.isfinite(pt.curvature)
            ):
                self._clear_active_path()
                return TrackerStatus.SAFETY_STOP_INVALID_INPUT
            c_pt = buf[i]
            c_pt.struct_size = sz
            c_pt.x = pt.x
            c_pt.y = pt.y
            c_pt.s = pt.s
            c_pt.tangent_yaw = pt.tangent_yaw
            c_pt.heading_yaw = pt.heading_yaw
            c_pt.curvature = pt.curvature
        rc = self._lib.qnc_path_tracker_set_path(self._handle, buf, n)
        if rc != 0:
            self._clear_active_path()
            return TrackerStatus.SAFETY_STOP_INVALID_INPUT
        self._bound_path_id = id(path)
        self._bound_path_ref = path
        return TrackerStatus.TRACKING

    def track(
        self,
        odom_state: LegOdomState,
        path: Path2D,
        dt: float,
        *,
        odom_age_s: float = 0.0,
    ) -> TrackerOutput:
        """
        单拍 50 Hz 全向跟踪：仅消费白名单 LegOdomState 与 O 系 Path2D。
        空路径/非法非有限路径/安全故障（低置信度/超时/倾角超限/NaN/dt<=0）均与 C++ 核心一致，
        安全返回精确零速 (0.0, 0.0, 0.0) 与明确安全状态码，不抛 ValueError。
        """
        if not isinstance(odom_state, LegOdomState):
            raise TypeError(
                f"PathTracker.track 仅接受白名单 LegOdomState，收到: {type(odom_state).__name__}"
            )
        if not isinstance(path, Path2D):
            raise TypeError(
                f"PathTracker.track 仅接受 Path2D，收到: {type(path).__name__}"
            )
        if self._bound_path_id != id(path) or self._bound_path_ref is not path:
            path_status = self.set_path(path)
            if path_status != TrackerStatus.TRACKING:
                return self._make_zero_output(path_status)

        _fill_c_odom_state(odom_state, self._c_odom)
        self._c_out.struct_size = ctypes.sizeof(_QncTrackerOutput)
        rc = self._lib.qnc_path_tracker_track(
            self._handle,
            ctypes.byref(self._c_odom),
            float(dt),
            float(odom_age_s),
            ctypes.byref(self._c_out),
        )
        # Note: C++ always writes safe (0, 0, 0) into _c_out even on non-kOk status (e.g., NaN / dt<=0)
        out = TrackerOutput(
            vx_cmd=float(self._c_out.vx_cmd),
            vy_cmd=float(self._c_out.vy_cmd),
            wz_cmd=float(self._c_out.wz_cmd),
            reached=bool(self._c_out.reached),
            saturated=bool(self._c_out.saturated),
            tracker_status=TrackerStatus(int(self._c_out.tracker_status)),
            s_proj=float(self._c_out.s_proj),
            s_remaining=float(self._c_out.s_remaining),
            cross_track_error_m=float(self._c_out.cross_track_error_m),
            heading_error_rad=float(self._c_out.heading_error_rad),
            dist_to_goal_m=float(self._c_out.dist_to_goal_m),
            ref_x=float(self._c_out.ref_x),
            ref_y=float(self._c_out.ref_y),
            ref_heading_rad=float(self._c_out.ref_heading_rad),
            ref_speed_m_s=float(self._c_out.ref_speed_m_s),
        )
        if rc != 0:
            # Ensure zero-vel safety stop is always returned rather than crashing on transient bad input
            return out
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_path_tracker_destroy(self._handle)
            self._handle = None
            self._bound_path_id = None
            self._bound_path_ref = None

    def __del__(self) -> None:
        self.close()
