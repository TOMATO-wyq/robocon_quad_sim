"""
阶段 4 odom 下多帧逐字段时序锁点 Python 绑定（直连纯 C++17 ObstacleTrackBank）。

严格白名单红线：
- 仅消费单帧 BridgeDetectionResult 与阶段 2 白名单 LegOdomState(t_capture)；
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
    _QncBridgeTrackState,
    _QncLegOdomState,
    _QncObstacleTrackConfig,
    _check_status,
    _from_c_leg_odom_state,
    get_core_lib,
)
from .detect_bridge import BridgeDetectionResult, _fill_c_bridge_detection
from .types import LegOdomState, make_readonly_copy


class TrackState(enum.IntEnum):
    NONE = 0
    TENTATIVE = 1
    LOCKED = 2
    LOST = 3


@dataclass(frozen=True)
class ObstacleTrackConfig:
    """C++17 odom 多帧时序锁点配置（与 C++ ObstacleTrackConfig 一一对应）。"""

    window_size: int = 6
    min_consistent_votes: int = 4
    max_pos_innov_m: float = 0.05
    max_z_innov_m: float = 0.06
    max_yaw_innov_deg: float = 5.0
    max_width_innov_m: float = 0.05
    max_height_innov_m: float = 0.04
    max_odom_pos_var_m2: float = 0.09
    max_odom_yaw_var_rad2: float = 0.09
    min_odom_confidence: float = 0.30
    max_odom_age_s: float = 0.10
    smooth_alpha_pos: float = 0.25
    smooth_alpha_yaw: float = 0.25
    smooth_alpha_dim: float = 0.20
    approach_offset_a_m: float = 0.45
    min_length_votes: int = 2
    max_tentative_misses: int = 4
    max_locked_misses: int = 25
    odom_buffer_capacity: int = 256

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "ObstacleTrackConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        sec = raw.get("track_bank", raw)
        int_fields = {
            "window_size",
            "min_consistent_votes",
            "min_length_votes",
            "max_tentative_misses",
            "max_locked_misses",
            "odom_buffer_capacity",
        }
        valid_keys = {f.name for f in fields(cls)}
        kwargs = {}
        for k, v in sec.items():
            if k not in valid_keys:
                continue
            kwargs[k] = int(v) if k in int_fields else float(v)
        return cls(**kwargs)


@dataclass(frozen=True)
class BridgeAnchorSet:
    """障碍局部系 H 锚点集：P1=(-a,0), P2=(0,0), P3=(L/2,0), P4=(L,0)（出口未见时 P3/P4 无效）。"""

    p1_valid: bool
    p1_odom: np.ndarray   # float64 [3]
    p1_bg: np.ndarray     # float64 [3]

    p2_valid: bool
    p2_odom: np.ndarray   # float64 [3]
    p2_bg: np.ndarray     # float64 [3]

    p3_valid: bool
    p3_odom: np.ndarray   # float64 [3]
    p3_bg: np.ndarray     # float64 [3]

    p4_valid: bool
    p4_odom: np.ndarray   # float64 [3]
    p4_bg: np.ndarray     # float64 [3]


@dataclass(frozen=True)
class BridgeTrackState:
    """odom 系下多帧锁点输出（含当前 B_g 预测投影与 H 系锚点 P1–P4）。"""

    track_id: int
    state: TrackState
    is_locked: bool
    is_duplicate_frame: bool
    last_update_time_s: float

    entrance_odom: np.ndarray      # float64 [3]
    axis_yaw_odom: float
    entrance_bg_pred: np.ndarray   # float64 [3]
    axis_yaw_bg_pred: float

    width_m: float
    height_m: float
    length_known: bool
    length_m: float | None

    consistent_votes: int
    window_count: int
    total_hits: int
    consecutive_misses: int
    last_pos_innov_m: float
    last_yaw_innov_deg: float
    confidence: float
    anchors: BridgeAnchorSet

    def digest_bytes(self) -> bytes:
        h = hashlib.sha256()
        len_val = float(self.length_m) if (self.length_known and self.length_m is not None) else -1.0
        h.update(struct.pack(
            "<iiiiddddddidiiiiiddd",
            self.track_id,
            int(self.state),
            1 if self.is_locked else 0,
            1 if self.is_duplicate_frame else 0,
            self.last_update_time_s,
            self.axis_yaw_odom,
            self.axis_yaw_bg_pred,
            self.width_m,
            self.height_m,
            len_val,
            1 if self.length_known else 0,
            self.confidence,
            self.consistent_votes,
            self.window_count,
            self.total_hits,
            self.consecutive_misses,
            1 if self.anchors.p3_valid else 0,
            self.last_pos_innov_m,
            self.last_yaw_innov_deg,
            0.0,
        ))
        h.update(self.entrance_odom.tobytes())
        h.update(self.entrance_bg_pred.tobytes())
        h.update(self.anchors.p1_odom.tobytes())
        h.update(self.anchors.p2_odom.tobytes())
        return h.digest()


def _to_c_track_config(cfg: ObstacleTrackConfig) -> _QncObstacleTrackConfig:
    c = _QncObstacleTrackConfig()
    c.struct_size = ctypes.sizeof(_QncObstacleTrackConfig)
    c.window_size = int(cfg.window_size)
    c.min_consistent_votes = int(cfg.min_consistent_votes)
    c.max_pos_innov_m = float(cfg.max_pos_innov_m)
    c.max_z_innov_m = float(cfg.max_z_innov_m)
    c.max_yaw_innov_deg = float(cfg.max_yaw_innov_deg)
    c.max_width_innov_m = float(cfg.max_width_innov_m)
    c.max_height_innov_m = float(cfg.max_height_innov_m)
    c.max_odom_pos_var_m2 = float(cfg.max_odom_pos_var_m2)
    c.max_odom_yaw_var_rad2 = float(cfg.max_odom_yaw_var_rad2)
    c.min_odom_confidence = float(cfg.min_odom_confidence)
    c.max_odom_age_s = float(cfg.max_odom_age_s)
    c.smooth_alpha_pos = float(cfg.smooth_alpha_pos)
    c.smooth_alpha_yaw = float(cfg.smooth_alpha_yaw)
    c.smooth_alpha_dim = float(cfg.smooth_alpha_dim)
    c.approach_offset_a_m = float(cfg.approach_offset_a_m)
    c.min_length_votes = int(cfg.min_length_votes)
    c.max_tentative_misses = int(cfg.max_tentative_misses)
    c.max_locked_misses = int(cfg.max_locked_misses)
    c.odom_buffer_capacity = int(cfg.odom_buffer_capacity)
    return c


def _fill_full_c_odom_state(st: LegOdomState, c: _QncLegOdomState) -> None:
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
    gb = np.ascontiguousarray(st.gyro_bias, dtype=np.float64).reshape(3)
    ab = np.ascontiguousarray(st.acc_bias, dtype=np.float64).reshape(3)
    pcov = np.ascontiguousarray(st.pose_cov_6x6, dtype=np.float64).reshape(36)
    tcov = np.ascontiguousarray(st.twist_cov_6x6, dtype=np.float64).reshape(36)
    sp = np.ascontiguousarray(st.stance_prob, dtype=np.float64).reshape(4)

    ctypes.memmove(c.pos_odom, pos.ctypes.data, 24)
    ctypes.memmove(c.quat_odom_body_wxyz, quat.ctypes.data, 32)
    ctypes.memmove(c.vel_odom, vo.ctypes.data, 24)
    ctypes.memmove(c.vel_body, vb.ctypes.data, 24)
    ctypes.memmove(c.ang_vel_body, wb.ctypes.data, 24)
    ctypes.memmove(c.gyro_bias, gb.ctypes.data, 24)
    ctypes.memmove(c.acc_bias, ab.ctypes.data, 24)
    ctypes.memmove(c.pose_cov_6x6, pcov.ctypes.data, 288)
    ctypes.memmove(c.twist_cov_6x6, tcov.ctypes.data, 288)
    ctypes.memmove(c.stance_prob, sp.ctypes.data, 32)
    c.active_stance_legs = int(st.active_stance_legs)
    c.zupt_active = 1 if st.zupt_active else 0


def _from_c_track_state(ct: _QncBridgeTrackState) -> BridgeTrackState:
    len_known = bool(ct.length_known) and math.isfinite(float(ct.length_m))
    anchors = BridgeAnchorSet(
        p1_valid=bool(ct.p1_valid),
        p1_odom=make_readonly_copy(np.ctypeslib.as_array(ct.p1_odom), np.float64),
        p1_bg=make_readonly_copy(np.ctypeslib.as_array(ct.p1_bg), np.float64),
        p2_valid=bool(ct.p2_valid),
        p2_odom=make_readonly_copy(np.ctypeslib.as_array(ct.p2_odom), np.float64),
        p2_bg=make_readonly_copy(np.ctypeslib.as_array(ct.p2_bg), np.float64),
        p3_valid=bool(ct.p3_valid),
        p3_odom=make_readonly_copy(np.ctypeslib.as_array(ct.p3_odom), np.float64),
        p3_bg=make_readonly_copy(np.ctypeslib.as_array(ct.p3_bg), np.float64),
        p4_valid=bool(ct.p4_valid),
        p4_odom=make_readonly_copy(np.ctypeslib.as_array(ct.p4_odom), np.float64),
        p4_bg=make_readonly_copy(np.ctypeslib.as_array(ct.p4_bg), np.float64),
    )
    return BridgeTrackState(
        track_id=int(ct.track_id),
        state=TrackState(int(ct.state)),
        is_locked=bool(ct.is_locked),
        is_duplicate_frame=bool(ct.is_duplicate_frame),
        last_update_time_s=float(ct.last_update_time_s),
        entrance_odom=make_readonly_copy(np.ctypeslib.as_array(ct.entrance_odom), np.float64),
        axis_yaw_odom=float(ct.axis_yaw_odom),
        entrance_bg_pred=make_readonly_copy(np.ctypeslib.as_array(ct.entrance_bg_pred), np.float64),
        axis_yaw_bg_pred=float(ct.axis_yaw_bg_pred),
        width_m=float(ct.width_m),
        height_m=float(ct.height_m),
        length_known=len_known,
        length_m=float(ct.length_m) if len_known else None,
        consistent_votes=int(ct.consistent_votes),
        window_count=int(ct.window_count),
        total_hits=int(ct.total_hits),
        consecutive_misses=int(ct.consecutive_misses),
        last_pos_innov_m=float(ct.last_pos_innov_m),
        last_yaw_innov_deg=float(ct.last_yaw_innov_deg),
        confidence=float(ct.confidence),
        anchors=anchors,
    )


class CppObstacleTrackBank:
    """封装 C++17 odom 下多帧逐字段时序锁点库（仅消费白名单 BridgeDetectionResult + LegOdomState）。"""

    def __init__(self, cfg: ObstacleTrackConfig | None = None) -> None:
        self._lib = get_core_lib()
        if cfg is None:
            self._handle = self._lib.qnc_obstacle_track_bank_create(None)
        else:
            c_cfg = _to_c_track_config(cfg)
            self._handle = self._lib.qnc_obstacle_track_bank_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 C++ ObstacleTrackBank（配置非法或内存不足）")
        self._c_odom = _QncLegOdomState()
        self._c_odom.struct_size = ctypes.sizeof(_QncLegOdomState)
        self._c_det = _QncBridgeDetection()
        self._c_det.struct_size = ctypes.sizeof(_QncBridgeDetection)
        self._c_tr = _QncBridgeTrackState()
        self._c_tr.struct_size = ctypes.sizeof(_QncBridgeTrackState)

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_obstacle_track_bank_reset(self._handle)

    def configure(self, cfg: ObstacleTrackConfig) -> None:
        c_cfg = _to_c_track_config(cfg)
        rc = self._lib.qnc_obstacle_track_bank_configure(self._handle, ctypes.byref(c_cfg))
        _check_status(self._lib, rc, "ObstacleTrackBank.configure")

    def push_odom(self, odom_state: LegOdomState) -> None:
        if not isinstance(odom_state, LegOdomState):
            raise TypeError(f"push_odom 仅接受白名单 LegOdomState，收到: {type(odom_state).__name__}")
        _fill_full_c_odom_state(odom_state, self._c_odom)
        rc = self._lib.qnc_obstacle_track_bank_push_odom(self._handle, ctypes.byref(self._c_odom))
        _check_status(self._lib, rc, "ObstacleTrackBank.push_odom")

    def interpolate_odom(self, t_capture_s: float) -> LegOdomState:
        out_c = _QncLegOdomState()
        out_c.struct_size = ctypes.sizeof(_QncLegOdomState)
        rc = self._lib.qnc_obstacle_track_bank_interpolate_odom(
            self._handle, float(t_capture_s), ctypes.byref(out_c)
        )
        _check_status(self._lib, rc, "ObstacleTrackBank.interpolate_odom")
        return _from_c_leg_odom_state(out_c)

    def update(
        self,
        detection: BridgeDetectionResult,
        odom_at_capture: LegOdomState,
    ) -> BridgeTrackState:
        if not isinstance(detection, BridgeDetectionResult):
            raise TypeError(f"update 仅接受 BridgeDetectionResult，收到: {type(detection).__name__}")
        if not isinstance(odom_at_capture, LegOdomState):
            raise TypeError(f"update 仅接受白名单 LegOdomState，收到: {type(odom_at_capture).__name__}")
        _fill_c_bridge_detection(detection, self._c_det)
        _fill_full_c_odom_state(odom_at_capture, self._c_odom)
        self._c_tr.struct_size = ctypes.sizeof(_QncBridgeTrackState)
        rc = self._lib.qnc_obstacle_track_bank_update(
            self._handle,
            ctypes.byref(self._c_det),
            ctypes.byref(self._c_odom),
            ctypes.byref(self._c_tr),
        )
        # Status::kDuplicateDepthTimestamp == 8 -> return predicted projection without voting
        if rc == 8:
            return _from_c_track_state(self._c_tr)
        _check_status(self._lib, rc, "ObstacleTrackBank.update")
        return _from_c_track_state(self._c_tr)

    def update_from_buffer(self, detection: BridgeDetectionResult) -> BridgeTrackState:
        if not isinstance(detection, BridgeDetectionResult):
            raise TypeError(f"update_from_buffer 仅接受 BridgeDetectionResult，收到: {type(detection).__name__}")
        _fill_c_bridge_detection(detection, self._c_det)
        self._c_tr.struct_size = ctypes.sizeof(_QncBridgeTrackState)
        rc = self._lib.qnc_obstacle_track_bank_update_from_buffer(
            self._handle,
            ctypes.byref(self._c_det),
            ctypes.byref(self._c_tr),
        )
        if rc == 8:
            return _from_c_track_state(self._c_tr)
        _check_status(self._lib, rc, "ObstacleTrackBank.update_from_buffer")
        return _from_c_track_state(self._c_tr)

    def predict_for_odom(
        self,
        current_odom: LegOdomState,
        R_bg_b: np.ndarray | None = None,
    ) -> BridgeTrackState:
        if not isinstance(current_odom, LegOdomState):
            raise TypeError(f"predict_for_odom 仅接受白名单 LegOdomState，收到: {type(current_odom).__name__}")
        _fill_full_c_odom_state(current_odom, self._c_odom)
        self._c_tr.struct_size = ctypes.sizeof(_QncBridgeTrackState)
        r_ptr = None
        if R_bg_b is not None:
            r_arr = np.ascontiguousarray(R_bg_b, dtype=np.float64).reshape(9)
            r_ptr = r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = self._lib.qnc_obstacle_track_bank_predict_for_odom(
            self._handle,
            ctypes.byref(self._c_odom),
            r_ptr,
            ctypes.byref(self._c_tr),
        )
        _check_status(self._lib, rc, "ObstacleTrackBank.predict_for_odom")
        return _from_c_track_state(self._c_tr)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_obstacle_track_bank_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
