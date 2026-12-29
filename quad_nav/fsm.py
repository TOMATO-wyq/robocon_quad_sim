"""
阶段 5 单关独木桥自主闭环 FSM 与盲区接力 Python 绑定（直连纯 C++17 核心库）。

严格白名单红线：
- step() 仅消费阶段 2 白名单 LegOdomState、规范 12 关节角 q、阶段 4 BridgeTrackState
  及可选白名单 BridgeDeckAheadObs；
- 严禁读取任何 sim 对象、世界位姿、场地 XML 坐标、接触真值或 gt_eval。
"""
from __future__ import annotations

import ctypes
import enum
import hashlib
import math
import struct
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import yaml

from .core_bindings import (
    _QncBridgeDeckObs,
    _QncBridgeFsmConfig,
    _QncBridgeFsmOutput,
    _QncBridgeTrackState,
    _QncLegOdomState,
    _QncPathPoint2D,
    _check_status,
    get_core_lib,
)
from .path import Path2D, PathPoint2D, _alloc_c_path_buffer, _c_buffer_to_path2d
from .track import BridgeTrackState, _fill_full_c_odom_state
from .tracker import PathTrackerConfig, TrackerOutput, TrackerStatus, _to_c_tracker_config
from .types import DepthFrame, ImuSample, LegOdomState, VelocityCmd, make_readonly_copy


class BridgeFsmState(enum.IntEnum):
    SEARCH = 0
    LOCK = 1
    ALIGN = 2
    CROSS = 3
    VERIFY = 4
    NEXT = 5
    HOLD = 6
    REACQUIRE = 7


class BridgeHoldReason(enum.IntEnum):
    NONE = 0
    CLEARANCE_MARGIN_INSUFFICIENT = 1
    ODOM_LOW_CONFIDENCE = 2
    ODOM_TIMEOUT = 3
    ODOM_COV_EXCEEDED = 4
    UNEXPECTED_EARLY_VISION_LOSS = 5
    BLIND_DIST_LIMIT_EXCEEDED = 6
    BLIND_TIME_LIMIT_EXCEEDED = 7
    TILT_EXCEEDED = 8
    INVALID_INPUT = 9
    SUPPORT_LENGTH_INSUFFICIENT = 10


@dataclass(frozen=True)
class BridgeFsmConfig:
    """C++17 BridgeSkillFSM 配置（与 C++ BridgeFsmConfig 一一对应）。"""

    search_speed_m_s: float = 0.24
    search_step_m: float = 0.85
    search_max_dist_m: float = 2.50

    approach_offset_a_m: float = 0.85
    pre_entry_gate_dist_m: float = 0.42
    min_pre_entry_standoff_m: float = 0.22
    align_lat_tol_m: float = 0.015
    align_yaw_tol_rad: float = 0.030
    align_speed_m_s: float = 0.34
    max_align_time_s: float = 8.0
    cross_speed_m_s: float = 0.43
    verify_speed_m_s: float = 0.24
    exit_clear_target_extra_m: float = 0.36
    path_ds_m: float = 0.02
    default_bridge_length_m: float = 3.00
    default_bridge_width_m: float = 0.40

    foot_radius_m: float = 0.024
    foot_contact_pad_m: float = 0.004
    foot_swing_margin_m: float = 0.002
    tracking_margin_m: float = 0.004
    cov_sigma_mult: float = 1.0
    lock_lat_std_m: float = 0.004
    lock_yaw_std_rad: float = 0.006
    min_clearance_margin_m: float = 0.0
    default_blind_dist_m: float = 0.45
    max_brake_decel_m_s2: float = 1.20
    brake_lead_time_s: float = 0.12
    min_support_runway_m: float = 0.20

    reproject_pos_thresh_m: float = 0.015
    reproject_yaw_thresh_deg: float = 1.2
    entrance_freeze_dist_m: float = 0.72
    exit_freeze_dist_m: float = 0.82
    far_edge_alpha_lat: float = 0.28
    far_edge_alpha_yaw: float = 0.20
    far_edge_max_lat_innov_m: float = 0.08
    far_edge_max_yaw_innov_deg: float = 5.0
    exit_alpha_lon: float = 0.65
    exit_max_lon_innov_m: float = 0.20
    min_exit_obs_votes: int = 2

    blind_window_start_m: float = 0.78
    max_early_vision_loss_frames: int = 3
    early_vision_timeout_s: float = 0.25
    allow_reacquire: bool = False
    max_reacquire_attempts: int = 2

    max_blind_dist_m: float = 1.85
    max_blind_time_s: float = 7.0
    max_blind_pos_std_m: float = 0.22
    max_blind_yaw_std_rad: float = 0.16
    min_odom_confidence_align: float = 0.25
    min_odom_confidence_cross: float = 0.03
    max_low_conf_cross_ticks: int = 14
    odom_timeout_s: float = 0.15
    max_tilt_stop_rad: float = 0.55

    rear_foot_clear_margin_m: float = 0.04
    verify_max_tilt_rad: float = 0.16
    verify_max_speed_m_s: float = 0.18
    verify_max_wz_rad_s: float = 0.28
    verify_settle_ticks: int = 4
    align_flythrough_ext_m: float = 0.0
    verify_enter_before_exit_m: float = 0.34

    tracker: PathTrackerConfig = field(default_factory=PathTrackerConfig)

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        tracker_yaml_path: str | Path | None = None,
    ) -> "BridgeFsmConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        sec = dict(raw.get("fsm", raw))
        int_fields = {
            "min_exit_obs_votes",
            "max_early_vision_loss_frames",
            "max_reacquire_attempts",
            "max_low_conf_cross_ticks",
            "verify_settle_ticks",
        }
        bool_fields = {"allow_reacquire"}
        valid_keys = {f.name for f in fields(cls) if f.name != "tracker"}
        kwargs: dict = {}
        for k, v in sec.items():
            if k not in valid_keys:
                continue
            if k in int_fields:
                kwargs[k] = int(v)
            elif k in bool_fields:
                kwargs[k] = bool(v)
            else:
                kwargs[k] = float(v)
        base_tracker = (
            PathTrackerConfig.from_yaml(tracker_yaml_path)
            if tracker_yaml_path is not None
            else PathTrackerConfig()
        )
        if "tracker" in raw and isinstance(raw["tracker"], dict):
            valid_t = {f.name for f in fields(PathTrackerConfig)}
            tracker_int_fields = {"brief_flight_max_ticks"}
            merged_t = {f.name: getattr(base_tracker, f.name) for f in fields(PathTrackerConfig)}
            for k, v in raw["tracker"].items():
                if k in valid_t:
                    merged_t[k] = int(v) if k in tracker_int_fields else float(v)
            kwargs["tracker"] = PathTrackerConfig(**merged_t)
        else:
            kwargs["tracker"] = base_tracker
        return cls(**kwargs)


@dataclass(frozen=True)
class BridgeDeckAheadObs:
    """桥上远边与出口边线白名单视觉观测结果（B_g 重力对齐机体系）。"""

    sim_time_s: float
    valid_frame: bool
    valid_depth_ratio: float
    deck_visible: bool
    lateral_center_bg_m: float
    deck_yaw_bg_rad: float
    measured_width_m: float
    deck_x_min_bg_m: float
    deck_x_max_bg_m: float
    exit_edge_visible: bool
    exit_pos_bg: np.ndarray  # float64 [3]
    confidence: float


@dataclass(frozen=True)
class BridgeFsmOutput:
    """单拍 50 Hz BridgeSkillFSM 输出（速度指令、状态、净空门控、盲区与四足 FK 包络）。"""

    state: BridgeFsmState
    hold_reason: BridgeHoldReason
    vx_cmd: float
    vy_cmd: float
    wz_cmd: float

    entrance_frozen: bool
    exit_locked: bool
    exit_frozen: bool
    blind_mode_active: bool
    clearance_gate_passed: bool
    all_feet_cleared_exit: bool
    skill_completed: bool

    plan_version: int
    exit_obs_votes: int
    early_vision_loss_count: int

    bridge_width_m: float
    bridge_length_m: float
    bridge_axis_yaw_odom: float
    p1_odom: np.ndarray  # float64 [3]
    p2_odom: np.ndarray  # float64 [3]
    p4_odom: np.ndarray  # float64 [3]

    robot_x_in_h_m: float
    robot_y_in_h_m: float
    robot_yaw_in_h_rad: float

    measured_foot_half_width_m: float
    clearance_required_m: float
    clearance_available_m: float
    clearance_margin_m: float
    brake_dist_m: float

    blind_dist_m: float
    blind_time_s: float
    odom_pos_std_m: float
    odom_yaw_std_rad: float

    rear_foot_min_s_past_exit_m: float
    foot_pos_odom: np.ndarray  # float64 [4, 3]
    foot_s_in_h: np.ndarray    # float64 [4]
    foot_t_in_h: np.ndarray    # float64 [4]

    tracker_out: TrackerOutput

    @property
    def cmd(self) -> VelocityCmd:
        return VelocityCmd(self.vx_cmd, self.vy_cmd, self.wz_cmd)

    def digest_bytes(self) -> bytes:
        h = hashlib.sha256()
        h.update(struct.pack(
            "<iidddiiiiiiiiiiddddddddddddd",
            int(self.state),
            int(self.hold_reason),
            self.vx_cmd,
            self.vy_cmd,
            self.wz_cmd,
            1 if self.entrance_frozen else 0,
            1 if self.exit_locked else 0,
            1 if self.exit_frozen else 0,
            1 if self.blind_mode_active else 0,
            1 if self.clearance_gate_passed else 0,
            1 if self.all_feet_cleared_exit else 0,
            1 if self.skill_completed else 0,
            self.plan_version,
            self.exit_obs_votes,
            self.early_vision_loss_count,
            self.bridge_width_m,
            self.bridge_length_m,
            self.bridge_axis_yaw_odom,
            self.robot_x_in_h_m,
            self.robot_y_in_h_m,
            self.robot_yaw_in_h_rad,
            self.measured_foot_half_width_m,
            self.clearance_margin_m,
            self.brake_dist_m,
            self.blind_dist_m,
            self.blind_time_s,
            self.rear_foot_min_s_past_exit_m,
            0.0,
        ))
        h.update(self.p2_odom.tobytes())
        h.update(self.p4_odom.tobytes())
        h.update(self.foot_pos_odom.tobytes())
        return h.digest()


def _to_c_fsm_config(cfg: BridgeFsmConfig) -> _QncBridgeFsmConfig:
    c = _QncBridgeFsmConfig()
    c.struct_size = ctypes.sizeof(_QncBridgeFsmConfig)
    for f in fields(BridgeFsmConfig):
        if f.name == "tracker":
            c.tracker = _to_c_tracker_config(cfg.tracker)
        elif f.name == "allow_reacquire":
            c.allow_reacquire = 1 if cfg.allow_reacquire else 0
        elif f.name in (
            "min_exit_obs_votes",
            "max_early_vision_loss_frames",
            "max_reacquire_attempts",
            "max_low_conf_cross_ticks",
            "verify_settle_ticks",
        ):
            setattr(c, f.name, int(getattr(cfg, f.name)))
        else:
            setattr(c, f.name, float(getattr(cfg, f.name)))
    return c


def _fill_c_track_state(tr: BridgeTrackState, ct: _QncBridgeTrackState) -> None:
    ct.struct_size = ctypes.sizeof(_QncBridgeTrackState)
    ct.track_id = int(tr.track_id)
    ct.state = int(tr.state)
    ct.is_locked = 1 if tr.is_locked else 0
    ct.is_duplicate_frame = 1 if tr.is_duplicate_frame else 0
    ct.last_update_time_s = float(tr.last_update_time_s)
    for attr, arr in (
        ("entrance_odom", tr.entrance_odom),
        ("entrance_bg_pred", tr.entrance_bg_pred),
        ("p1_odom", tr.anchors.p1_odom),
        ("p1_bg", tr.anchors.p1_bg),
        ("p2_odom", tr.anchors.p2_odom),
        ("p2_bg", tr.anchors.p2_bg),
        ("p3_odom", tr.anchors.p3_odom),
        ("p3_bg", tr.anchors.p3_bg),
        ("p4_odom", tr.anchors.p4_odom),
        ("p4_bg", tr.anchors.p4_bg),
    ):
        a3 = np.ascontiguousarray(arr, dtype=np.float64).reshape(3)
        ctypes.memmove(getattr(ct, attr), a3.ctypes.data, 24)
    ct.axis_yaw_odom = float(tr.axis_yaw_odom)
    ct.axis_yaw_bg_pred = float(tr.axis_yaw_bg_pred)
    ct.width_m = float(tr.width_m)
    ct.height_m = float(tr.height_m)
    ct.length_known = 1 if (tr.length_known and tr.length_m is not None) else 0
    ct.length_m = float(tr.length_m) if (tr.length_known and tr.length_m is not None) else float("nan")
    ct.consistent_votes = int(tr.consistent_votes)
    ct.window_count = int(tr.window_count)
    ct.total_hits = int(tr.total_hits)
    ct.consecutive_misses = int(tr.consecutive_misses)
    ct.last_pos_innov_m = float(tr.last_pos_innov_m)
    ct.last_yaw_innov_deg = float(tr.last_yaw_innov_deg)
    ct.confidence = float(tr.confidence)
    ct.p1_valid = 1 if tr.anchors.p1_valid else 0
    ct.p2_valid = 1 if tr.anchors.p2_valid else 0
    ct.p3_valid = 1 if tr.anchors.p3_valid else 0
    ct.p4_valid = 1 if tr.anchors.p4_valid else 0


def _fill_c_deck_obs(obs: BridgeDeckAheadObs, co: _QncBridgeDeckObs) -> None:
    co.struct_size = ctypes.sizeof(_QncBridgeDeckObs)
    co.sim_time_s = float(obs.sim_time_s)
    co.valid_frame = 1 if obs.valid_frame else 0
    co.valid_depth_ratio = float(obs.valid_depth_ratio)
    co.deck_visible = 1 if obs.deck_visible else 0
    co.lateral_center_bg_m = float(obs.lateral_center_bg_m)
    co.deck_yaw_bg_rad = float(obs.deck_yaw_bg_rad)
    co.measured_width_m = float(obs.measured_width_m)
    co.deck_x_min_bg_m = float(obs.deck_x_min_bg_m)
    co.deck_x_max_bg_m = float(obs.deck_x_max_bg_m)
    co.exit_edge_visible = 1 if obs.exit_edge_visible else 0
    ep = np.ascontiguousarray(obs.exit_pos_bg, dtype=np.float64).reshape(3)
    ctypes.memmove(co.exit_pos_bg, ep.ctypes.data, 24)
    co.confidence = float(obs.confidence)


def _from_c_deck_obs(co: _QncBridgeDeckObs) -> BridgeDeckAheadObs:
    return BridgeDeckAheadObs(
        sim_time_s=float(co.sim_time_s),
        valid_frame=bool(co.valid_frame),
        valid_depth_ratio=float(co.valid_depth_ratio),
        deck_visible=bool(co.deck_visible),
        lateral_center_bg_m=float(co.lateral_center_bg_m),
        deck_yaw_bg_rad=float(co.deck_yaw_bg_rad),
        measured_width_m=float(co.measured_width_m),
        deck_x_min_bg_m=float(co.deck_x_min_bg_m),
        deck_x_max_bg_m=float(co.deck_x_max_bg_m),
        exit_edge_visible=bool(co.exit_edge_visible),
        exit_pos_bg=make_readonly_copy(np.ctypeslib.as_array(co.exit_pos_bg), np.float64),
        confidence=float(co.confidence),
    )


def _from_c_fsm_output(cf: _QncBridgeFsmOutput) -> BridgeFsmOutput:
    ct = cf.tracker_out
    tr_out = TrackerOutput(
        vx_cmd=float(ct.vx_cmd),
        vy_cmd=float(ct.vy_cmd),
        wz_cmd=float(ct.wz_cmd),
        reached=bool(ct.reached),
        saturated=bool(ct.saturated),
        tracker_status=TrackerStatus(int(ct.tracker_status)),
        s_proj=float(ct.s_proj),
        s_remaining=float(ct.s_remaining),
        cross_track_error_m=float(ct.cross_track_error_m),
        heading_error_rad=float(ct.heading_error_rad),
        dist_to_goal_m=float(ct.dist_to_goal_m),
        ref_x=float(ct.ref_x),
        ref_y=float(ct.ref_y),
        ref_heading_rad=float(ct.ref_heading_rad),
        ref_speed_m_s=float(ct.ref_speed_m_s),
    )
    return BridgeFsmOutput(
        state=BridgeFsmState(int(cf.state)),
        hold_reason=BridgeHoldReason(int(cf.hold_reason)),
        vx_cmd=float(cf.vx_cmd),
        vy_cmd=float(cf.vy_cmd),
        wz_cmd=float(cf.wz_cmd),
        entrance_frozen=bool(cf.entrance_frozen),
        exit_locked=bool(cf.exit_locked),
        exit_frozen=bool(cf.exit_frozen),
        blind_mode_active=bool(cf.blind_mode_active),
        clearance_gate_passed=bool(cf.clearance_gate_passed),
        all_feet_cleared_exit=bool(cf.all_feet_cleared_exit),
        skill_completed=bool(cf.skill_completed),
        plan_version=int(cf.plan_version),
        exit_obs_votes=int(cf.exit_obs_votes),
        early_vision_loss_count=int(cf.early_vision_loss_count),
        bridge_width_m=float(cf.bridge_width_m),
        bridge_length_m=float(cf.bridge_length_m),
        bridge_axis_yaw_odom=float(cf.bridge_axis_yaw_odom),
        p1_odom=make_readonly_copy(np.ctypeslib.as_array(cf.p1_odom), np.float64),
        p2_odom=make_readonly_copy(np.ctypeslib.as_array(cf.p2_odom), np.float64),
        p4_odom=make_readonly_copy(np.ctypeslib.as_array(cf.p4_odom), np.float64),
        robot_x_in_h_m=float(cf.robot_x_in_h_m),
        robot_y_in_h_m=float(cf.robot_y_in_h_m),
        robot_yaw_in_h_rad=float(cf.robot_yaw_in_h_rad),
        measured_foot_half_width_m=float(cf.measured_foot_half_width_m),
        clearance_required_m=float(cf.clearance_required_m),
        clearance_available_m=float(cf.clearance_available_m),
        clearance_margin_m=float(cf.clearance_margin_m),
        brake_dist_m=float(cf.brake_dist_m),
        blind_dist_m=float(cf.blind_dist_m),
        blind_time_s=float(cf.blind_time_s),
        odom_pos_std_m=float(cf.odom_pos_std_m),
        odom_yaw_std_rad=float(cf.odom_yaw_std_rad),
        rear_foot_min_s_past_exit_m=float(cf.rear_foot_min_s_past_exit_m),
        foot_pos_odom=make_readonly_copy(np.ctypeslib.as_array(cf.foot_pos_odom).reshape(4, 3), np.float64),
        foot_s_in_h=make_readonly_copy(np.ctypeslib.as_array(cf.foot_s_in_h), np.float64),
        foot_t_in_h=make_readonly_copy(np.ctypeslib.as_array(cf.foot_t_in_h), np.float64),
        tracker_out=tr_out,
    )


def observe_bridge_deck_ahead_cpp(
    depth_frame: DepthFrame,
    imu_or_quat: ImuSample | np.ndarray,
    *,
    expected_width_m: float = 0.40,
    expected_height_m: float = 0.10,
    expected_yaw_bg_rad: float = 0.0,
    expected_lat_bg_m: float = 0.0,
) -> BridgeDeckAheadObs:
    """调用纯 C++17 桥上远边与出口边线观测器（严格白名单 DepthFrame + 消偏航 IMU）。"""
    if not isinstance(depth_frame, DepthFrame):
        raise TypeError(f"observe_bridge_deck_ahead_cpp 仅接受 DepthFrame，收到: {type(depth_frame).__name__}")
    lib = get_core_lib()
    q_arr = (
        np.ascontiguousarray(imu_or_quat.quat_wxyz, dtype=np.float64).reshape(4)
        if isinstance(imu_or_quat, ImuSample)
        else np.ascontiguousarray(imu_or_quat, dtype=np.float64).reshape(4)
    )
    depth = np.ascontiguousarray(depth_frame.depth_m, dtype=np.float32)
    mask_u8 = np.ascontiguousarray(depth_frame.valid_mask, dtype=np.uint8)
    K = np.ascontiguousarray(depth_frame.K, dtype=np.float64).reshape(9)
    T_bc = np.ascontiguousarray(depth_frame.T_BC, dtype=np.float64).reshape(16)

    c_obs = _QncBridgeDeckObs()
    c_obs.struct_size = ctypes.sizeof(_QncBridgeDeckObs)
    rc = lib.qnc_observe_bridge_deck_ahead(
        float(depth_frame.sim_time_s),
        int(depth_frame.step_index),
        depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(depth_frame.width),
        int(depth_frame.height),
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        T_bc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(expected_width_m),
        float(expected_height_m),
        float(expected_yaw_bg_rad),
        float(expected_lat_bg_m),
        ctypes.byref(c_obs),
    )
    _check_status(lib, rc, "observe_bridge_deck_ahead")
    return _from_c_deck_obs(c_obs)


class CppBridgeSkillFSM:
    """封装纯 C++17 单关独木桥有限状态机 BridgeSkillFSM（严格白名单接口）。"""

    def __init__(self, cfg: BridgeFsmConfig | None = None) -> None:
        self._lib = get_core_lib()
        if cfg is None:
            self._handle = self._lib.qnc_bridge_fsm_create(None)
        else:
            c_cfg = _to_c_fsm_config(cfg)
            self._handle = self._lib.qnc_bridge_fsm_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 C++ BridgeSkillFSM（配置非法或内存不足）")
        self._c_odom = _QncLegOdomState()
        self._c_odom.struct_size = ctypes.sizeof(_QncLegOdomState)
        self._c_tr = _QncBridgeTrackState()
        self._c_tr.struct_size = ctypes.sizeof(_QncBridgeTrackState)
        self._c_obs = _QncBridgeDeckObs()
        self._c_obs.struct_size = ctypes.sizeof(_QncBridgeDeckObs)
        self._c_out = _QncBridgeFsmOutput()
        self._c_out.struct_size = ctypes.sizeof(_QncBridgeFsmOutput)

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_bridge_fsm_reset(self._handle)

    def configure(self, cfg: BridgeFsmConfig) -> None:
        c_cfg = _to_c_fsm_config(cfg)
        rc = self._lib.qnc_bridge_fsm_configure(self._handle, ctypes.byref(c_cfg))
        _check_status(self._lib, rc, "BridgeSkillFSM.configure")

    def step(
        self,
        *,
        sim_time_s: float,
        odom_state: LegOdomState,
        q_joints: np.ndarray,
        odom_age_s: float = 0.0,
        track: BridgeTrackState | None = None,
        has_new_vision_frame: bool = False,
        vision_frame_valid: bool = False,
        deck_obs: BridgeDeckAheadObs | None = None,
    ) -> BridgeFsmOutput:
        if not isinstance(odom_state, LegOdomState):
            raise TypeError(f"BridgeSkillFSM.step 仅接受白名单 LegOdomState，收到: {type(odom_state).__name__}")
        q_arr = np.ascontiguousarray(q_joints, dtype=np.float64).reshape(12)
        _fill_full_c_odom_state(odom_state, self._c_odom)

        tr_ptr = None
        if track is not None:
            if not isinstance(track, BridgeTrackState):
                raise TypeError(f"track 必须为 BridgeTrackState，收到: {type(track).__name__}")
            _fill_c_track_state(track, self._c_tr)
            tr_ptr = ctypes.byref(self._c_tr)

        obs_ptr = None
        if deck_obs is not None:
            if not isinstance(deck_obs, BridgeDeckAheadObs):
                raise TypeError(f"deck_obs 必须为 BridgeDeckAheadObs，收到: {type(deck_obs).__name__}")
            _fill_c_deck_obs(deck_obs, self._c_obs)
            obs_ptr = ctypes.byref(self._c_obs)

        self._c_out.struct_size = ctypes.sizeof(_QncBridgeFsmOutput)
        rc = self._lib.qnc_bridge_fsm_step(
            self._handle,
            float(sim_time_s),
            ctypes.byref(self._c_odom),
            float(odom_age_s),
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tr_ptr,
            1 if has_new_vision_frame else 0,
            1 if vision_frame_valid else 0,
            obs_ptr,
            ctypes.byref(self._c_out),
        )
        _check_status(self._lib, rc, "BridgeSkillFSM.step")
        return _from_c_fsm_output(self._c_out)

    def get_active_path(self) -> Path2D | None:
        n_c = ctypes.c_uint64(0)
        tot_c = ctypes.c_double(0.0)
        rc = self._lib.qnc_bridge_fsm_get_active_path(
            self._handle, None, 0, ctypes.byref(n_c), ctypes.byref(tot_c)
        )
        _check_status(self._lib, rc, "BridgeSkillFSM.get_active_path(query)")
        n = int(n_c.value)
        if n < 2:
            return None
        buf = _alloc_c_path_buffer(n)
        rc = self._lib.qnc_bridge_fsm_get_active_path(
            self._handle, buf, n, ctypes.byref(n_c), ctypes.byref(tot_c)
        )
        _check_status(self._lib, rc, "BridgeSkillFSM.get_active_path(copy)")
        return _c_buffer_to_path2d(buf, n, float(tot_c.value))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_bridge_fsm_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
