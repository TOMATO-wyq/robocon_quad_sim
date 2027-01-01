"""
阶段 6：全赛道多障碍 C++17 检测器、单关技能 FSM 与顶层 MissionManager Python 白名单封装。

严格红线：
- 所有几何检测、互斥竞争拟合、绕桩样条规划、后足清线与多关任务状态机全部由同一份 C++17 核心库执行；
- 仅消费白名单 SensorPacket / DepthFrame / ImuSample / LegOdomState / q[12]；严禁接触 sim 或 gt_eval。
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from .core_bindings import (
    _QncActionFeedback,
    _QncActionRequest,
    _QncExtObstacleDetection,
    _QncExtObstacleDetectorConfig,
    _QncLegOdomState,
    _QncMissionCourseConfig,
    _QncMissionOutput,
    _QncMissionStageLog,
    _QncMissionStageSpec,
    _QncPathPoint2D,
    _QncPoleSlalomDetection,
    _QncPoleSlalomDetectorConfig,
    _QncPoleSlalomFsmConfig,
    _QncPoleSlalomFsmOutput,
    _QncRampStairsDetection,
    _QncRampStairsDetectorConfig,
    _QncRampStairsFsmConfig,
    _QncRampStairsFsmOutput,
    _QncRoughPitDetection,
    _QncRoughPitGeometry,
    _QncRoughPitDetectorConfig,
    _QncRoughPitFsmConfig,
    _QncRoughPitFsmOutput,
    _check_status,
    get_core_lib,
)
from .detect_bridge import EvidenceStatus
from .fsm import BridgeFsmState, BridgeHoldReason
from .path import Path2D, PathPoint2D, _c_buffer_to_path2d
from .types import DepthFrame, ImuSample, LegOdomState, SensorPacket, VelocityCmd


class PoleSlalomCurveMode(IntEnum):
    LEGACY_WIDE = 0
    TIGHT_TANGENT = 1

    @classmethod
    def from_value(cls, v: Any) -> "PoleSlalomCurveMode":
        if isinstance(v, cls):
            return v
        if isinstance(v, str):
            key = v.strip().lower()
            if key in ("legacy", "legacy_wide", "wide", "0"):
                return cls.LEGACY_WIDE
            if key in ("tight", "tight_tangent", "tangent", "1"):
                return cls.TIGHT_TANGENT
            raise ValueError(f"未知绕桩曲线模式: {v}")
        return cls(int(v))


class ObstacleType(IntEnum):
    UNKNOWN = 0
    NARROW_BRIDGE = 1
    POLE_SLALOM = 2
    RAMP = 3
    STAIRS = 4
    ROUGH_PIT = 5
    HIGH_WALL = 6
    LIMIT_FRAME = 7
    PLATFORM_GAP = 8
    STEPPING_STONES = 9
    TIRE_ARRAY = 10

    @classmethod
    def from_name(cls, name: str) -> "ObstacleType":
        mapping = {
            "unknown": cls.UNKNOWN,
            "narrow_bridge": cls.NARROW_BRIDGE,
            "l_piles_slalom": cls.POLE_SLALOM,
            "pole_slalom": cls.POLE_SLALOM,
            "ramp": cls.RAMP,
            "stairs": cls.STAIRS,
            "rough_pit": cls.ROUGH_PIT,
            "high_wall": cls.HIGH_WALL,
            "limit_frame": cls.LIMIT_FRAME,
            "platform_gap": cls.PLATFORM_GAP,
            "stepping_stones": cls.STEPPING_STONES,
            "tire_array": cls.TIRE_ARRAY,
        }
        key = str(name).strip().lower()
        if key not in mapping:
            raise ValueError(f"未知障碍物类型: {name}")
        return mapping[key]


class ActionGateLabel(IntEnum):
    PASSABLE_WALK = 0
    ACTION_CROUCH = 1
    ACTION_JUMP = 2
    ACTION_FOOTHOLD = 3
    HOLD_UNKNOWN = 4


class MissionState(IntEnum):
    IDLE = 0
    RUNNING_STAGE = 1
    STAGE_TRANSITION = 2
    MISSION_COMPLETE = 3
    CAPABILITY_HOLD = 4
    SAFETY_HOLD = 5
    FAILED = 6
    PRE_STAGE_ALIGN = 7
    TRANSITION_SEARCH = 8


class MissionFailureAttribution(IntEnum):
    NONE = 0
    VISION_FAIL = 1
    ODOM_DRIFT = 2
    TRACKER_SAT = 3
    CAPABILITY_GATE = 4
    GAIT_FAIL = 5
    TIMEOUT = 6

    @property
    def label(self) -> str:
        return {
            0: "none",
            1: "vision_fail",
            2: "odom_drift",
            3: "tracker_sat",
            4: "gait_capability_gap",
            5: "gait_fail",
            6: "timeout",
        }[int(self)]


def _prep_depth_buffers(frame: DepthFrame, imu: ImuSample):
    depth_c = np.ascontiguousarray(frame.depth_m, dtype=np.float32)
    mask_c = np.ascontiguousarray(frame.valid_mask, dtype=np.uint8)
    K_c = np.ascontiguousarray(frame.K, dtype=np.float64).reshape(9)
    T_c = np.ascontiguousarray(frame.T_BC, dtype=np.float64).reshape(16)
    q_c = np.ascontiguousarray(imu.quat_wxyz, dtype=np.float64).reshape(4)
    return depth_c, mask_c, K_c, T_c, q_c


def _to_c_leg_odom_state(st: LegOdomState) -> _QncLegOdomState:
    c = _QncLegOdomState()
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
    pc = np.ascontiguousarray(st.pose_cov_6x6, dtype=np.float64).reshape(36)
    tc = np.ascontiguousarray(st.twist_cov_6x6, dtype=np.float64).reshape(36)
    sp = np.ascontiguousarray(st.stance_prob, dtype=np.float64).reshape(4)
    ctypes.memmove(c.pos_odom, pos.ctypes.data, 24)
    ctypes.memmove(c.quat_odom_body_wxyz, quat.ctypes.data, 32)
    ctypes.memmove(c.vel_odom, vo.ctypes.data, 24)
    ctypes.memmove(c.vel_body, vb.ctypes.data, 24)
    ctypes.memmove(c.ang_vel_body, wb.ctypes.data, 24)
    ctypes.memmove(c.gyro_bias, gb.ctypes.data, 24)
    ctypes.memmove(c.acc_bias, ab.ctypes.data, 24)
    ctypes.memmove(c.pose_cov_6x6, pc.ctypes.data, 288)
    ctypes.memmove(c.twist_cov_6x6, tc.ctypes.data, 288)
    ctypes.memmove(c.stance_prob, sp.ctypes.data, 32)
    c.active_stance_legs = int(st.active_stance_legs)
    c.zupt_active = 1 if st.zupt_active else 0
    return c


@dataclass(frozen=True)
class PoleSlalomDetection:
    sim_time_s: float
    is_duplicate_frame: bool
    verdict: EvidenceStatus
    action_gate: ActionGateLabel
    num_poles: int
    pole_centers_bg: np.ndarray  # [N, 2]
    pole_radii_m: np.ndarray     # [N]
    pole_heights_m: np.ndarray   # [N]
    pole_arc_deg: np.ndarray     # [N]
    l_graph_valid: bool
    corner_detected: bool
    corner_pole_index: int
    upstream_clear_verified: bool
    l_origin_bg: np.ndarray
    long_arm_yaw_bg: float
    short_arm_yaw_bg: float
    measured_pitch_m: float
    circles_source: int
    circle_a_valid: bool
    circle_a_bg: np.ndarray
    circle_b_valid: bool
    circle_b_bg: np.ndarray
    circle_c_valid: bool
    circle_c_bg: np.ndarray
    R_bg_b: np.ndarray
    has_ground_plane: bool
    ground_z_bg: float
    confidence: float
    _raw_c: _QncPoleSlalomDetection | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class RampStairsDetection:
    sim_time_s: float
    is_duplicate_frame: bool
    verdict: EvidenceStatus
    detected_type: ObstacleType
    action_gate: ActionGateLabel
    is_descending: bool
    entrance_bg: np.ndarray
    axis_yaw_bg: float
    width_m: float
    slope_deg: float
    visible_length_m: float
    step_count: int
    step_rise_m: float
    step_tread_m: float
    ramp_holdout_rms_m: float
    stairs_holdout_rms_m: float
    holdout_error_ratio: float
    R_bg_b: np.ndarray
    has_ground_plane: bool
    ground_z_bg: float
    confidence: float
    left_edge_visible: bool = False
    right_edge_visible: bool = False
    _raw_c: _QncRampStairsDetection | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class RoughPitDetection:
    sim_time_s: float
    is_duplicate_frame: bool
    verdict: EvidenceStatus
    action_gate: ActionGateLabel
    entrance_bg: np.ndarray
    rough_center_bg: np.ndarray
    axis_yaw_bg: float
    inner_width_m: float
    roughness_p90_p10_median_m: float
    roughness_p90_p10_p90_m: float
    rough_area_m2: float
    rough_window_count: int
    walls_detected: bool
    separator_detected: bool
    wall_point_count: int
    R_bg_b: np.ndarray
    has_ground_plane: bool
    ground_z_bg: float
    confidence: float
    _raw_c: _QncRoughPitDetection | None = field(default=None, repr=False, compare=False)
    entrance_front_edge_valid: bool = False
    corridor_point_bg: tuple[float, float] | None = None
    corridor_dual_sided: bool = False
    corridor_yaw_bg: float = 0.0
    corridor_width_m: float = 0.0
    far_dropoff_bg: tuple[float, float] | None = None


@dataclass(frozen=True)
class ExtObstacleDetection:
    sim_time_s: float
    is_duplicate_frame: bool
    target_type: ObstacleType
    verdict: EvidenceStatus
    action_gate: ActionGateLabel
    passable_with_current_capability: bool
    trigger_bg: np.ndarray
    axis_yaw_bg: float
    width_m: float
    height_m: float
    gap_or_pitch_m: float
    coverage_or_fill: float
    positive_ray_count: int
    num_sub_targets: int
    sub_target_centers_bg: np.ndarray  # [N, 3]
    sub_target_sizes: np.ndarray       # [N, 2]
    sub_target_safe_r: np.ndarray      # [N]
    R_bg_b: np.ndarray
    has_ground_plane: bool
    ground_z_bg: float
    confidence: float


@dataclass(frozen=True)
class TransitionHint:
    transit_fwd_m: float = 0.0
    transit_lat_m: float = 0.0
    transit_turn_deg: float = 0.0
    search_yaw_half_deg: float = 22.0
    expect_lock_dist_min_m: float = 0.45
    expect_lock_dist_max_m: float = 3.20
    max_safe_advance_m: float = 2.00


@dataclass(frozen=True)
class ActionRequest:
    valid: bool
    trigger_ready: bool
    stage_index: int
    obstacle_type: ObstacleType
    action_gate: ActionGateLabel
    trigger_odom: np.ndarray
    axis_yaw_odom: float
    standoff_m: float
    width_m: float
    height_m: float
    gap_or_pitch_m: float
    exit_odom: np.ndarray
    num_footholds: int
    foothold_targets_odom: np.ndarray  # [N, 3]


@dataclass(frozen=True)
class ActionFeedback:
    active: bool = False
    completed: bool = False
    failed: bool = False
    suppress_airborne_estop: bool = False


@dataclass(frozen=True)
class MissionStageSpec:
    obstacle_type: ObstacleType
    nominal_length_m: float = 3.00
    nominal_width_m: float = 0.40
    arm2_length_m: float = 0.0
    l_turn_deg: float = 90.0
    expect_descending: bool = False
    capability_enabled: bool = True
    timeout_s: float = 45.0
    post_stage_turn_deg: float = 0.0
    transition_hint: TransitionHint = field(default_factory=TransitionHint)


@dataclass(frozen=True)
class MissionStageLog:
    stage_index: int
    obstacle_type: ObstacleType
    entered: bool
    locked: bool
    completed: bool
    enter_time_s: float
    first_lock_time_s: float
    first_lock_dist_m: float
    clear_time_s: float
    action_gate: ActionGateLabel
    failure_attribution: MissionFailureAttribution


@dataclass(frozen=True)
class MissionOutput:
    mission_state: MissionState
    active_skill_state: BridgeFsmState
    hold_reason: BridgeHoldReason
    action_gate: ActionGateLabel
    failure_attribution: MissionFailureAttribution
    active_stage_index: int
    num_stages: int
    completed_stages: int
    active_obstacle_type: ObstacleType
    mission_completed: bool
    cmd: VelocityCmd
    active_target_locked: bool
    active_anchor_odom: np.ndarray
    active_axis_yaw_odom: float
    active_stage_elapsed_s: float
    rel_odom_pos_std_m: float = 0.0
    rel_odom_yaw_std_rad: float = 0.0
    trigger_ready: bool = False
    cliff_guard_active: bool = False

    def digest_bytes(self) -> bytes:
        arr = np.asarray(
            [
                float(self.mission_state),
                float(self.active_skill_state),
                float(self.hold_reason),
                float(self.action_gate),
                float(self.active_stage_index),
                float(self.completed_stages),
                float(self.cmd.vx),
                float(self.cmd.vy),
                float(self.cmd.wz),
                float(self.active_anchor_odom[0]),
                float(self.active_anchor_odom[1]),
                float(self.active_axis_yaw_odom),
            ],
            dtype=np.float64,
        )
        return arr.tobytes()


class CppPoleSlalomDetector:
    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        self._lib = get_core_lib()
        c_cfg = _QncPoleSlalomDetectorConfig()
        self._lib.qnc_default_pole_slalom_detector_config(ctypes.byref(c_cfg))
        if overrides:
            for k, v in overrides.items():
                if hasattr(c_cfg, k):
                    setattr(c_cfg, k, v)
        self._handle = self._lib.qnc_pole_slalom_detector_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 CppPoleSlalomDetector（参数非法）")

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_pole_slalom_detector_reset(self._handle)

    def detect(
        self,
        frame: DepthFrame,
        imu: ImuSample,
        *,
        foot_support_z_bg_override: float = float("nan"),
    ) -> PoleSlalomDetection:
        depth_c, mask_c, K_c, T_c, q_c = _prep_depth_buffers(frame, imu)
        out = _QncPoleSlalomDetection()
        out.struct_size = ctypes.sizeof(_QncPoleSlalomDetection)
        rc = self._lib.qnc_pole_slalom_detector_detect(
            self._handle,
            float(frame.sim_time_s),
            int(frame.step_index),
            depth_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(frame.width),
            int(frame.height),
            K_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(foot_support_z_bg_override),
            ctypes.byref(out),
        )
        _check_status(self._lib, rc, "PoleSlalomDetector.detect")
        n = int(out.num_poles)
        centers = np.array([out.pole_centers_bg[i] for i in range(2 * n)], dtype=np.float64).reshape(n, 2)
        radii = np.array([out.pole_radii_m[i] for i in range(n)], dtype=np.float64)
        heights = np.array([out.pole_heights_m[i] for i in range(n)], dtype=np.float64)
        arcs = np.array([out.pole_arc_deg[i] for i in range(n)], dtype=np.float64)
        return PoleSlalomDetection(
            sim_time_s=float(out.sim_time_s),
            is_duplicate_frame=bool(out.is_duplicate_frame),
            verdict=EvidenceStatus(int(out.verdict)),
            action_gate=ActionGateLabel(int(out.action_gate)),
            num_poles=n,
            pole_centers_bg=centers,
            pole_radii_m=radii,
            pole_heights_m=heights,
            pole_arc_deg=arcs,
            l_graph_valid=bool(out.l_graph_valid),
            corner_detected=bool(out.corner_detected),
            corner_pole_index=int(out.corner_pole_index),
            upstream_clear_verified=bool(out.upstream_clear_verified),
            l_origin_bg=np.array([out.l_origin_bg[0], out.l_origin_bg[1]], dtype=np.float64),
            long_arm_yaw_bg=float(out.long_arm_yaw_bg),
            short_arm_yaw_bg=float(out.short_arm_yaw_bg),
            measured_pitch_m=float(out.measured_pitch_m),
            circles_source=int(out.circles_source),
            circle_a_valid=bool(out.circle_a_valid),
            circle_a_bg=np.array([out.circle_a_bg[0], out.circle_a_bg[1]], dtype=np.float64),
            circle_b_valid=bool(out.circle_b_valid),
            circle_b_bg=np.array([out.circle_b_bg[0], out.circle_b_bg[1]], dtype=np.float64),
            circle_c_valid=bool(out.circle_c_valid),
            circle_c_bg=np.array([out.circle_c_bg[0], out.circle_c_bg[1]], dtype=np.float64),
            R_bg_b=np.array(list(out.R_bg_b), dtype=np.float64).reshape(3, 3),
            has_ground_plane=bool(out.has_ground_plane),
            ground_z_bg=float(out.ground_z_bg),
            confidence=float(out.confidence),
            _raw_c=out,
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_pole_slalom_detector_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class CppRampStairsDetector:
    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        self._lib = get_core_lib()
        c_cfg = _QncRampStairsDetectorConfig()
        self._lib.qnc_default_ramp_stairs_detector_config(ctypes.byref(c_cfg))
        if overrides:
            for k, v in overrides.items():
                if hasattr(c_cfg, k):
                    setattr(c_cfg, k, v)
        self._handle = self._lib.qnc_ramp_stairs_detector_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 CppRampStairsDetector（参数非法）")

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_ramp_stairs_detector_reset(self._handle)

    def detect(
        self,
        frame: DepthFrame,
        imu: ImuSample,
        *,
        foot_support_z_bg_override: float = float("nan"),
    ) -> RampStairsDetection:
        depth_c, mask_c, K_c, T_c, q_c = _prep_depth_buffers(frame, imu)
        out = _QncRampStairsDetection()
        out.struct_size = ctypes.sizeof(_QncRampStairsDetection)
        rc = self._lib.qnc_ramp_stairs_detector_detect(
            self._handle,
            float(frame.sim_time_s),
            int(frame.step_index),
            depth_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(frame.width),
            int(frame.height),
            K_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(foot_support_z_bg_override),
            ctypes.byref(out),
        )
        _check_status(self._lib, rc, "RampStairsDetector.detect")
        return RampStairsDetection(
            sim_time_s=float(out.sim_time_s),
            is_duplicate_frame=bool(out.is_duplicate_frame),
            verdict=EvidenceStatus(int(out.verdict)),
            detected_type=ObstacleType(int(out.detected_type)),
            action_gate=ActionGateLabel(int(out.action_gate)),
            is_descending=bool(out.is_descending),
            entrance_bg=np.array(list(out.entrance_bg), dtype=np.float64),
            axis_yaw_bg=float(out.axis_yaw_bg),
            width_m=float(out.width_m),
            slope_deg=float(out.slope_deg),
            visible_length_m=float(out.visible_length_m),
            step_count=int(out.step_count),
            step_rise_m=float(out.step_rise_m),
            step_tread_m=float(out.step_tread_m),
            ramp_holdout_rms_m=float(out.ramp_holdout_rms_m),
            stairs_holdout_rms_m=float(out.stairs_holdout_rms_m),
            holdout_error_ratio=float(out.holdout_error_ratio),
            R_bg_b=np.array(list(out.R_bg_b), dtype=np.float64).reshape(3, 3),
            has_ground_plane=bool(out.has_ground_plane),
            ground_z_bg=float(out.ground_z_bg),
            confidence=float(out.confidence),
            left_edge_visible=bool(out.left_edge_visible),
            right_edge_visible=bool(out.right_edge_visible),
            _raw_c=out,
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_ramp_stairs_detector_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class CppRoughPitDetector:
    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        self._lib = get_core_lib()
        c_cfg = _QncRoughPitDetectorConfig()
        self._lib.qnc_default_rough_pit_detector_config(ctypes.byref(c_cfg))
        if overrides:
            for k, v in overrides.items():
                if hasattr(c_cfg, k):
                    setattr(c_cfg, k, v)
        self._handle = self._lib.qnc_rough_pit_detector_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 CppRoughPitDetector（参数非法）")

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_rough_pit_detector_reset(self._handle)

    def detect(
        self,
        frame: DepthFrame,
        imu: ImuSample,
        *,
        foot_support_z_bg_override: float = float("nan"),
    ) -> RoughPitDetection:
        depth_c, mask_c, K_c, T_c, q_c = _prep_depth_buffers(frame, imu)
        out = _QncRoughPitDetection()
        out.struct_size = ctypes.sizeof(_QncRoughPitDetection)
        rc = self._lib.qnc_rough_pit_detector_detect(
            self._handle,
            float(frame.sim_time_s),
            int(frame.step_index),
            depth_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(frame.width),
            int(frame.height),
            K_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(foot_support_z_bg_override),
            ctypes.byref(out),
        )
        _check_status(self._lib, rc, "RoughPitDetector.detect")
        geo = _QncRoughPitGeometry()
        geo.struct_size = ctypes.sizeof(geo)
        if hasattr(self._lib, "qnc_rough_pit_detector_geometry"):
            rc = self._lib.qnc_rough_pit_detector_geometry(self._handle, ctypes.byref(geo))
            _check_status(self._lib, rc, "RoughPitDetector.geometry")
        return RoughPitDetection(
            entrance_front_edge_valid=bool(geo.entrance_front_edge_valid),
            corridor_point_bg=tuple(geo.corridor_point_bg) if geo.corridor_valid else None,
            corridor_dual_sided=bool(geo.corridor_dual_sided),
            corridor_yaw_bg=float(geo.corridor_yaw_bg),
            corridor_width_m=float(geo.corridor_width_m),
            far_dropoff_bg=tuple(geo.far_dropoff_bg) if geo.far_dropoff_valid else None,
            sim_time_s=float(out.sim_time_s),
            is_duplicate_frame=bool(out.is_duplicate_frame),
            verdict=EvidenceStatus(int(out.verdict)),
            action_gate=ActionGateLabel(int(out.action_gate)),
            entrance_bg=np.array(list(out.entrance_bg), dtype=np.float64),
            rough_center_bg=np.array(list(out.rough_center_bg), dtype=np.float64),
            axis_yaw_bg=float(out.axis_yaw_bg),
            inner_width_m=float(out.inner_width_m),
            roughness_p90_p10_median_m=float(out.roughness_p90_p10_median_m),
            roughness_p90_p10_p90_m=float(out.roughness_p90_p10_p90_m),
            rough_area_m2=float(out.rough_area_m2),
            rough_window_count=int(out.rough_window_count),
            walls_detected=bool(out.walls_detected),
            separator_detected=bool(out.separator_detected),
            wall_point_count=int(out.wall_point_count),
            R_bg_b=np.array(list(out.R_bg_b), dtype=np.float64).reshape(3, 3),
            has_ground_plane=bool(out.has_ground_plane),
            ground_z_bg=float(out.ground_z_bg),
            confidence=float(out.confidence),
            _raw_c=out,
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_rough_pit_detector_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class CppExtObstacleDetector:
    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        self._lib = get_core_lib()
        c_cfg = _QncExtObstacleDetectorConfig()
        self._lib.qnc_default_ext_obstacle_detector_config(ctypes.byref(c_cfg))
        if overrides:
            for k, v in overrides.items():
                if hasattr(c_cfg, k):
                    setattr(c_cfg, k, int(v) if isinstance(v, bool) else v)
        self._handle = self._lib.qnc_ext_obstacle_detector_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 CppExtObstacleDetector（参数非法）")

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_ext_obstacle_detector_reset(self._handle)

    def detect(
        self,
        target_type: ObstacleType,
        frame: DepthFrame,
        imu: ImuSample,
        *,
        foot_support_z_bg_override: float = float("nan"),
    ) -> ExtObstacleDetection:
        depth_c, mask_c, K_c, T_c, q_c = _prep_depth_buffers(frame, imu)
        out = _QncExtObstacleDetection()
        out.struct_size = ctypes.sizeof(_QncExtObstacleDetection)
        rc = self._lib.qnc_ext_obstacle_detector_detect(
            self._handle,
            int(target_type),
            float(frame.sim_time_s),
            int(frame.step_index),
            depth_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(frame.width),
            int(frame.height),
            K_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            T_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(foot_support_z_bg_override),
            ctypes.byref(out),
        )
        _check_status(self._lib, rc, "ExtObstacleDetector.detect")
        n = int(out.num_sub_targets)
        centers = np.array([out.sub_target_centers_bg[i] for i in range(3 * n)], dtype=np.float64).reshape(n, 3)
        sizes = np.array([out.sub_target_sizes[i] for i in range(2 * n)], dtype=np.float64).reshape(n, 2)
        safe_r = np.array([out.sub_target_safe_r[i] for i in range(n)], dtype=np.float64)
        return ExtObstacleDetection(
            sim_time_s=float(out.sim_time_s),
            is_duplicate_frame=bool(out.is_duplicate_frame),
            target_type=ObstacleType(int(out.target_type)),
            verdict=EvidenceStatus(int(out.verdict)),
            action_gate=ActionGateLabel(int(out.action_gate)),
            passable_with_current_capability=bool(out.passable_with_current_capability),
            trigger_bg=np.array(list(out.trigger_bg), dtype=np.float64),
            axis_yaw_bg=float(out.axis_yaw_bg),
            width_m=float(out.width_m),
            height_m=float(out.height_m),
            gap_or_pitch_m=float(out.gap_or_pitch_m),
            coverage_or_fill=float(out.coverage_or_fill),
            positive_ray_count=int(out.positive_ray_count),
            num_sub_targets=n,
            sub_target_centers_bg=centers,
            sub_target_sizes=sizes,
            sub_target_safe_r=safe_r,
            R_bg_b=np.array(list(out.R_bg_b), dtype=np.float64).reshape(3, 3),
            has_ground_plane=bool(out.has_ground_plane),
            ground_z_bg=float(out.ground_z_bg),
            confidence=float(out.confidence),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_ext_obstacle_detector_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class CppMissionManager:
    """顶层 C++17 多关任务管理器封装（支持 course.yaml 任意顺序重排，严格零真值泄露）。"""

    def __init__(
        self,
        stages: Sequence[MissionStageSpec],
        *,
        min_odom_confidence: float = 0.04,
        odom_timeout_s: float = 0.15,
        max_tilt_stop_rad: float = 0.68,
        transition_turn_speed_rad_s: float = 0.65,
        bridge_detector_overrides: dict[str, Any] | None = None,
        bridge_fsm_overrides: dict[str, Any] | None = None,
        pole_detector_overrides: dict[str, Any] | None = None,
        pole_fsm_overrides: dict[str, Any] | None = None,
        ramp_stairs_detector_overrides: dict[str, Any] | None = None,
        ramp_fsm_overrides: dict[str, Any] | None = None,
        stairs_fsm_overrides: dict[str, Any] | None = None,
        rough_pit_detector_overrides: dict[str, Any] | None = None,
        rough_pit_fsm_overrides: dict[str, Any] | None = None,
        ext_detector_overrides: dict[str, Any] | None = None,
    ) -> None:
        if not (1 <= len(stages) <= 16):
            raise ValueError(f"任务关卡数必须在 1..16 之间，收到: {len(stages)}")
        self._lib = get_core_lib()
        self._num_stages = len(stages)
        c_cfg = _QncMissionCourseConfig()
        self._lib.qnc_default_mission_course_config(ctypes.byref(c_cfg))
        c_cfg.num_stages = self._num_stages
        for i, spec in enumerate(stages):
            cs = c_cfg.stages[i]
            cs.struct_size = ctypes.sizeof(_QncMissionStageSpec)
            cs.obstacle_type = int(spec.obstacle_type)
            cs.nominal_length_m = float(spec.nominal_length_m)
            cs.nominal_width_m = float(spec.nominal_width_m)
            cs.arm2_length_m = float(spec.arm2_length_m)
            cs.l_turn_deg = float(spec.l_turn_deg)
            cs.expect_descending = 1 if spec.expect_descending else 0
            cs.capability_enabled = 1 if spec.capability_enabled else 0
            cs.timeout_s = float(spec.timeout_s)
            cs.post_stage_turn_deg = float(spec.post_stage_turn_deg)
            th = spec.transition_hint
            cs.transit_fwd_m = float(th.transit_fwd_m)
            cs.transit_lat_m = float(th.transit_lat_m)
            cs.transit_turn_deg = float(th.transit_turn_deg)
            cs.search_yaw_half_deg = float(th.search_yaw_half_deg)
            cs.expect_lock_dist_min_m = float(th.expect_lock_dist_min_m)
            cs.expect_lock_dist_max_m = float(th.expect_lock_dist_max_m)
            cs.max_safe_advance_m = float(th.max_safe_advance_m)
        c_cfg.min_odom_confidence = float(min_odom_confidence)
        c_cfg.odom_timeout_s = float(odom_timeout_s)
        c_cfg.max_tilt_stop_rad = float(max_tilt_stop_rad)
        c_cfg.transition_turn_speed_rad_s = float(transition_turn_speed_rad_s)

        def _apply(sub, d: dict[str, Any] | None) -> None:
            if not d:
                return
            for k, v in d.items():
                if hasattr(sub, k):
                    cur = getattr(sub, k)
                    if isinstance(v, dict) and isinstance(cur, ctypes.Structure):
                        _apply(cur, v)
                    elif k == "curve_mode":
                        setattr(sub, k, int(PoleSlalomCurveMode.from_value(v)))
                    else:
                        setattr(sub, k, int(v) if isinstance(v, bool) else v)

        _apply(c_cfg.bridge_detector, bridge_detector_overrides)
        _apply(c_cfg.bridge_fsm, bridge_fsm_overrides)
        _apply(c_cfg.pole_detector, pole_detector_overrides)
        _apply(c_cfg.pole_fsm, pole_fsm_overrides)
        _apply(c_cfg.ramp_stairs_detector, ramp_stairs_detector_overrides)
        _apply(c_cfg.ramp_fsm, ramp_fsm_overrides)
        _apply(c_cfg.stairs_fsm, stairs_fsm_overrides)
        _apply(c_cfg.rough_pit_detector, rough_pit_detector_overrides)
        _apply(c_cfg.rough_pit_fsm, rough_pit_fsm_overrides)
        _apply(c_cfg.ext_detector, ext_detector_overrides)

        self._handle = self._lib.qnc_mission_manager_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 CppMissionManager（配置参数非法）")

    @classmethod
    def from_course_yaml(
        cls,
        course_yaml: str | Path,
        *,
        obstacles_yaml: str | Path | None = None,
        apply_bypass: bool = False,
    ) -> "CppMissionManager":
        """Load sequential obstacle stages from course.yaml.

        Contract for ``apply_bypass=True``:
        - ``CppMissionManager`` executes sequential single-stage obstacle FSMs and does NOT
          contain a global 2D flat-ground bypass detour planner.
        - Stages marked ``mode: bypass`` (or ``capability_enabled: false`` with
          ``fallback: bypass``) are omitted from the active traversal list and recorded
          separately in ``mgr.bypassed_stages`` (with ``status='BYPASSED'`` and their
          ``exclusion_box`` metadata); they are never executed or counted toward
          ``completed_stages``.
        - For global 2D flat-ground detour planning around static exclusion boxes between
          stages, use ``quad_nav.relay.Relay.from_course_yaml()`` / ``plan_static_bypass_route()``.
        """
        with open(course_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        stages_raw = data.get("stages", [])
        stages = []
        bypassed_stages: list[dict[str, Any]] = []
        traversed_stages: list[str] = []
        for s in stages_raw:
            otype_name = str(s["obstacle_type"])
            cap_en = bool(s.get("capability_enabled", True))
            mode = str(s.get("mode", "traverse" if cap_en else "bypass"))
            fallback = str(s.get("fallback", ""))
            is_bypass = (mode == "bypass") or (not cap_en and fallback == "bypass")
            if is_bypass:
                ebox_raw = s.get("exclusion_box")
                bypassed_stages.append({
                    "obstacle_type": otype_name,
                    "mode": "bypass",
                    "fallback": fallback,
                    "reason": str(s.get("reason", "gait_capability_gap")),
                    "status": "BYPASSED",
                    "exclusion_box": tuple(float(v) for v in ebox_raw) if ebox_raw is not None else None,
                })
                if apply_bypass:
                    continue
            else:
                traversed_stages.append(otype_name)
            th_raw = s.get("transition_hint") or {}
            th = TransitionHint(
                transit_fwd_m=float(th_raw.get("transit_fwd_m", 0.0)),
                transit_lat_m=float(th_raw.get("transit_lat_m", 0.0)),
                transit_turn_deg=float(th_raw.get("transit_turn_deg", s.get("post_stage_turn_deg", 0.0))),
                search_yaw_half_deg=float(th_raw.get("search_yaw_half_deg", 22.0)),
                expect_lock_dist_min_m=float(th_raw.get("expect_lock_dist_min_m", 0.45)),
                expect_lock_dist_max_m=float(th_raw.get("expect_lock_dist_max_m", 3.20)),
                max_safe_advance_m=float(th_raw.get("max_safe_advance_m", 2.00)),
            )
            stages.append(
                MissionStageSpec(
                    obstacle_type=ObstacleType.from_name(otype_name),
                    nominal_length_m=float(s.get("nominal_length_m", 3.0)),
                    nominal_width_m=float(s.get("nominal_width_m", 0.40)),
                    arm2_length_m=float(s.get("arm2_length_m", 0.0)),
                    l_turn_deg=float(s.get("l_turn_deg", 90.0)),
                    expect_descending=bool(s.get("expect_descending", False)),
                    capability_enabled=cap_en,
                    timeout_s=float(s.get("timeout_s", 45.0)),
                    post_stage_turn_deg=float(s.get("post_stage_turn_deg", 0.0)),
                    transition_hint=th,
                )
            )
        pole_ov = rs_ov = pit_ov = ext_ov = None
        if obstacles_yaml is not None and Path(obstacles_yaml).is_file():
            with open(obstacles_yaml, "r", encoding="utf-8") as f:
                obs = yaml.safe_load(f) or {}
            pole_ov = obs.get("l_piles_slalom")
            rs_ov = obs.get("ramp_stairs")
            pit_ov = obs.get("rough_pit")
            env = obs.get("robot_envelope") or {}
            ext_sec = obs.get("extended_gated_obstacles") or {}
            hw = ext_sec.get("high_wall") or {}
            lf = ext_sec.get("limit_frame") or {}
            pg = ext_sec.get("platform_gap") or {}
            st = ext_sec.get("stepping_stones") or {}
            ta = ext_sec.get("tire_array") or {}
            ext_ov = {
                "robot_standing_height_m": env.get("standing_height_m", 0.408),
                "robot_crouch_height_m": env.get("crouch_height_m", 0.24),
                "crouch_capability_enabled": env.get("crouch_capability_enabled", False),
                "jump_capability_enabled": env.get("jump_capability_enabled", False),
                "foothold_capability_enabled": env.get("foothold_capability_enabled", False),
                "high_wall_width_min_m": hw.get("width_min_m", 0.62),
                "high_wall_width_max_m": hw.get("width_max_m", 0.98),
                "high_wall_height_min_m": hw.get("height_min_m", 0.24),
                "high_wall_height_max_m": hw.get("height_max_m", 0.38),
                "high_wall_min_vertical_coverage": hw.get("min_vertical_coverage", 0.70),
                "limit_frame_clear_width_min_m": lf.get("clear_width_min_m", 0.65),
                "limit_frame_clear_width_max_m": lf.get("clear_width_max_m", 0.96),
                "limit_frame_clear_height_min_m": lf.get("clear_height_min_m", 0.22),
                "limit_frame_clear_height_max_m": lf.get("clear_height_max_m", 0.36),
                "limit_frame_min_bg_pierce_rays": lf.get("min_bg_pierce_rays", 5),
                "gap_min_width_m": pg.get("gap_min_width_m", 0.30),
                "gap_max_width_m": pg.get("gap_max_width_m", 0.42),
                "gap_max_bank_height_diff_m": pg.get("max_bank_height_diff_m", 0.03),
                "gap_max_edge_parallel_err_deg": pg.get("max_edge_parallel_err_deg", 8.0),
                "gap_min_pierce_rays": pg.get("min_pierce_rays", 3),
                "stone_size_min_m": st.get("stone_size_min_m", 0.14),
                "stone_size_max_m": st.get("stone_size_max_m", 0.26),
                "stone_safe_inner_half_m": st.get("safe_inner_half_m", 0.06),
                "stone_min_count": st.get("min_count", 2),
                "tire_outer_r_min_m": ta.get("outer_r_min_m", 0.22),
                "tire_outer_r_max_m": ta.get("outer_r_max_m", 0.32),
                "tire_pitch_min_m": ta.get("pitch_min_m", 0.45),
                "tire_pitch_max_m": ta.get("pitch_max_m", 0.65),
                "tire_height_min_m": ta.get("height_min_m", 0.12),
                "tire_height_max_m": ta.get("height_max_m", 0.21),
                "tire_min_count": ta.get("min_count", 2),
            }
        mgr = cls(
            stages,
            min_odom_confidence=float(data.get("min_odom_confidence", 0.04)),
            odom_timeout_s=float(data.get("odom_timeout_s", 0.15)),
            max_tilt_stop_rad=float(data.get("max_tilt_stop_rad", 0.68)),
            transition_turn_speed_rad_s=float(data.get("transition_turn_speed_rad_s", 0.65)),
            pole_detector_overrides=pole_ov,
            pole_fsm_overrides=pole_ov,
            ramp_stairs_detector_overrides=rs_ov,
            rough_pit_detector_overrides=pit_ov,
            ext_detector_overrides=ext_ov,
        )
        mgr.bypassed_stages = bypassed_stages
        mgr.traversed_stages = traversed_stages
        return mgr

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_mission_manager_reset(self._handle)

    def step(
        self,
        packet: SensorPacket,
        odom_state: LegOdomState,
        *,
        odom_age_s: float = 0.0,
        depth_override: DepthFrame | None = None,
        force_drop_vision: bool = False,
    ) -> MissionOutput:
        if not isinstance(packet, SensorPacket):
            raise TypeError(f"CppMissionManager.step 仅接受白名单 SensorPacket，收到: {type(packet).__name__}")
        if not isinstance(odom_state, LegOdomState):
            raise TypeError(f"CppMissionManager.step 仅接受白名单 LegOdomState，收到: {type(odom_state).__name__}")

        c_odom = _to_c_leg_odom_state(odom_state)
        q_c = np.ascontiguousarray(packet.joints.q, dtype=np.float64).reshape(12)
        depth_frame = None if force_drop_vision else (
            depth_override if depth_override is not None else packet.depth_frame
        )

        out = _QncMissionOutput()
        out.struct_size = ctypes.sizeof(_QncMissionOutput)

        if depth_frame is not None:
            depth_c, mask_c, K_c, T_c, imu_q_c = _prep_depth_buffers(depth_frame, packet.imu)
            rc = self._lib.qnc_mission_manager_step(
                self._handle,
                float(packet.sim_time_s),
                ctypes.byref(c_odom),
                float(odom_age_s),
                q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1,
                float(depth_frame.sim_time_s),
                int(depth_frame.step_index),
                depth_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(depth_frame.width),
                int(depth_frame.height),
                K_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                T_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                imu_q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out),
            )
        else:
            rc = self._lib.qnc_mission_manager_step(
                self._handle,
                float(packet.sim_time_s),
                ctypes.byref(c_odom),
                float(odom_age_s),
                q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                0,
                0.0,
                0,
                None,
                None,
                0,
                0,
                None,
                None,
                None,
                ctypes.byref(out),
            )
        _check_status(self._lib, rc, "MissionManager.step")
        return MissionOutput(
            mission_state=MissionState(int(out.mission_state)),
            active_skill_state=BridgeFsmState(int(out.active_skill_state)),
            hold_reason=BridgeHoldReason(int(out.hold_reason)),
            action_gate=ActionGateLabel(int(out.action_gate)),
            failure_attribution=MissionFailureAttribution(int(out.failure_attribution)),
            active_stage_index=int(out.active_stage_index),
            num_stages=int(out.num_stages),
            completed_stages=int(out.completed_stages),
            active_obstacle_type=ObstacleType(int(out.active_obstacle_type)),
            mission_completed=bool(out.mission_completed),
            cmd=VelocityCmd(float(out.vx_cmd), float(out.vy_cmd), float(out.wz_cmd)),
            active_target_locked=bool(out.active_target_locked),
            active_anchor_odom=np.array(list(out.active_anchor_odom), dtype=np.float64),
            active_axis_yaw_odom=float(out.active_axis_yaw_odom),
            active_stage_elapsed_s=float(out.active_stage_elapsed_s),
            rel_odom_pos_std_m=float(out.rel_odom_pos_std_m),
            rel_odom_yaw_std_rad=float(out.rel_odom_yaw_std_rad),
            trigger_ready=bool(out.trigger_ready),
            cliff_guard_active=bool(out.cliff_guard_active),
        )

    def get_action_request(self) -> ActionRequest:
        c_req = _QncActionRequest()
        c_req.struct_size = ctypes.sizeof(_QncActionRequest)
        rc = self._lib.qnc_mission_manager_get_action_request(self._handle, ctypes.byref(c_req))
        _check_status(self._lib, rc, "MissionManager.get_action_request")
        n = int(c_req.num_footholds)
        fhs = np.array([c_req.foothold_targets_odom[i] for i in range(3 * n)], dtype=np.float64).reshape(n, 3)
        return ActionRequest(
            valid=bool(c_req.valid),
            trigger_ready=bool(c_req.trigger_ready),
            stage_index=int(c_req.stage_index),
            obstacle_type=ObstacleType(int(c_req.obstacle_type)),
            action_gate=ActionGateLabel(int(c_req.action_gate)),
            trigger_odom=np.array(list(c_req.trigger_odom), dtype=np.float64),
            axis_yaw_odom=float(c_req.axis_yaw_odom),
            standoff_m=float(c_req.standoff_m),
            width_m=float(c_req.width_m),
            height_m=float(c_req.height_m),
            gap_or_pitch_m=float(c_req.gap_or_pitch_m),
            exit_odom=np.array(list(c_req.exit_odom), dtype=np.float64),
            num_footholds=n,
            foothold_targets_odom=fhs,
        )

    def set_action_feedback(self, fb: ActionFeedback) -> None:
        c_fb = _QncActionFeedback()
        c_fb.struct_size = ctypes.sizeof(_QncActionFeedback)
        c_fb.active = 1 if fb.active else 0
        c_fb.completed = 1 if fb.completed else 0
        c_fb.failed = 1 if fb.failed else 0
        c_fb.suppress_airborne_estop = 1 if fb.suppress_airborne_estop else 0
        rc = self._lib.qnc_mission_manager_set_action_feedback(self._handle, ctypes.byref(c_fb))
        _check_status(self._lib, rc, "MissionManager.set_action_feedback")

    def get_stage_logs(self) -> list[MissionStageLog]:
        logs: list[MissionStageLog] = []
        for i in range(self._num_stages):
            c_log = _QncMissionStageLog()
            c_log.struct_size = ctypes.sizeof(_QncMissionStageLog)
            rc = self._lib.qnc_mission_manager_get_stage_log(self._handle, i, ctypes.byref(c_log))
            _check_status(self._lib, rc, "MissionManager.get_stage_log")
            logs.append(
                MissionStageLog(
                    stage_index=int(c_log.stage_index),
                    obstacle_type=ObstacleType(int(c_log.obstacle_type)),
                    entered=bool(c_log.entered),
                    locked=bool(c_log.locked),
                    completed=bool(c_log.completed),
                    enter_time_s=float(c_log.enter_time_s),
                    first_lock_time_s=float(c_log.first_lock_time_s),
                    first_lock_dist_m=float(c_log.first_lock_dist_m),
                    clear_time_s=float(c_log.clear_time_s),
                    action_gate=ActionGateLabel(int(c_log.action_gate)),
                    failure_attribution=MissionFailureAttribution(int(c_log.failure_attribution)),
                )
            )
        return logs

    def get_active_path(self) -> Path2D | None:
        cap = 4096
        buf = (_QncPathPoint2D * cap)()
        for i in range(cap):
            buf[i].struct_size = ctypes.sizeof(_QncPathPoint2D)
        out_cnt = ctypes.c_uint64(0)
        out_len = ctypes.c_double(0.0)
        rc = self._lib.qnc_mission_manager_get_active_path(
            self._handle, buf, cap, ctypes.byref(out_cnt), ctypes.byref(out_len)
        )
        _check_status(self._lib, rc, "MissionManager.get_active_path")
        n = int(out_cnt.value)
        if n == 0:
            return None
        return _c_buffer_to_path2d(buf, n, float(out_len.value))

    def get_pole_slalom_output(self) -> dict[str, Any]:
        c_out = _QncPoleSlalomFsmOutput()
        c_out.struct_size = ctypes.sizeof(_QncPoleSlalomFsmOutput)
        rc = self._lib.qnc_mission_manager_get_pole_slalom_output(self._handle, ctypes.byref(c_out))
        _check_status(self._lib, rc, "MissionManager.get_pole_slalom_output")
        return {
            "state": BridgeFsmState(int(c_out.state)),
            "hold_reason": BridgeHoldReason(int(c_out.hold_reason)),
            "confirmed_pole_count": int(c_out.confirmed_pole_count),
            "corner_observed": bool(c_out.corner_observed),
            "circle_a_reached": bool(c_out.circle_a_reached),
            "circle_c_reached": bool(c_out.circle_c_reached),
            "circle_b_reached": bool(c_out.circle_b_reached),
            "skill_completed": bool(c_out.skill_completed),
            "plan_version": int(c_out.plan_version),
            "circle_a_odom": [float(c_out.circle_a_odom[0]), float(c_out.circle_a_odom[1])],
            "circle_c_odom": [float(c_out.circle_c_odom[0]), float(c_out.circle_c_odom[1])],
            "circle_b_odom": [float(c_out.circle_b_odom[0]), float(c_out.circle_b_odom[1])],
            "estimated_poles_odom": [
                [float(c_out.estimated_poles_odom[2 * i]), float(c_out.estimated_poles_odom[2 * i + 1])]
                for i in range(6)
            ],
            "next_pole": int(c_out.next_pole),
            "approaching_a": bool(c_out.approaching_a),
            "turn_sign_confirmed": bool(c_out.turn_sign_confirmed),
            "turn_sign_confirmed_time_s": float(c_out.turn_sign_confirmed_time_s),
            "turn_sign_confirmed_next_pole": int(c_out.turn_sign_confirmed_next_pole),
            "last_short_arm_obs_time_s": float(c_out.last_short_arm_obs_time_s),
            "last_short_arm_obs_dist_to_b_m": float(c_out.last_short_arm_obs_dist_to_b_m),
            "entry_a_heading_err_deg": float(c_out.entry_a_heading_err_deg),
            "tracker_saturated": bool(c_out.tracker_out.saturated),
            "tracker_ref_speed_m_s": float(c_out.tracker_out.ref_speed_m_s),
            "tracker_heading_error_rad": float(c_out.tracker_out.heading_error_rad),
            "tracker_cross_track_error_m": float(c_out.tracker_out.cross_track_error_m),
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_mission_manager_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
