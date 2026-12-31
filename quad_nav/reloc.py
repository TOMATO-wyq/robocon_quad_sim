"""
统一全障碍无 Tag 几何重定位（map -> odom）核心封装层。

架构红线：
1. 100% 无 AprilTag、无帧间 VO、不依赖外围墙、零仿真真值泄漏；
2. 所有几何观测均来自真实 C++17 检测器（独木桥 / 楼梯 / 20° 斜坡 / 高墙 / L 形绕桩 / 限高框架），
   仅对照静态竞赛场地蓝图先验（Robocon2027 静态障碍坐标）；
3. 严格按各障碍物真实几何可观测自由度（Observable DOFs）投影更新 map -> odom：
   - 独木桥 / L 形绕桩 / 双侧边完整可见的楼梯·斜坡·高墙·限高框：完整 3-DOF (x, y, yaw)；
   - 单侧裁切或边宽不完整的楼梯·斜坡·高墙·限高框：严格 2-DOF (纵向沿轴位置, yaw)，绝不编造不可观测横向轴；
4. 仅在 HEALTHY + 低速/停稳 + 低倾角 + 多帧紧一致（<=5.5cm, <=2.8°）+ 先验空间扇区校验全部通过时，
   一次性拉回真实 IMU/Odom 漂移（容忍 <=0.65m / <=22°）。
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Sequence

import numpy as np

from .core_bindings import (
    _QncObstacleRelocConfig,
    _QncObstacleRelocObs,
    _QncObstacleRelocResult,
    _check_status,
    get_core_lib,
)
from .detect_bridge import BridgeDetectionResult, EvidenceStatus
from .mission import (
    ExtObstacleDetection,
    ObstacleType,
    PoleSlalomDetection,
    RampStairsDetection,
    _to_c_leg_odom_state,
)
from .types import LegOdomState


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quat_wxyz_to_yaw(q: Sequence[float] | np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class RelocDofMode(IntEnum):
    FULL_3DOF = 0
    LON_YAW_2DOF = 1

    @property
    def label(self) -> str:
        return "3-DOF (x,y,yaw)" if self == RelocDofMode.FULL_3DOF else "2-DOF (s,yaw)"


class RelocStatus(IntEnum):
    IDLE = 0
    VOTING = 1
    ACCEPTED = 2
    SKIPPED_SMALL_DELTA = 3
    REJECTED_ODOM_UNHEALTHY = 4
    REJECTED_HIGH_SPEED = 5
    REJECTED_HIGH_TILT = 6
    REJECTED_LOW_QUALITY = 7
    REJECTED_PRIOR_SECTOR = 8
    REJECTED_INNOVATION_LIMIT = 9
    REJECTED_DUPLICATE_STAMP = 10


@dataclass(frozen=True)
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def to_parent(self, lx: float, ly: float) -> tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (self.x + c * lx - s * ly, self.y + s * lx + c * ly)

    def to_local(self, px: float, py: float) -> tuple[float, float]:
        dx, dy = px - self.x, py - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (c * dx + s * dy, -s * dx + c * dy)

    def compose(self, child: "Pose2D") -> "Pose2D":
        px, py = self.to_parent(child.x, child.y)
        return Pose2D(px, py, wrap_angle(self.yaw + child.yaw))


def odom_state_to_pose2d(odom: LegOdomState) -> Pose2D:
    return Pose2D(
        float(odom.pos_odom[0]),
        float(odom.pos_odom[1]),
        quat_wxyz_to_yaw(odom.quat_odom_body_wxyz),
    )


@dataclass(frozen=True)
class ObstacleRelocConfig:
    min_odom_confidence: float = 0.20
    min_stance_legs: int = 2
    max_lin_speed_m_s: float = 0.16
    max_ang_speed_rad_s: float = 0.24
    max_tilt_rad: float = 0.22
    min_det_confidence: float = 0.40
    max_fit_rms_m: float = 0.040
    min_consistent_votes: int = 3
    max_vote_span_s: float = 1.40
    frame_consist_pos_m: float = 0.055
    frame_consist_yaw_deg: float = 2.8
    max_drift_pos_m: float = 0.65
    max_drift_yaw_deg: float = 22.0
    min_commit_pos_m: float = 0.008
    min_commit_yaw_deg: float = 0.40


@dataclass(frozen=True)
class ObstacleRelocResult:
    status: RelocStatus
    applied: bool
    dof_mode: RelocDofMode
    landmark_id: int
    source_name: str
    pending_votes: int
    required_votes: int
    T_map_odom: Pose2D
    map_body: Pose2D
    delta_pos_m: float
    delta_yaw_rad: float
    delta_x_m: float
    delta_y_m: float

    @property
    def delta_yaw_deg(self) -> float:
        return math.degrees(self.delta_yaw_rad)


class CppObstacleRelocalizer:
    """Thin ctypes wrapper around C++17 quad_nav_core::ObstacleRelocalizer."""

    def __init__(self, cfg: ObstacleRelocConfig | None = None) -> None:
        self._lib = get_core_lib()
        self._cfg = cfg or ObstacleRelocConfig()
        c_cfg = _QncObstacleRelocConfig()
        self._lib.qnc_default_obstacle_reloc_config(ctypes.byref(c_cfg))
        c_cfg.struct_size = ctypes.sizeof(_QncObstacleRelocConfig)
        c_cfg.min_odom_confidence = float(self._cfg.min_odom_confidence)
        c_cfg.min_stance_legs = int(self._cfg.min_stance_legs)
        c_cfg.max_lin_speed_m_s = float(self._cfg.max_lin_speed_m_s)
        c_cfg.max_ang_speed_rad_s = float(self._cfg.max_ang_speed_rad_s)
        c_cfg.max_tilt_rad = float(self._cfg.max_tilt_rad)
        c_cfg.min_det_confidence = float(self._cfg.min_det_confidence)
        c_cfg.max_fit_rms_m = float(self._cfg.max_fit_rms_m)
        c_cfg.min_consistent_votes = int(self._cfg.min_consistent_votes)
        c_cfg.max_vote_span_s = float(self._cfg.max_vote_span_s)
        c_cfg.frame_consist_pos_m = float(self._cfg.frame_consist_pos_m)
        c_cfg.frame_consist_yaw_deg = float(self._cfg.frame_consist_yaw_deg)
        c_cfg.max_drift_pos_m = float(self._cfg.max_drift_pos_m)
        c_cfg.max_drift_yaw_deg = float(self._cfg.max_drift_yaw_deg)
        c_cfg.min_commit_pos_m = float(self._cfg.min_commit_pos_m)
        c_cfg.min_commit_yaw_deg = float(self._cfg.min_commit_yaw_deg)

        self._handle = self._lib.qnc_obstacle_relocalizer_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 C++ ObstacleRelocalizer（配置非法）")

    @property
    def config(self) -> ObstacleRelocConfig:
        return self._cfg

    def reset(self, initial_T_map_odom: Pose2D) -> None:
        if self._handle:
            self._lib.qnc_obstacle_relocalizer_reset(
                self._handle,
                float(initial_T_map_odom.x),
                float(initial_T_map_odom.y),
                float(initial_T_map_odom.yaw),
            )

    def set_map_odom(self, T_map_odom: Pose2D) -> None:
        if self._handle:
            self._lib.qnc_obstacle_relocalizer_set_map_odom(
                self._handle,
                float(T_map_odom.x),
                float(T_map_odom.y),
                float(T_map_odom.yaw),
            )

    def clear_votes(self) -> None:
        if self._handle:
            self._lib.qnc_obstacle_relocalizer_clear_votes(self._handle)

    def get_map_odom(self) -> Pose2D:
        buf = (ctypes.c_double * 3)()
        rc = self._lib.qnc_obstacle_relocalizer_get_map_odom(self._handle, buf)
        _check_status(self._lib, rc, "ObstacleRelocalizer.get_map_odom")
        return Pose2D(float(buf[0]), float(buf[1]), float(buf[2]))

    def observe(
        self,
        *,
        sim_time_s: float,
        landmark_id: int,
        dof_mode: RelocDofMode,
        feature_odom: Pose2D,
        prior_map: Pose2D,
        odom_state: LegOdomState,
        det_confidence: float = 1.0,
        fit_rms_m: float = 0.0,
        source_name: str = "",
    ) -> ObstacleRelocResult:
        c_obs = _QncObstacleRelocObs()
        c_obs.struct_size = ctypes.sizeof(_QncObstacleRelocObs)
        c_obs.sim_time_s = float(sim_time_s)
        c_obs.landmark_id = int(landmark_id)
        c_obs.dof_mode = int(dof_mode)
        c_obs.feature_odom[0] = float(feature_odom.x)
        c_obs.feature_odom[1] = float(feature_odom.y)
        c_obs.feature_odom[2] = float(feature_odom.yaw)
        c_obs.prior_map[0] = float(prior_map.x)
        c_obs.prior_map[1] = float(prior_map.y)
        c_obs.prior_map[2] = float(prior_map.yaw)
        c_obs.det_confidence = float(det_confidence)
        c_obs.fit_rms_m = float(fit_rms_m)

        c_odom = _to_c_leg_odom_state(odom_state)
        c_res = _QncObstacleRelocResult()
        c_res.struct_size = ctypes.sizeof(_QncObstacleRelocResult)

        rc = self._lib.qnc_obstacle_relocalizer_observe(
            self._handle,
            ctypes.byref(c_obs),
            ctypes.byref(c_odom),
            ctypes.byref(c_res),
        )
        _check_status(self._lib, rc, "ObstacleRelocalizer.observe")
        return ObstacleRelocResult(
            status=RelocStatus(int(c_res.status)),
            applied=bool(c_res.applied),
            dof_mode=RelocDofMode(int(c_res.dof_mode)),
            landmark_id=int(c_res.landmark_id),
            source_name=source_name or f"landmark_{int(c_res.landmark_id)}",
            pending_votes=int(c_res.pending_votes),
            required_votes=int(c_res.required_votes),
            T_map_odom=Pose2D(
                float(c_res.T_map_odom[0]),
                float(c_res.T_map_odom[1]),
                float(c_res.T_map_odom[2]),
            ),
            map_body=Pose2D(
                float(c_res.map_body[0]),
                float(c_res.map_body[1]),
                float(c_res.map_body[2]),
            ),
            delta_pos_m=float(c_res.delta_pos_m),
            delta_yaw_rad=float(c_res.delta_yaw_rad),
            delta_x_m=float(c_res.delta_x_m),
            delta_y_m=float(c_res.delta_y_m),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_obstacle_relocalizer_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


# =========================================================================
# Static Robocon 2027 Competition Blueprint Priors (ZERO Robot Ground Truth)
# =========================================================================

@dataclass(frozen=True)
class ArenaLandmarkPrior:
    landmark_id: int
    name: str
    obstacle_type: ObstacleType
    prior_map: Pose2D
    # When width falls inside full_width_band, both lateral edges are observed -> FULL_3DOF;
    # otherwise fall back strictly to LON_YAW_2DOF (never fabricate unobserved transverse axis!).
    full_width_band: tuple[float, float] | None = None
    always_full_3dof: bool = False
    descending: bool | None = None


DEFAULT_ROBOCON2027_POLES: tuple[tuple[float, float], ...] = (
    (3.30, -2.00),
    (4.20, -2.00),
    (5.10, -2.00),
    (6.00, -2.00),
    (6.00, -1.10),
    (6.00, -0.20),
)

DEFAULT_ROBOCON2027_LANDMARKS: tuple[ArenaLandmarkPrior, ...] = (
    # Narrow Bridge (platform_04: x in [-3.50, -0.50], y=2.00, W=0.40 m)
    ArenaLandmarkPrior(
        1, "narrow_bridge_e2w", ObstacleType.NARROW_BRIDGE,
        Pose2D(-0.50, 2.00, math.pi), always_full_3dof=True,
    ),
    ArenaLandmarkPrior(
        2, "narrow_bridge_w2e", ObstacleType.NARROW_BRIDGE,
        Pose2D(-3.50, 2.00, 0.0), always_full_3dof=True,
    ),
    # Stairs (stairs_07_00/01: x in [-4.64, -4.00], y=-2.00, W=0.80 m)
    ArenaLandmarkPrior(
        3, "stairs_up", ObstacleType.STAIRS,
        Pose2D(-4.00, -2.00, math.pi), full_width_band=(0.68, 0.88), descending=False,
    ),
    ArenaLandmarkPrior(
        4, "stairs_down", ObstacleType.STAIRS,
        Pose2D(-4.64, -2.00, 0.0), full_width_band=(0.68, 0.88), descending=True,
    ),
    # 20 deg Ramp (ramp_10: x=-6.20, y in [-1.60, -0.611], W=0.80 m)
    ArenaLandmarkPrior(
        5, "ramp_up", ObstacleType.RAMP,
        Pose2D(-6.20, -0.611, -0.5 * math.pi), full_width_band=(0.68, 0.88), descending=False,
    ),
    ArenaLandmarkPrior(
        6, "ramp_down", ObstacleType.RAMP,
        Pose2D(-6.20, -1.600, 0.5 * math.pi), full_width_band=(0.68, 0.88), descending=True,
    ),
    # High Wall (high_wall_00: x in [1.16, 1.24], y=2.00, W=0.80 m, H=0.30 m)
    ArenaLandmarkPrior(
        7, "high_wall_w2e", ObstacleType.HIGH_WALL,
        Pose2D(1.16, 2.00, 0.0), full_width_band=(0.72, 0.88),
    ),
    ArenaLandmarkPrior(
        8, "high_wall_e2w", ObstacleType.HIGH_WALL,
        Pose2D(1.24, 2.00, math.pi), full_width_band=(0.72, 0.88),
    ),
    # Limit Frame (x in [0.56, 1.44], y=-2.02, clear W=0.80 m)
    ArenaLandmarkPrior(
        9, "limit_frame_w2e", ObstacleType.LIMIT_FRAME,
        Pose2D(0.58, -2.02, 0.0), full_width_band=(0.72, 0.88),
    ),
    ArenaLandmarkPrior(
        10, "limit_frame_e2w", ObstacleType.LIMIT_FRAME,
        Pose2D(1.42, -2.02, math.pi), full_width_band=(0.72, 0.88),
    ),
)

_SLALOM_LANDMARK_ID = 11


def _fit_se2_kabsch_2d(src_xy: np.ndarray, dst_xy: np.ndarray) -> tuple[Pose2D, float]:
    """Rigid 2D SE(2) fit mapping src_xy [N,2] -> dst_xy [N,2] (returns Pose2D and RMS error)."""
    mu_s = np.mean(src_xy, axis=0)
    mu_d = np.mean(dst_xy, axis=0)
    ds = src_xy - mu_s
    dd = dst_xy - mu_d
    # Maximize sum dd . (R(theta) ds) -> cos_num, sin_num
    c_num = float(np.sum(ds[:, 0] * dd[:, 0] + ds[:, 1] * dd[:, 1]))
    s_num = float(np.sum(ds[:, 0] * dd[:, 1] - ds[:, 1] * dd[:, 0]))
    yaw = math.atan2(s_num, c_num)
    c, s = math.cos(yaw), math.sin(yaw)
    tx = float(mu_d[0] - (c * mu_s[0] - s * mu_s[1]))
    ty = float(mu_d[1] - (s * mu_s[0] + c * mu_s[1]))
    pred_x = tx + c * src_xy[:, 0] - s * src_xy[:, 1]
    pred_y = ty + s * src_xy[:, 0] + c * src_xy[:, 1]
    err2 = (pred_x - dst_xy[:, 0]) ** 2 + (pred_y - dst_xy[:, 1]) ** 2
    rms = math.sqrt(float(np.mean(err2)))
    return Pose2D(tx, ty, yaw), rms


class ArenaObstacleRelocalizer:
    """
    统一障碍物视觉扫描重定位器（C++17 核心 + Robocon2027 静态场地蓝图先验）。

    支持全部障碍类型（独木桥 / 楼梯 / 20° 斜坡 / 高墙 / L 形绕桩 / 限高框架），
    可直接挂载至 Web 工作台（单关 / 手动 / 全赛道）与 9 段全场地闭环控制器。
    """

    def __init__(
        self,
        *,
        config: ObstacleRelocConfig | None = None,
        landmarks: Sequence[ArenaLandmarkPrior] = DEFAULT_ROBOCON2027_LANDMARKS,
        prior_poles: Sequence[tuple[float, float]] = DEFAULT_ROBOCON2027_POLES,
    ) -> None:
        self._core = CppObstacleRelocalizer(config)
        self._landmarks = list(landmarks)
        self._prior_poles = [tuple(map(float, p)) for p in prior_poles]
        self._initial_T_map_odom = Pose2D()
        self._applied_count = 0
        self._last_source = "NONE"
        self._last_dof_mode = "NONE"
        self._last_time_s: float | None = None
        self._last_status = "IDLE"
        self._last_jump_pos_m = 0.0
        self._last_jump_yaw_deg = 0.0
        self._last_jump_dx_m = 0.0
        self._last_jump_dy_m = 0.0
        self._pending_votes = 0
        # Multi-frame static-anchor pole tracks in odom frame for anti-dynamic pole reloc
        # Each track keeps an IMMUTABLE first anchor (first_x, first_y, first_t) to defeat slow movers.
        self._pole_tracks: list[dict[str, Any]] = []
        self._prev_poles_stamp: float = -1.0

    def close(self) -> None:
        self._core.close()

    def reset(self, initial_T_map_odom: Pose2D) -> None:
        self._initial_T_map_odom = Pose2D(
            float(initial_T_map_odom.x),
            float(initial_T_map_odom.y),
            wrap_angle(float(initial_T_map_odom.yaw)),
        )
        self._core.reset(self._initial_T_map_odom)
        self._applied_count = 0
        self._last_source = "NONE"
        self._last_dof_mode = "NONE"
        self._last_time_s = None
        self._last_status = "IDLE"
        self._last_jump_pos_m = 0.0
        self._last_jump_yaw_deg = 0.0
        self._last_jump_dx_m = 0.0
        self._last_jump_dy_m = 0.0
        self._pending_votes = 0
        self._pole_tracks.clear()
        self._prev_poles_stamp = -1.0

    def set_map_odom(self, T_map_odom: Pose2D) -> None:
        self._core.set_map_odom(T_map_odom)

    def clear_votes(self) -> None:
        self._core.clear_votes()
        self._pending_votes = 0
        self._pole_tracks.clear()
        self._prev_poles_stamp = -1.0

    @property
    def T_map_odom(self) -> Pose2D:
        return self._core.get_map_odom()

    @property
    def applied_count(self) -> int:
        return self._applied_count

    def compose_map_body(self, odom: LegOdomState) -> Pose2D:
        return self.T_map_odom.compose(odom_state_to_pose2d(odom))

    def _record_result(self, res: ObstacleRelocResult, sim_time_s: float) -> ObstacleRelocResult:
        self._pending_votes = res.pending_votes
        self._last_status = res.status.name
        if res.applied:
            self._applied_count += 1
            self._last_source = res.source_name
            self._last_dof_mode = res.dof_mode.label
            self._last_time_s = float(sim_time_s)
            self._last_jump_pos_m = float(res.delta_pos_m)
            self._last_jump_yaw_deg = float(res.delta_yaw_deg)
            self._last_jump_dx_m = float(res.delta_x_m)
            self._last_jump_dy_m = float(res.delta_y_m)
        return res

    def _select_landmark(
        self,
        obstacle_type: ObstacleType,
        feature_odom: Pose2D,
        *,
        descending: bool | None = None,
    ) -> ArenaLandmarkPrior | None:
        feat_map = self.T_map_odom.compose(feature_odom)
        max_yaw = math.radians(self._core.config.max_drift_yaw_deg)
        best: ArenaLandmarkPrior | None = None
        best_score = 1e9
        for lm in self._landmarks:
            if lm.obstacle_type != obstacle_type:
                continue
            if lm.descending is not None and descending is not None and lm.descending != descending:
                continue
            dyaw = abs(wrap_angle(feat_map.yaw - lm.prior_map.yaw))
            if dyaw > max_yaw:
                continue
            dpos = math.hypot(feat_map.x - lm.prior_map.x, feat_map.y - lm.prior_map.y)
            if dpos > 1.45:
                continue
            score = dpos + 1.5 * dyaw
            if score < best_score:
                best_score = score
                best = lm
        return best

    def _dof_mode_for_width(self, lm: ArenaLandmarkPrior, width_m: float) -> RelocDofMode:
        if lm.always_full_3dof:
            return RelocDofMode.FULL_3DOF
        if lm.full_width_band is not None and math.isfinite(width_m):
            w_lo, w_hi = lm.full_width_band
            if w_lo <= width_m <= w_hi:
                return RelocDofMode.FULL_3DOF
        return RelocDofMode.LON_YAW_2DOF

    def observe_locked_feature(
        self,
        *,
        sim_time_s: float,
        feature_odom: Pose2D,
        prior_map: Pose2D,
        odom_state: LegOdomState,
        dof_mode: RelocDofMode = RelocDofMode.FULL_3DOF,
        landmark_id: int = 100,
        source_name: str = "locked_feature",
        det_confidence: float = 0.95,
        fit_rms_m: float = 0.0,
    ) -> ObstacleRelocResult:
        res = self._core.observe(
            sim_time_s=sim_time_s,
            landmark_id=landmark_id,
            dof_mode=dof_mode,
            feature_odom=feature_odom,
            prior_map=prior_map,
            odom_state=odom_state,
            det_confidence=det_confidence,
            fit_rms_m=fit_rms_m,
            source_name=source_name,
        )
        return self._record_result(res, sim_time_s)

    def observe_bridge(
        self,
        det: BridgeDetectionResult,
        odom_state: LegOdomState,
        *,
        expected_prior: Pose2D | None = None,
        source_name: str | None = None,
    ) -> ObstacleRelocResult | None:
        if det.is_duplicate_frame or det.verdict != EvidenceStatus.PASS:
            return None
        if not (all(math.isfinite(v) for v in det.entrance_bg) and math.isfinite(det.axis_yaw_bg)):
            return None
        op = odom_state_to_pose2d(odom_state)
        fx_o, fy_o = op.to_parent(float(det.entrance_bg[0]), float(det.entrance_bg[1]))
        fyaw_o = wrap_angle(op.yaw + float(det.axis_yaw_bg))
        feat_o = Pose2D(fx_o, fy_o, fyaw_o)

        if expected_prior is not None:
            prior = expected_prior
            lid = 1
            sname = source_name or "narrow_bridge"
        else:
            lm = self._select_landmark(ObstacleType.NARROW_BRIDGE, feat_o)
            if lm is None:
                return None
            prior = lm.prior_map
            lid = lm.landmark_id
            sname = source_name or lm.name

        rms = float(det.plane_rms_m) if math.isfinite(det.plane_rms_m) and det.plane_rms_m > 0.0 else 0.0
        return self.observe_locked_feature(
            sim_time_s=float(det.sim_time_s),
            feature_odom=feat_o,
            prior_map=prior,
            odom_state=odom_state,
            dof_mode=RelocDofMode.FULL_3DOF,
            landmark_id=lid,
            source_name=sname,
            det_confidence=float(det.confidence),
            fit_rms_m=rms,
        )

    def observe_ramp_stairs(
        self,
        det: RampStairsDetection,
        odom_state: LegOdomState,
        *,
        expected_prior: Pose2D | None = None,
        source_name: str | None = None,
        full_width_band: tuple[float, float] = (0.68, 0.88),
    ) -> ObstacleRelocResult | None:
        if det.is_duplicate_frame or det.verdict != EvidenceStatus.PASS:
            return None
        if det.detected_type not in (ObstacleType.STAIRS, ObstacleType.RAMP):
            return None
        if not (all(math.isfinite(v) for v in det.entrance_bg) and math.isfinite(det.axis_yaw_bg)):
            return None
        op = odom_state_to_pose2d(odom_state)
        fx_o, fy_o = op.to_parent(float(det.entrance_bg[0]), float(det.entrance_bg[1]))
        fyaw_o = wrap_angle(op.yaw + float(det.axis_yaw_bg))
        feat_o = Pose2D(fx_o, fy_o, fyaw_o)

        both_edges_visible = bool(getattr(det, "left_edge_visible", False)) and bool(
            getattr(det, "right_edge_visible", False)
        )
        if expected_prior is not None:
            prior = expected_prior
            lid = 3 if det.detected_type == ObstacleType.STAIRS else 5
            if det.is_descending:
                lid += 1
            sname = source_name or (
                ("stairs_down" if det.is_descending else "stairs_up")
                if det.detected_type == ObstacleType.STAIRS
                else ("ramp_down" if det.is_descending else "ramp_up")
            )
            w = float(det.width_m)
            dof = (
                RelocDofMode.FULL_3DOF
                if (both_edges_visible and math.isfinite(w) and full_width_band[0] <= w <= full_width_band[1])
                else RelocDofMode.LON_YAW_2DOF
            )
        else:
            lm = self._select_landmark(det.detected_type, feat_o, descending=bool(det.is_descending))
            if lm is None:
                return None
            prior = lm.prior_map
            lid = lm.landmark_id
            sname = source_name or lm.name
            dof = (
                self._dof_mode_for_width(lm, float(det.width_m))
                if both_edges_visible
                else RelocDofMode.LON_YAW_2DOF
            )

        rms = (
            float(det.stairs_holdout_rms_m)
            if det.detected_type == ObstacleType.STAIRS
            else float(det.ramp_holdout_rms_m)
        )
        rms = rms if (math.isfinite(rms) and rms > 0.0) else 0.0
        return self.observe_locked_feature(
            sim_time_s=float(det.sim_time_s),
            feature_odom=feat_o,
            prior_map=prior,
            odom_state=odom_state,
            dof_mode=dof,
            landmark_id=lid,
            source_name=sname,
            det_confidence=float(det.confidence),
            fit_rms_m=rms,
        )

    def observe_ext_obstacle(
        self,
        det: ExtObstacleDetection,
        odom_state: LegOdomState,
        *,
        expected_prior: Pose2D | None = None,
        source_name: str | None = None,
        full_width_band: tuple[float, float] = (0.72, 0.88),
    ) -> ObstacleRelocResult | None:
        if det.is_duplicate_frame or det.verdict != EvidenceStatus.PASS:
            return None
        if det.target_type not in (ObstacleType.HIGH_WALL, ObstacleType.LIMIT_FRAME):
            return None
        if not (all(math.isfinite(v) for v in det.trigger_bg) and math.isfinite(det.axis_yaw_bg)):
            return None
        op = odom_state_to_pose2d(odom_state)
        fx_o, fy_o = op.to_parent(float(det.trigger_bg[0]), float(det.trigger_bg[1]))
        fyaw_o = wrap_angle(op.yaw + float(det.axis_yaw_bg))
        feat_o = Pose2D(fx_o, fy_o, fyaw_o)

        if expected_prior is not None:
            prior = expected_prior
            lid = 7 if det.target_type == ObstacleType.HIGH_WALL else 9
            sname = source_name or det.target_type.name.lower()
            w = float(det.width_m)
            dof = (
                RelocDofMode.FULL_3DOF
                if (math.isfinite(w) and full_width_band[0] <= w <= full_width_band[1])
                else RelocDofMode.LON_YAW_2DOF
            )
        else:
            lm = self._select_landmark(det.target_type, feat_o)
            if lm is None:
                return None
            prior = lm.prior_map
            lid = lm.landmark_id
            sname = source_name or lm.name
            dof = self._dof_mode_for_width(lm, float(det.width_m))

        return self.observe_locked_feature(
            sim_time_s=float(det.sim_time_s),
            feature_odom=feat_o,
            prior_map=prior,
            odom_state=odom_state,
            dof_mode=dof,
            landmark_id=lid,
            source_name=sname,
            det_confidence=float(det.confidence),
            fit_rms_m=0.0,
        )

    def observe_pole_slalom(
        self,
        det: PoleSlalomDetection,
        odom_state: LegOdomState,
        *,
        prior_poles: Sequence[tuple[float, float]] | None = None,
        source_name: str = "l_piles_slalom",
    ) -> ObstacleRelocResult | None:
        """
        Multi-pole rigid SE(2) relocalization against the 6 static L-poles.
        Handles large drift (up to 0.65m / 22 deg) using rigid pairwise / multi-pole
        association + stationary-pole check (rejects moving decoys) + ambiguity check.
        """
        if det.is_duplicate_frame or det.verdict != EvidenceStatus.PASS or det.num_poles < 2:
            return None
        poles_ref = list(prior_poles) if prior_poles is not None else self._prior_poles
        if len(poles_ref) < 2:
            return None

        op = odom_state_to_pose2d(odom_state)
        cur_T = self.T_map_odom
        body_old = cur_T.compose(op)

        obs_odom: list[tuple[float, float]] = []
        for i in range(int(det.num_poles)):
            bx, by = float(det.pole_centers_bg[i, 0]), float(det.pole_centers_bg[i, 1])
            if math.isfinite(bx) and math.isfinite(by):
                obs_odom.append(op.to_parent(bx, by))
        if len(obs_odom) < 2:
            return None

        # Anti-dynamic multi-frame static-anchor dwell check in odom frame:
        # Track each pole against its IMMUTABLE first anchor over >= 0.195 s & >= 4 frames.
        # Rejects slow movers (0.25/0.50 m/s) as well as fast movers while admitting static poles cleanly.
        t_now = float(det.sim_time_s)
        if self._prev_poles_stamp > 0.0 and t_now < self._prev_poles_stamp - 1e-6:
            self._pole_tracks.clear()
        elif self._prev_poles_stamp > 0.0 and t_now <= self._prev_poles_stamp + 1e-6:
            return None

        # Prune expired tracks (> 0.50 s unseen)
        self._pole_tracks = [tr for tr in self._pole_tracks if (t_now - tr["last_t"]) <= 0.50]

        used_tracks: set[int] = set()
        static_obs: list[tuple[float, float]] = []
        for ox, oy in obs_odom:
            best_idx = -1
            best_d = 0.15
            for tidx, tr in enumerate(self._pole_tracks):
                if tidx in used_tracks:
                    continue
                d = math.hypot(ox - tr["last_x"], oy - tr["last_y"])
                if d < best_d:
                    best_d = d
                    best_idx = tidx
            if best_idx >= 0:
                used_tracks.add(best_idx)
                tr = self._pole_tracks[best_idx]
                tr["last_x"] = ox
                tr["last_y"] = oy
                tr["last_t"] = t_now
                tr["hits"] += 1
                disp = math.hypot(ox - tr["first_x"], oy - tr["first_y"])
                if disp > tr["max_disp"]:
                    tr["max_disp"] = disp
                span = t_now - tr["first_t"]
                if tr["max_disp"] > 0.035 or (span >= 0.115 and (disp / max(span, 1e-6)) >= 0.15):
                    tr["dynamic"] = True
                if (
                    (not tr["dynamic"])
                    and tr["hits"] >= 4
                    and span >= 0.195
                    and tr["max_disp"] <= 0.035
                    and (disp / max(span, 1e-6)) < 0.15
                ):
                    static_obs.append((ox, oy))
            else:
                self._pole_tracks.append(
                    {
                        "first_x": ox,
                        "first_y": oy,
                        "first_t": t_now,
                        "last_x": ox,
                        "last_y": oy,
                        "last_t": t_now,
                        "hits": 1,
                        "max_disp": 0.0,
                        "dynamic": False,
                    }
                )
        self._prev_poles_stamp = t_now
        if len(static_obs) < 2:
            return None

        # Enumerate rigid adjacent/skip-1 pole pairs in prior_poles and score full consensus fit
        max_p = self._core.config.max_drift_pos_m
        max_y = math.radians(self._core.config.max_drift_yaw_deg)
        candidates: list[tuple[float, int, float, Pose2D, Pose2D, Pose2D]] = []

        n_ref = len(poles_ref)
        n_obs = len(static_obs)
        obs_arr = np.asarray(static_obs, dtype=np.float64)
        ref_arr = np.asarray(poles_ref, dtype=np.float64)

        for i in range(n_obs):
            for j in range(i + 1, n_obs):
                d_obs = math.hypot(obs_arr[j, 0] - obs_arr[i, 0], obs_arr[j, 1] - obs_arr[i, 1])
                if d_obs < 0.75 or d_obs > 2.95:
                    continue
                for r0 in range(n_ref):
                    for r1 in range(n_ref):
                        if r0 == r1:
                            continue
                        d_ref = math.hypot(ref_arr[r1, 0] - ref_arr[r0, 0], ref_arr[r1, 1] - ref_arr[r0, 1])
                        if abs(d_obs - d_ref) > 0.065:
                            continue
                        # Initial SE(2) from pair (i->r0, j->r1)
                        src2 = np.array([obs_arr[i], obs_arr[j]], dtype=np.float64)
                        dst2 = np.array([ref_arr[r0], ref_arr[r1]], dtype=np.float64)
                        T_cand, rms2 = _fit_se2_kabsch_2d(src2, dst2)
                        b_cand = T_cand.compose(op)
                        d_body = math.hypot(b_cand.x - body_old.x, b_cand.y - body_old.y)
                        dy_body = abs(wrap_angle(b_cand.yaw - body_old.yaw))
                        if d_body > max_p or dy_body > max_y:
                            continue

                        # Collect all inlier poles agreeing with T_cand (<= 0.065 m)
                        src_in = []
                        dst_in = []
                        used_r: set[int] = set()
                        for oi in range(n_obs):
                            mx, my = T_cand.to_parent(float(obs_arr[oi, 0]), float(obs_arr[oi, 1]))
                            dists = np.hypot(ref_arr[:, 0] - mx, ref_arr[:, 1] - my)
                            ri = int(np.argmin(dists))
                            if float(dists[ri]) <= 0.065 and ri not in used_r:
                                used_r.add(ri)
                                src_in.append(obs_arr[oi])
                                dst_in.append(ref_arr[ri])
                        if len(src_in) < 2:
                            continue
                        src_m = np.asarray(src_in, dtype=np.float64)
                        dst_m = np.asarray(dst_in, dtype=np.float64)
                        T_refit, rms = _fit_se2_kabsch_2d(src_m, dst_m)
                        if rms > 0.045:
                            continue
                        b_refit = T_refit.compose(op)
                        d_b = math.hypot(b_refit.x - body_old.x, b_refit.y - body_old.y)
                        dy_b = abs(wrap_angle(b_refit.yaw - body_old.yaw))
                        if d_b > max_p or dy_b > max_y:
                            continue
                        # Express as (feature_odom, prior_map) anchored at first matched pole + fitted heading
                        p_src0 = src_m[0]
                        p_dst0 = dst_m[0]
                        feat_o = Pose2D(float(p_src0[0]), float(p_src0[1]), wrap_angle(-T_refit.yaw))
                        prior_m = Pose2D(float(p_dst0[0]), float(p_dst0[1]), 0.0)
                        score = d_b + 0.8 * dy_b + 4.0 * rms - 0.12 * len(src_in)
                        candidates.append((score, len(src_in), rms, feat_o, prior_m, b_refit))

        if not candidates:
            return None

        candidates.sort(key=lambda c: c[0])
        best = candidates[0]
        # Reject ambiguous distinct hypotheses (e.g., 1-pitch shift with nearly equal score!)
        for alt in candidates[1:]:
            b_sep = math.hypot(alt[5].x - best[5].x, alt[5].y - best[5].y)
            y_sep = abs(wrap_angle(alt[5].yaw - best[5].yaw))
            if (b_sep > 0.15 or y_sep > 0.10) and alt[1] >= best[1] and (alt[0] - best[0]) < 0.12:
                return None

        return self.observe_locked_feature(
            sim_time_s=t_now,
            feature_odom=best[3],
            prior_map=best[4],
            odom_state=odom_state,
            dof_mode=RelocDofMode.FULL_3DOF,
            landmark_id=_SLALOM_LANDMARK_ID,
            source_name=source_name,
            det_confidence=float(det.confidence),
            fit_rms_m=float(best[2]),
        )

    def get_telemetry_dict(self) -> dict[str, Any]:
        cur = self.T_map_odom
        init = self._initial_T_map_odom
        return {
            "applied_count": int(self._applied_count),
            "last_source": self._last_source,
            "last_dof_mode": self._last_dof_mode,
            "last_time_s": round(self._last_time_s, 3) if self._last_time_s is not None else None,
            "last_status": self._last_status,
            "pending_votes": int(self._pending_votes),
            "required_votes": int(self._core.config.min_consistent_votes),
            "T_map_odom": {
                "x": round(cur.x, 4),
                "y": round(cur.y, 4),
                "yaw_deg": round(math.degrees(cur.yaw), 2),
            },
            "delta_from_init": {
                "dx_m": round(cur.x - init.x, 4),
                "dy_m": round(cur.y - init.y, 4),
                "dyaw_deg": round(math.degrees(wrap_angle(cur.yaw - init.yaw)), 2),
            },
            "last_jump": {
                "pos_cm": round(self._last_jump_pos_m * 100.0, 2),
                "dx_cm": round(self._last_jump_dx_m * 100.0, 2),
                "dy_cm": round(self._last_jump_dy_m * 100.0, 2),
                "yaw_deg": round(self._last_jump_yaw_deg, 2),
            },
        }
