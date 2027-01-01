"""
ROBOCON 工作台真实视觉感知 Debug 叠加层引擎（零真值偷看、全向量化低耗时）。

严格红线：
1. 全部点云、语义着色、有效/NaN 统计与检测几何严格来自白名单 DepthFrame（含注入故障）、
   白名单消偏航 IMU (quat_wxyz)、白名单 LegOdomState 与真实 C++17 检测器输出；
2. 严禁读取任何 MuJoCo 世界障碍物坐标、gt_eval 或 XML 真值来伪造检测框或点云；
3. 仅在工作台侧运行，零侵入核心 C++17 库与阶段 1-7 代码。
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from quad_nav import (
    BridgeDetectionResult,
    BridgeDetectorConfig,
    BridgeFsmState,
    BridgeRejectReason,
    BridgeTrackState,
    CppBridgeDetector,
    CppExtObstacleDetector,
    CppPoleSlalomDetector,
    CppRampStairsDetector,
    CppRoughPitDetector,
    DepthFrame,
    EvidenceStatus,
    ExtObstacleDetection,
    ImuSample,
    LegOdomState,
    ObstacleType,
    PoleSlalomDetection,
    RampStairsDetection,
    RoughPitDetection,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_BRIDGE_DET_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"


@dataclass
class VisionDebugConfig:
    """工作台视觉 Debug 开关（默认全开，支持前端一键总控与细粒度子开关）。"""

    enabled: bool = True
    semantic: bool = True
    geometry: bool = True
    map_points: bool = True
    hud: bool = True

    def to_dict(self) -> dict[str, bool]:
        return {k: bool(v) for k, v in asdict(self).items()}

    def update(self, patch: dict[str, Any]) -> "VisionDebugConfig":
        d = self.to_dict()
        for k in ("enabled", "semantic", "geometry", "map_points", "hud"):
            if k in patch and patch[k] is not None:
                d[k] = bool(patch[k])
        return VisionDebugConfig(**d)


def quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    """将消偏航机载 IMU 四元数 [w,x,y,z] 转为 R_{B_g <- B}（3x3）。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_wxyz_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _bg_to_map_xy(
    px_bg: float,
    py_bg: float,
    odom_map_x: float,
    odom_map_y: float,
    odom_map_yaw: float,
) -> list[float]:
    c = math.cos(odom_map_yaw)
    s = math.sin(odom_map_yaw)
    return [
        round(odom_map_x + c * px_bg - s * py_bg, 4),
        round(odom_map_y + s * px_bg + c * py_bg, 4),
    ]


class VisionDebugProcessor:
    """
    管理真实 C++17 检测器探针、向量化深度语义分割、3D->2D 精确投影与 2D 态势点云提取。
    """

    def __init__(self, bridge_det_yaml: Path = DEFAULT_BRIDGE_DET_YAML) -> None:
        self.config = VisionDebugConfig()

        # Lazy/dedicated read-only C++17 detectors for debug visibility in non-bridge/manual modes
        det_cfg = BridgeDetectorConfig.from_yaml(bridge_det_yaml)
        self._bridge_det = CppBridgeDetector(det_cfg)
        self._pole_det = CppPoleSlalomDetector()
        self._rs_det = CppRampStairsDetector()
        self._pit_det = CppRoughPitDetector()
        self._ext_det = CppExtObstacleDetector()

        # Cached normalized ray grid for fast vectorized back-projection
        self._ray_key: tuple[int, int, float, float, float, float] | None = None
        self._ray_xn: np.ndarray | None = None
        self._ray_yn: np.ndarray | None = None

        # Latest computed snapshot (safe for API / HUD / 2D map)
        self._latest_state: dict[str, Any] = self._make_idle_state()
        self._latest_masks: dict[str, np.ndarray] | None = None
        self._latest_cam_geoms: list[dict[str, Any]] = []
        self._latest_K: np.ndarray | None = None
        self._latest_T_BC: np.ndarray | None = None
        self._latest_R_bg_b: np.ndarray | None = None
        self._last_raw_det_kind: str = "none"
        self._last_raw_det: Any = None
        # Global persistent L-array pole slot tracker (P0..P5 in odom_map frame; strictly zero GT!)
        self._global_pole_slots_map: list[list[float]] | None = None
        self._global_pole_long_yaw_map: float | None = None
        self._global_pole_turn_sign: int = 1

    def close(self) -> None:
        for attr in ("_bridge_det", "_pole_det", "_rs_det", "_pit_det", "_ext_det"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def reset(self) -> None:
        for obj in (self._bridge_det, self._pole_det, self._rs_det, self._pit_det, self._ext_det):
            if obj is not None:
                obj.reset()
        self._latest_state = self._make_idle_state()
        self._latest_masks = None
        self._latest_cam_geoms = []
        self._last_raw_det_kind = "none"
        self._last_raw_det = None
        self._global_pole_slots_map = None
        self._global_pole_long_yaw_map = None
        self._global_pole_turn_sign = 1

    def get_last_raw_detection(self) -> tuple[str, Any]:
        return self._last_raw_det_kind, self._last_raw_det

    def _make_idle_state(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "detector_name": "NONE",
            "status": "IDLE",
            "reject_reason": "NONE",
            "valid_ratio": 0.0,
            "nan_ratio": 1.0,
            "obstacle_points": 0,
            "ground_points": 0,
            "dropoff_points": 0,
            "confidence": 0.0,
            "rms_mm": None,
            "ground_z_bg": -0.303,
            "compute_ms": 0.0,
            "extra_metrics": {},
            "map_obs_pts": [],
            "map_ground_pts": [],
            "map_geoms": [],
        }

    def get_state_dict(self) -> dict[str, Any]:
        st = dict(self._latest_state)
        st["config"] = self.config.to_dict()
        return st

    def _ensure_ray_grid(self, width: int, height: int, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        key = (width, height, round(fx, 4), round(fy, 4), round(cx, 4), round(cy, 4))
        if self._ray_key != key or self._ray_xn is None or self._ray_yn is None:
            u = np.arange(width, dtype=np.float32)
            v = np.arange(height, dtype=np.float32)
            uu, vv = np.meshgrid(u, v)
            self._ray_xn = (uu - np.float32(cx)) / np.float32(fx)
            self._ray_yn = (vv - np.float32(cy)) / np.float32(fy)
            self._ray_key = key
        return self._ray_xn, self._ray_yn

    def _select_detector_kind(
        self,
        *,
        mode: str,
        preset_id: str,
        active_obstacle_type: ObstacleType | None,
        odom_map_pose: tuple[float, float, float] | None = None,
    ) -> tuple[str, ObstacleType]:
        if mode == "skill_bridge":
            return "bridge", ObstacleType.NARROW_BRIDGE
        if mode == "skill_slalom":
            return "pole_slalom", ObstacleType.POLE_SLALOM
        if mode == "skill_stairs":
            return "ramp_stairs", ObstacleType.STAIRS
        if mode == "skill_ramp":
            return "ramp_stairs", ObstacleType.RAMP
        if mode == "skill_rough_pit":
            return "rough_pit", ObstacleType.ROUGH_PIT
        if mode == "full_course" and active_obstacle_type is not None:
            if active_obstacle_type == ObstacleType.NARROW_BRIDGE:
                return "bridge", ObstacleType.NARROW_BRIDGE
            if active_obstacle_type == ObstacleType.POLE_SLALOM:
                return "pole_slalom", ObstacleType.POLE_SLALOM
            if active_obstacle_type in (ObstacleType.RAMP, ObstacleType.STAIRS):
                return "ramp_stairs", active_obstacle_type
            if active_obstacle_type == ObstacleType.ROUGH_PIT:
                return "rough_pit", ObstacleType.ROUGH_PIT
            if active_obstacle_type in (
                ObstacleType.HIGH_WALL,
                ObstacleType.LIMIT_FRAME,
                ObstacleType.PLATFORM_GAP,
                ObstacleType.STEPPING_STONES,
                ObstacleType.TIRE_ARRAY,
            ):
                return "ext", active_obstacle_type
        # Manual mode: pick relevant C++ detector by user-selected TP obstacle context
        pid = (preset_id or "").lower()
        if "bridge" in pid:
            return "bridge", ObstacleType.NARROW_BRIDGE
        if "slalom" in pid:
            return "pole_slalom", ObstacleType.POLE_SLALOM
        if "stairs" in pid:
            return "ramp_stairs", ObstacleType.STAIRS
        if "ramp" in pid:
            return "ramp_stairs", ObstacleType.RAMP
        if "pit" in pid:
            return "rough_pit", ObstacleType.ROUGH_PIT
        if "high_wall" in pid:
            return "ext", ObstacleType.HIGH_WALL
        if "gap" in pid:
            return "ext", ObstacleType.PLATFORM_GAP
        if "limit_frame" in pid:
            return "ext", ObstacleType.LIMIT_FRAME
        if "tire" in pid:
            return "ext", ObstacleType.TIRE_ARRAY
        if "stepping" in pid:
            return "ext", ObstacleType.STEPPING_STONES
        # Fallback for manual roaming from start_zone/custom: pick nearest static blueprint landmark
        # using ONLY estimated odom_map_pose (zero GT!).
        if odom_map_pose is not None:
            rx, ry, ryaw = odom_map_pose
            # Static blueprint centroids: (x, y, kind, otype)
            static_zones = (
                (-2.00, 2.00, "bridge", ObstacleType.NARROW_BRIDGE),
                (-4.32, -2.00, "ramp_stairs", ObstacleType.STAIRS),
                (-6.20, -1.10, "ramp_stairs", ObstacleType.RAMP),
                (1.20, 2.00, "ext", ObstacleType.HIGH_WALL),
                (1.00, -2.02, "ext", ObstacleType.LIMIT_FRAME),
                (4.65, -1.70, "pole_slalom", ObstacleType.POLE_SLALOM),
                (-5.70, 1.50, "rough_pit", ObstacleType.ROUGH_PIT),
            )
            best_d = 3.2
            best_pair = ("bridge", ObstacleType.NARROW_BRIDGE)
            for zx, zy, dk, ot in static_zones:
                d = math.hypot(rx - zx, ry - zy)
                if d < best_d:
                    best_d = d
                    best_pair = (dk, ot)
            return best_pair
        return "bridge", ObstacleType.NARROW_BRIDGE

    # ------------------------------------------------------------------
    # Core update (runs on sim thread at camera cadence; strictly zero GT)
    # ------------------------------------------------------------------

    def _resolve_global_pole_slots(
        self,
        det_poles_map: list[tuple[float, float]],
        odom_map_pose: tuple[float, float, float],
        *,
        pdet: PoleSlalomDetection,
        live_pole_slots_map: list[list[float]] | None,
    ) -> list[int]:
        """Assign each detected pole a globally stable L-array slot ID P0..P5 (strictly zero GT).

        Priority:
          1. Live locked PoleSlalomSkillFSM estimated_poles_odom transformed into odom_map (6x2);
          2. Pure odom_map L-array geometry reconstruction & rolling EMA update from depth detections.
        Returns a list of slot IDs in [0..5] (or -1 if unassociated outlier), one-to-one matched.
        """
        pitch = 0.90
        if live_pole_slots_map is not None and len(live_pole_slots_map) == 6:
            valid_live = all(
                math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
                for p in live_pole_slots_map
            )
            if valid_live:
                # Verify live poles aren't all uninitialized (0, 0)
                span = math.hypot(
                    float(live_pole_slots_map[3][0]) - float(live_pole_slots_map[0][0]),
                    float(live_pole_slots_map[3][1]) - float(live_pole_slots_map[0][1]),
                )
                if span > 0.50:
                    self._global_pole_slots_map = [
                        [float(p[0]), float(p[1])] for p in live_pole_slots_map
                    ]
                    self._global_pole_long_yaw_map = math.atan2(
                        float(live_pole_slots_map[3][1]) - float(live_pole_slots_map[0][1]),
                        float(live_pole_slots_map[3][0]) - float(live_pole_slots_map[0][0]),
                    )

        # Fallback pure-odom-map L-array slot reconstruction when FSM slots are not yet available
        if self._global_pole_slots_map is None and len(det_poles_map) >= 2:
            rx, ry, ryaw = odom_map_pose
            rfwd_x, rfwd_y = math.cos(ryaw), math.sin(ryaw)
            best_pair: tuple[int, int] | None = None
            best_score = -1e9
            for i in range(len(det_poles_map)):
                for j in range(len(det_poles_map)):
                    if i == j:
                        continue
                    dx = det_poles_map[j][0] - det_poles_map[i][0]
                    dy = det_poles_map[j][1] - det_poles_map[i][1]
                    d = math.hypot(dx, dy)
                    if not (pitch - 0.16 <= d <= pitch + 0.16):
                        continue
                    ux, uy = dx / d, dy / d
                    align = ux * rfwd_x + uy * rfwd_y
                    if align < 0.30:
                        continue
                    score = 2.0 * align - math.hypot(det_poles_map[i][0] - rx, det_poles_map[i][1] - ry)
                    if score > best_score:
                        best_score = score
                        best_pair = (i, j)
            if best_pair is not None:
                ia, ib = best_pair
                ux = det_poles_map[ib][0] - det_poles_map[ia][0]
                uy = det_poles_map[ib][1] - det_poles_map[ia][1]
                un = max(1e-9, math.hypot(ux, uy))
                ux, uy = ux / un, uy / un
                collinear = []
                for px, py in det_poles_map:
                    lat = abs(-uy * (px - det_poles_map[ia][0]) + ux * (py - det_poles_map[ia][1]))
                    if lat <= 0.18:
                        collinear.append((px, py))
                collinear.sort(key=lambda pt: pt[0] * ux + pt[1] * uy)
                if len(collinear) >= 2:
                    dx_c = collinear[-1][0] - collinear[0][0]
                    dy_c = collinear[-1][1] - collinear[0][1]
                    nc = max(1e-9, math.hypot(dx_c, dy_c))
                    ux, uy = dx_c / nc, dy_c / nc
                p0x, p0y = collinear[0]
                long_yaw = math.atan2(uy, ux)
                turn_sign = 1
                if pdet.corner_detected and math.isfinite(float(pdet.short_arm_yaw_bg)) and math.isfinite(float(pdet.long_arm_yaw_bg)):
                    dyaw_l = math.atan2(
                        math.sin(float(pdet.short_arm_yaw_bg) - float(pdet.long_arm_yaw_bg)),
                        math.cos(float(pdet.short_arm_yaw_bg) - float(pdet.long_arm_yaw_bg)),
                    )
                    turn_sign = 1 if dyaw_l >= 0.0 else -1
                short_yaw = long_yaw + turn_sign * 0.5 * math.pi
                sx, sy = math.cos(short_yaw), math.sin(short_yaw)
                slots = [[p0x + k * pitch * ux, p0y + k * pitch * uy] for k in range(4)]
                p3x, p3y = slots[3]
                slots.append([p3x + pitch * sx, p3y + pitch * sy])
                slots.append([p3x + 2.0 * pitch * sx, p3y + 2.0 * pitch * sy])
                self._global_pole_slots_map = slots
                self._global_pole_long_yaw_map = long_yaw
                self._global_pole_turn_sign = turn_sign

        if self._global_pole_slots_map is None:
            return list(range(len(det_poles_map)))

        # Check upstream pole discovery if fallback tracker initialized on P1 instead of P0
        if live_pole_slots_map is None and self._global_pole_long_yaw_map is not None:
            ux = math.cos(self._global_pole_long_yaw_map)
            uy = math.sin(self._global_pole_long_yaw_map)
            p_up_x = self._global_pole_slots_map[0][0] - pitch * ux
            p_up_y = self._global_pole_slots_map[0][1] - pitch * uy
            for px, py in det_poles_map:
                if math.hypot(px - p_up_x, py - p_up_y) < 0.24:
                    short_yaw = self._global_pole_long_yaw_map + self._global_pole_turn_sign * 0.5 * math.pi
                    sx, sy = math.cos(short_yaw), math.sin(short_yaw)
                    new_slots = [[px + k * pitch * ux, py + k * pitch * uy] for k in range(4)]
                    p3x, p3y = new_slots[3]
                    new_slots.append([p3x + pitch * sx, p3y + pitch * sy])
                    new_slots.append([p3x + 2.0 * pitch * sx, p3y + 2.0 * pitch * sy])
                    self._global_pole_slots_map = new_slots
                    break

        # Greedy minimum-distance one-to-one assignment between detected poles and global P0..P5 slots
        pairs: list[tuple[float, int, int]] = []
        for di, (mx, my) in enumerate(det_poles_map):
            for si, (sx_m, sy_m) in enumerate(self._global_pole_slots_map):
                d = math.hypot(mx - sx_m, my - sy_m)
                if d <= 0.34:
                    pairs.append((d, di, si))
        pairs.sort(key=lambda it: it[0])
        assigned = [-1] * len(det_poles_map)
        used_slots: set[int] = set()
        for _, di, si in pairs:
            if assigned[di] == -1 and si not in used_slots:
                assigned[di] = si
                used_slots.add(si)
                # Gentle EMA refinement in standalone/manual mode when live FSM slots aren't provided
                if live_pole_slots_map is None:
                    a = 0.20
                    self._global_pole_slots_map[si][0] = (1.0 - a) * self._global_pole_slots_map[si][0] + a * det_poles_map[di][0]
                    self._global_pole_slots_map[si][1] = (1.0 - a) * self._global_pole_slots_map[si][1] + a * det_poles_map[di][1]
        return assigned

    def process_frame(
        self,
        *,
        depth_frame: DepthFrame | None,
        imu: ImuSample,
        odom: LegOdomState,
        odom_map_pose: tuple[float, float, float],
        mode: str,
        preset_id: str,
        fsm_state_name: str,
        drop_active: bool,
        nan_active: bool,
        bridge_det_live: BridgeDetectionResult | None = None,
        bridge_track_live: BridgeTrackState | None = None,
        mission_target_locked: bool = False,
        active_obstacle_type: ObstacleType | None = None,
        live_pole_slots_map: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        det_kind, target_otype = self._select_detector_kind(
            mode=mode,
            preset_id=preset_id,
            active_obstacle_type=active_obstacle_type,
            odom_map_pose=odom_map_pose,
        )
        det_name_map = {
            "bridge": "CppBridgeDetector",
            "pole_slalom": "CppPoleSlalomDetector",
            "ramp_stairs": "CppRampStairsDetector",
            "rough_pit": "CppRoughPitDetector",
            "ext": f"CppExtDetector({target_otype.name})",
        }
        detector_name = det_name_map.get(det_kind, "DepthPerception")

        # Handle dropped camera frame honestly
        if drop_active or depth_frame is None:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._latest_masks = None
            self._latest_cam_geoms = []
            self._last_raw_det_kind = "none"
            self._last_raw_det = None
            self._latest_state = {
                "config": self.config.to_dict(),
                "detector_name": detector_name,
                "status": "STALE",
                "reject_reason": "camera_frame_drop" if drop_active else "no_depth_frame",
                "valid_ratio": 0.0,
                "nan_ratio": 1.0,
                "obstacle_points": 0,
                "ground_points": 0,
                "dropoff_points": 0,
                "confidence": 0.0,
                "rms_mm": None,
                "ground_z_bg": -0.303,
                "compute_ms": dt_ms,
                "extra_metrics": {},
                "map_obs_pts": [],
                "map_ground_pts": [],
                "map_geoms": [],
            }
            return self.get_state_dict()

        # 1. Run real C++17 detector (or reuse live NarrowBridgeSkill detection)
        status = "SEARCH"
        reject_reason = "NONE"
        confidence = 0.0
        rms_mm: float | None = None
        ground_z_bg = -0.303
        has_ground = False
        R_bg_b = quat_wxyz_to_rot(imu.quat_wxyz)
        extra_metrics: dict[str, Any] = {}
        cam_geoms: list[dict[str, Any]] = []
        map_geoms: list[dict[str, Any]] = []

        ox_m, oy_m, oyaw_m = odom_map_pose

        # Compute raw depth validity statistics first
        H, W = int(depth_frame.height), int(depth_frame.width)
        depth_m = depth_frame.depth_m
        valid = (
            depth_frame.valid_mask
            & np.isfinite(depth_m)
            & (depth_m >= float(depth_frame.min_depth_m))
            & (depth_m <= float(depth_frame.max_depth_m))
        )
        total_px = max(1, H * W)
        valid_count = int(np.count_nonzero(valid))
        valid_ratio = float(valid_count) / float(total_px)
        nan_ratio = 1.0 - valid_ratio

        # Run detector (only if not completely empty, or run anyway to get authentic C++ reject_reason!)
        self._last_raw_det_kind = "none"
        self._last_raw_det = None
        self._global_pole_slots_map = None
        self._global_pole_long_yaw_map = None
        self._global_pole_turn_sign = 1
        if det_kind == "bridge":
            bdet: BridgeDetectionResult | None = bridge_det_live
            if bdet is None and self._bridge_det is not None:
                try:
                    bdet = self._bridge_det.detect(depth_frame, imu)
                except Exception:
                    bdet = None

            if bdet is not None:
                self._last_raw_det_kind = "bridge"
                self._last_raw_det = bdet
                R_bg_b = np.asarray(bdet.R_bg_b, dtype=np.float64)
                if bdet.has_ground_plane and math.isfinite(bdet.ground_z_bg):
                    ground_z_bg = float(bdet.ground_z_bg)
                    has_ground = True
                confidence = float(bdet.confidence)
                if math.isfinite(bdet.plane_rms_m) and bdet.plane_rms_m > 0.0:
                    rms_mm = round(float(bdet.plane_rms_m) * 1000.0, 2)
                if bdet.verdict == EvidenceStatus.PASS:
                    status = "LOCKED"
                    reject_reason = "NONE"
                elif bdet.verdict == EvidenceStatus.REJECT:
                    status = "REJECTED"
                    reject_reason = bdet.reject_reason.name.lower()
                else:
                    status = "SEARCH"
                    reject_reason = bdet.reject_reason.name.lower() if bdet.reject_reason != BridgeRejectReason.NONE else "no_lock"

                extra_metrics = {
                    "width_m": round(float(bdet.width_m), 3) if math.isfinite(bdet.width_m) else None,
                    "height_m": round(float(bdet.height_m), 3) if math.isfinite(bdet.height_m) else None,
                    "covisible_m": round(float(bdet.covisible_length_m), 2) if math.isfinite(bdet.covisible_length_m) else None,
                    "edge_err_deg": round(float(bdet.edge_parallel_err_deg), 2) if math.isfinite(bdet.edge_parallel_err_deg) else None,
                }

                if bdet.verdict == EvidenceStatus.PASS or bdet.inlier_point_count >= 60:
                    z_deck = float(bdet.entrance_bg[2]) if math.isfinite(bdet.entrance_bg[2]) else (ground_z_bg + 0.10)
                    l0 = [float(bdet.left_edge_start_bg[0]), float(bdet.left_edge_start_bg[1]), z_deck]
                    l1 = [float(bdet.left_edge_end_bg[0]), float(bdet.left_edge_end_bg[1]), z_deck]
                    r0 = [float(bdet.right_edge_start_bg[0]), float(bdet.right_edge_start_bg[1]), z_deck]
                    r1 = [float(bdet.right_edge_end_bg[0]), float(bdet.right_edge_end_bg[1]), z_deck]
                    if all(math.isfinite(v) for v in (*l0, *l1, *r0, *r1)) and math.hypot(l1[0] - l0[0], l1[1] - l0[1]) > 0.15:
                        c0 = [0.5 * (l0[0] + r0[0]), 0.5 * (l0[1] + r0[1]), z_deck]
                        c1 = [0.5 * (l1[0] + r1[0]), 0.5 * (l1[1] + r1[1]), z_deck]
                        locked_flag = bdet.verdict == EvidenceStatus.PASS
                        cam_geoms.append({
                            "type": "bridge",
                            "locked": locked_flag,
                            "left": [l0, l1],
                            "right": [r0, r1],
                            "center": [c0, c1],
                            "entrance": [float(bdet.entrance_bg[0]), float(bdet.entrance_bg[1]), z_deck],
                            "label": f"BRIDGE W={bdet.width_m:.2f}m H={bdet.height_m:.2f}m",
                        })
                        map_geoms.append({
                            "type": "bridge",
                            "locked": locked_flag,
                            "status": status,
                            "left": [_bg_to_map_xy(l0[0], l0[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(l1[0], l1[1], ox_m, oy_m, oyaw_m)],
                            "right": [_bg_to_map_xy(r0[0], r0[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(r1[0], r1[1], ox_m, oy_m, oyaw_m)],
                            "center": [_bg_to_map_xy(c0[0], c0[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(c1[0], c1[1], ox_m, oy_m, oyaw_m)],
                            "entrance": _bg_to_map_xy(bdet.entrance_bg[0], bdet.entrance_bg[1], ox_m, oy_m, oyaw_m),
                            "label": f"Bridge {status}",
                        })

            # If in CROSS with a locked odom track (and live single-frame bridge detector couldn't see approach entrance),
            # project the REAL locked BridgeTrackState corridor from odom -> B_g!
            if (
                bridge_track_live is not None
                and bridge_track_live.is_locked
                and not cam_geoms
                and not nan_active
                and valid_ratio >= 0.08
            ):
                status = "LOCKED"
                reject_reason = "NONE"
                confidence = max(confidence, float(bridge_track_live.confidence))
                tr = bridge_track_live
                ax_o, ay_o, az_o = float(tr.entrance_odom[0]), float(tr.entrance_odom[1]), float(tr.entrance_odom[2])
                tyaw_o = float(tr.axis_yaw_odom)
                hw = 0.5 * float(tr.width_m)
                length_vis = float(tr.length_m) if (tr.length_known and tr.length_m is not None) else 3.0

                ox_l, oy_l, oz_l = float(odom.pos_odom[0]), float(odom.pos_odom[1]), float(odom.pos_odom[2])
                oyaw_l = _quat_wxyz_to_yaw(odom.quat_odom_body_wxyz)
                co, so = math.cos(-oyaw_l), math.sin(-oyaw_l)

                def _odom_pt_to_bg(x_o: float, y_o: float, z_o: float) -> list[float]:
                    dx, dy = x_o - ox_l, y_o - oy_l
                    return [co * dx - so * dy, so * dx + co * dy, z_o - oz_l]

                ux, uy = math.cos(tyaw_o), math.sin(tyaw_o)
                nx, ny = -uy, ux
                p_l0 = _odom_pt_to_bg(ax_o + hw * nx, ay_o + hw * ny, az_o)
                p_l1 = _odom_pt_to_bg(ax_o + length_vis * ux + hw * nx, ay_o + length_vis * uy + hw * ny, az_o)
                p_r0 = _odom_pt_to_bg(ax_o - hw * nx, ay_o - hw * ny, az_o)
                p_r1 = _odom_pt_to_bg(ax_o + length_vis * ux - hw * nx, ay_o + length_vis * uy - hw * ny, az_o)
                p_c0 = _odom_pt_to_bg(ax_o, ay_o, az_o)
                p_c1 = _odom_pt_to_bg(ax_o + length_vis * ux, ay_o + length_vis * uy, az_o)
                cam_geoms.append({
                    "type": "bridge",
                    "locked": True,
                    "left": [p_l0, p_l1],
                    "right": [p_r0, p_r1],
                    "center": [p_c0, p_c1],
                    "entrance": p_c0,
                    "label": f"BRIDGE TRACK W={tr.width_m:.2f}m",
                })
                map_geoms.append({
                    "type": "bridge",
                    "locked": True,
                    "status": "LOCKED",
                    "left": [_bg_to_map_xy(p_l0[0], p_l0[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(p_l1[0], p_l1[1], ox_m, oy_m, oyaw_m)],
                    "right": [_bg_to_map_xy(p_r0[0], p_r0[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(p_r1[0], p_r1[1], ox_m, oy_m, oyaw_m)],
                    "center": [_bg_to_map_xy(p_c0[0], p_c0[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(p_c1[0], p_c1[1], ox_m, oy_m, oyaw_m)],
                    "entrance": _bg_to_map_xy(p_c0[0], p_c0[1], ox_m, oy_m, oyaw_m),
                    "label": "Bridge LOCKED",
                })

        elif det_kind == "pole_slalom" and self._pole_det is not None:
            pdet: PoleSlalomDetection = self._pole_det.detect(depth_frame, imu)
            self._last_raw_det_kind = "pole_slalom"
            self._last_raw_det = pdet
            R_bg_b = np.asarray(pdet.R_bg_b, dtype=np.float64)
            if pdet.has_ground_plane and math.isfinite(pdet.ground_z_bg):
                ground_z_bg = float(pdet.ground_z_bg)
                has_ground = True
            confidence = float(pdet.confidence)
            if pdet.verdict == EvidenceStatus.PASS:
                status = "LOCKED"
                reject_reason = "NONE"
            elif pdet.verdict == EvidenceStatus.REJECT:
                status = "REJECTED"
                reject_reason = "insufficient_valid_points" if valid_ratio < 0.08 else "pole_graph_rejected"
            else:
                status = "LOCKED" if (mission_target_locked and not nan_active and valid_ratio >= 0.08 and pdet.num_poles > 0) else "SEARCH"
                reject_reason = "too_few_points" if valid_ratio < 0.08 else ("no_poles_visible" if pdet.num_poles == 0 else "no_lock")

            extra_metrics = {
                "num_poles": int(pdet.num_poles),
                "l_graph_valid": bool(pdet.l_graph_valid),
                "corner_detected": bool(pdet.corner_detected),
                "pitch_m": round(float(pdet.measured_pitch_m), 3) if math.isfinite(pdet.measured_pitch_m) else None,
            }

            det_entries: list[tuple[int, float, float, float, float, float, float]] = []
            for i in range(int(pdet.num_poles)):
                px, py = float(pdet.pole_centers_bg[i, 0]), float(pdet.pole_centers_bg[i, 1])
                pr = float(pdet.pole_radii_m[i]) if i < len(pdet.pole_radii_m) else 0.05
                ph = float(pdet.pole_heights_m[i]) if i < len(pdet.pole_heights_m) else 0.20
                if not (math.isfinite(px) and math.isfinite(py)):
                    continue
                mx, my = _bg_to_map_xy(px, py, ox_m, oy_m, oyaw_m)
                det_entries.append((i, px, py, pr, ph, mx, my))

            slot_ids = self._resolve_global_pole_slots(
                [(e[5], e[6]) for e in det_entries],
                odom_map_pose,
                pdet=pdet,
                live_pole_slots_map=live_pole_slots_map,
            )

            poles_cam = []
            poles_map = []
            visible_slot_labels: list[str] = []
            for idx_e, (raw_i, px, py, pr, ph, mx, my) in enumerate(det_entries):
                slot_id = slot_ids[idx_e] if idx_e < len(slot_ids) else -1
                is_corner = (
                    (slot_id == 3)
                    if slot_id >= 0
                    else bool(pdet.corner_detected and raw_i == int(pdet.corner_pole_index))
                )
                is_locked = bool(pdet.verdict == EvidenceStatus.PASS or pdet.l_graph_valid or self._global_pole_slots_map is not None)
                lbl = (f"P{slot_id}*" if is_corner else f"P{slot_id}") if slot_id >= 0 else "P?"
                visible_slot_labels.append(lbl)
                poles_cam.append({
                    "x": px,
                    "y": py,
                    "z_base": ground_z_bg,
                    "r": max(0.03, min(0.12, pr)),
                    "h": max(0.10, min(0.50, ph)),
                    "slot_id": int(slot_id),
                    "label": lbl,
                    "locked": is_locked,
                    "is_corner": is_corner,
                })
                poles_map.append({
                    "x": mx,
                    "y": my,
                    "r": round(max(0.03, min(0.12, pr)), 3),
                    "slot_id": int(slot_id),
                    "label": lbl,
                    "locked": is_locked,
                    "is_corner": is_corner,
                })
            extra_metrics["visible_pole_slots"] = visible_slot_labels
            if self._global_pole_slots_map is not None:
                extra_metrics["global_pole_slots_map"] = [
                    [round(float(p[0]), 3), round(float(p[1]), 3)] for p in self._global_pole_slots_map
                ]
            if poles_cam:
                cam_geoms.append({"type": "poles", "poles": poles_cam})
                map_geoms.append({"type": "poles", "status": status, "poles": poles_map})

            circles_cam = []
            circles_map = []
            for cname, cvalid, cbg in (
                ("A", pdet.circle_a_valid, pdet.circle_a_bg),
                ("C", pdet.circle_c_valid, pdet.circle_c_bg),
                ("B", pdet.circle_b_valid, pdet.circle_b_bg),
            ):
                if cvalid and math.isfinite(cbg[0]) and math.isfinite(cbg[1]):
                    circles_cam.append({"name": cname, "x": float(cbg[0]), "y": float(cbg[1]), "z": ground_z_bg, "r": 0.15})
                    mx, my = _bg_to_map_xy(float(cbg[0]), float(cbg[1]), ox_m, oy_m, oyaw_m)
                    circles_map.append({"name": cname, "x": mx, "y": my, "r": 0.15})
            if circles_cam:
                cam_geoms.append({"type": "circles", "circles": circles_cam})
                map_geoms.append({"type": "circles", "circles": circles_map})

        elif det_kind == "ramp_stairs" and self._rs_det is not None:
            rdet: RampStairsDetection = self._rs_det.detect(depth_frame, imu)
            self._last_raw_det_kind = "ramp_stairs"
            self._last_raw_det = rdet
            R_bg_b = np.asarray(rdet.R_bg_b, dtype=np.float64)
            if rdet.has_ground_plane and math.isfinite(rdet.ground_z_bg):
                ground_z_bg = float(rdet.ground_z_bg)
                has_ground = True
            confidence = float(rdet.confidence)
            rms_val = rdet.stairs_holdout_rms_m if rdet.detected_type == ObstacleType.STAIRS else rdet.ramp_holdout_rms_m
            if math.isfinite(rms_val) and rms_val > 0.0:
                rms_mm = round(float(rms_val) * 1000.0, 2)
            if rdet.verdict == EvidenceStatus.PASS:
                status = "LOCKED"
                reject_reason = "NONE"
            elif rdet.verdict == EvidenceStatus.REJECT:
                status = "REJECTED"
                reject_reason = "insufficient_valid_points" if valid_ratio < 0.08 else "ramp_stairs_rejected"
            else:
                status = "SEARCH"
                reject_reason = "too_few_points" if valid_ratio < 0.08 else "no_lock"
            extra_metrics = {
                "detected_type": rdet.detected_type.name,
                "slope_deg": round(float(rdet.slope_deg), 1) if math.isfinite(rdet.slope_deg) else None,
                "step_count": int(rdet.step_count),
                "step_rise_m": round(float(rdet.step_rise_m), 3) if math.isfinite(rdet.step_rise_m) else None,
                "width_m": round(float(rdet.width_m), 2) if math.isfinite(rdet.width_m) else None,
            }
            if rdet.verdict == EvidenceStatus.PASS and all(math.isfinite(v) for v in rdet.entrance_bg):
                ex, ey, ez = float(rdet.entrance_bg[0]), float(rdet.entrance_bg[1]), float(rdet.entrance_bg[2])
                yaw = float(rdet.axis_yaw_bg) if math.isfinite(rdet.axis_yaw_bg) else 0.0
                hw = 0.5 * max(0.3, min(1.2, float(rdet.width_m) if math.isfinite(rdet.width_m) else 0.8))
                vis_l = max(0.4, min(2.0, float(rdet.visible_length_m) if math.isfinite(rdet.visible_length_m) else 0.8))
                ux, uy = math.cos(yaw), math.sin(yaw)
                nx, ny = -uy, ux
                dz = vis_l * math.tan(math.radians(float(rdet.slope_deg))) * (-1.0 if rdet.is_descending else 1.0)
                fl = [ex + hw * nx, ey + hw * ny, ez]
                fr = [ex - hw * nx, ey - hw * ny, ez]
                c1 = [ex + vis_l * ux, ey + vis_l * uy, ez + dz]
                lbl = (
                    f"STAIRS N={rdet.step_count} rise={rdet.step_rise_m:.2f}m"
                    if rdet.detected_type == ObstacleType.STAIRS
                    else f"RAMP {rdet.slope_deg:.1f}deg {'DN' if rdet.is_descending else 'UP'}"
                )
                cam_geoms.append({
                    "type": "front_axis",
                    "locked": True,
                    "front": [fl, fr],
                    "axis": [[ex, ey, ez], c1],
                    "label": lbl,
                })
                map_geoms.append({
                    "type": "front_axis",
                    "locked": True,
                    "status": status,
                    "front": [_bg_to_map_xy(fl[0], fl[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(fr[0], fr[1], ox_m, oy_m, oyaw_m)],
                    "axis": [_bg_to_map_xy(ex, ey, ox_m, oy_m, oyaw_m), _bg_to_map_xy(c1[0], c1[1], ox_m, oy_m, oyaw_m)],
                    "label": lbl,
                })

        elif det_kind == "rough_pit" and self._pit_det is not None:
            rpit: RoughPitDetection = self._pit_det.detect(depth_frame, imu)
            self._last_raw_det_kind = det_kind
            self._last_raw_det = rpit
            R_bg_b = np.asarray(rpit.R_bg_b, dtype=np.float64)
            if rpit.has_ground_plane and math.isfinite(rpit.ground_z_bg):
                ground_z_bg = float(rpit.ground_z_bg)
                has_ground = True
            confidence = float(rpit.confidence)
            if math.isfinite(rpit.roughness_p90_p10_median_m) and rpit.roughness_p90_p10_median_m > 0:
                rms_mm = round(float(rpit.roughness_p90_p10_median_m) * 1000.0, 1)
            if rpit.verdict == EvidenceStatus.PASS:
                status = "LOCKED"
                reject_reason = "NONE"
            elif rpit.verdict == EvidenceStatus.REJECT:
                status = "REJECTED"
                reject_reason = "insufficient_valid_points" if valid_ratio < 0.08 else "rough_pit_rejected"
            else:
                status = "SEARCH"
                reject_reason = "too_few_points" if valid_ratio < 0.08 else "no_lock"
            extra_metrics = {
                "inner_width_m": round(float(rpit.inner_width_m), 2) if math.isfinite(rpit.inner_width_m) else None,
                "walls_detected": bool(rpit.walls_detected),
                "wall_pts": int(rpit.wall_point_count),
            }
            # Near the turn and exit, the entrance classifier can legitimately
            # reject while the same frame still measures a corridor or a drop.
            extra_metrics.update(
                entrance_visible=rpit.entrance_front_edge_valid,
                corridor_dual_sided=rpit.corridor_dual_sided,
                corridor_width_m=round(rpit.corridor_width_m, 3) if rpit.corridor_point_bg else None,
                far_wall_m=round(rpit.far_dropoff_bg[0], 3) if rpit.far_dropoff_bg else None,
                skill_state=fsm_state_name,
            )

            def pit_segment(kind: str, x: float, y: float, angle: float, half: float) -> None:
                dx, dy = half * math.cos(angle), half * math.sin(angle)
                pts = [[x - dx, y - dy, ground_z_bg], [x + dx, y + dy, ground_z_bg]]
                cam_geoms.append({"type": kind, "points": pts})
                map_geoms.append({
                    "type": kind,
                    "points": [_bg_to_map_xy(px, py, ox_m, oy_m, oyaw_m) for px, py, _ in pts],
                })

            if rpit.verdict == EvidenceStatus.PASS and rpit.entrance_front_edge_valid:
                pit_segment("pit_entrance", *rpit.entrance_bg[:2], rpit.axis_yaw_bg + math.pi / 2,
                            rpit.inner_width_m / 2)
            if rpit.corridor_point_bg:
                pit_segment("pit_center", *rpit.corridor_point_bg, rpit.corridor_yaw_bg, 0.55)
            if rpit.far_dropoff_bg:
                pit_segment("pit_far_wall", *rpit.far_dropoff_bg, math.pi / 2, 0.32)

        elif det_kind == "ext" and self._ext_det is not None:
            edet: ExtObstacleDetection = self._ext_det.detect(target_otype, depth_frame, imu)
            self._last_raw_det_kind = "ext"
            self._last_raw_det = edet
            R_bg_b = np.asarray(edet.R_bg_b, dtype=np.float64)
            if edet.has_ground_plane and math.isfinite(edet.ground_z_bg):
                ground_z_bg = float(edet.ground_z_bg)
                has_ground = True
            confidence = float(edet.confidence)
            if edet.verdict == EvidenceStatus.PASS:
                status = "LOCKED"
                reject_reason = "NONE"
            elif edet.verdict == EvidenceStatus.REJECT:
                status = "REJECTED"
                reject_reason = "insufficient_valid_points" if valid_ratio < 0.08 else "ext_rejected"
            else:
                status = "SEARCH"
                reject_reason = "too_few_points" if valid_ratio < 0.08 else "no_lock"
            extra_metrics = {
                "target": target_otype.name,
                "width_m": round(float(edet.width_m), 2) if math.isfinite(edet.width_m) else None,
                "height_m": round(float(edet.height_m), 2) if math.isfinite(edet.height_m) else None,
                "gap_m": round(float(edet.gap_or_pitch_m), 2) if math.isfinite(edet.gap_or_pitch_m) else None,
            }
            if edet.verdict == EvidenceStatus.PASS and all(math.isfinite(v) for v in edet.trigger_bg):
                tx, ty, tz = float(edet.trigger_bg[0]), float(edet.trigger_bg[1]), float(edet.trigger_bg[2])
                yaw = float(edet.axis_yaw_bg) if math.isfinite(edet.axis_yaw_bg) else 0.0
                hw = 0.5 * max(0.3, min(1.2, float(edet.width_m) if math.isfinite(edet.width_m) else 0.8))
                ux, uy = math.cos(yaw), math.sin(yaw)
                nx, ny = -uy, ux
                fl = [tx + hw * nx, ty + hw * ny, tz]
                fr = [tx - hw * nx, ty - hw * ny, tz]
                c1 = [tx + 0.5 * ux, ty + 0.5 * uy, tz]
                lbl = f"{target_otype.name} H={edet.height_m:.2f}m"
                cam_geoms.append({"type": "front_axis", "locked": True, "front": [fl, fr], "axis": [[tx, ty, tz], c1], "label": lbl})
                map_geoms.append({
                    "type": "front_axis",
                    "locked": True,
                    "status": status,
                    "front": [_bg_to_map_xy(fl[0], fl[1], ox_m, oy_m, oyaw_m), _bg_to_map_xy(fr[0], fr[1], ox_m, oy_m, oyaw_m)],
                    "axis": [_bg_to_map_xy(tx, ty, ox_m, oy_m, oyaw_m), _bg_to_map_xy(c1[0], c1[1], ox_m, oy_m, oyaw_m)],
                    "label": lbl,
                })

        # Override reject_reason clearly when all-NaN fault is active
        if nan_active and valid_ratio < 0.02:
            status = "REJECTED"
            reject_reason = "all_nan_blind_zone"
            cam_geoms = []
            map_geoms = []
            self._last_raw_det_kind = "none"
            self._last_raw_det = None

        # 2. Vectorized NumPy back-projection from real DepthFrame to B_g (gravity-aligned body frame)
        xn, yn = self._ensure_ray_grid(W, H, depth_frame.K)
        R_bg_opt = (R_bg_b @ depth_frame.T_BC[:3, :3]).astype(np.float32)
        t_bg_opt = (R_bg_b @ depth_frame.T_BC[:3, 3]).astype(np.float32)

        z_safe = np.where(valid, depth_m, np.float32(0.0))
        x_opt = xn * z_safe
        y_opt = yn * z_safe

        x_bg = R_bg_opt[0, 0] * x_opt + R_bg_opt[0, 1] * y_opt + R_bg_opt[0, 2] * z_safe + t_bg_opt[0]
        y_bg = R_bg_opt[1, 0] * x_opt + R_bg_opt[1, 1] * y_opt + R_bg_opt[1, 2] * z_safe + t_bg_opt[1]
        z_bg = R_bg_opt[2, 0] * x_opt + R_bg_opt[2, 1] * y_opt + R_bg_opt[2, 2] * z_safe + t_bg_opt[2]

        # Exclude robot self-body/legs bounding box (matches BridgeDetectorConfig self_mask)
        self_mask = (
            (x_bg >= -0.30)
            & (x_bg <= 0.26)
            & (np.abs(y_bg) <= 0.22)
            & (z_bg >= -0.35)
            & (z_bg <= 0.14)
        )
        usable = valid & (~self_mask)

        # Estimate ground reference height if detector didn't return one
        if not has_ground and valid_count > 100:
            near_z = z_bg[usable & (x_bg > 0.35) & (x_bg < 2.2) & (z_bg > -0.45) & (z_bg < -0.18)]
            if near_z.size >= 40:
                ground_z_bg = float(np.percentile(near_z, 25))

        dz_rel = z_bg - np.float32(ground_z_bg)
        ground_mask = usable & (np.abs(dz_rel) <= 0.035)
        obs_mask = usable & (dz_rel > 0.038) & (dz_rel < 1.20)
        drop_mask = usable & (dz_rel < -0.045)
        invalid_mask = ~valid

        ground_pts_cnt = int(np.count_nonzero(ground_mask))
        obs_pts_cnt = int(np.count_nonzero(obs_mask))
        drop_pts_cnt = int(np.count_nonzero(drop_mask))

        # 3. Extract downsampled 2D map point clouds (strictly projected via ESTIMATED odom pose!)
        map_obs_pts: list[list[float]] = []
        map_ground_pts: list[list[float]] = []
        if valid_count > 0:
            c_om = math.cos(oyaw_m)
            s_om = math.sin(oyaw_m)

            # Downsample stride 4x4 for crisp, fast 2D map overlay
            obs_sub = obs_mask[::4, ::4]
            if np.any(obs_sub):
                ox_arr = x_bg[::4, ::4][obs_sub]
                oy_arr = y_bg[::4, ::4][obs_sub]
                step_o = max(1, ox_arr.size // 180)
                ox_s = ox_arr[::step_o][:180]
                oy_s = oy_arr[::step_o][:180]
                mx_s = ox_m + c_om * ox_s - s_om * oy_s
                my_s = oy_m + s_om * ox_s + c_om * oy_s
                map_obs_pts = [[round(float(mx), 3), round(float(my), 3)] for mx, my in zip(mx_s, my_s)]

            # Ground frontier / edge sample
            gnd_sub = ground_mask[::6, ::6]
            if np.any(gnd_sub):
                gx_arr = x_bg[::6, ::6][gnd_sub]
                gy_arr = y_bg[::6, ::6][gnd_sub]
                step_g = max(1, gx_arr.size // 90)
                gx_s = gx_arr[::step_g][:90]
                gy_s = gy_arr[::step_g][:90]
                mx_g = ox_m + c_om * gx_s - s_om * gy_s
                my_g = oy_m + s_om * gx_s + c_om * gy_s
                map_ground_pts = [[round(float(mx), 3), round(float(my), 3)] for mx, my in zip(mx_g, my_g)]

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self._latest_masks = {
            "ground": ground_mask,
            "obs": obs_mask,
            "drop": drop_mask,
            "invalid": invalid_mask,
        }
        self._latest_cam_geoms = cam_geoms
        self._latest_K = depth_frame.K.copy()
        self._latest_T_BC = depth_frame.T_BC.copy()
        self._latest_R_bg_b = R_bg_b.copy()

        self._latest_state = {
            "config": self.config.to_dict(),
            "detector_name": detector_name,
            "status": status,
            "reject_reason": reject_reason,
            "valid_ratio": round(valid_ratio, 4),
            "nan_ratio": round(nan_ratio, 4),
            "obstacle_points": obs_pts_cnt,
            "ground_points": ground_pts_cnt,
            "dropoff_points": drop_pts_cnt,
            "confidence": round(confidence, 3),
            "rms_mm": rms_mm,
            "ground_z_bg": round(ground_z_bg, 3),
            "compute_ms": dt_ms,
            "extra_metrics": extra_metrics,
            "map_obs_pts": map_obs_pts,
            "map_ground_pts": map_ground_pts,
            "map_geoms": map_geoms,
        }
        return self.get_state_dict()

    # ------------------------------------------------------------------
    # Camera Image Overlay (D435i Depth / RGB 424x240)
    # ------------------------------------------------------------------

    def _bg_to_opt(self, p_bg: list[float] | np.ndarray) -> np.ndarray:
        assert self._latest_R_bg_b is not None and self._latest_T_BC is not None
        p_b = self._latest_R_bg_b.T @ np.asarray(p_bg, dtype=np.float64)
        R_BC = self._latest_T_BC[:3, :3]
        t_BC = self._latest_T_BC[:3, 3]
        return R_BC.T @ (p_b - t_BC)

    def _project_opt_pt(self, p_opt: np.ndarray) -> tuple[int, int] | None:
        assert self._latest_K is not None
        z = float(p_opt[2])
        if z < 0.14:
            return None
        fx, fy = float(self._latest_K[0, 0]), float(self._latest_K[1, 1])
        cx, cy = float(self._latest_K[0, 2]), float(self._latest_K[1, 2])
        u = int(round(fx * (float(p_opt[0]) / z) + cx))
        v = int(round(fy * (float(p_opt[1]) / z) + cy))
        return (u, v)

    def _draw_bg_segment(
        self,
        img: np.ndarray,
        p0_bg: list[float],
        p1_bg: list[float],
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        p0 = self._bg_to_opt(p0_bg)
        p1 = self._bg_to_opt(p1_bg)
        z_near = 0.16
        z0, z1 = float(p0[2]), float(p1[2])
        if z0 < z_near and z1 < z_near:
            return
        if z0 < z_near:
            t = (z_near - z0) / max(1e-9, z1 - z0)
            p0 = p0 + t * (p1 - p0)
        elif z1 < z_near:
            t = (z_near - z1) / max(1e-9, z0 - z1)
            p1 = p1 + t * (p0 - p1)
        uv0 = self._project_opt_pt(p0)
        uv1 = self._project_opt_pt(p1)
        if uv0 is None or uv1 is None:
            return
        h, w = img.shape[:2]
        ok, c0, c1 = cv2.clipLine((0, 0, w, h), uv0, uv1)
        if ok:
            cv2.line(img, c0, c1, color, thickness, cv2.LINE_AA)

    def _draw_bg_ring(
        self,
        img: np.ndarray,
        cx: float,
        cy: float,
        cz: float,
        radius: float,
        color: tuple[int, int, int],
        thickness: int = 1,
        segs: int = 16,
    ) -> None:
        pts = [
            [cx + radius * math.cos(2.0 * math.pi * k / segs), cy + radius * math.sin(2.0 * math.pi * k / segs), cz]
            for k in range(segs)
        ]
        for k in range(segs):
            self._draw_bg_segment(img, pts[k], pts[(k + 1) % segs], color, thickness)

    def render_overlay(self, img_rgb: np.ndarray, *, is_depth: bool) -> np.ndarray:
        """在 424x240 RGB 或伪彩深度图上叠加真实感知语义、投影几何与诊断 HUD。"""
        if not self.config.enabled:
            return img_rgb

        out = img_rgb.copy()
        H, W = out.shape[:2]

        # 1. Semantic Pixel Overlay (vectorized alpha blend, preserves underlying image clarity)
        if self.config.semantic and self._latest_masks is not None:
            m_gnd = self._latest_masks["ground"]
            m_obs = self._latest_masks["obs"]
            m_drp = self._latest_masks["drop"]
            m_inv = self._latest_masks["invalid"]
            if m_gnd.shape == (H, W):
                # Float blend only on masked pixels for speed (~0.4 ms)
                if np.any(m_gnd):
                    alpha = 0.28 if is_depth else 0.24
                    out[m_gnd] = (
                        out[m_gnd].astype(np.float32) * (1.0 - alpha)
                        + np.array([46.0, 204.0, 113.0], dtype=np.float32) * alpha
                    ).astype(np.uint8)
                if np.any(m_obs):
                    alpha = 0.48 if is_depth else 0.42
                    out[m_obs] = (
                        out[m_obs].astype(np.float32) * (1.0 - alpha)
                        + np.array([255.0, 108.0, 38.0], dtype=np.float32) * alpha
                    ).astype(np.uint8)
                if np.any(m_drp):
                    alpha = 0.36
                    out[m_drp] = (
                        out[m_drp].astype(np.float32) * (1.0 - alpha)
                        + np.array([56.0, 189.0, 248.0], dtype=np.float32) * alpha
                    ).astype(np.uint8)
                if np.any(m_inv) and not is_depth:
                    alpha = 0.45
                    out[m_inv] = (
                        out[m_inv].astype(np.float32) * (1.0 - alpha)
                        + np.array([54.0, 38.0, 74.0], dtype=np.float32) * alpha
                    ).astype(np.uint8)

        # 2. Projected C++17 Detector Geometry Layer
        if (
            self.config.geometry
            and self._latest_cam_geoms
            and self._latest_K is not None
            and self._latest_T_BC is not None
            and self._latest_R_bg_b is not None
        ):
            for geom in self._latest_cam_geoms:
                gtype = geom.get("type")
                if gtype == "bridge":
                    col_edge = (56, 232, 255) if geom.get("locked") else (250, 204, 21)
                    col_axis = (132, 245, 76)
                    self._draw_bg_segment(out, geom["left"][0], geom["left"][1], col_edge, 2)
                    self._draw_bg_segment(out, geom["right"][0], geom["right"][1], col_edge, 2)
                    self._draw_bg_segment(out, geom["left"][0], geom["right"][0], col_edge, 2)
                    self._draw_bg_segment(out, geom["center"][0], geom["center"][1], col_axis, 2)
                    uv_ent = self._project_opt_pt(self._bg_to_opt(geom["entrance"]))
                    if uv_ent and 0 <= uv_ent[0] < W and 0 <= uv_ent[1] < H:
                        cv2.circle(out, uv_ent, 4, (56, 232, 255), -1, cv2.LINE_AA)
                        cv2.putText(
                            out,
                            geom.get("label", "BRIDGE"),
                            (max(4, min(W - 150, uv_ent[0] - 48)), max(48, uv_ent[1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            (224, 252, 255),
                            1,
                            cv2.LINE_AA,
                        )
                elif gtype == "poles":
                    for pl in geom.get("poles", []):
                        px, py, zb, pr, ph = pl["x"], pl["y"], pl["z_base"], pl["r"], pl["h"]
                        col = (250, 204, 21) if pl["is_corner"] else ((56, 232, 255) if pl["locked"] else (255, 165, 56))
                        self._draw_bg_ring(out, px, py, zb + 0.01, pr, col, 2, segs=12)
                        self._draw_bg_ring(out, px, py, zb + ph, pr, col, 2, segs=12)
                        # Draw 4 vertical cylinder ribs
                        for ang in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
                            dx, dy = pr * math.cos(ang), pr * math.sin(ang)
                            self._draw_bg_segment(out, [px + dx, py + dy, zb + 0.01], [px + dx, py + dy, zb + ph], col, 1)
                        uv_top = self._project_opt_pt(self._bg_to_opt([px, py, zb + ph + 0.03]))
                        if uv_top and 4 <= uv_top[0] < W - 20 and 38 <= uv_top[1] < H - 20:
                            cv2.putText(
                                out,
                                pl["label"],
                                (uv_top[0] - 8, uv_top[1] - 3),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.42,
                                col,
                                1,
                                cv2.LINE_AA,
                            )
                elif gtype == "circles":
                    for ci in geom.get("circles", []):
                        self._draw_bg_ring(out, ci["x"], ci["y"], ci["z"] + 0.01, ci["r"], (244, 114, 182), 1, segs=16)
                        uv_c = self._project_opt_pt(self._bg_to_opt([ci["x"], ci["y"], ci["z"] + 0.02]))
                        if uv_c and 4 <= uv_c[0] < W - 14 and 38 <= uv_c[1] < H - 20:
                            cv2.putText(out, ci["name"], uv_c, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (244, 114, 182), 1, cv2.LINE_AA)
                elif gtype in ("pit_entrance", "pit_center", "pit_far_wall"):
                    color = {"pit_entrance": (56, 232, 255), "pit_center": (132, 245, 76),
                             "pit_far_wall": (255, 198, 42)}[gtype]
                    self._draw_bg_segment(out, *geom["points"], color, 2)
                elif gtype == "front_axis":
                    col = (56, 232, 255) if geom.get("locked") else (250, 204, 21)
                    self._draw_bg_segment(out, geom["front"][0], geom["front"][1], col, 2)
                    self._draw_bg_segment(out, geom["axis"][0], geom["axis"][1], (132, 245, 76), 2)
                    uv_a = self._project_opt_pt(self._bg_to_opt(geom["axis"][0]))
                    if uv_a and 4 <= uv_a[0] < W - 120 and 38 <= uv_a[1] < H - 20:
                        cv2.putText(out, geom.get("label", ""), (uv_a[0] - 30, uv_a[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

        # 3. Compact Top-Left Diagnostic HUD + Bottom Legend Strip (in-frame, zero DOM layout shift)
        if self.config.hud:
            st = self._latest_state
            status = str(st.get("status", "IDLE"))
            det_name = str(st.get("detector_name", "NONE"))
            valid_pct = float(st.get("valid_ratio", 0.0)) * 100.0
            nan_pct = float(st.get("nan_ratio", 1.0)) * 100.0
            obs_n = int(st.get("obstacle_points", 0))
            conf = float(st.get("confidence", 0.0))
            rms_mm = st.get("rms_mm")
            rej = str(st.get("reject_reason", "NONE"))

            status_colors = {
                "LOCKED": (52, 211, 153),
                "SEARCH": (251, 191, 36),
                "REJECTED": (248, 113, 113),
                "STALE": (248, 113, 113),
                "IDLE": (164, 177, 194),
            }
            scol = status_colors.get(status, (226, 232, 240))

            # Top dark HUD strip (34px tall)
            overlay_top = out[:34, :, :].copy()
            cv2.rectangle(overlay_top, (0, 0), (W, 34), (13, 17, 23), -1)
            out[:34, :, :] = cv2.addWeighted(overlay_top, 0.80, out[:34, :, :], 0.20, 0.0)

            rms_txt = f" rms={rms_mm:.1f}mm" if rms_mm is not None else ""
            subject = "CppRoughPitDetector entry" if det_name == "CppRoughPitDetector" else det_name
            line1 = f"{subject} [{status}] conf={conf:.2f}{rms_txt}"
            cv2.putText(out, line1[:62], (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.37, scol, 1, cv2.LINE_AA)

            rej_txt = f" rej={rej}" if (rej and rej != "NONE" and status != "LOCKED") else ""
            line2 = f"valid={valid_pct:4.1f}% NaN={nan_pct:4.1f}% obs={obs_n}{rej_txt}"
            if det_name == "CppRoughPitDetector":
                met = st["extra_metrics"]
                width, far = met.get("corridor_width_m"), met.get("far_wall_m")
                width_s = f"{width:.2f}m" if width is not None else "--"
                far_s = f"{far:.2f}m" if far is not None else "--"
                line2 = f"{met.get('skill_state', '')}  corridor={width_s}  far wall={far_s}  valid={valid_pct:.0f}%"
            cv2.putText(out, line2[:64], (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (212, 222, 234), 1, cv2.LINE_AA)

            # Bottom compact 1-line color legend (18px tall)
            overlay_bot = out[H - 18 :, :, :].copy()
            cv2.rectangle(overlay_bot, (0, 0), (W, 18), (13, 17, 23), -1)
            out[H - 18 :, :, :] = cv2.addWeighted(overlay_bot, 0.82, out[H - 18 :, :, :], 0.18, 0.0)

            leg_items = [
                ((46, 204, 113), "Gnd"),
                ((255, 108, 38), "Obs"),
                ((110, 74, 152), "NaN/OOR"),
                ((56, 232, 255), "LockedGeom"),
            ]
            if det_name == "CppRoughPitDetector":
                leg_items = [
                    ((56, 232, 255), "Entrance"),
                    ((132, 245, 76), "Centerline"),
                    ((255, 198, 42), "Far wall"),
                    ((110, 74, 152), "NaN/OOR"),
                ]
            lx = 6
            for col_l, txt_l in leg_items:
                cv2.rectangle(out, (lx, H - 12), (lx + 7, H - 5), col_l, -1)
                cv2.putText(out, txt_l, (lx + 10, H - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (212, 222, 234), 1, cv2.LINE_AA)
                lx += 14 + len(txt_l) * 7 + 10

        return out
