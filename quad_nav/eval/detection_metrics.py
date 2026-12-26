"""
阶段 4 离线独木桥检测与锁点真值评测模块（FOR_EVALUATION_ONLY）。

严格遵守零真值泄露红线：
- 本模块仅在离线评测与测试脚本中调用，严禁被检测/锁点算法导入；
- 按锁定瞬间机器人真实位姿计算独木桥真实入口中心与轴向在 B_g 下的真值，
  在真值桥局部系 H_gt 中统计纵向、横向与轴向误差（全部正例样本纳入统计，不剔除异常样本）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .odom_metrics import quat_wxyz_to_rotmat, quat_wxyz_to_yaw, wrap_angle_rad


@dataclass(frozen=True)
class BridgeGroundTruthWorld:
    """离线评测专用：独木桥在世界系中的真值入口、轴向与物理尺寸。"""

    FOR_EVALUATION_ONLY: bool
    entrance_world: np.ndarray   # float64 [3], (ex, ey, z_top)
    axis_yaw_world: float        # rad, pointing from entrance into bridge interior
    width_m: float
    height_m: float
    length_m: float


@dataclass(frozen=True)
class SingleBridgeTrialResult:
    """单段正例或负例靠近试验的离线评测结果。"""

    trial_index: int
    group: str
    is_positive: bool
    locked: bool
    lock_time_s: float | None
    lock_dist_m: float | None
    lon_err_cm: float | None
    lat_err_cm: float | None
    yaw_err_deg: float | None
    width_err_cm: float | None
    height_err_cm: float | None
    length_known_at_lock: bool
    false_pass_frames: int
    total_depth_frames: int
    max_votes_seen: int


@dataclass(frozen=True)
class PositiveBatchMetrics:
    """100 段正例独立靠近汇总指标（含锁定率与 P95 / Max / Mean，绝不剔除高误差样本）。"""

    total_trials: int
    locked_in_window_count: int
    lock_rate: float
    lon_p95_cm: float
    lon_max_cm: float
    lon_mean_cm: float
    lat_p95_cm: float
    lat_max_cm: float
    lat_mean_cm: float
    yaw_p95_deg: float
    yaw_max_deg: float
    yaw_mean_deg: float
    width_p95_cm: float
    height_p95_cm: float


def compute_bridge_gt_in_bg(
    robot_pos_world: np.ndarray,
    robot_quat_world_wxyz: np.ndarray,
    bridge_gt: BridgeGroundTruthWorld,
) -> tuple[np.ndarray, float]:
    """
    将世界系独木桥真值入口与轴向投影到当前重力对齐机体系 B_g（yaw = robot_yaw, roll = pitch = 0）。
    """
    yaw_w = quat_wxyz_to_yaw(robot_quat_world_wxyz)
    ca = math.cos(yaw_w)
    sa = math.sin(yaw_w)
    # R_W_Bg = Rz(yaw_w), so p_Bg = Rz(-yaw_w) @ (p_W - p_robot_W)
    dp = np.asarray(bridge_gt.entrance_world, dtype=np.float64) - np.asarray(robot_pos_world, dtype=np.float64)
    ex_bg = ca * dp[0] + sa * dp[1]
    ey_bg = -sa * dp[0] + ca * dp[1]
    ez_bg = dp[2]
    axis_yaw_bg = wrap_angle_rad(float(bridge_gt.axis_yaw_world) - yaw_w)
    return np.array([ex_bg, ey_bg, ez_bg], dtype=np.float64), axis_yaw_bg


def evaluate_bridge_lock_error(
    *,
    est_entrance_bg: np.ndarray,
    est_axis_yaw_bg: float,
    robot_pos_world: np.ndarray,
    robot_quat_world_wxyz: np.ndarray,
    bridge_gt: BridgeGroundTruthWorld,
) -> tuple[float, float, float, float]:
    """
    在独木桥真值局部系 H_gt 中计算锁定瞬间的入口纵向误差、横向误差、轴向误差与真实距入口距离。

    返回: (abs_lon_err_m, abs_lat_err_m, abs_yaw_err_deg, true_dist_m)
    """
    gt_ent_bg, gt_yaw_bg = compute_bridge_gt_in_bg(robot_pos_world, robot_quat_world_wxyz, bridge_gt)
    diff_xy = np.asarray(est_entrance_bg, dtype=np.float64)[:2] - gt_ent_bg[:2]
    u_gt = np.array([math.cos(gt_yaw_bg), math.sin(gt_yaw_bg)], dtype=np.float64)
    v_gt = np.array([-u_gt[1], u_gt[0]], dtype=np.float64)

    lon_err_m = abs(float(np.dot(diff_xy, u_gt)))
    lat_err_m = abs(float(np.dot(diff_xy, v_gt)))
    yaw_err_deg = abs(math.degrees(wrap_angle_rad(float(est_axis_yaw_bg) - gt_yaw_bg)))
    true_dist_m = float(np.linalg.norm(gt_ent_bg[:2]))
    return lon_err_m, lat_err_m, yaw_err_deg, true_dist_m


def _quantile_including_failures(values: list[float], q: float) -> float:
    """
    计算包含失败/未锁样本（以 +inf 计入全量样本）的分位数，避免 0*inf 产生 NaN。
    绝不剔除未锁或高误差样本！
    """
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = int(arr.size)
    if n == 0:
        return float("inf")
    if n == 1:
        return float(arr[0])
    pos = float(q) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    v_lo = float(arr[lo])
    v_hi = float(arr[hi])
    if frac <= 0.0:
        return v_lo
    if frac >= 1.0:
        return v_hi
    if math.isinf(v_lo) or math.isinf(v_hi):
        return float("inf")
    return v_lo + frac * (v_hi - v_lo)


def aggregate_positive_trials(trials: list[SingleBridgeTrialResult]) -> PositiveBatchMetrics:
    """
    汇总全部正例试验指标。
    严禁剔除未锁定失败样本！未锁定样本按 +inf 纳入全量样本的 P95 / Max 分位数计算，
    Mean 仅在有已锁定样本时统计已锁定均值（全部失败时返回 +inf）。
    """
    if not trials:
        raise ValueError("trials 不能为空")
    locked = [t for t in trials if t.locked and t.lon_err_cm is not None]
    if not locked:
        return PositiveBatchMetrics(
            total_trials=len(trials),
            locked_in_window_count=0,
            lock_rate=0.0,
            lon_p95_cm=float("inf"),
            lon_max_cm=float("inf"),
            lon_mean_cm=float("inf"),
            lat_p95_cm=float("inf"),
            lat_max_cm=float("inf"),
            lat_mean_cm=float("inf"),
            yaw_p95_deg=float("inf"),
            yaw_max_deg=float("inf"),
            yaw_mean_deg=float("inf"),
            width_p95_cm=float("inf"),
            height_p95_cm=float("inf"),
        )

    def _full_series(attr: str) -> list[float]:
        out: list[float] = []
        for t in trials:
            val = getattr(t, attr)
            if t.locked and val is not None and math.isfinite(float(val)):
                out.append(float(val))
            else:
                out.append(float("inf"))
        return out

    lons_all = _full_series("lon_err_cm")
    lats_all = _full_series("lat_err_cm")
    yaws_all = _full_series("yaw_err_deg")
    werrs_all = _full_series("width_err_cm")
    herrs_all = _full_series("height_err_cm")

    lons_fin = [v for v in lons_all if math.isfinite(v)]
    lats_fin = [v for v in lats_all if math.isfinite(v)]
    yaws_fin = [v for v in yaws_all if math.isfinite(v)]

    return PositiveBatchMetrics(
        total_trials=len(trials),
        locked_in_window_count=len(locked),
        lock_rate=len(locked) / float(len(trials)),
        lon_p95_cm=_quantile_including_failures(lons_all, 0.95),
        lon_max_cm=float(max(lons_all)),
        lon_mean_cm=float(np.mean(lons_fin)) if lons_fin else float("inf"),
        lat_p95_cm=_quantile_including_failures(lats_all, 0.95),
        lat_max_cm=float(max(lats_all)),
        lat_mean_cm=float(np.mean(lats_fin)) if lats_fin else float("inf"),
        yaw_p95_deg=_quantile_including_failures(yaws_all, 0.95),
        yaw_max_deg=float(max(yaws_all)),
        yaw_mean_deg=float(np.mean(yaws_fin)) if yaws_fin else float("inf"),
        width_p95_cm=_quantile_including_failures(werrs_all, 0.95),
        height_p95_cm=_quantile_including_failures(herrs_all, 0.95),
    )
