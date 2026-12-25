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


def aggregate_positive_trials(trials: list[SingleBridgeTrialResult]) -> PositiveBatchMetrics:
    """
    汇总全部正例试验指标。
    对全部已锁定样本计算 P95/Max/Mean（绝不剔除高误差样本）；未锁定样本计入锁定率分母。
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
    lons = np.asarray([float(t.lon_err_cm) for t in locked], dtype=np.float64)
    lats = np.asarray([float(t.lat_err_cm) for t in locked], dtype=np.float64)
    yaws = np.asarray([float(t.yaw_err_deg) for t in locked], dtype=np.float64)
    werrs = np.asarray([float(t.width_err_cm) for t in locked if t.width_err_cm is not None], dtype=np.float64)
    herrs = np.asarray([float(t.height_err_cm) for t in locked if t.height_err_cm is not None], dtype=np.float64)

    return PositiveBatchMetrics(
        total_trials=len(trials),
        locked_in_window_count=len(locked),
        lock_rate=len(locked) / float(len(trials)),
        lon_p95_cm=float(np.percentile(lons, 95)),
        lon_max_cm=float(np.max(lons)),
        lon_mean_cm=float(np.mean(lons)),
        lat_p95_cm=float(np.percentile(lats, 95)),
        lat_max_cm=float(np.max(lats)),
        lat_mean_cm=float(np.mean(lats)),
        yaw_p95_deg=float(np.percentile(yaws, 95)),
        yaw_max_deg=float(np.max(yaws)),
        yaw_mean_deg=float(np.mean(yaws)),
        width_p95_cm=float(np.percentile(werrs, 95)) if werrs.size > 0 else 0.0,
        height_p95_cm=float(np.percentile(herrs, 95)) if herrs.size > 0 else 0.0,
    )
