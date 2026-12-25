"""
阶段 3 离线路径跟踪评测模块（FOR_EVALUATION_ONLY）。

严格遵守无作弊评分原则：
- 每次运行仅在跟踪起点 start_idx 处按相对刚体位姿将离线真值投影到 O 系（严禁全程 Umeyama / 最小二乘轨迹拟合掩盖里程计漂移）；
- 统计全部运行样本（30/30 绝不剔除高误差或失败样本），报告 P95、Max、Mean；
- 独立记录摔倒判定（z < 0.16 m 或 |roll| > 45 deg 或 |pitch| > 45 deg）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..path import Path2D
from .odom_metrics import quat_wxyz_to_yaw, wrap_angle_rad


@dataclass(frozen=True)
class SingleRunTrackingResult:
    """单次闭环路径跟踪的离线真值评分结果。"""

    run_index: int
    mode: str
    lateral_offset_m: float
    reached: bool
    fell: bool
    steps: int
    gt_pos_o: np.ndarray        # [T, 2] start-aligned GT XY in O frame
    gt_yaw_o: np.ndarray        # [T] start-aligned GT yaw in O frame
    est_pos_o: np.ndarray       # [T, 2] LegOdom XY in O frame
    est_yaw_o: np.ndarray       # [T] LegOdom yaw in O frame
    lat_errs_m: np.ndarray      # [T] GT lateral cross-track error (m)
    head_errs_deg: np.ndarray   # [T] GT heading error (deg)
    endpoint_err_m: float       # GT settled endpoint 2D error (m)
    est_endpoint_err_m: float   # Odom-frame endpoint 2D error (m)
    odom_end_drift_m: float     # ||est_end - gt_end|| (m)
    lat_p95_cm: float
    lat_max_cm: float
    head_p95_deg: float
    head_max_deg: float


@dataclass(frozen=True)
class BatchTrackingMetrics:
    """多轮（如 30 次）闭环跟踪汇总统计（包含全部样本，绝不剔除失败样本）。"""

    mode: str
    num_runs: int
    reached_count: int
    fall_count: int
    lat_p95_cm: float
    lat_max_cm: float
    lat_mean_cm: float
    head_p95_deg: float
    head_max_deg: float
    head_mean_deg: float
    endpoint_p95_cm: float
    endpoint_max_cm: float
    endpoint_mean_cm: float
    per_run_lat_p95_cm: np.ndarray
    per_run_head_p95_deg: np.ndarray
    per_run_endpoint_cm: np.ndarray
    all_lat_cm: np.ndarray
    all_head_deg: np.ndarray


def align_gt_2d_to_odom_start(
    *,
    gt_pos_world: np.ndarray,
    gt_quat_wxyz: np.ndarray,
    p_gt0_xy: np.ndarray,
    yaw_gt0: float,
    p_est0_xy: np.ndarray,
    yaw_est0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    严格按单一起点位姿 (p_gt0, yaw_gt0) -> (p_est0, yaw_est0) 将离线真值轨迹投影到 O 系。
    绝不使用全局拟合或终点对齐。
    """
    gt_xy = np.asarray(gt_pos_world, dtype=np.float64)[:, :2]
    gt_q = np.asarray(gt_quat_wxyz, dtype=np.float64)
    p_gt0 = np.asarray(p_gt0_xy, dtype=np.float64).reshape(2)
    p_est0 = np.asarray(p_est0_xy, dtype=np.float64).reshape(2)

    dyaw = wrap_angle_rad(float(yaw_est0) - float(yaw_gt0))
    ca, sa = math.cos(dyaw), math.sin(dyaw)
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

    gt_pos_o = p_est0[None, :] + (gt_xy - p_gt0[None, :]) @ R.T
    gt_yaw_o = np.empty(gt_q.shape[0], dtype=np.float64)
    for k in range(gt_q.shape[0]):
        yk = quat_wxyz_to_yaw(gt_q[k])
        gt_yaw_o[k] = wrap_angle_rad(float(yaw_est0) + wrap_angle_rad(yk - float(yaw_gt0)))
    return gt_pos_o, gt_yaw_o


def evaluate_gt_against_path2d(
    path: Path2D,
    gt_pos_o: np.ndarray,
    gt_yaw_o: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """计算起点对齐后的离线真值相对参考 Path2D 的逐拍横向误差、航向误差与终点位置误差。"""
    pts = path.xy
    head = path.heading_yaw
    seg_a = pts[:-1]
    seg_b = pts[1:]
    ab = seg_b - seg_a
    l2_safe = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    head_diff = np.arctan2(np.sin(head[1:] - head[:-1]), np.cos(head[1:] - head[:-1]))

    n = int(gt_pos_o.shape[0])
    lat_errs_m = np.empty(n, dtype=np.float64)
    head_errs_deg = np.empty(n, dtype=np.float64)

    for k in range(n):
        p = gt_pos_o[k]
        t = np.clip(np.sum((p - seg_a) * ab, axis=1) / l2_safe, 0.0, 1.0)
        q = seg_a + t[:, None] * ab
        d2 = np.sum((p - q) ** 2, axis=1)
        idx = int(np.argmin(d2))
        lat_errs_m[k] = math.sqrt(float(d2[idx]))
        h_ref = float(head[idx]) + float(t[idx]) * float(head_diff[idx])
        head_errs_deg[k] = abs(math.degrees(wrap_angle_rad(float(gt_yaw_o[k]) - h_ref)))

    endpoint_err_m = float(np.linalg.norm(gt_pos_o[-1] - pts[-1]))
    return lat_errs_m, head_errs_deg, endpoint_err_m


def aggregate_batch_tracking(mode: str, runs: list[SingleRunTrackingResult]) -> BatchTrackingMetrics:
    """汇总全部运行（绝不剔除任何样本）的 P95 / Max / Mean 指标。"""
    if not runs:
        raise ValueError("runs 不能为空")
    all_lat_cm = np.concatenate([r.lat_errs_m for r in runs]) * 100.0
    all_head_deg = np.concatenate([r.head_errs_deg for r in runs])
    end_cm = np.asarray([r.endpoint_err_m * 100.0 for r in runs], dtype=np.float64)
    per_run_lat_p95 = np.asarray([r.lat_p95_cm for r in runs], dtype=np.float64)
    per_run_head_p95 = np.asarray([r.head_p95_deg for r in runs], dtype=np.float64)

    return BatchTrackingMetrics(
        mode=mode,
        num_runs=len(runs),
        reached_count=sum(1 for r in runs if r.reached and not r.fell),
        fall_count=sum(1 for r in runs if r.fell),
        lat_p95_cm=float(np.percentile(all_lat_cm, 95)),
        lat_max_cm=float(np.max(all_lat_cm)),
        lat_mean_cm=float(np.mean(all_lat_cm)),
        head_p95_deg=float(np.percentile(all_head_deg, 95)),
        head_max_deg=float(np.max(all_head_deg)),
        head_mean_deg=float(np.mean(all_head_deg)),
        endpoint_p95_cm=float(np.percentile(end_cm, 95)),
        endpoint_max_cm=float(np.max(end_cm)),
        endpoint_mean_cm=float(np.mean(end_cm)),
        per_run_lat_p95_cm=per_run_lat_p95,
        per_run_head_p95_deg=per_run_head_p95,
        per_run_endpoint_cm=end_cm,
        all_lat_cm=all_lat_cm,
        all_head_deg=all_head_deg,
    )
