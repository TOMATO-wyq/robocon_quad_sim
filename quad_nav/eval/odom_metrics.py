"""
阶段 2 离线里程计评测模块（FOR_EVALUATION_ONLY）。

严格遵守无作弊评分原则：
- 仅在每个滑窗起点 i 处进行相对位姿对齐（严禁全程 Umeyama / 最小二乘轨迹拟合掩盖漂移）；
- 统计全部采样窗口（绝不丢弃高误差窗口），报告 P95、Max、Mean；
- 同时支持相对 3D/2D 平移误差与相对航向角误差。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / max(1e-12, float(np.linalg.norm(q)))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_wxyz_to_yaw(q: np.ndarray) -> float:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / max(1e-12, float(np.linalg.norm(q)))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle_rad(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass(frozen=True)
class RelativeWindowMetrics:
    window_length_m: float
    num_windows: int
    trans_err_3d_p95_m: float
    trans_err_3d_max_m: float
    trans_err_3d_mean_m: float
    trans_err_2d_p95_m: float
    trans_err_2d_max_m: float
    yaw_err_p95_deg: float
    yaw_err_max_deg: float
    yaw_err_mean_deg: float
    trans_errs_3d_m: np.ndarray
    yaw_errs_deg: np.ndarray


def evaluate_relative_windows(
    *,
    est_pos: np.ndarray,
    est_quat_wxyz: np.ndarray,
    gt_pos: np.ndarray,
    gt_quat_wxyz: np.ndarray,
    window_length_m: float,
    start_idx: int = 0,
    max_windows: int | None = None,
) -> RelativeWindowMetrics:
    """
    按窗口起点相对位姿对齐计算滑窗相对平移误差（3D/2D）与相对航向误差。

    窗口定义：对每个起点 i >= start_idx，找到首个使真实累计弧长 s[j] - s[i] >= window_length_m 的终点 j，
    在窗口起点 i 处将估计与真值对齐到各自起点局部系（SE(3) 相对位姿）：
        dp_true = R_gt[i]^T @ (p_gt[j] - p_gt[i])
        dp_est  = R_est[i]^T @ (p_est[j] - p_est[i])
        dyaw_true = wrap(yaw_gt[j] - yaw_gt[i])
        dyaw_est  = wrap(yaw_est[j] - yaw_est[i])
    绝不使用全局拟合或剔除异常窗口。
    """
    est_pos = np.asarray(est_pos, dtype=np.float64)
    est_quat_wxyz = np.asarray(est_quat_wxyz, dtype=np.float64)
    gt_pos = np.asarray(gt_pos, dtype=np.float64)
    gt_quat_wxyz = np.asarray(gt_quat_wxyz, dtype=np.float64)
    n = int(est_pos.shape[0])
    if n < 2 or gt_pos.shape != (n, 3) or est_pos.shape != (n, 3):
        raise ValueError(f"轨迹数组尺寸非法: est={est_pos.shape}, gt={gt_pos.shape}")
    if window_length_m <= 0.0:
        raise ValueError("window_length_m 必须为正数")

    # Cumulative ground-truth planar arc length
    step_ds = np.linalg.norm(np.diff(gt_pos[:, :2], axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(step_ds)])

    # Collect all valid (i, j) pairs where cum_s[j] - cum_s[i] >= window_length_m
    pairs: list[tuple[int, int]] = []
    j = max(0, int(start_idx))
    for i in range(max(0, int(start_idx)), n - 1):
        target_s = cum_s[i] + window_length_m
        while j < n and cum_s[j] < target_s:
            j += 1
        if j >= n:
            break
        pairs.append((i, j))

    if not pairs:
        raise ValueError(
            f"轨迹总路程 {float(cum_s[-1] - cum_s[max(0, start_idx)]):.3f} m 不足窗口长度 {window_length_m:.3f} m"
        )

    if max_windows is not None and len(pairs) > max_windows:
        idxs = np.linspace(0, len(pairs) - 1, int(max_windows), dtype=np.int64)
        pairs = [pairs[int(k)] for k in idxs]

    trans_3d = np.empty(len(pairs), dtype=np.float64)
    trans_2d = np.empty(len(pairs), dtype=np.float64)
    yaw_deg = np.empty(len(pairs), dtype=np.float64)

    for idx_w, (i, j_end) in enumerate(pairs):
        R_gt_i = quat_wxyz_to_rotmat(gt_quat_wxyz[i])
        R_est_i = quat_wxyz_to_rotmat(est_quat_wxyz[i])
        dp_gt = R_gt_i.T @ (gt_pos[j_end] - gt_pos[i])
        dp_est = R_est_i.T @ (est_pos[j_end] - est_pos[i])
        err_vec = dp_est - dp_gt
        trans_3d[idx_w] = float(np.linalg.norm(err_vec))
        trans_2d[idx_w] = float(np.linalg.norm(err_vec[:2]))

        dyaw_gt = wrap_angle_rad(quat_wxyz_to_yaw(gt_quat_wxyz[j_end]) - quat_wxyz_to_yaw(gt_quat_wxyz[i]))
        dyaw_est = wrap_angle_rad(quat_wxyz_to_yaw(est_quat_wxyz[j_end]) - quat_wxyz_to_yaw(est_quat_wxyz[i]))
        yaw_deg[idx_w] = abs(math.degrees(wrap_angle_rad(dyaw_est - dyaw_gt)))

    return RelativeWindowMetrics(
        window_length_m=float(window_length_m),
        num_windows=len(pairs),
        trans_err_3d_p95_m=float(np.percentile(trans_3d, 95)),
        trans_err_3d_max_m=float(np.max(trans_3d)),
        trans_err_3d_mean_m=float(np.mean(trans_3d)),
        trans_err_2d_p95_m=float(np.percentile(trans_2d, 95)),
        trans_err_2d_max_m=float(np.max(trans_2d)),
        yaw_err_p95_deg=float(np.percentile(yaw_deg, 95)),
        yaw_err_max_deg=float(np.max(yaw_deg)),
        yaw_err_mean_deg=float(np.mean(yaw_deg)),
        trans_errs_3d_m=trans_3d,
        yaw_errs_deg=yaw_deg,
    )


def align_trajectory_to_start(
    est_pos: np.ndarray,
    est_quat_wxyz: np.ndarray,
    gt_pos: np.ndarray,
    gt_quat_wxyz: np.ndarray,
    align_idx: int = 0,
) -> np.ndarray:
    """
    仅使用单一起点 align_idx 的相对刚体变换将估计轨迹投影到世界系（仅供可视化对比，严禁轨迹拟合）。
    """
    R_gt_0 = quat_wxyz_to_rotmat(gt_quat_wxyz[align_idx])
    R_est_0 = quat_wxyz_to_rotmat(est_quat_wxyz[align_idx])
    R_w_o = R_gt_0 @ R_est_0.T
    t_w_o = gt_pos[align_idx] - R_w_o @ est_pos[align_idx]
    return (est_pos @ R_w_o.T) + t_w_o
