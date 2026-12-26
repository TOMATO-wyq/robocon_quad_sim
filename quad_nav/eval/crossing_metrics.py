"""
阶段 5 离线独木桥全闭环通关与后足清线真值评测模块（FOR_EVALUATION_ONLY）。

严格遵守零真值泄露与零剔除评分原则：
- 仅在离线评测与测试脚本中调用，严禁被导航算法导入；
- 按每次运行的起始相对位姿对齐及真桥实际出口边线 P4_gt 评分；
- 独立判定跌落（z < 0.16 m 或 |roll| > 45 deg 或 |pitch| > 45 deg 或在桥区中途踩空坠落）与误切关；
- 严禁剔除失败样本，全部纳入统计并报告 P95 / Max / Mean！
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .detection_metrics import BridgeGroundTruthWorld, _quantile_including_failures
from .odom_metrics import quat_wxyz_to_rotmat, quat_wxyz_to_yaw, wrap_angle_rad
from ..core_bindings import compute_foot_position_body_cpp


@dataclass(frozen=True)
class SingleCrossingTrialResult:
    """单次独木桥自主过桥闭环试验的离线真值评测结果。"""

    trial_index: int
    group: str
    passed: bool
    fell: bool
    false_switch: bool
    reached_next: bool
    triggered_hold: bool
    final_state: str
    hold_reason: str
    steps: int
    # Offline GT errors at rear-foot clearance (NEXT transition) relative to true bridge exit P4_gt:
    lon_err_cm: float | None
    lat_err_cm: float | None
    yaw_err_deg: float | None
    # True rear-foot clearance past true P4_gt (m) at NEXT transition
    gt_min_rear_foot_past_exit_m: float | None
    est_min_rear_foot_past_exit_m: float | None
    # Max lateral deviation of base center from bridge centerline while on the bridge
    max_bridge_lat_cm: float
    # Blind handover metrics
    blind_dist_m: float
    forced_occlusion_triggered: bool


@dataclass(frozen=True)
class BatchCrossingMetrics:
    """100 次随机全闭环过桥汇总统计（失败单列不剔除，报告 P95 / Max / Mean）。"""

    total_trials: int
    passed_count: int
    pass_rate: float
    fall_count: int
    false_switch_count: int
    failed_indices: tuple[int, ...]
    lon_p95_cm: float
    lon_max_cm: float
    lon_mean_cm: float
    lat_p95_cm: float
    lat_max_cm: float
    lat_mean_cm: float
    yaw_p95_deg: float
    yaw_max_deg: float
    yaw_mean_deg: float
    max_bridge_lat_p95_cm: float
    max_bridge_lat_max_cm: float


def compute_gt_four_feet_in_bridge_h(
    robot_pos_world: np.ndarray,
    robot_quat_world_wxyz: np.ndarray,
    q_joints: np.ndarray,
    bridge_gt: BridgeGroundTruthWorld,
    *,
    foot_radius_m: float = 0.024,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    离线真值评分：根据世界系机器人真值位姿与规范关节角 q[12] 计算四足在真值桥系 H_gt 中的
    (s_foot[4], t_foot[4], min_foot_s_past_exit_m)。
    """
    R_wb = quat_wxyz_to_rotmat(robot_quat_world_wxyz)
    p_wb = np.asarray(robot_pos_world, dtype=np.float64).reshape(3)
    e_w = np.asarray(bridge_gt.entrance_world, dtype=np.float64).reshape(3)
    ca = math.cos(bridge_gt.axis_yaw_world)
    sa = math.sin(bridge_gt.axis_yaw_world)

    s_arr = np.empty(4, dtype=np.float64)
    t_arr = np.empty(4, dtype=np.float64)
    min_past = float("inf")
    for leg in range(4):
        pf_b = compute_foot_position_body_cpp(leg, q_joints[leg * 3 : (leg + 1) * 3])
        pf_w = p_wb + R_wb @ pf_b
        dx = float(pf_w[0] - e_w[0])
        dy = float(pf_w[1] - e_w[1])
        sf = ca * dx + sa * dy
        tf = -sa * dx + ca * dy
        s_arr[leg] = sf
        t_arr[leg] = tf
        min_past = min(min_past, (sf - foot_radius_m) - float(bridge_gt.length_m))
    return s_arr, t_arr, float(min_past)


def evaluate_rear_foot_clearance_error(
    *,
    robot_pos_world: np.ndarray,
    robot_quat_world_wxyz: np.ndarray,
    q_joints: np.ndarray,
    est_min_rear_foot_past_exit_m: float,
    bridge_gt: BridgeGroundTruthWorld,
    foot_radius_m: float = 0.024,
) -> tuple[float, float, float, float]:
    """
    在后足清线（NEXT 切换瞬间）按真桥实际出口边线 P4_gt 评分：
    - 纵向误差：|真实后足越过 P4_gt 距离 - FSM 估计后足越过 P4 距离|（即盲区接力相对真出口的纵向定位误差）
    - 横向误差：|机器人质心相对真桥中心线 y_H_gt|
    - 航向误差：|wrap(yaw_robot_gt - yaw_bridge_gt)| (deg)
    - 返回: (lon_err_m, lat_err_m, yaw_err_deg, gt_min_rear_foot_past_exit_m)
    """
    _, _, gt_min_past = compute_gt_four_feet_in_bridge_h(
        robot_pos_world, robot_quat_world_wxyz, q_joints, bridge_gt, foot_radius_m=foot_radius_m
    )
    e_w = np.asarray(bridge_gt.entrance_world, dtype=np.float64).reshape(3)
    ca = math.cos(bridge_gt.axis_yaw_world)
    sa = math.sin(bridge_gt.axis_yaw_world)
    dx = float(robot_pos_world[0] - e_w[0])
    dy = float(robot_pos_world[1] - e_w[1])
    lat_err_m = abs(-sa * dx + ca * dy)
    lon_err_m = abs(gt_min_past - float(est_min_rear_foot_past_exit_m))
    yaw_w = quat_wxyz_to_yaw(robot_quat_world_wxyz)
    yaw_err_deg = abs(math.degrees(wrap_angle_rad(yaw_w - float(bridge_gt.axis_yaw_world))))
    return lon_err_m, lat_err_m, yaw_err_deg, gt_min_past


def is_robot_fallen(pos_world_m: np.ndarray, rpy_rad: np.ndarray) -> bool:
    """离线真值摔倒判定（z < 0.16 m 或 |roll| > 45 deg 或 |pitch| > 45 deg）。"""
    return bool(
        float(pos_world_m[2]) < 0.16
        or abs(float(rpy_rad[0])) > math.radians(45.0)
        or abs(float(rpy_rad[1])) > math.radians(45.0)
    )


def aggregate_crossing_trials(trials: list[SingleCrossingTrialResult]) -> BatchCrossingMetrics:
    """汇总全部过桥试验指标（严禁剔除任何失败或高误差样本）。"""
    if not trials:
        raise ValueError("trials 不能为空")

    passed_cnt = sum(1 for t in trials if t.passed)
    fall_cnt = sum(1 for t in trials if t.fell)
    false_sw_cnt = sum(1 for t in trials if t.false_switch)
    failed_idx = tuple(t.trial_index for t in trials if not t.passed)

    def _full_series(attr: str) -> list[float]:
        out: list[float] = []
        for t in trials:
            val = getattr(t, attr)
            if t.passed and val is not None and math.isfinite(float(val)):
                out.append(float(val))
            else:
                out.append(float("inf"))
        return out

    lons_all = _full_series("lon_err_cm")
    lats_all = _full_series("lat_err_cm")
    yaws_all = _full_series("yaw_err_deg")
    blats_all = [
        float(t.max_bridge_lat_cm) if math.isfinite(float(t.max_bridge_lat_cm)) else float("inf")
        for t in trials
    ]

    def _stats(vals: list[float]) -> tuple[float, float, float]:
        if not vals:
            return float("inf"), float("inf"), float("inf")
        fin = [v for v in vals if math.isfinite(v)]
        return (
            _quantile_including_failures(vals, 0.95),
            float(max(vals)),
            float(np.mean(fin)) if fin else float("inf"),
        )

    lon_p95, lon_max, lon_mean = _stats(lons_all)
    lat_p95, lat_max, lat_mean = _stats(lats_all)
    yaw_p95, yaw_max, yaw_mean = _stats(yaws_all)
    blat_p95, blat_max, _ = _stats(blats_all)

    return BatchCrossingMetrics(
        total_trials=len(trials),
        passed_count=passed_cnt,
        pass_rate=passed_cnt / float(len(trials)),
        fall_count=fall_cnt,
        false_switch_count=false_sw_cnt,
        failed_indices=failed_idx,
        lon_p95_cm=lon_p95,
        lon_max_cm=lon_max,
        lon_mean_cm=lon_mean,
        lat_p95_cm=lat_p95,
        lat_max_cm=lat_max,
        lat_mean_cm=lat_mean,
        yaw_p95_deg=yaw_p95,
        yaw_max_deg=yaw_max,
        yaw_mean_deg=yaw_mean,
        max_bridge_lat_p95_cm=blat_p95,
        max_bridge_lat_max_cm=blat_max,
    )
