"""独立离线真值评测工具包（严禁在导航算法或白名单适配器中导入）。"""
from .crossing_metrics import (
    BatchCrossingMetrics,
    SingleCrossingTrialResult,
    aggregate_crossing_trials,
    compute_gt_four_feet_in_bridge_h,
    evaluate_rear_foot_clearance_error,
    is_robot_fallen,
)
from .detection_metrics import (
    BridgeGroundTruthWorld,
    PositiveBatchMetrics,
    SingleBridgeTrialResult,
    aggregate_positive_trials,
    compute_bridge_gt_in_bg,
    evaluate_bridge_lock_error,
)
from .odom_metrics import (
    RelativeWindowMetrics,
    align_trajectory_to_start,
    evaluate_relative_windows,
    quat_wxyz_to_rotmat,
    quat_wxyz_to_yaw,
    wrap_angle_rad,
)
from .tracking_metrics import (
    BatchTrackingMetrics,
    SingleRunTrackingResult,
    aggregate_batch_tracking,
    align_gt_2d_to_odom_start,
    evaluate_gt_against_path2d,
)
from .truth_logger import TruthLogger, TruthRecord

__all__ = [
    "BatchCrossingMetrics",
    "BatchTrackingMetrics",
    "BridgeGroundTruthWorld",
    "PositiveBatchMetrics",
    "RelativeWindowMetrics",
    "SingleBridgeTrialResult",
    "SingleCrossingTrialResult",
    "SingleRunTrackingResult",
    "TruthLogger",
    "TruthRecord",
    "aggregate_batch_tracking",
    "aggregate_crossing_trials",
    "aggregate_positive_trials",
    "align_gt_2d_to_odom_start",
    "align_trajectory_to_start",
    "compute_bridge_gt_in_bg",
    "compute_gt_four_feet_in_bridge_h",
    "evaluate_bridge_lock_error",
    "evaluate_gt_against_path2d",
    "evaluate_rear_foot_clearance_error",
    "evaluate_relative_windows",
    "is_robot_fallen",
    "quat_wxyz_to_rotmat",
    "quat_wxyz_to_yaw",
    "wrap_angle_rad",
]
