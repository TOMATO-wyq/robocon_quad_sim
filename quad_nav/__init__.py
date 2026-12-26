"""
ROBOCON 四足视觉导航包（阶段 1：白名单传感接口 + C++17 核心绑定 + 离线评估隔离）。

红线约束：
- 导航模块与白名单适配器严禁访问 sim 对象、gt_eval、世界自由度、接触真值、场地 XML 坐标或随机种子；
- 离线真值采集严格隔离在 quad_nav.eval 中。
"""
from __future__ import annotations

from .core_bindings import (
    CppLegOdomEstimator,
    CppSensorStreamValidator,
    compute_base_velocity_from_leg_cpp,
    compute_foot_jacobian_body_cpp,
    compute_foot_position_body_cpp,
    compute_gravity_alignment_rotation,
    project_depth_cpp,
    project_depth_numpy_ref,
    strip_yaw_from_quat_wxyz,
)
from .detect_bridge import (
    BridgeDetectionResult,
    BridgeDetectorConfig,
    BridgeRejectReason,
    CppBridgeDetector,
    EvidenceStatus,
)
from .fsm import (
    BridgeDeckAheadObs,
    BridgeFsmConfig,
    BridgeFsmOutput,
    BridgeFsmState,
    BridgeHoldReason,
    CppBridgeSkillFSM,
    observe_bridge_deck_ahead_cpp,
)
from .skills import (
    BridgeSkillStepResult,
    NarrowBridgeSkill,
)
from .path import (
    Path2D,
    PathPoint2D,
    QuinticSCurveConfig,
    compute_quintic_scurve_peak_vy,
    generate_catmull_rom_path,
    generate_quintic_scurve_path,
    generate_straight_path,
    generate_straight_path_from_heading,
)
from .track import (
    BridgeAnchorSet,
    BridgeTrackState,
    CppObstacleTrackBank,
    ObstacleTrackConfig,
    TrackState,
)
from .tracker import (
    CppPathTracker,
    PathTrackerConfig,
    TrackerOutput,
    TrackerStatus,
)
from .types import (
    CANONICAL_JOINT_NAMES,
    DepthFrame,
    ImuSample,
    JointSample,
    LegOdomConfig,
    LegOdomHealth,
    LegOdomState,
    PointCloudConfig,
    PointCloudResult,
    ProprioPacket,
    SensorPacket,
    VelocityCmd,
)

__all__ = [
    "BridgeAnchorSet",
    "BridgeDeckAheadObs",
    "BridgeDetectionResult",
    "BridgeDetectorConfig",
    "BridgeFsmConfig",
    "BridgeFsmOutput",
    "BridgeFsmState",
    "BridgeHoldReason",
    "BridgeRejectReason",
    "BridgeSkillStepResult",
    "BridgeTrackState",
    "CANONICAL_JOINT_NAMES",
    "CppBridgeDetector",
    "CppBridgeSkillFSM",
    "CppLegOdomEstimator",
    "CppObstacleTrackBank",
    "CppPathTracker",
    "CppSensorStreamValidator",
    "DepthFrame",
    "EvidenceStatus",
    "ImuSample",
    "JointSample",
    "LegOdomConfig",
    "LegOdomHealth",
    "LegOdomState",
    "NarrowBridgeSkill",
    "ObstacleTrackConfig",
    "Path2D",
    "PathPoint2D",
    "PathTrackerConfig",
    "PointCloudConfig",
    "PointCloudResult",
    "ProprioPacket",
    "QuinticSCurveConfig",
    "SensorPacket",
    "TrackState",
    "TrackerOutput",
    "TrackerStatus",
    "VelocityCmd",
    "compute_base_velocity_from_leg_cpp",
    "compute_foot_jacobian_body_cpp",
    "compute_foot_position_body_cpp",
    "compute_gravity_alignment_rotation",
    "compute_quintic_scurve_peak_vy",
    "generate_catmull_rom_path",
    "generate_quintic_scurve_path",
    "generate_straight_path",
    "generate_straight_path_from_heading",
    "observe_bridge_deck_ahead_cpp",
    "project_depth_cpp",
    "project_depth_numpy_ref",
    "strip_yaw_from_quat_wxyz",
]
