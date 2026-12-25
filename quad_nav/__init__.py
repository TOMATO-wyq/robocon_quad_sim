"""
ROBOCON 四足视觉导航包（阶段 1：白名单传感接口 + C++17 核心绑定 + 离线评估隔离）。

红线约束：
- 导航模块与白名单适配器严禁访问 sim 对象、gt_eval、世界自由度、接触真值、场地 XML 坐标或随机种子；
- 离线真值采集严格隔离在 quad_nav.eval 中。
"""
from __future__ import annotations

from .core_bindings import (
    CppSensorStreamValidator,
    compute_gravity_alignment_rotation,
    project_depth_cpp,
    project_depth_numpy_ref,
    strip_yaw_from_quat_wxyz,
)
from .types import (
    CANONICAL_JOINT_NAMES,
    DepthFrame,
    ImuSample,
    JointSample,
    PointCloudConfig,
    PointCloudResult,
    SensorPacket,
    VelocityCmd,
)

__all__ = [
    "CANONICAL_JOINT_NAMES",
    "CppSensorStreamValidator",
    "DepthFrame",
    "ImuSample",
    "JointSample",
    "PointCloudConfig",
    "PointCloudResult",
    "SensorPacket",
    "VelocityCmd",
    "compute_gravity_alignment_rotation",
    "project_depth_cpp",
    "project_depth_numpy_ref",
    "strip_yaw_from_quat_wxyz",
]
