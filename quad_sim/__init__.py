"""
ROBOCON 四足机器人 MuJoCo Sim2Sim 部署包（A 方案）。

模块职责严格解耦：
- policy: ONNX 策略元数据自动解析、6×47 帧主序历史缓存与 HIMLoco 推理（零硬件依赖、零真值注入）
- control: 速度指令接口 set_command(vx, vy, wz) 与键盘交互控制
- vision: 独立可配置前向深度相机（RGB、米制深度、内参、外参、伪彩可视化、点云转换）、IMU 读取与显式隔离的 Ground Truth 评估读取器
- scene_manager: 机器人与场地独立管理、Robocon2027.xml 无损组合加载及单障碍扩展地形接口
- runner: MuJoCo 物理闭环运行器（内置位置伺服 + 传感器时间同步）
"""

from .control import KeyboardTeleop, MotionController, VelocityCommand
from .policy import (
    GaitPhaseClock,
    HIMLocoPolicy,
    OnnxPolicyMetadata,
    PolicyPhysicsContract,
    SuperMimicMoEAdapter,
    SuperMimicMoEMetadata,
    describe_policy,
    detect_policy_format,
    load_policy,
)
from .runner import MuJoCoSim2SimRunner
from .scene_manager import SceneComposer, list_available_scenes, list_terrain_extensions
from .vision import (
    CameraConfig,
    CameraExtrinsics,
    CameraFrame,
    CameraIntrinsics,
    ForwardDepthCamera,
    GroundTruthEvaluator,
    ImuReader,
)

__all__ = [
    "CameraConfig",
    "CameraExtrinsics",
    "CameraFrame",
    "CameraIntrinsics",
    "ForwardDepthCamera",
    "GaitPhaseClock",
    "GroundTruthEvaluator",
    "HIMLocoPolicy",
    "ImuReader",
    "KeyboardTeleop",
    "MotionController",
    "MuJoCoSim2SimRunner",
    "OnnxPolicyMetadata",
    "PolicyPhysicsContract",
    "SceneComposer",
    "SuperMimicMoEAdapter",
    "SuperMimicMoEMetadata",
    "VelocityCommand",
    "describe_policy",
    "detect_policy_format",
    "list_available_scenes",
    "list_terrain_extensions",
    "load_policy",
]
