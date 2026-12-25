"""
阶段 1 白名单传感器与点云数据结构（深拷贝、只读、零真值字段）。
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

import numpy as np

CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_shank_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_shank_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_shank_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_shank_joint",
)


def make_readonly_copy(arr: np.ndarray, dtype: np.dtype | type) -> np.ndarray:
    """生成连续深拷贝并设为只读，避免导航模块意外篡改或共享底层缓冲。"""
    out = np.ascontiguousarray(arr, dtype=dtype).copy()
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class VelocityCmd:
    """50 Hz 全向机体系速度指令（m/s, m/s, rad/s）。"""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (("vx", self.vx), ("vy", self.vy), ("wz", self.wz)):
            if not math.isfinite(float(val)):
                raise ValueError(f"VelocityCmd.{name} 必须为有限实数: {val}")

    def to_bytes(self) -> bytes:
        return struct.pack("<3d", float(self.vx), float(self.vy), float(self.wz))


@dataclass(frozen=True)
class ImuSample:
    """
    白名单机载 IMU 样本（严格不含世界位置、世界线速度或世界偏航角）。

    注意：quat_wxyz 已经过偏航角剥离（yaw = 0），仅保留由重力参考决定的 roll/pitch 倾角，
    与 R_Bg_B = Ry(pitch) @ Rx(roll) 一致。
    """

    sim_time_s: float
    step_index: int
    ang_vel_body_rad_s: np.ndarray      # float64 [3], read-only
    lin_acc_body_m_s2: np.ndarray       # float64 [3], read-only
    quat_wxyz: np.ndarray               # float64 [4], read-only, tilt-only (yaw == 0)
    projected_gravity_body: np.ndarray  # float64 [3], read-only


@dataclass(frozen=True)
class JointSample:
    """白名单 12 关节同拍原始编码器样本（固定规范顺序 FL/FR/RR/RL × hip/thigh/shank）。"""

    sim_time_s: float
    step_index: int
    joint_names: tuple[str, ...]
    q: np.ndarray   # float64 [12], rad, read-only
    dq: np.ndarray  # float64 [12], rad/s, read-only


@dataclass(frozen=True)
class DepthFrame:
    """
    白名单深度相机帧（不含未裁剪原始深度 depth_raw_m 或世界相机位姿）。
    """

    sim_time_s: float
    step_index: int
    width: int
    height: int
    depth_m: np.ndarray        # float32 [H, W], meters, invalid is NaN, read-only
    valid_mask: np.ndarray     # bool [H, W], read-only
    K: np.ndarray              # float64 [3, 3], read-only
    T_BC: np.ndarray           # float64 [4, 4], T_body_optical, read-only
    min_depth_m: float
    max_depth_m: float
    rgb: np.ndarray | None = None  # uint8 [H, W, 3] optional visualization image, read-only


@dataclass(frozen=True)
class SensorPacket:
    """单控制周期同步白名单传感包（空深度拍时 depth_frame 严格为 None，绝不重用旧帧）。"""

    sim_time_s: float
    control_step: int
    physics_step: int
    imu: ImuSample
    joints: JointSample
    depth_frame: DepthFrame | None

    def digest_bytes(self) -> bytes:
        """计算整包逐字节摘要（用于真值隔离逐字节等价性验证）。"""
        h = hashlib.sha256()
        h.update(struct.pack("<dqq", self.sim_time_s, self.control_step, self.physics_step))
        h.update(struct.pack("<dq", self.imu.sim_time_s, self.imu.step_index))
        h.update(self.imu.ang_vel_body_rad_s.tobytes())
        h.update(self.imu.lin_acc_body_m_s2.tobytes())
        h.update(self.imu.quat_wxyz.tobytes())
        h.update(self.imu.projected_gravity_body.tobytes())
        h.update(struct.pack("<dq", self.joints.sim_time_s, self.joints.step_index))
        h.update(",".join(self.joints.joint_names).encode("utf-8"))
        h.update(self.joints.q.tobytes())
        h.update(self.joints.dq.tobytes())
        if self.depth_frame is None:
            h.update(b"\x00")
        else:
            df = self.depth_frame
            h.update(b"\x01")
            h.update(struct.pack("<dqii2d", df.sim_time_s, df.step_index, df.width, df.height, df.min_depth_m, df.max_depth_m))
            h.update(df.depth_m.tobytes())
            h.update(df.valid_mask.tobytes())
            h.update(df.K.tobytes())
            h.update(df.T_BC.tobytes())
        return h.digest()


@dataclass(frozen=True)
class PointCloudConfig:
    """C++17 反投影与滤波管线配置（内参/外参由帧传入，不硬编码）。"""

    min_depth_m: float = 0.28
    max_depth_m: float = 3.50
    stride: int = 1
    enable_roi_crop: bool = False
    roi_min: tuple[float, float, float] = (-0.5, -2.5, -1.0)
    roi_max: tuple[float, float, float] = (3.5, 2.5, 1.5)
    enable_self_mask: bool = False
    self_mask_min: tuple[float, float, float] = (-0.30, -0.22, -0.35)
    self_mask_max: tuple[float, float, float] = (0.26, 0.22, 0.14)
    enable_voxel_downsample: bool = False
    voxel_size_m: float = 0.01


@dataclass(frozen=True)
class PointCloudResult:
    """单帧深度反投影结果（支持 base_link 与重力对齐 base_gravity）。"""

    points_base_link: np.ndarray | None      # float32 [N, 3]
    points_base_gravity: np.ndarray | None   # float32 [M, 3]
    valid_pixel_count: int
    filtered_self_mask_count: int
    filtered_roi_count: int
    roll_rad: float
    pitch_rad: float
