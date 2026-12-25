"""
阶段 1 白名单传感器与点云数据结构（深拷贝、只读、零真值字段）。
"""
from __future__ import annotations

import enum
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
class ProprioPacket:
    """
    阶段 2 本体里程计白名单传感包（深拷贝、只读）。

    严格仅包含：同拍 sim_time_s、机体系角速度 gyro_body[3]、机体系比力加速度 acc_body[3]、
    规范序 12 关节位置 q[12] 与速度 dq[12]。
    严禁包含任何世界位姿/速度/偏航、接触碰撞真值、控制指令 cmd 或 gt_eval。
    """

    sim_time_s: float
    gyro_body: np.ndarray  # float64 [3], rad/s, read-only
    acc_body: np.ndarray   # float64 [3], m/s^2, read-only
    q: np.ndarray          # float64 [12], rad, read-only
    dq: np.ndarray         # float64 [12], rad/s, read-only

    @classmethod
    def from_sensor_packet(cls, pkt: SensorPacket) -> "ProprioPacket":
        return cls(
            sim_time_s=float(pkt.sim_time_s),
            gyro_body=make_readonly_copy(pkt.imu.ang_vel_body_rad_s, np.float64),
            acc_body=make_readonly_copy(pkt.imu.lin_acc_body_m_s2, np.float64),
            q=make_readonly_copy(pkt.joints.q, np.float64),
            dq=make_readonly_copy(pkt.joints.dq, np.float64),
        )

    def digest_bytes(self) -> bytes:
        h = hashlib.sha256()
        h.update(struct.pack("<d", self.sim_time_s))
        h.update(self.gyro_body.tobytes())
        h.update(self.acc_body.tobytes())
        h.update(self.q.tobytes())
        h.update(self.dq.tobytes())
        return h.digest()


class LegOdomHealth(enum.IntEnum):
    UNINITIALIZED = 0
    HEALTHY = 1
    DEGRADED = 2
    AIRBORNE = 3
    FAULT = 4


@dataclass(frozen=True)
class LegOdomConfig:
    """C++17 + Eigen 短距本体里程计 ES-EKF 配置（与 C++ LegOdomConfig 字段一一对应）。"""

    gravity_m_s2: float = 9.81
    foot_radius_m: float = 0.024
    max_dt_s: float = 0.25
    gyro_noise_rad_s: float = 0.015
    acc_noise_m_s2: float = 0.65
    gyro_bias_rw_rad_s2: float = 1e-4
    acc_bias_rw_m_s3: float = 5e-3
    leg_vel_noise_xy_m_s: float = 0.055
    leg_vel_noise_z_m_s: float = 0.28
    gravity_dir_noise: float = 0.12
    gravity_acc_gate_m_s2: float = 1.6
    stance_height_sigma_m: float = 0.032
    stance_vz_sigma_m_s: float = 0.14
    stance_innov_sigma_m_s: float = 0.35
    stance_prob_min_update: float = 0.25
    stance_alpha_up: float = 0.45
    stance_alpha_down: float = 0.72
    leg_min_z_grav_m: float = -0.405
    freefall_acc_min_m_s2: float = 5.5
    freefall_acc_max_m_s2: float = 22.0
    huber_threshold_sigma: float = 2.0
    reject_threshold_sigma: float = 5.5
    zupt_dq_max_rad_s: float = 0.08
    zupt_gyro_max_rad_s: float = 0.05
    zupt_acc_dev_m_s2: float = 0.35
    zupt_vel_noise_m_s: float = 0.004
    zupt_gyro_bias_noise_rad_s: float = 0.01
    zupt_min_steps: int = 4
    foot_z_anchor_noise_m: float = 0.008
    foot_z_anchor_prob_thresh: float = 0.55
    no_support_vel_noise_scale: float = 6.0
    no_support_pos_noise_m_s: float = 0.25


@dataclass(frozen=True)
class LegOdomState:
    """C++17 + Eigen 本体里程计单拍输出状态（只读、可逐字节摘要）。"""

    sim_time_s: float
    initialized: bool
    health: LegOdomHealth
    confidence: float
    pos_odom: np.ndarray            # float64 [3]
    quat_odom_body_wxyz: np.ndarray # float64 [4]
    vel_odom: np.ndarray            # float64 [3]
    vel_body: np.ndarray            # float64 [3]
    ang_vel_body: np.ndarray        # float64 [3]
    gyro_bias: np.ndarray           # float64 [3]
    acc_bias: np.ndarray            # float64 [3]
    pose_cov_6x6: np.ndarray        # float64 [6, 6]
    twist_cov_6x6: np.ndarray       # float64 [6, 6]
    stance_prob: np.ndarray         # float64 [4]
    active_stance_legs: int
    zupt_active: bool

    def digest_bytes(self) -> bytes:
        h = hashlib.sha256()
        h.update(struct.pack(
            "<diidii",
            self.sim_time_s,
            1 if self.initialized else 0,
            int(self.health),
            self.confidence,
            int(self.active_stance_legs),
            1 if self.zupt_active else 0,
        ))
        h.update(self.pos_odom.tobytes())
        h.update(self.quat_odom_body_wxyz.tobytes())
        h.update(self.vel_odom.tobytes())
        h.update(self.vel_body.tobytes())
        h.update(self.ang_vel_body.tobytes())
        h.update(self.gyro_bias.tobytes())
        h.update(self.acc_bias.tobytes())
        h.update(self.pose_cov_6x6.tobytes())
        h.update(self.twist_cov_6x6.tobytes())
        h.update(self.stance_prob.tobytes())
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
