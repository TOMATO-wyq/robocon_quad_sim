"""
仿真白名单传感器适配器 (SimSensorAdapter)。

严格红线：
1. 绝不向调用方暴露底层 runner / sim / MjModel / MjData / sensor_data；
2. 绝不读取或暴露 gt_eval、基座世界自由度、世界相机位姿、接触碰撞真值、场地 XML 坐标或随机种子；
3. 对所有输出数组做深拷贝与只读保护，并剥离 IMU 四元数的世界偏航角（仅保留重力倾角 roll/pitch）；
4. 经由 C++17 SensorStreamValidator 强制校验时间戳单调、有限性与 25Hz 空帧不复用。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from quad_sim.runner import MuJoCoSim2SimRunner

from ..core_bindings import CppSensorStreamValidator, strip_yaw_from_quat_wxyz
from ..types import (
    CANONICAL_JOINT_NAMES,
    DepthFrame,
    ImuSample,
    JointSample,
    ProprioPacket,
    SensorPacket,
    VelocityCmd,
    make_readonly_copy,
)


class SimSensorAdapter:
    """
    将 MuJoCoSim2SimRunner 包装为仅输出白名单机载传感包的导航接口。

    用法：
        adapter = SimSensorAdapter(runner)
        packet = adapter.step(VelocityCmd(0.4, 0.0, 0.0))
    """

    def __init__(self, runner: MuJoCoSim2SimRunner, *, include_rgb_for_vis: bool = True) -> None:
        self._runner = runner
        self._include_rgb_for_vis = bool(include_rgb_for_vis)
        self._validator = CppSensorStreamValidator()
        self._joint_perm = self._build_canonical_joint_permutation(runner.joint_names)

    @staticmethod
    def _build_canonical_joint_permutation(raw_joint_names: Sequence[str]) -> np.ndarray:
        name_to_idx = {name: i for i, name in enumerate(raw_joint_names)}
        missing = [name for name in CANONICAL_JOINT_NAMES if name not in name_to_idx]
        if missing:
            raise ValueError(f"仿真关节列表缺少规范关节: {missing}")
        if len(raw_joint_names) != len(CANONICAL_JOINT_NAMES):
            raise ValueError(
                f"期望 12 个关节，实际收到 {len(raw_joint_names)}: {tuple(raw_joint_names)}"
            )
        return np.asarray([name_to_idx[name] for name in CANONICAL_JOINT_NAMES], dtype=np.int32)

    @property
    def control_dt(self) -> float:
        return float(self._runner.control_dt)

    @property
    def policy_hz(self) -> float:
        return float(self._runner.policy_hz)

    def reset(
        self,
        spawn_pos: Sequence[float] | None = None,
        spawn_quat_wxyz: Sequence[float] | None = None,
        *,
        clear_command: bool = True,
    ) -> None:
        self._runner.reset(
            spawn_pos=spawn_pos,
            spawn_quat_wxyz=spawn_quat_wxyz,
            clear_command=clear_command,
        )
        self._validator.reset()

    def step(
        self,
        cmd: VelocityCmd | tuple[float, float, float],
        *,
        capture_camera_override: bool | None = None,
    ) -> SensorPacket:
        """施加机体系速度指令并推进 1 个 50 Hz 控制周期，仅返回只读白名单 SensorPacket。"""
        if isinstance(cmd, VelocityCmd):
            vcmd = cmd
        else:
            if len(cmd) != 3:
                raise ValueError(f"速度指令长度必须为 3，收到: {cmd}")
            vcmd = VelocityCmd(float(cmd[0]), float(cmd[1]), float(cmd[2]))

        self._runner.set_command(vcmd.vx, vcmd.vy, vcmd.wz)
        telem = self._runner.step_control(capture_camera_override=capture_camera_override)

        # 仅提取白名单机载 IMU（并剥离世界偏航角，防止下游误用世界航向）
        tilt_quat = strip_yaw_from_quat_wxyz(telem.imu.quat_wxyz)
        imu = ImuSample(
            sim_time_s=float(telem.imu.sim_time_s),
            step_index=int(telem.imu.step_index),
            ang_vel_body_rad_s=make_readonly_copy(telem.imu.ang_vel_body_rad_s, np.float64),
            lin_acc_body_m_s2=make_readonly_copy(telem.imu.lin_acc_body_m_s2, np.float64),
            quat_wxyz=make_readonly_copy(tilt_quat, np.float64),
            projected_gravity_body=make_readonly_copy(telem.imu.projected_gravity_body, np.float64),
        )

        # 12 关节同拍原始 q/dq，按规范顺序 FL/FR/RR/RL × hip/thigh/shank 重排并只读化
        q_raw = telem.joint_pos_policy[self._joint_perm]
        dq_raw = telem.joint_vel_policy[self._joint_perm]
        joints = JointSample(
            sim_time_s=float(telem.sim_time_s),
            step_index=int(telem.physics_step),
            joint_names=CANONICAL_JOINT_NAMES,
            q=make_readonly_copy(q_raw, np.float64),
            dq=make_readonly_copy(dq_raw, np.float64),
        )

        # 空深度帧严格保持 None，绝不重用上一帧；有效帧仅暴露白名单字段（不含 depth_raw_m）
        depth_frame: DepthFrame | None = None
        cam = telem.camera_frame
        if cam is not None:
            cam_cfg = self._runner.camera_cfg
            rgb_copy = (
                make_readonly_copy(cam.rgb, np.uint8)
                if self._include_rgb_for_vis
                else None
            )
            depth_frame = DepthFrame(
                sim_time_s=float(cam.sim_time_s),
                step_index=int(cam.step_index),
                width=int(cam.intrinsics.width),
                height=int(cam.intrinsics.height),
                depth_m=make_readonly_copy(cam.depth_m, np.float32),
                valid_mask=make_readonly_copy(cam.valid_mask, np.bool_),
                K=make_readonly_copy(cam.intrinsics.K, np.float64),
                T_BC=make_readonly_copy(cam.T_body_optical, np.float64),
                min_depth_m=float(cam_cfg.min_depth_m),
                max_depth_m=float(cam_cfg.max_depth_m),
                rgb=rgb_copy,
            )

        self._validator.validate_step(
            packet_time_s=float(telem.sim_time_s),
            control_step=int(telem.control_step),
            imu=imu,
            joints=joints,
            depth_frame=depth_frame,
        )

        return SensorPacket(
            sim_time_s=float(telem.sim_time_s),
            control_step=int(telem.control_step),
            physics_step=int(telem.physics_step),
            imu=imu,
            joints=joints,
            depth_frame=depth_frame,
        )

    def step_proprio(
        self,
        cmd: VelocityCmd | tuple[float, float, float],
    ) -> ProprioPacket:
        """推进 1 个 50 Hz 控制周期，仅返回阶段 2 本体里程计白名单 ProprioPacket。"""
        pkt = self.step(cmd, capture_camera_override=False)
        return ProprioPacket.from_sensor_packet(pkt)

    def close(self) -> None:
        self._validator.close()
