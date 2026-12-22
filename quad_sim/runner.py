"""
MuJoCo Sim2Sim 物理闭环运行器 (MuJoCoSim2SimRunner)。

核心保证（需求 4 / 5 / 6 / 7）：
1. 按关节名精确对齐策略 12 维关节顺序与 MuJoCo qpos / qvel / actuator 索引，杜绝索引错位；
2. 仅通过策略输出期望角 -> PD 力矩控制 -> mujoco.mj_step 物理积分驱动机器人运动，
   严禁在运行步中直接修改 qpos/位姿伪造行走；
3. 严禁导入或连接任何真实机器人硬件接口；
4. 策略仅接收机载 IMU (角速度 + 重力投影)、关节编码器 (位置 + 速度) 与期望速度指令；
   视觉模块 (ForwardDepthCamera) 与真值评估器 (GroundTruthEvaluator) 与控制回路严格解耦。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from .control import KeyboardTeleop, MotionController
from .policy import GaitPhaseClock, HIMLocoPolicy
from .scene_manager import ComposedSceneResult, SceneComposer
from .vision import (
    CameraConfig,
    CameraFrame,
    ForwardDepthCamera,
    GroundTruthEvalSnapshot,
    GroundTruthEvaluator,
    ImuReader,
    ImuReading,
)


@dataclass
class StepTelemetry:
    """单步物理/控制与评估遥测记录。"""

    physics_step: int
    sim_time_s: float
    cmd_vx: float
    cmd_vy: float
    cmd_wz: float
    imu: ImuReading
    joint_pos_policy: np.ndarray       # float64 [12]
    joint_vel_policy: np.ndarray       # float64 [12]
    target_joint_pos_policy: np.ndarray# float64 [12]
    pd_torques_policy: np.ndarray      # float64 [12]
    camera_frame: CameraFrame | None
    gt_eval: GroundTruthEvalSnapshot | None


class MuJoCoSim2SimRunner:
    """
    四足机器人强化学习 MuJoCo Sim2Sim 独立部署主运行器。
    """

    def __init__(
        self,
        *,
        onnx_path: str | Path,
        robot_xml_path: str | Path,
        scene: str | Path = "flat",
        sim_timestep: float = 0.002,
        control_decimation: int = 10,
        phase_clock: GaitPhaseClock | None = None,
        controller: MotionController | None = None,
        camera_cfg: CameraConfig | None = None,
        extra_obstacles: Sequence[tuple[str, tuple[float, float, float]]] | None = None,
        spawn_pos: Sequence[float] = (0.0, 0.0, 0.38),
        spawn_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        enable_camera: bool = True,
        enable_gt_evaluation: bool = True,
    ) -> None:
        if sim_timestep <= 0.0 or control_decimation < 1:
            raise ValueError("sim_timestep 必须 > 0 且 control_decimation >= 1")

        self.sim_timestep = float(sim_timestep)
        self.control_decimation = int(control_decimation)
        self.policy_dt = self.sim_timestep * self.control_decimation
        self.policy_hz = 1.0 / self.policy_dt
        self.spawn_pos = np.asarray(spawn_pos, dtype=np.float64).reshape(3)
        self.spawn_quat_wxyz = np.asarray(spawn_quat_wxyz, dtype=np.float64).reshape(4)
        self.spawn_quat_wxyz /= max(1e-12, float(np.linalg.norm(self.spawn_quat_wxyz)))

        # 1. 加载 ONNX 策略与内嵌契约元数据
        self.policy = HIMLocoPolicy(onnx_path=onnx_path, phase_clock=phase_clock)

        # 2. 独立组合场地 + 机器人 + 前向深度相机
        self.camera_cfg = camera_cfg if camera_cfg is not None else CameraConfig()
        self.composer = SceneComposer()
        self.composed: ComposedSceneResult = self.composer.compose(
            scene=scene,
            robot_xml_path=robot_xml_path,
            camera_cfg=self.camera_cfg if enable_camera else None,
            extra_obstacles=extra_obstacles,
            spawn_pos=self.spawn_pos,
            spawn_quat_wxyz=self.spawn_quat_wxyz,
            sim_timestep=self.sim_timestep,
        )
        self.model: mujoco.MjModel = self.composed.mj_model
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        assert self.composed.robot_base_body_name is not None
        self.base_body_name: str = self.composed.robot_base_body_name

        # 3. 按关节名精确建立策略顺序 <-> MuJoCo qpos / qvel / actuator 映射
        (
            self._base_qpos_adr,
            self._jnt_qpos_idx,
            self._jnt_dof_idx,
            self._act_idx,
            self._jnt_limits,
        ) = self._build_name_aligned_mapping()

        # 4. 初始化运动控制器、机载 IMU、独立深度相机与隔离的真值评估器
        self.controller = controller if controller is not None else MotionController()
        self.imu_reader = ImuReader(self.model, self.base_body_name)
        self.camera: ForwardDepthCamera | None = (
            ForwardDepthCamera(self.model, self.camera_cfg) if enable_camera else None
        )
        self.gt_evaluator: GroundTruthEvaluator | None = (
            GroundTruthEvaluator(self.model, self.base_body_name, purpose="evaluation_only")
            if enable_gt_evaluation
            else None
        )

        cam_period = 1.0 / max(1.0, self.camera_cfg.fps)
        self._camera_decimation = max(1, int(round(cam_period / self.sim_timestep)))

        self._physics_step_count = 0
        self._target_q_policy = self.policy.meta.default_joint_pos.copy()
        self._last_camera_frame: CameraFrame | None = None

        self.reset()

    def _build_name_aligned_mapping(
        self,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.base_body_name)
        free_jid = int(self.model.body_jntadr[base_bid])
        base_qpos_adr = int(self.model.jnt_qposadr[free_jid])

        qpos_indices = []
        dof_indices = []
        act_indices = []
        limits = []

        # 建立关节 id -> actuator id 查找表
        jnt_to_act: dict[int, int] = {}
        for aid in range(self.model.nu):
            if self.model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT:
                jid_target = int(self.model.actuator_trnid[aid, 0])
                jnt_to_act[jid_target] = aid

        missing_joints = []
        missing_actuators = []
        for jname in self.policy.meta.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                missing_joints.append(jname)
                continue
            qpos_indices.append(int(self.model.jnt_qposadr[jid]))
            dof_indices.append(int(self.model.jnt_dofadr[jid]))
            if bool(self.model.jnt_limited[jid]):
                limits.append((float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])))
            else:
                limits.append((-np.inf, np.inf))

            if jid not in jnt_to_act:
                missing_actuators.append(jname)
            else:
                act_indices.append(jnt_to_act[jid])

        if missing_joints:
            avail = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                for i in range(self.model.njnt)
            ]
            raise ValueError(
                f"机器人模型与策略关节名不匹配！策略要求但模型缺失的关节: {missing_joints}；"
                f"当前模型关节列表: {avail}"
            )
        if missing_actuators:
            raise ValueError(f"以下关节缺少对应的力矩执行器 (<motor>/<general>): {missing_actuators}")

        limits_arr = np.asarray(limits, dtype=np.float64)
        # 校验默认关节角必须处于关节物理限位之内
        def_q = self.policy.meta.default_joint_pos
        out_of_range = [
            (name, float(q), float(lo), float(hi))
            for name, q, (lo, hi) in zip(self.policy.meta.joint_names, def_q, limits_arr)
            if not (lo - 1e-4 <= q <= hi + 1e-4)
        ]
        if out_of_range:
            raise ValueError(f"策略 default_joint_pos 超出机器人关节物理限位: {out_of_range}")

        return (
            base_qpos_adr,
            np.asarray(qpos_indices, dtype=np.int32),
            np.asarray(dof_indices, dtype=np.int32),
            np.asarray(act_indices, dtype=np.int32),
            limits_arr,
        )

    def reset(
        self,
        spawn_pos: Sequence[float] | None = None,
        spawn_quat_wxyz: Sequence[float] | None = None,
    ) -> None:
        """重置物理状态、关节默认姿态与策略历史缓存（仅在重置时初始化 qpos）。"""
        if spawn_pos is not None:
            self.spawn_pos = np.asarray(spawn_pos, dtype=np.float64).reshape(3)
        if spawn_quat_wxyz is not None:
            q = np.asarray(spawn_quat_wxyz, dtype=np.float64).reshape(4)
            self.spawn_quat_wxyz = q / max(1e-12, float(np.linalg.norm(q)))

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._base_qpos_adr : self._base_qpos_adr + 3] = self.spawn_pos
        self.data.qpos[self._base_qpos_adr + 3 : self._base_qpos_adr + 7] = self.spawn_quat_wxyz
        self.data.qpos[self._jnt_qpos_idx] = self.policy.meta.default_joint_pos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._physics_step_count = 0
        self._target_q_policy = self.policy.meta.default_joint_pos.copy()
        self.policy.reset(sim_time_s=float(self.data.time))
        self._last_camera_frame = None

    def step_physics(self, capture_camera_override: bool | None = None) -> StepTelemetry:
        """
        推进单个物理时间步 (dt = sim_timestep)：
        1. 检查是否有重置请求；
        2. 到达控制分频点时读取机载 IMU 与编码器，执行 ONNX 策略推理更新期望关节角；
        3. 计算 12 关节 PD 力矩写入 ctrl 并调用 mj_step 物理积分；
        4. 检查数值稳定性（无 NaN/Inf）；
        5. 按相机帧率独立同步采集前向 RGB-D 图像。
        """
        if self.controller.consume_reset_request():
            self.reset()

        q_policy = self.data.qpos[self._jnt_qpos_idx].astype(np.float64).copy()
        dq_policy = self.data.qvel[self._jnt_dof_idx].astype(np.float64).copy()
        imu = self.imu_reader.read(self.data, step_index=self._physics_step_count)
        cmd = self.controller.get_command()

        if self._physics_step_count % self.control_decimation == 0:
            self._target_q_policy, _, _ = self.policy.step(
                base_ang_vel_body=imu.ang_vel_body_rad_s,
                projected_gravity_body=imu.projected_gravity_body,
                command_twist=cmd.as_array(),
                sim_time_s=float(self.data.time),
                joint_pos_policy_order=q_policy,
                joint_vel_policy_order=dq_policy,
            )

        # PD 力矩控制（策略顺序 -> 按执行器索引写入 ctrl，受模型 ctrlrange 物理限幅）
        kp = self.policy.meta.joint_stiffness
        kd = self.policy.meta.joint_damping
        tau_policy = kp * (self._target_q_policy - q_policy) - kd * dq_policy

        for policy_i, act_i in enumerate(self._act_idx):
            t_val = float(tau_policy[policy_i])
            if bool(self.model.actuator_ctrllimited[act_i]):
                lo, hi = self.model.actuator_ctrlrange[act_i]
                t_val = min(max(t_val, float(lo)), float(hi))
                tau_policy[policy_i] = t_val
            self.data.ctrl[act_i] = t_val

        mujoco.mj_step(self.model, self.data)
        self._physics_step_count += 1

        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            raise FloatingPointError(
                f"物理引擎在 step={self._physics_step_count}, t={self.data.time:.4f}s 出现数值发散 (NaN/Inf)"
            )

        # 物理步进后同步读取当前时刻传感器与（可选）视觉帧
        imu_post = self.imu_reader.read(self.data, step_index=self._physics_step_count)
        should_cap = (
            capture_camera_override
            if capture_camera_override is not None
            else (self.camera is not None and (self._physics_step_count % self._camera_decimation == 0))
        )
        cam_frame: CameraFrame | None = None
        if should_cap and self.camera is not None:
            cam_frame = self.camera.capture(self.data, step_index=self._physics_step_count)
            self._last_camera_frame = cam_frame

        gt_snap: GroundTruthEvalSnapshot | None = (
            self.gt_evaluator.read_for_evaluation(self.data, step_index=self._physics_step_count)
            if self.gt_evaluator is not None
            else None
        )

        return StepTelemetry(
            physics_step=self._physics_step_count,
            sim_time_s=float(self.data.time),
            cmd_vx=cmd.vx,
            cmd_vy=cmd.vy,
            cmd_wz=cmd.wz,
            imu=imu_post,
            joint_pos_policy=self.data.qpos[self._jnt_qpos_idx].astype(np.float64).copy(),
            joint_vel_policy=self.data.qvel[self._jnt_dof_idx].astype(np.float64).copy(),
            target_joint_pos_policy=self._target_q_policy.copy(),
            pd_torques_policy=tau_policy.copy(),
            camera_frame=cam_frame,
            gt_eval=gt_snap,
        )

    def run_interactive_viewer(
        self,
        duration_s: float | None = None,
        show_depth_window: bool = False,
    ) -> None:
        """启动原生 MuJoCo 3D 可视化交互窗口 + 键盘遥控 (W/S/A/D/Q/E/Space/R)。"""
        import mujoco.viewer

        teleop = KeyboardTeleop(self.controller, on_log=print)
        evdev_ok = teleop.try_start_evdev_listener()
        mode_note = "evdev 按住移动 + Viewer 按键双模式" if evdev_ok else "Viewer 窗口按键步进调速模式"

        print("=" * 68)
        print(f"[Sim2Sim] 场地: {self.composed.scene_name} | 策略频率: {self.policy_hz:.1f} Hz | 键盘: {mode_note}")
        print("[键位] W/S: 前进/后退 | A/D: 左移/右移 | Q/E: 左转/右转 | Space: 停止 | R: 重置")
        print("=" * 68)

        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            key_callback=teleop.handle_keycode,
        ) as viewer:
            viewer.cam.lookat[:] = [self.spawn_pos[0], self.spawn_pos[1], self.spawn_pos[2]]
            viewer.cam.distance = 2.4
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -20.0
            viewer.sync()

            wall_t0 = time.perf_counter()
            while viewer.is_running():
                if duration_s is not None and (time.perf_counter() - wall_t0) >= duration_s:
                    break
                step_t0 = time.perf_counter()
                telem = self.step_physics()

                if show_depth_window and telem.camera_frame is not None and self.camera is not None:
                    self.camera.show_realtime_window(telem.camera_frame)

                if telem.physics_step % max(1, int(round(1.0 / self.sim_timestep))) == 0:
                    pos_str = (
                        f"({telem.gt_eval.pos_world_m[0]:+.2f},{telem.gt_eval.pos_world_m[1]:+.2f},{telem.gt_eval.pos_world_m[2]:.2f})"
                        if telem.gt_eval is not None
                        else "N/A"
                    )
                    print(
                        f"[t={telem.sim_time_s:6.2f}s] cmd=({telem.cmd_vx:+.2f},{telem.cmd_vy:+.2f},{telem.cmd_wz:+.2f}) "
                        f"eval_pos={pos_str}"
                    )

                viewer.sync()
                rem = self.sim_timestep - (time.perf_counter() - step_t0)
                if rem > 0:
                    time.sleep(rem)

    def close(self) -> None:
        if self.camera is not None:
            self.camera.close()
