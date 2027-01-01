"""
MuJoCo Sim2Sim 物理闭环运行器 (MuJoCoSim2SimRunner)。

参照 Nazarite-mjlab 的 XZ2IO + HIMObservationBuilder + HIMPolicy：
1. 物理频率 200 Hz (dt=0.005s)、控制分频 decimation=4 -> 策略频率 50 Hz (control_dt=0.02s)；
2. 关节执行器采用与 mjlab 训练一致的 BuiltinPositionActuator（隐式阻尼 IMPLICITFAST，
   Kp=32.5/35.5, Kd=1.9/1.8, 扭矩限幅 ±31.7 N·m, armature=0.025392063）；
3. 动作目标 q_target = ACTION_OFFSET + 0.25 * action（含静态重力负载预补偿），
   仅通过物理引擎积分推进状态，严禁直接改位姿伪造行走；
4. 严禁连接任何真实机器人硬件；
5. 独立前向深度相机 (ForwardDepthCamera) 与隔离的真值评估器 (GroundTruthEvaluator) 同策略控制严格解耦。
"""
from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from .control import KeyboardTeleop, MotionController, VelocityCommand
from .policy import (
    GaitPhaseClock,
    HIMLocoPolicy,
    PolicyPhysicsContract,
    SuperMimicMoEAdapter,
    describe_policy,
    load_policy,
)
from .scene_manager import DEFAULT_XZ2_XML, ActuatorContractCfg, ComposedSceneResult, SceneComposer
from .vision import (
    CameraConfig,
    CameraFrame,
    ForwardDepthCamera,
    GroundTruthEvalSnapshot,
    GroundTruthEvaluator,
    ImuReader,
    ImuReading,
)


@contextmanager
def _passive_viewer(model, data, key_callback):
    """持有本次 Viewer 的渲染线程，在调用者释放相机或退出 Python 之前收回。"""
    import mujoco.viewer

    if sys.platform == "darwin":  # mjpython 使用专用 UI 调度器
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as handle:
            yield handle, handle.is_running
        return

    # MuJoCo 3.17 的 launch_passive 没有返回线程，Handle.close 只请求退出。
    # 沿用该版本的被动渲染入口及句柄回传协议，避免按线程名或全局线程差集猜测所有权。
    mujoco.mj_forward(model, data)
    ready = threading.Event()
    handle = None
    failure = None

    class Handoff:
        def put_nowait(self, value):
            nonlocal handle
            handle = value
            ready.set()

    def render():
        nonlocal failure
        try:
            if key_callback is None:
                mujoco.viewer._launch_internal(
                    model, data, run_physics_thread=False, handle_return=Handoff(), key_callback=None,
                )
            else:
                from .viewer_keys import launch_keyboard_viewer
                launch_keyboard_viewer(model, data, Handoff(), key_callback)
        except BaseException as exc:
            failure = exc  # 由主线程在 join 后重新抛出
        finally:
            ready.set()

    thread = threading.Thread(target=render, name="QuadSim Viewer", daemon=True)
    thread.start()
    try:
        if not ready.wait(timeout=10):
            raise TimeoutError("MuJoCo Viewer 启动超时")
        if handle is not None:
            # 后台异常时底层句柄可能还处于 running 状态，不能让无限时长主循环继续。
            yield handle, lambda: thread.is_alive() and handle.is_running()
        elif failure is None:
            raise RuntimeError("MuJoCo Viewer 在返回句柄前退出")
    finally:
        # 启动中收到 Ctrl+C 时也给刚创建的窗口机会交回句柄。
        deadline = time.monotonic() + 5
        try:
            if ready.wait(timeout=5) and handle is not None:
                handle.close()
        finally:
            thread.join(timeout=max(0, deadline - time.monotonic()))
            if thread.is_alive():
                raise TimeoutError("MuJoCo Viewer 渲染线程未在 5 秒内退出")
            if failure is not None:
                raise failure


@dataclass
class ControlStepTelemetry:
    """单个 50 Hz 控制周期（含 decimation 个物理子步）完成后的同步遥测与评估记录。"""

    control_step: int
    physics_step: int
    sim_time_s: float
    cmd_vx: float
    cmd_vy: float
    cmd_wz: float
    imu: ImuReading
    joint_pos_policy: np.ndarray        # float64 [12]
    joint_vel_policy: np.ndarray        # float64 [12]
    target_joint_pos_policy: np.ndarray # float64 [12]
    actuator_torques_nm: np.ndarray     # float64 [12], MuJoCo 实际施加关节力矩
    camera_frame: CameraFrame | None
    gt_eval: GroundTruthEvalSnapshot | None
    joint_names: tuple[str, ...] = ()


class MuJoCoSim2SimRunner:
    """
    ROBOCON XZ2 四足机器人强化学习 MuJoCo Sim2Sim 独立部署主运行器。
    """

    def __init__(
        self,
        *,
        onnx_path: str | Path,
        robot_xml_path: str | Path = DEFAULT_XZ2_XML,
        scene: str | Path = "robocon2027",
        sim_timestep: float = 0.005,
        control_decimation: int = 4,
        torque_limit_nm: float = 31.7,
        armature: float = 0.025392063,
        default_joint_pos_override: Sequence[float] | None = None,
        action_offset_override: Sequence[float] | None = None,
        phase_clock: GaitPhaseClock | None = None,
        controller: MotionController | None = None,
        camera_cfg: CameraConfig | None = None,
        extra_obstacles: Sequence[tuple[str, tuple[float, float, float]]] | None = None,
        spawn_pos: Sequence[float] = (0.0, 0.0, 0.306),
        spawn_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        enable_camera: bool = True,
        enable_gt_evaluation: bool = True,
    ) -> None:
        if sim_timestep <= 0.0 or control_decimation < 1:
            raise ValueError("sim_timestep 必须 > 0 且 control_decimation >= 1")

        self.sim_timestep = float(sim_timestep)
        self.control_decimation = int(control_decimation)
        self.control_dt = self.sim_timestep * self.control_decimation
        self.policy_hz = 1.0 / self.control_dt
        self.spawn_pos = np.asarray(spawn_pos, dtype=np.float64).reshape(3)
        self.spawn_quat_wxyz = np.asarray(spawn_quat_wxyz, dtype=np.float64).reshape(4)
        self.spawn_quat_wxyz /= max(1e-12, float(np.linalg.norm(self.spawn_quat_wxyz)))

        # 1. 加载 ONNX 策略（自动路由旧版 HIMLoco V1 与新版 SuperMimic-MoE v1）
        self.policy = load_policy(
            onnx_path=onnx_path,
            phase_clock=phase_clock,
            default_joint_pos_override=default_joint_pos_override,
            action_offset_override=action_offset_override,
        )
        self._physics_contract: PolicyPhysicsContract | None = getattr(
            self.policy, "physics_contract", None
        )

        # 2. 按 ONNX metadata + 训练电机契约构建独立组合场景
        act_contract = ActuatorContractCfg(
            joint_names=self.policy.meta.joint_names,
            kp=self.policy.meta.joint_stiffness,
            kd=self.policy.meta.joint_damping,
            torque_limit=float(torque_limit_nm),
            armature=float(armature),
        )
        self.camera_cfg = camera_cfg if camera_cfg is not None else CameraConfig()
        if enable_camera and self.camera_cfg.fps > self.policy_hz:
            raise ValueError("同步相机帧率不能超过策略频率")
        self._frames_per_step = self.camera_cfg.fps * self.control_dt
        self.composer = SceneComposer()
        self.composed: ComposedSceneResult = self.composer.compose(
            scene=scene,
            robot_xml_path=robot_xml_path,
            actuator_contract=act_contract,
            camera_cfg=self.camera_cfg if enable_camera else None,
            extra_obstacles=extra_obstacles,
            spawn_pos=self.spawn_pos,
            spawn_quat_wxyz=self.spawn_quat_wxyz,
            sim_timestep=self.sim_timestep,
        )
        self.model: mujoco.MjModel = self.composed.mj_model
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self.sensor_data = mujoco.MjData(self.model)
        assert self.composed.robot_base_body_name is not None
        self.base_body_name: str = self.composed.robot_base_body_name

        # 3. 按关节名精确绑定 qpos / qvel / position actuator 索引
        (
            self._base_qpos_adr,
            self._jnt_qpos_idx,
            self._jnt_dof_idx,
            self._act_idx,
        ) = self._build_name_aligned_mapping()

        # 3b. 仅当策略声明物理契约（如 SuperMimic-MoE）时激活官方 solver/CCD/元数据同步；
        #     旧 HIMLoco V1 策略 _physics_contract 为 None，保持原模型参数 100% 逐字节不变！
        if self._physics_contract is not None:
            self._apply_physics_contract(self._physics_contract)

        # 4. 初始化运动控制器、机载 IMU、独立深度相机与隔离的真值评估器
        self.controller = controller if controller is not None else MotionController()
        self._gyro = self.data.sensor("imu_ang_vel")
        self.imu_reader = ImuReader(self.model, self.base_body_name)
        self.camera: ForwardDepthCamera | None = (
            ForwardDepthCamera(self.model, self.camera_cfg) if enable_camera else None
        )
        self.gt_evaluator: GroundTruthEvaluator | None = (
            GroundTruthEvaluator(self.model, self.base_body_name, purpose="evaluation_only")
            if enable_gt_evaluation
            else None
        )

        self._control_step_count = 0
        self._physics_step_count = 0
        self._target_q_policy = self.policy.action_offset.astype(np.float64).copy()
        self._last_camera_frame: CameraFrame | None = None

        self.reset(clear_command=False)

    def _build_name_aligned_mapping(self) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.base_body_name)
        free_jid = int(self.model.body_jntadr[base_bid])
        base_qpos_adr = int(self.model.jnt_qposadr[free_jid])

        qpos_indices = []
        dof_indices = []
        act_indices = []
        for jname in self.policy.meta.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"机器人模型缺少策略关节: {jname}")
            qpos_indices.append(int(self.model.jnt_qposadr[jid]))
            dof_indices.append(int(self.model.jnt_dofadr[jid]))
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_position")
            if aid < 0:
                raise ValueError(f"机器人模型缺少位置执行器: {jname}_position")
            act_indices.append(int(aid))

        return (
            base_qpos_adr,
            np.asarray(qpos_indices, dtype=np.int32),
            np.asarray(dof_indices, dtype=np.int32),
            np.asarray(act_indices, dtype=np.int32),
        )

    def _apply_physics_contract(self, contract: PolicyPhysicsContract) -> None:
        """对齐上游 SuperMimicXZ2IO.configure_policy 物理与执行器契约。"""
        solver_map = {
            "CG": mujoco.mjtSolver.mjSOL_CG,
            "NEWTON": mujoco.mjtSolver.mjSOL_NEWTON,
            "PGS": mujoco.mjtSolver.mjSOL_PGS,
        }
        if contract.solver is not None:
            key = contract.solver.upper()
            if key not in solver_map:
                raise ValueError(f"未知 MuJoCo 求解器: {contract.solver}")
            self.model.opt.solver = solver_map[key]
        if contract.ccd_iterations is not None:
            self.model.opt.ccd_iterations = int(contract.ccd_iterations)
        if contract.joint_stiffness is not None and contract.joint_damping is not None:
            kp = np.asarray(contract.joint_stiffness, dtype=np.float64)
            kd = np.asarray(contract.joint_damping, dtype=np.float64)
            self.model.actuator_gainprm[self._act_idx, 0] = kp
            self.model.actuator_biasprm[self._act_idx, 1] = -kp
            self.model.actuator_biasprm[self._act_idx, 2] = -kd
        if contract.joint_armature is not None:
            self.model.dof_armature[self._jnt_dof_idx] = np.asarray(
                contract.joint_armature, dtype=np.float64
            )
        if contract.joint_effort_limit is not None:
            eff = np.asarray(contract.joint_effort_limit, dtype=np.float64)
            self.model.actuator_forcerange[self._act_idx] = np.column_stack((-eff, eff))
        if contract.joint_armature is not None or contract.joint_effort_limit is not None:
            mujoco.mj_setConst(self.model, self.data)
        if isinstance(self.policy, SuperMimicMoEAdapter):
            jnt_ids = np.array(
                [
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                    for name in self.policy.meta.joint_names
                ],
                dtype=np.int32,
            )
            lower, upper = self.model.jnt_range[jnt_ids].T
            self.policy.bind_model_joint_limits(lower, upper)

    @property
    def policy_info(self) -> dict[str, object]:
        """返回当前加载策略及实时物理求解器契约摘要。"""
        info = describe_policy(self.policy)
        solver_names = {
            int(mujoco.mjtSolver.mjSOL_PGS): "PGS",
            int(mujoco.mjtSolver.mjSOL_CG): "CG",
            int(mujoco.mjtSolver.mjSOL_NEWTON): "NEWTON",
        }
        info["solver"] = solver_names.get(int(self.model.opt.solver), str(int(self.model.opt.solver)))
        info["ccd_iterations"] = int(self.model.opt.ccd_iterations)
        return info

    @property
    def joint_names(self) -> tuple[str, ...]:
        """策略与遥测使用的 12 关节名称顺序（默认 FL/FR/RR/RL 各 hip/thigh/shank）。"""
        return self.policy.meta.joint_names

    def set_command(self, vx: float, vy: float, wz: float) -> VelocityCommand:
        """设置持续生效的机体系速度，单位为 m/s、m/s、rad/s。"""
        return self.controller.set_command(vx, vy, wz)

    def reset(
        self,
        spawn_pos: Sequence[float] | None = None,
        spawn_quat_wxyz: Sequence[float] | None = None,
        *, clear_command: bool = True,
    ) -> None:
        """重置物理状态、初始默认关节角、静态负载补偿控制量及策略历史缓存。"""
        if clear_command:
            self.controller.stop()
        if spawn_pos is not None:
            self.spawn_pos = np.asarray(spawn_pos, dtype=np.float64).reshape(3)
        if spawn_quat_wxyz is not None:
            q = np.asarray(spawn_quat_wxyz, dtype=np.float64).reshape(4)
            self.spawn_quat_wxyz = q / max(1e-12, float(np.linalg.norm(q)))

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._base_qpos_adr : self._base_qpos_adr + 3] = self.spawn_pos
        self.data.qpos[self._base_qpos_adr + 3 : self._base_qpos_adr + 7] = self.spawn_quat_wxyz
        self.data.qpos[self._jnt_qpos_idx] = self.policy.default_joint_pos.astype(np.float64)
        self.data.ctrl[self._act_idx] = self.policy.action_offset.astype(np.float64)
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_copyData(self.sensor_data, self.model, self.data)

        self._control_step_count = 0
        self._physics_step_count = 0
        self._target_q_policy = self.policy.action_offset.astype(np.float64).copy()
        self.policy.reset()
        self._last_camera_frame = None

    def _compute_projected_gravity_from_qpos(self) -> np.ndarray:
        """严格按 Nazarite-mjlab sim2sim/shared/observation.py 从基座姿态四元数计算投影重力。"""
        quat = self.data.qpos[self._base_qpos_adr + 3 : self._base_qpos_adr + 7]
        rot = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, quat)
        return (rot.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)

    def step_control(self, capture_camera_override: bool | None = None) -> ControlStepTelemetry:
        """
        推进一个完整的 50 Hz 控制周期（1 次 ONNX 策略推理 + decimation=4 个 200 Hz MuJoCo 物理步）：
        1. 若收到 R 重置请求则原子执行 reset；
        2. 读取机载 IMU 陀螺仪 (`imu_ang_vel`)、投影重力与关节编码器反馈；
        3. 执行 ONNX 策略推理得到期望位置 `target_q = action_offset + 0.25 * action` 并写入内置位置执行器；
        4. 连续执行 `control_decimation` 个 `mj_step` 物理步并检查数值稳定性；
        5. 同步采集 IMU、可选前向 RGB-D 深度相机帧及隔离的评估真值。
        """
        if self.controller.consume_reset_request():
            self.reset()

        cmd = self.controller.get_command()
        q_pre = self.data.qpos[self._jnt_qpos_idx]
        dq_pre = self.data.qvel[self._jnt_dof_idx].astype(np.float32).copy()
        proj_grav = self._compute_projected_gravity_from_qpos()

        target_q, _, _ = self.policy.step(
            base_ang_vel_body=self._gyro.data.astype(np.float32),
            projected_gravity_body=proj_grav,
            command_twist=cmd.as_array(),
            control_dt=self.control_dt,
            joint_pos_policy_order=q_pre,
            joint_vel_policy_order=dq_pre,
        )
        self._target_q_policy = target_q
        contract = self._physics_contract
        if contract is not None and contract.use_float64_ctrl:
            self.data.ctrl[self._act_idx] = target_q
        else:
            self.data.ctrl[self._act_idx] = target_q.astype(np.float32)

        vel_limit = contract.joint_velocity_limit_rad_s if contract is not None else None
        for _ in range(self.control_decimation):
            mujoco.mj_step(self.model, self.data)
            if vel_limit is not None:
                speed = self.data.qvel[self._jnt_dof_idx]
                limited = np.clip(speed, -vel_limit, vel_limit)
                self.data.qpos[self._jnt_qpos_idx] += self.model.opt.timestep * (limited - speed)
                self.data.qvel[self._jnt_dof_idx] = limited
            self._physics_step_count += 1

            if (self.data.warning.number.any() or not np.isfinite(self.data.qpos).all()
                    or not np.isfinite(self.data.qvel).all() or not np.isfinite(self.data.qacc).all()):
                raise FloatingPointError(
                    f"MuJoCo 状态异常 step={self._physics_step_count}, warnings={self.data.warning.number}"
                )

        self._control_step_count += 1
        # mj_step 在积分之前更新派生量。原生控制读取该陀螺仪缓存；对外遥测则需要
        # 积分后的同一时刻。只在副本上前向计算，保护控制输入和求解器热启动状态。
        mujoco.mj_copyData(self.sensor_data, self.model, self.data)
        mujoco.mj_forward(self.model, self.sensor_data)
        imu_post = self.imu_reader.read(self.sensor_data, step_index=self._physics_step_count)
        # 只在控制周期边界采样；非整数分频使用累计帧数避免 30 Hz 被舍入到 25 Hz。
        n = self._control_step_count
        should_cap = int(n * self._frames_per_step + 1e-10) > int((n - 1) * self._frames_per_step + 1e-10)
        if capture_camera_override is not None:
            should_cap = capture_camera_override
        cam_frame: CameraFrame | None = None
        if should_cap and self.camera is not None:
            cam_frame = self.camera.capture(self.sensor_data, step_index=self._physics_step_count)
            self._last_camera_frame = cam_frame

        gt_snap: GroundTruthEvalSnapshot | None = (
            self.gt_evaluator.read_for_evaluation(self.data, step_index=self._physics_step_count)
            if self.gt_evaluator is not None
            else None
        )

        return ControlStepTelemetry(
            control_step=self._control_step_count,
            physics_step=self._physics_step_count,
            sim_time_s=float(self.data.time),
            cmd_vx=cmd.vx,
            cmd_vy=cmd.vy,
            cmd_wz=cmd.wz,
            imu=imu_post,
            joint_pos_policy=self.data.qpos[self._jnt_qpos_idx].astype(np.float64).copy(),
            joint_vel_policy=self.data.qvel[self._jnt_dof_idx].astype(np.float64).copy(),
            target_joint_pos_policy=self._target_q_policy.copy(),
            actuator_torques_nm=self.data.actuator_force[self._act_idx].astype(np.float64).copy(),
            camera_frame=cam_frame,
            gt_eval=gt_snap,
            joint_names=self.policy.meta.joint_names,
        )

    def run_interactive_viewer(
        self,
        duration_s: float | None = None,
        show_depth_window: bool = False,
        keyboard_step: tuple[float, float, float] = (0.25, 0.20, 0.35),
    ) -> None:
        """启动原生 MuJoCo 3D 可视化交互窗口 + 键盘遥控 (W/S/A/D/Q/E/Space/R)。"""
        teleop = KeyboardTeleop(self.controller, *keyboard_step, on_log=print)
        pinfo = self.policy_info
        mode_note = "聚焦 MuJoCo 窗口，无修饰键单按步进调速，长按不连发"
        print("=" * 72)
        print(
            f"[XZ2 Sim2Sim] 场地: {self.composed.scene_name} | 策略: {pinfo['name']} ({pinfo['display_type']})"
        )
        vel_lim_str = (
            f" | 关节限速: ±{pinfo['joint_velocity_limit_rad_s']} rad/s"
            if pinfo["joint_velocity_limit_rad_s"] is not None
            else ""
        )
        print(
            f"[物理契约] {self.policy_hz:.0f} Hz / {1.0 / self.sim_timestep:.0f} Hz | "
            f"solver={pinfo['solver']} ccd={pinfo['ccd_iterations']}{vel_lim_str}"
        )
        print(
            f"[遥控上限] vx={self.controller.vx_range} m/s | vy={self.controller.vy_range} m/s | "
            f"wz={self.controller.wz_range} rad/s | 键盘: {mode_note}"
        )
        print("[键位] W/S: 前进/后退 | A/D: 左移/右移 | Q/E: 左转/右转 | Space: 停止 | R: 重置")
        print("=" * 72)

        with _passive_viewer(
            self.model,
            self.sensor_data,
            key_callback=teleop.handle_keycode,
        ) as (viewer, is_running):
            viewer.cam.lookat[:] = [self.spawn_pos[0], self.spawn_pos[1], self.spawn_pos[2]]
            viewer.cam.distance = 2.4
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -20.0
            viewer.sync()

            deadline = time.perf_counter()
            wall_t0 = deadline
            while is_running():
                if duration_s is not None and (time.perf_counter() - wall_t0) >= duration_s:
                    break
                telem = self.step_control()

                if telem.gt_eval is not None:
                    viewer.cam.lookat[0] = telem.gt_eval.pos_world_m[0]
                    viewer.cam.lookat[1] = telem.gt_eval.pos_world_m[1]

                if show_depth_window and telem.camera_frame is not None and self.camera is not None:
                    self.camera.show_realtime_window(telem.camera_frame)

                if telem.control_step % max(1, int(round(self.policy_hz))) == 0:
                    pos_str = (
                        f"({telem.gt_eval.pos_world_m[0]:+.2f},{telem.gt_eval.pos_world_m[1]:+.2f},{telem.gt_eval.pos_world_m[2]:.3f})"
                        if telem.gt_eval is not None
                        else "N/A"
                    )
                    print(
                        f"[t={telem.sim_time_s:6.2f}s] cmd=({telem.cmd_vx:+.2f},{telem.cmd_vy:+.2f},{telem.cmd_wz:+.2f}) "
                        f"eval_pos={pos_str}"
                    )

                viewer.sync()
                deadline += self.control_dt
                time.sleep(max(0.0, deadline - time.perf_counter()))
                deadline = max(deadline, time.perf_counter() - self.control_dt)

    def close(self) -> None:
        if self.camera is not None:
            self.camera.close()
