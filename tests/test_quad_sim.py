"""
quad_sim 单元测试与控制组 Nazarite-mjlab 原生 Sim2Sim 逐拍等价性回归测试套件。
覆盖：
1. ONNX 策略元数据提取、6×47 帧主序首帧填充与移位缓存、0.6s 步态相位及静态负载预补偿契约
2. 与控制组 third_party/Nazarite-mjlab 原生 sim2sim.xz2.him 在 100 控制步 (400 物理步) 上的逐拍状态完全等价性检验
3. 运动控制 API set_command(vx, vy, wz) 与键盘 W/S/A/D/Q/E/Space/R 状态转换
4. 独立前向深度相机米制深度精度、内参/外参、在线重配置、3D 点云反投影几何一致性、GT 显式隔离
5. 场地管理器只读加载 inputs/Robocon2027.xml（校验原文件零改动）及 5 类预留地形扩展位
6. 安全红线检查（核心包零实机串口/CAN/电机驱动依赖）
"""
from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest
import yaml

from scripts.analyze_inputs import extract_xz2_literals
from scripts.run_sim2sim import make_runner
from quad_sim.control import KeyboardTeleop, MotionController
from quad_sim.policy import (
    XZ2_EXACT_ACTION_OFFSET,
    XZ2_EXACT_DEFAULT_JOINT_POS,
    FrameMajorHistoryBuffer,
    GaitPhaseClock,
    HIMLocoPolicy,
    OnnxPolicyMetadata,
)
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import DEFAULT_XZ2_XML, SceneComposer, list_available_scenes, list_terrain_extensions
from quad_sim.vision import (
    CameraConfig,
    CameraExtrinsics,
    ForwardDepthCamera,
    GroundTruthEvaluator,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"
XZ2_ONNX = REPO_ROOT / "inputs" / "xz2_him.onnx"
ROBOCON_XML = REPO_ROOT / "inputs" / "Robocon2027.xml"
NAZARITE_TRAIN_DIR = REPO_ROOT / "third_party" / "Nazarite-mjlab" / "Train" / "Nazarite"


def test_onnx_metadata_and_history_order() -> None:
    meta = OnnxPolicyMetadata.from_onnx(POLICY_ONNX)
    assert meta.him_history_size == 6
    assert meta.him_frame_size == 47
    assert meta.him_export_history_order == "frame_major_current_first"
    assert meta.him_action_observation_slice == (35, 47)
    assert len(meta.joint_names) == 12
    assert meta.joint_names[0] == "FL_hip_joint"
    assert meta.joint_names[2] == "FL_shank_joint"
    assert np.allclose(meta.action_scale, 0.25)

    # 验证首帧填满 6 帧 + 第二帧移位（与 Nazarite HIMObservationBuilder 一致）
    buf = FrameMajorHistoryBuffer(history_size=6, frame_size=47, fill_on_first_push=True)
    f1 = np.full(47, 1.0, dtype=np.float32)
    f2 = np.full(47, 2.0, dtype=np.float32)
    buf.push(f1)
    assert np.allclose(buf.get_batch()[0], 1.0)
    buf.push(f2)
    batch = buf.get_batch()
    assert batch.shape == (1, 282)
    assert np.allclose(batch[0, 0:47], 2.0)
    assert np.allclose(batch[0, 47:], 1.0)


def test_himloco_policy_step_and_phase_gating() -> None:
    for onnx_file in (POLICY_ONNX, XZ2_ONNX):
        pol = HIMLocoPolicy(onnx_file, phase_clock=GaitPhaseClock(period_s=0.6, stand_vel_threshold=0.1))
        # 零速指令 (||cmd|| < 0.1) 时 phase 必须严格为 [0, 0]
        _, _, stand_obs = pol.step(
            base_ang_vel_body=np.zeros(3, dtype=np.float32),
            projected_gravity_body=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            command_twist=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            control_dt=0.02,
            joint_pos_policy_order=XZ2_EXACT_DEFAULT_JOINT_POS.copy(),
            joint_vel_policy_order=np.zeros(12, dtype=np.float32),
        )
        assert np.allclose(stand_obs[9:11], [0.0, 0.0])

        # 有效速度指令 (||cmd|| >= 0.1) 时 phase 为非零单位圆向量 [sin, cos]，动作目标叠加 ACTION_OFFSET
        target_q, clipped_act, walk_obs = pol.step(
            base_ang_vel_body=np.zeros(3, dtype=np.float32),
            projected_gravity_body=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            command_twist=np.array([0.5, 0.0, 0.0], dtype=np.float32),
            control_dt=0.02,
            joint_pos_policy_order=XZ2_EXACT_DEFAULT_JOINT_POS.copy(),
            joint_vel_policy_order=np.zeros(12, dtype=np.float32),
        )
        assert np.isclose(np.linalg.norm(walk_obs[9:11]), 1.0, atol=1e-5)
        assert np.allclose(target_q, XZ2_EXACT_ACTION_OFFSET + 0.25 * clipped_act, atol=1e-5)


@pytest.mark.parametrize("weight", [POLICY_ONNX, XZ2_ONNX])
def test_bit_exact_parity_with_nazarite_native_xz2_sim2sim(weight, monkeypatch) -> None:
    """验证独立开发的 MuJoCoSim2SimRunner 与控制组原仓库 XZ2IO 在 100 控制步 (2.0s) 上逐拍轨迹完全一致！"""
    assert DEFAULT_XZ2_XML.is_file(), "请按 DEPLOY.md 获取控制组模型"

    monkeypatch.syspath_prepend(str(NAZARITE_TRAIN_DIR))

    from sim2sim.shared.him.observation import HIMObservationBuilder
    from sim2sim.shared.him.policy import HIMPolicy
    from sim2sim.xz2.him.main import CONTROL_DT, JOINT_NAMES, XZ2IO

    native_io = XZ2IO(ROBOCON_XML, (0.0, 0.0, 0.306), 0.0)
    native_policy = HIMPolicy(weight, joint_names=JOINT_NAMES)
    native_builder = HIMObservationBuilder()

    cfg = yaml.safe_load((REPO_ROOT / "configs/sim2sim_xz2.yaml").read_text())
    runner = make_runner(cfg, "robocon2027", CameraConfig(), onnx_path=weight)
    np.testing.assert_array_equal(runner.model.jnt_range, native_io.model.jnt_range)
    np.testing.assert_array_equal(runner.model.jnt_axis, native_io.model.jnt_axis)
    np.testing.assert_array_equal(runner.model.actuator_gainprm, native_io.model.actuator_gainprm)
    np.testing.assert_array_equal(runner.model.actuator_biasprm, native_io.model.actuator_biasprm)
    np.testing.assert_array_equal(runner.model.actuator_forcerange, native_io.model.actuator_forcerange)
    np.testing.assert_array_equal(runner.model.dof_armature, native_io.model.dof_armature)
    assert runner.control_dt == CONTROL_DT and runner.model.opt.timestep == native_io.model.opt.timestep
    commands = [(0., 0., 0.), (.4, 0., 0.), (.1, -.3, .2), (0., 0., -.4), (0., 0., 0.)]

    try:
        for i in range(100):
            native_cmd = np.array(commands[i // 20], dtype=np.float32)
            runner.controller.set_command(*native_cmd)
            obs = native_builder.build(native_io, native_cmd, native_policy.last_action)
            act = native_policy.step(obs)
            native_io.send_target(native_io.action_offset + native_io.action_scale * act)
            native_io.step()
            native_builder.advance(CONTROL_DT)

            runner.step_control(capture_camera_override=i % 10 == 0)
            np.testing.assert_array_equal(runner.policy.history.get_batch()[0], obs)
            np.testing.assert_array_equal(runner.policy.last_clipped_action, act)
            np.testing.assert_array_equal(runner.data.ctrl, native_io.data.ctrl)
            np.testing.assert_array_equal(runner.data.qpos, native_io.data.qpos)
            np.testing.assert_array_equal(runner.data.qvel, native_io.data.qvel)
    finally:
        runner.close()


def test_motion_controller_and_keyboard_teleop() -> None:
    ctrl = MotionController(vx_range=(-1.0, 1.0), vy_range=(-1.0, 1.0), wz_range=(-1.0, 1.0), deadband=0.02)
    cmd = ctrl.set_command(0.01, -0.015, 0.0)
    assert (cmd.vx, cmd.vy, cmd.wz) == (0.0, 0.0, 0.0)

    cmd = ctrl.set_command(2.5, -1.5, 3.0)
    assert (cmd.vx, cmd.vy, cmd.wz) == (1.0, -1.0, 1.0)
    assert ctrl.was_clamped is True

    with pytest.raises(ValueError):
        ctrl.set_command(float("nan"), 0.0, 0.0)

    ctrl.stop()
    teleop = KeyboardTeleop(ctrl, step_vx=0.3, step_vy=0.2, step_wz=0.5)
    assert teleop.handle_keycode(ord("w"))
    assert np.isclose(ctrl.get_command().vx, 0.3)
    assert teleop.handle_keycode(ord("a"))
    assert np.isclose(ctrl.get_command().vy, 0.2)
    assert teleop.handle_keycode(ord("e"))
    assert np.isclose(ctrl.get_command().wz, -0.5)
    assert teleop.handle_keycode(ord(" "))
    assert (ctrl.get_command().vx, ctrl.get_command().vy, ctrl.get_command().wz) == (0.0, 0.0, 0.0)
    assert teleop.handle_keycode(ord("R"))
    assert ctrl.consume_reset_request() is True
    assert ctrl.consume_reset_request() is False


def test_depth_camera_pointcloud_and_reconfigure() -> None:
    composer = SceneComposer()
    cam_cfg = CameraConfig(
        width=160,
        height=120,
        fovy_deg=58.0,
        min_depth_m=0.10,
        max_depth_m=4.0,
        extrinsics=CameraExtrinsics(mount_pos_body_m=(0.24, 0.0, 0.15), pitch_down_deg=30.0),
    )
    composed = composer.compose("flat", robot_xml_path=None, camera_cfg=cam_cfg, spawn_pos=(0.0, 0.0, 0.35))
    data = mujoco.MjData(composed.mj_model)
    cam = ForwardDepthCamera(composed.mj_model, cam_cfg)
    mujoco.mj_forward(composed.mj_model, data)

    frame = cam.capture(data, step_index=1)
    assert frame.rgb.shape == (120, 160, 3)
    assert frame.depth_m.shape == (120, 160)
    assert frame.depth_64x64_c_scheme is not None and frame.depth_64x64_c_scheme.shape == (64, 64)

    pts_body = cam.depth_to_pointcloud(frame, target_frame="body", stride=2)
    assert pts_body.shape[0] > 500
    z_err = np.max(np.abs(pts_body[:, 2] - (-0.35)))
    assert z_err < 1e-3, f"机体系地面点云高度误差过大: max_err={z_err:.5f}m"

    cam.reconfigure(width=64, height=64, fovy_deg=65.0, mount_height_m=0.25, pitch_down_deg=35.0)
    mujoco.mj_forward(composed.mj_model, data)
    frame2 = cam.capture(data, step_index=2)
    assert frame2.rgb.shape == (64, 64, 3)
    assert np.isclose(frame2.extrinsics.mount_height_m, 0.25)
    pts_body2 = cam.depth_to_pointcloud(frame2, target_frame="body")
    assert np.max(np.abs(pts_body2[:, 2] - (-0.35))) < 1e-3
    cam.close()


def test_ground_truth_isolation_guard() -> None:
    xml = """
    <mujoco><worldbody>
      <body name="base" pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.1"/></body>
    </worldbody></mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    with pytest.raises(PermissionError):
        GroundTruthEvaluator(m, "base", purpose="localization")
    gt = GroundTruthEvaluator(m, "base", purpose="evaluation_only")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    snap = gt.read_for_evaluation(d)
    assert snap.FOR_EVALUATION_ONLY is True
    assert np.allclose(snap.pos_world_m, [0.0, 0.0, 0.3])


def test_scene_composer_readonly_robocon2027_and_extensions() -> None:
    orig_hash = hashlib.sha256(ROBOCON_XML.read_bytes()).hexdigest()
    composer = SceneComposer()
    cam_cfg = CameraConfig(width=120, height=64)

    for scene_name in list_available_scenes():
        res = composer.compose(scene=scene_name, robot_xml_path=None, camera_cfg=cam_cfg)
        assert res.mj_model.ngeom >= 1
    assert set(list_terrain_extensions()) == {
        "narrow_bridge",
        "ramp",
        "stairs",
        "stepping_stones",
        "hurdles",
    }
    after_hash = hashlib.sha256(ROBOCON_XML.read_bytes()).hexdigest()
    assert orig_hash == after_hash, "inputs/Robocon2027.xml 只读文件被意外修改！"


def test_zero_real_robot_hardware_imports() -> None:
    forbidden = {"serial", "pyserial", "can", "unitree_sdk2py", "lcm", "cybergear"}
    pkg_dir = REPO_ROOT / "quad_sim"
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in forbidden, f"{py_file.name} 导入了禁止的实机硬件模块: {root_mod}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module
                assert root_mod.split(".")[0] not in forbidden, f"{py_file.name} 导入了禁止的实机硬件模块: {root_mod}"


@pytest.mark.parametrize("key,expected", [
    ("w", (.25, 0, 0)), ("S", (-.25, 0, 0)),
    ("A", (0, .2, 0)), ("d", (0, -.2, 0)),
    ("Q", (0, 0, .35)), ("e", (0, 0, -.35)),
])
def test_default_keyboard_steps(key, expected):
    controller = MotionController()
    keys = KeyboardTeleop(controller)
    assert keys.handle_keycode(ord(key))
    np.testing.assert_allclose(controller.get_command_array(), expected)
    assert keys.handle_keycode(ord(" "))
    np.testing.assert_array_equal(controller.get_command_array(), np.zeros(3))


def test_reset_clears_state_and_small_command_preserved():
    runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat", enable_camera=False)
    try:
        first = runner.step_control()
        runner.set_command(.01, .2, -.3)
        runner.step_control()
        np.testing.assert_allclose(runner.policy.history.get_batch()[0, 6:9], [.01, .2, -.3])
        KeyboardTeleop(runner.controller).handle_keycode(ord("R"))
        after = runner.step_control()
        assert after.control_step == first.control_step == 1
        assert after.sim_time_s == first.sim_time_s
        np.testing.assert_array_equal(after.joint_pos_policy, first.joint_pos_policy)
        np.testing.assert_array_equal(runner.controller.get_command_array(), np.zeros(3))
        runner.set_command(2, -2, .5)
        np.testing.assert_array_equal(runner.controller.get_command_array(), [1, -1, .5])
        runner.reset()
        assert runner.data.time == 0 and runner.policy.phase_clock.phase == 0
        assert not runner.policy.history.get_batch().any()
        assert not runner.controller.get_command_array().any()
    finally:
        runner.close()


def test_moving_rgbd_imu_and_ground_truth_sync():
    sim = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat",
                              camera_cfg=CameraConfig(width=160, height=120, fps=30))
    try:
        sim.set_command(.45, .05, .1)
        images = 0
        for _ in range(50):
            t = sim.step_control()
            gt = t.gt_eval
            assert t.imu.sim_time_s == gt.sim_time_s == t.sim_time_s
            np.testing.assert_allclose(t.imu.quat_wxyz, gt.quat_world_wxyz, atol=1e-10)
            np.testing.assert_allclose(t.imu.ang_vel_body_rad_s, gt.ang_vel_body_rad_s, atol=1e-10)
            f = t.camera_frame
            if f is None:
                continue
            assert f.sim_time_s == t.sim_time_s
            assert f.step_index == t.imu.step_index == gt.step_index == t.physics_step
            images += 1
            points = sim.camera.depth_to_pointcloud(f, stride=4)
            assert len(points) > 100
            # 仅在测试中利用真值将机身点云变换至世界系，地面应落在 z=0。
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, gt.quat_world_wxyz)
            z = points @ rotation.reshape(3, 3)[2] + gt.pos_world_m[2]
            assert np.max(np.abs(z)) < 1e-3
        assert images == 30
    finally:
        sim.close()


def test_sensor_and_eval_toggle_preserves_control():
    a = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat", enable_camera=False,
                            enable_gt_evaluation=False)
    b = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat")
    try:
        for sim in (a, b):
            sim.set_command(.4, .2, -.2)
        for i in range(50):
            t = a.step_control()
            assert t.gt_eval is t.camera_frame is None
            assert (b.step_control().camera_frame is not None) == (i % 2 == 1)
            np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
            np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
    finally:
        a.close()
        b.close()


def test_training_source_literals_and_deployment_yaml():
    # 不依赖未入库的 logs/.../params/env.yaml。只核对当前提交中可查到的任务代码。
    src = NAZARITE_TRAIN_DIR / "Nazarite-src/nazarite"
    task = extract_xz2_literals(src / "HIM/xz2/env_cfg.py")
    robot = extract_xz2_literals(src / "config/robot_config/xz2_cfg.py")
    cfg = yaml.safe_load((REPO_ROOT / "configs/sim2sim_xz2.yaml").read_text())
    meta = OnnxPolicyMetadata.from_onnx(POLICY_ONNX)
    assert cfg["simulation"]["timestep"] == task["XZ2_HIM_PHYSICS_DT"]
    assert cfg["simulation"]["control_decimation"] == task["XZ2_HIM_DECIMATION"]
    assert cfg["gait_phase"]["period_s"] == task["XZ2_HIM_GAIT_PERIOD"]
    assert cfg["gait_phase"]["stand_vel_threshold"] == task["XZ2_HIM_GAIT_COMMAND_THRESHOLD"]
    assert cfg["actuator"]["armature"] == robot["XZ2_OUTPUT_INERTIA"]
    assert cfg["actuator"]["torque_limit_nm"] == robot["XZ2_MOTOR_TORQUE_LIMIT"]
    assert cfg["policy"]["onnx_path"] == "inputs/policy.onnx"
    init = robot["XZ2_INIT_STATE"]
    np.testing.assert_array_equal(cfg["robot"]["spawn_pos"], init["pos"])
    np.testing.assert_array_equal(cfg["robot"]["spawn_quat_wxyz"], init["rot"])
    for i, name in enumerate(meta.joint_names):
        joint = "SHANK" if "shank" in name else "HIP_THIGH"
        assert meta.joint_stiffness[i] == robot[f"XZ2_{joint}_STIFFNESS"]
        assert meta.joint_damping[i] == robot[f"XZ2_{joint}_DAMPING"]
        assert cfg["actuator"]["default_joint_pos"][i] == init["joint_pos"][name]
        offset = init["joint_pos"][name] + task["XZ2_HIM_STANCE_PRECOMPENSATION"][name]
        assert cfg["actuator"]["action_offset"][i] == pytest.approx(offset, abs=1e-9)


def test_repeated_terrain_geometry():
    model = SceneComposer().compose("flat", extra_obstacles=[
        ("stairs", (1, 0, 0)), ("stairs", (5, 0, 0))
    ]).mj_model
    assert model.ngeom == 11
    assert model.body("terrain0_ext_stairs").pos[0] == 1
    assert model.body("terrain1_ext_stairs").pos[0] == 5


def test_phase_threshold_and_running_clock():
    phase = GaitPhaseClock()
    phase.advance(.15)
    np.testing.assert_array_equal(phase.current_obs([.06, 0., .06]), [0., 0.])
    np.testing.assert_allclose(phase.current_obs([.1, 0., 0.]), [1., 0.], atol=1e-7)
    np.testing.assert_allclose(phase.current_obs([.08, .08, 0.]), [1., 0.], atol=1e-7)
