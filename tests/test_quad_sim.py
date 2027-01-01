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
from scripts.run_sim2sim import build_camera_config, make_runner, parse_args
from quad_sim.control import KeyboardTeleop, MotionController
from quad_sim.policy import (
    XZ2_EXACT_ACTION_OFFSET,
    XZ2_EXACT_DEFAULT_JOINT_POS,
    XZ2_JOINT_NAMES,
    FrameMajorHistoryBuffer,
    GaitPhaseClock,
    HIMLocoPolicy,
    OnnxPolicyMetadata,
    SuperMimicMoEAdapter,
    describe_policy,
    detect_policy_format,
    load_policy,
)
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import DEFAULT_XZ2_XML, SceneComposer, list_available_scenes, list_terrain_extensions
from quad_sim.vision import (
    CameraConfig,
    CameraExtrinsics,
    CameraIntrinsics,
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
    # 上游 main 已为新训练权重移除 STANCE_PRECOMPENSATION；旧基线权重 inputs/policy.onnx
    # 仍基于原静态重力预补偿训练，故在此对齐旧权重偏置以检验完整物理与观测逐拍等价性。
    native_io.action_offset = XZ2_EXACT_ACTION_OFFSET.copy()
    native_io.reset()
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
        if "XZ2_HIM_STANCE_PRECOMPENSATION" in task:
            offset = init["joint_pos"][name] + task["XZ2_HIM_STANCE_PRECOMPENSATION"][name]
            assert cfg["actuator"]["action_offset"][i] == pytest.approx(offset, abs=1e-9)
        else:
            assert cfg["actuator"]["action_offset"][i] == pytest.approx(float(XZ2_EXACT_ACTION_OFFSET[i]), abs=1e-6)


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


def test_d435i_default_config_and_yaml_alignment() -> None:
    yaml_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")
    default_cfg = CameraConfig()
    assert yaml_cfg == default_cfg
    assert yaml_cfg.width == 424
    assert yaml_cfg.height == 240
    assert yaml_cfg.fovy_deg == pytest.approx(58.0)
    assert yaml_cfg.min_depth_m == pytest.approx(0.28)
    assert yaml_cfg.max_depth_m == pytest.approx(3.50)
    assert yaml_cfg.fps == pytest.approx(25.0)
    assert yaml_cfg.extrinsics.mount_pos_body_m == pytest.approx((0.2800, 0.0, 0.1050), abs=1e-6)
    assert yaml_cfg.extrinsics.roll_deg == pytest.approx(0.0)
    assert yaml_cfg.extrinsics.pitch_down_deg == pytest.approx(20.0)
    assert yaml_cfg.extrinsics.yaw_deg == pytest.approx(0.0)

    intr = CameraIntrinsics.from_fovy(yaml_cfg.width, yaml_cfg.height, yaml_cfg.fovy_deg)
    assert 87.0 <= intr.fovx_deg <= 89.0
    assert intr.fovx_deg == pytest.approx(88.80, abs=0.05)

    # 校验外参相对 visual_base_link.stl 真实顶板前框上沿 (160.0, 0, 65.0) mm 精确叠加 (+120, 0, +40) mm
    # （区别于顶板主平面 (155.4, 0, 60.5) mm 及简化碰撞盒包络 (168.8, 0, 61.2) mm）
    res = SceneComposer().compose("flat", robot_xml_path=DEFAULT_XZ2_XML)
    m = res.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    mesh_gid = next(
        gid for gid in range(m.ngeom)
        if m.geom_bodyid[gid] == base_id and m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
    )
    mid = m.geom_dataid[mesh_gid]
    v_adr, v_num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    verts_w = m.mesh_vert[v_adr : v_adr + v_num] @ d.geom_xmat[mesh_gid].reshape(3, 3).T + d.geom_xpos[mesh_gid]
    verts_b = (verts_w - d.xpos[base_id]) @ d.xmat[base_id].reshape(3, 3)

    top_lip = verts_b[np.abs(verts_b[:, 2] - 0.0650) < 2e-4]
    x_top_lip = float(top_lip[:, 0].max())
    z_top_lip = float(np.median(top_lip[:, 2]))
    assert x_top_lip == pytest.approx(0.1600, abs=1e-4)
    assert z_top_lip == pytest.approx(0.0650, abs=1e-4)
    assert yaml_cfg.extrinsics.mount_pos_body_m[0] == pytest.approx(x_top_lip + 0.12, abs=1e-4)
    assert yaml_cfg.extrinsics.mount_pos_body_m[2] == pytest.approx(z_top_lip + 0.04, abs=1e-4)


def test_d435i_zero_self_occlusion_standing_and_walking() -> None:
    cam_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")
    sim = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat", camera_cfg=cam_cfg)
    try:
        m = sim.model
        ground_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, sim.base_body_name)
        intr = sim.camera.intrinsics
        ext = cam_cfg.extrinsics

        us = np.linspace(0, cam_cfg.width - 1, 24, dtype=int)
        vs = np.linspace(0, cam_cfg.height - 1, 16, dtype=int)
        ug, vg = np.meshgrid(us, vs)
        dirs_opt = np.stack(
            [(ug - intr.cx) / intr.fx, (vg - intr.cy) / intr.fy, np.ones_like(ug, dtype=np.float64)],
            axis=-1,
        ).reshape(-1, 3)
        dirs_opt /= np.linalg.norm(dirs_opt, axis=-1, keepdims=True)
        dirs_body = dirs_opt @ ext.R_body_optical.T
        pos_body = np.asarray(ext.mount_pos_body_m, dtype=np.float64)

        gg_vis = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        gg_col = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        geomid_out = np.zeros(1, dtype=np.int32)

        def assert_no_self_occlusion(telem) -> None:
            sd = sim.sensor_data
            R_wb = sd.xmat[base_id].reshape(3, 3)
            p_wb = sd.xpos[base_id]
            cam_w = p_wb + R_wb @ pos_body
            dirs_w = dirs_body @ R_wb.T
            for dw in dirs_w:
                dv = mujoco.mj_ray(m, sd, cam_w, dw, gg_vis, 1, -1, geomid_out)
                assert dv < 0 or geomid_out[0] == ground_gid, f"视觉网格发生自遮挡 geom={geomid_out[0]}"
                dc = mujoco.mj_ray(m, sd, cam_w, dw, gg_col, 1, -1, geomid_out)
                assert dc < 0 or geomid_out[0] == ground_gid, f"碰撞体发生自遮挡 geom={geomid_out[0]}"
            frame = telem.camera_frame
            assert frame is not None
            pts_body = sim.camera.depth_to_pointcloud(frame, target_frame="body", stride=2)
            assert pts_body.shape[0] > 1000
            z_world = pts_body @ R_wb[2] + p_wb[2]
            assert float(np.max(np.abs(z_world))) < 1e-3

        # 1. 稳态静立检查 (1.0s 后)
        sim.set_command(0.0, 0.0, 0.0)
        for step in range(50):
            telem = sim.step_control(capture_camera_override=(step == 49))
        assert_no_self_occlusion(telem)

        # 2. 行走步态全周期检查 (vx=0.5 m/s，预热 0.6s 后每 5 步抽检覆盖完整 0.6s 步态周期)
        sim.set_command(0.5, 0.0, 0.0)
        for _ in range(30):
            sim.step_control(capture_camera_override=False)
        for step in range(30):
            check_now = (step % 5 == 0)
            telem = sim.step_control(capture_camera_override=check_now)
            if check_now:
                assert_no_self_occlusion(telem)
    finally:
        sim.close()


def test_d435i_near_blind_zone_masking() -> None:
    xml = """
    <mujoco model="d435i_blind_zone_test">
      <statistic center="0 0 0.5" extent="4.0"/>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <body name="cam_base" pos="0 0 0.5">
          <camera name="front_depth_cam" pos="0 0 0" fovy="58"/>
        </body>
        <!-- 左侧近障：光轴深度 z = 0.20 m (< 0.28 m 盲区)，右侧远障：光轴深度 z = 0.60 m (有效区) -->
        <geom name="near_wall" type="box" pos="0.21 0.15 0.5" size="0.01 0.14 0.4" rgba="0.8 0.2 0.2 1"/>
        <geom name="far_wall" type="box" pos="0.61 -0.25 0.5" size="0.01 0.24 0.4" rgba="0.2 0.7 0.3 1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    cfg = CameraConfig(
        extrinsics=CameraExtrinsics(mount_pos_body_m=(0.0, 0.0, 0.0), pitch_down_deg=0.0),
    )
    assert cfg.min_depth_m == pytest.approx(0.28)
    cam = ForwardDepthCamera(model, cfg)
    try:
        mujoco.mj_forward(model, data)
        frame = cam.capture(data, step_index=1)
        h, w = cfg.height, cfg.width
        cy = h // 2
        # 左侧像素落于近障 (0.20 m < 0.28 m)，原始深度应准确测得且被屏蔽为 NaN
        near_roi_raw = frame.depth_raw_m[cy - 10 : cy + 10, int(w * 0.20) : int(w * 0.35)]
        near_roi_valid = frame.valid_mask[cy - 10 : cy + 10, int(w * 0.20) : int(w * 0.35)]
        near_roi_depth = frame.depth_m[cy - 10 : cy + 10, int(w * 0.20) : int(w * 0.35)]
        assert np.allclose(near_roi_raw, 0.20, atol=2e-3)
        assert not np.any(near_roi_valid)
        assert np.all(np.isnan(near_roi_depth))

        # 右侧像素落于远障 (0.60 m >= 0.28 m)，应完全有效
        far_roi_valid = frame.valid_mask[cy - 10 : cy + 10, int(w * 0.65) : int(w * 0.80)]
        far_roi_depth = frame.depth_m[cy - 10 : cy + 10, int(w * 0.65) : int(w * 0.80)]
        assert np.all(far_roi_valid)
        assert np.allclose(far_roi_depth, 0.60, atol=2e-3)

        pts_opt = cam.depth_to_pointcloud(frame, target_frame="optical", stride=2)
        assert pts_opt.shape[0] > 500
        assert float(pts_opt[:, 2].min()) >= 0.28 - 1e-6
        assert np.allclose(pts_opt[:, 2], 0.60, atol=2e-3)
    finally:
        cam.close()


def test_cli_camera_extrinsics_overrides() -> None:
    default_args = parse_args([])
    default_cfg = build_camera_config(default_args)
    assert default_cfg == CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")

    args = parse_args([
        "--cam-width", "848",
        "--cam-height", "480",
        "--cam-fovy", "57.5",
        "--cam-min-depth", "0.30",
        "--cam-mount-x", "0.31",
        "--cam-mount-y", "-0.02",
        "--cam-mount-z", "0.12",
        "--cam-roll", "1.5",
        "--cam-pitch", "25.0",
        "--cam-yaw", "-3.0",
    ])
    cfg = build_camera_config(args)
    assert (cfg.width, cfg.height) == (848, 480)
    assert cfg.fovy_deg == pytest.approx(57.5)
    assert cfg.min_depth_m == pytest.approx(0.30)
    assert cfg.extrinsics.mount_pos_body_m == pytest.approx((0.31, -0.02, 0.12))
    assert cfg.extrinsics.roll_deg == pytest.approx(1.5)
    assert cfg.extrinsics.pitch_down_deg == pytest.approx(25.0)
    assert cfg.extrinsics.yaw_deg == pytest.approx(-3.0)


@pytest.mark.parametrize("near_dist_m", [0.03, 0.01])
def test_d435i_coaxial_very_near_obstacle_no_penetration(near_dist_m: float) -> None:
    """同轴 1cm/3cm 近障挡板后接 1m 远墙时，近裁剪面不得穿透挡板泄露后方点云。"""
    half_thick = 0.002
    near_center_x = near_dist_m + half_thick
    xml = f"""
    <mujoco model="coaxial_near_obstacle_test">
      <statistic center="0 0 0.5" extent="14.0"/>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <body name="cam_base" pos="0 0 0.5">
          <camera name="front_depth_cam" pos="0 0 0" fovy="58"/>
        </body>
        <geom name="near_blocker" type="box" pos="{near_center_x:.6f} 0 0.5" size="{half_thick} 0.5 0.5" rgba="0.8 0.2 0.2 1"/>
        <geom name="back_wall" type="box" pos="1.01 0 0.5" size="0.01 2.0 2.0" rgba="0.2 0.7 0.3 1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    cfg = CameraConfig(
        extrinsics=CameraExtrinsics(mount_pos_body_m=(0.0, 0.0, 0.0), pitch_down_deg=0.0),
    )
    cam = ForwardDepthCamera(model, cfg)
    try:
        mujoco.mj_forward(model, data)
        frame = cam.capture(data, step_index=1)
        assert np.allclose(frame.depth_raw_m, near_dist_m, atol=2e-3)
        assert int(frame.valid_mask.sum()) == 0
        assert np.all(np.isnan(frame.depth_m))
        pts = cam.depth_to_pointcloud(frame, target_frame="optical")
        assert pts.shape == (0, 3)
    finally:
        cam.close()


def test_stairs_3cm_close_surface_returns_zero_points() -> None:
    """复现 stairs 场景镜头距台阶顶面仅 3cm 的俯视工况：不得穿透台阶输出地面假点。"""
    cfg = CameraConfig(
        extrinsics=CameraExtrinsics(mount_pos_body_m=(2.45, 0.0, 0.044), pitch_down_deg=90.0),
    )
    composed = SceneComposer().compose("stairs", robot_xml_path=None, camera_cfg=cfg, spawn_pos=(0.0, 0.0, 0.306))
    data = mujoco.MjData(composed.mj_model)
    cam = ForwardDepthCamera(composed.mj_model, cfg)
    try:
        mujoco.mj_forward(composed.mj_model, data)
        frame = cam.capture(data, step_index=0)
        assert np.allclose(frame.depth_raw_m, 0.030, atol=2e-3)
        assert int(frame.valid_mask.sum()) == 0
        pts = cam.depth_to_pointcloud(frame, target_frame="body", stride=2, with_rgb=True)
        assert pts.shape == (0, 6)
    finally:
        cam.close()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_camera_rejects_nonfinite_params_and_cli_args(bad: float) -> None:
    with pytest.raises(ValueError):
        CameraExtrinsics(mount_pos_body_m=(bad, 0.0, 0.1))
    with pytest.raises(ValueError):
        CameraExtrinsics(mount_pos_body_m=(0.28, bad, 0.1))
    with pytest.raises(ValueError):
        CameraExtrinsics(mount_pos_body_m=(0.28, 0.0, bad))
    with pytest.raises(ValueError):
        CameraExtrinsics(roll_deg=bad)
    with pytest.raises(ValueError):
        CameraExtrinsics(pitch_down_deg=bad)
    with pytest.raises(ValueError):
        CameraExtrinsics(yaw_deg=bad)
    with pytest.raises(ValueError):
        CameraConfig(fovy_deg=bad)
    with pytest.raises(ValueError):
        CameraConfig(min_depth_m=bad)
    with pytest.raises(ValueError):
        CameraConfig(max_depth_m=bad)
    with pytest.raises(ValueError):
        CameraConfig(fps=bad)
    with pytest.raises(ValueError):
        CameraConfig(c_scheme_clip_max_m=bad)

    bad_str = str(bad)
    for flag in (
        "--cam-mount-x", "--cam-mount-y", "--cam-mount-z",
        "--cam-roll", "--cam-pitch", "--cam-yaw",
        "--cam-fovy", "--cam-min-depth",
        "--vx", "--vy", "--wz",
        "--max-vx", "--max-vy", "--max-yaw",
    ):
        with pytest.raises(SystemExit) as exc_info:
            parse_args([flag, bad_str])
        assert exc_info.value.code != 0


def _write_synthetic_supermimic_moe_onnx(out_path: Path) -> Path:
    """构造自完备的 235->12 SuperMimic-MoE v1 测试 ONNX（零外部权重依赖）。"""
    import json
    import onnx
    from onnx import TensorProto, helper

    w = np.zeros((235, 12), dtype=np.float32)
    # 轻微比例反馈：由最新帧 joint_pos_offset (cols 4*47+6 .. 4*47+18) 驱动小幅动作
    for j in range(12):
        w[4 * 47 + 6 + j, j] = -0.15
    b = np.full((12,), 0.05, dtype=np.float32)
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [235, 12], w.flatten().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [12], b.tolist())
    node_mm = helper.make_node("MatMul", ["obs_history", "W"], ["mm_out"])
    node_add = helper.make_node("Add", ["mm_out", "B"], ["actions"])
    graph = helper.make_graph(
        [node_mm, node_add],
        "synthetic_supermimic_moe",
        [helper.make_tensor_value_info("obs_history", TensorProto.FLOAT, ["batch", 235])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", 12])],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    layout = [
        {"name": "base_angular_velocity_body", "width": 3},
        {"name": "projected_gravity_body", "width": 3},
        {"name": "joint_position_offset_with_encoder_bias", "width": 12},
        {"name": "joint_velocity", "width": 12},
        {"name": "previous_unscaled_action", "width": 12},
        {"name": "velocity_command_body_xy_world_yaw", "width": 3},
        {"name": "gait_phase_sin_cos", "width": 2},
    ]
    meta = {
        "format": json.dumps("supermimic_moe_velocity_policy_v1"),
        "algorithm": json.dumps("moe_history_encoder"),
        "iteration": json.dumps(12345),
        "history_length": json.dumps(5),
        "history_order": json.dumps("frame_major_oldest_first"),
        "observation_dim": json.dumps(47),
        "observation_layout": json.dumps(layout),
        "joint_names": json.dumps(list(XZ2_JOINT_NAMES)),
        "default_joint_positions": json.dumps([float(x) for x in XZ2_EXACT_DEFAULT_JOINT_POS]),
        "action_scales": json.dumps([0.25, 0.5, 0.5] * 4),
        "joint_stiffness": json.dumps([32.5, 32.5, 35.5] * 4),
        "joint_damping": json.dumps([1.9, 1.9, 1.8] * 4),
        "joint_armature": json.dumps([0.025392063] * 12),
        "joint_effort_limit": json.dumps([31.7] * 12),
        "joint_velocity_limit_rad_s": json.dumps(15.0),
        "joint_target_lower": json.dumps(
            [-0.523599, -1.570796, -2.722714, -1.047198, -1.570796, -2.722714,
             -1.047198, -1.570796, -2.722714, -0.523599, -1.570796, -2.722714]
        ),
        "joint_target_upper": json.dumps(
            [1.047198, 1.570796, -0.689405, 0.523599, 1.570796, -0.689405,
             0.523599, 2.617994, -0.689405, 1.047198, 2.617994, -0.689405]
        ),
        "gait_phase": json.dumps({"period_seconds": 0.6, "standing_command_threshold": 0.1}),
    }
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(model, str(out_path))
    return out_path


def test_motion_controller_configurable_high_speed_limits() -> None:
    # 默认保持 [-1, 1] 向后兼容
    ctrl_def = MotionController()
    assert ctrl_def.vx_range == (-1.0, 1.0)
    assert ctrl_def.set_command(1.8, -1.5, 2.0) == (1.0, -1.0, 1.0) or (
        ctrl_def.get_command().vx == 1.0 and ctrl_def.get_command().vy == -1.0 and ctrl_def.get_command().wz == 1.0
    )

    # 参数放开高速上限
    ctrl_hi = MotionController(max_vx=2.2, max_vy=1.2, max_yaw=2.0)
    cmd = ctrl_hi.set_command(2.0, -1.1, 1.8)
    assert (cmd.vx, cmd.vy, cmd.wz) == pytest.approx((2.0, -1.1, 1.8))
    cmd_c = ctrl_hi.set_command(3.0, 0.0, 0.0)
    assert cmd_c.vx == pytest.approx(2.2)
    assert ctrl_hi.was_clamped is True

    # 在线调整上限立即重限幅当前指令
    ctrl_hi.set_limits(max_vx=1.5)
    assert ctrl_hi.get_command().vx == pytest.approx(1.5)

    with pytest.raises(ValueError):
        MotionController(max_vx=-1.0)

    args = parse_args(["--policy", str(POLICY_ONNX), "--max-vx", "2.0", "--max-vy", "1.2", "--max-yaw", "2.0"])
    assert args.onnx == POLICY_ONNX
    assert args.max_vx == pytest.approx(2.0)
    assert args.max_vy == pytest.approx(1.2)
    assert args.max_yaw == pytest.approx(2.0)
    with pytest.raises(SystemExit):
        parse_args(["--max-vx", "0"])


def test_policy_auto_routing_upstream_supermimic_moe_and_physics_contract(tmp_path: Path, monkeypatch) -> None:
    # 1. 旧版 HIMLoco V1 路由与物理求解器 100% 零改动
    assert detect_policy_format(POLICY_ONNX) == "himloco_v1"
    pol_old = load_policy(POLICY_ONNX)
    assert isinstance(pol_old, HIMLocoPolicy)
    assert describe_policy(pol_old)["display_type"] == "HIMLoco V1"
    r_old = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat", enable_camera=False)
    try:
        assert r_old.model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
        assert r_old._physics_contract is None
    finally:
        r_old.close()

    # 2. 新版 SuperMimic-MoE 自动路由、直接复用上游 SuperMimicMoEPolicy、并与回退实现逐比特一致
    moe_onnx = _write_synthetic_supermimic_moe_onnx(tmp_path / "synthetic_moe.onnx")
    assert detect_policy_format(moe_onnx) == "supermimic_moe_v1"
    pol_up = load_policy(moe_onnx)
    pol_fb = SuperMimicMoEAdapter(moe_onnx, force_fallback=True)
    assert isinstance(pol_up, SuperMimicMoEAdapter)
    assert pol_up.using_upstream_policy is True
    assert pol_fb.using_upstream_policy is False
    assert describe_policy(pol_up)["display_type"] == "SuperMimic-MoE v1"
    np.testing.assert_array_equal(pol_up.action_offset, pol_up.default_joint_pos)

    for step_idx in range(10):
        cmd = np.array([0.0, 0.0, 0.0] if step_idx < 2 else [1.5, -0.2, 0.3], dtype=np.float32)
        q = XZ2_EXACT_DEFAULT_JOINT_POS + np.float32(0.02 * step_idx)
        dq = np.full(12, 0.1 * step_idx, dtype=np.float32)
        t1, a1, f1 = pol_up.step(np.zeros(3, np.float32), np.array([0, 0, -1], np.float32), cmd, 0.02, q, dq)
        t2, a2, f2 = pol_fb.step(np.zeros(3, np.float32), np.array([0, 0, -1], np.float32), cmd, 0.02, q, dq)
        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(t1, t2)

    # 3. 与上游 SuperMimicXZ2IO 物理契约 (mjSOL_CG + ccd=50 + +-15 rad/s 子步限速) 逐拍完全等价
    monkeypatch.syspath_prepend(str(NAZARITE_TRAIN_DIR))
    from sim2sim.xz2.him.main import JOINT_NAMES
    from sim2sim.xz2.supermimic_moe.main import SuperMimicXZ2IO, build_observation
    from sim2sim.xz2.supermimic_moe.policy import SuperMimicMoEPolicy

    native_io = SuperMimicXZ2IO(ROBOCON_XML, (0.0, 0.0, 0.306), 0.0)
    native_pol = SuperMimicMoEPolicy(moe_onnx, joint_names=JOINT_NAMES)
    native_io.configure_policy(native_pol)

    runner = MuJoCoSim2SimRunner(
        onnx_path=moe_onnx,
        scene="robocon2027",
        controller=MotionController(max_vx=2.0, max_vy=1.2, max_yaw=2.0),
        enable_camera=False,
    )
    try:
        assert runner.model.opt.solver == mujoco.mjtSolver.mjSOL_CG
        assert runner.model.opt.ccd_iterations == 50
        assert runner._physics_contract is not None
        assert runner._physics_contract.joint_velocity_limit_rad_s == pytest.approx(15.0)
        np.testing.assert_array_equal(runner.model.actuator_gainprm, native_io.model.actuator_gainprm)
        np.testing.assert_array_equal(runner.model.actuator_biasprm, native_io.model.actuator_biasprm)
        np.testing.assert_array_equal(runner.model.actuator_forcerange, native_io.model.actuator_forcerange)
        np.testing.assert_array_equal(runner.model.dof_armature, native_io.model.dof_armature)

        for i in range(40):
            c = np.array([1.2, 0.0, 0.1] if i >= 5 else [0.0, 0.0, 0.0], dtype=np.float32)
            runner.controller.set_command(*c)
            frame = build_observation(
                native_io, c, native_pol.last_action,
                episode_step=native_pol.episode_step,
                period=native_pol.period,
                threshold=native_pol.threshold,
            )
            act = native_pol.step(frame)
            native_io.send_target(native_io.action_offset + native_io.action_scale * act)
            native_io.step()

            runner.step_control()
            np.testing.assert_array_equal(runner.data.ctrl, native_io.data.ctrl)
            np.testing.assert_array_equal(runner.data.qpos, native_io.data.qpos)
            np.testing.assert_array_equal(runner.data.qvel, native_io.data.qvel)
            assert float(np.max(np.abs(runner.data.qvel[runner._jnt_dof_idx]))) <= 15.0 + 1e-9
    finally:
        runner.close()
