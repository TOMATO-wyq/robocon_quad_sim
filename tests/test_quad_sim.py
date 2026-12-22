"""
quad_sim 单元测试与模块契约验证套件。
覆盖：
1. ONNX 策略元数据提取、6×47 帧主序移位缓存、单步观测切片与动作缩放契约
2. 运动控制 API set_command(vx, vy, wz) 与键盘 W/S/A/D/Q/E/Space/R 状态转换
3. 独立前向深度相机米制深度精度、内参/外参、在线重配置、3D 点云反投影几何一致性、GT 显式隔离
4. 场地管理器加载 flat、只读加载 inputs/Robocon2027.xml（校验原文件零改动）及 5 类预留地形扩展位
5. 安全红线检查（核心包零实机串口/CAN/电机驱动依赖）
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

from quad_sim.control import KeyboardTeleop, MotionController
from quad_sim.policy import FrameMajorHistoryBuffer, GaitPhaseClock, HIMLocoPolicy, OnnxPolicyMetadata
from quad_sim.scene_manager import SceneComposer, list_available_scenes, list_terrain_extensions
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

    buf = FrameMajorHistoryBuffer(history_size=6, frame_size=47)
    f1 = np.full(47, 1.0, dtype=np.float32)
    f2 = np.full(47, 2.0, dtype=np.float32)
    buf.push(f1)
    buf.push(f2)
    batch = buf.get_batch()
    assert batch.shape == (1, 282)
    # 最新帧必须在 [0:47]，上一帧在 [47:94]，更早帧为 0
    assert np.allclose(batch[0, 0:47], 2.0)
    assert np.allclose(batch[0, 47:94], 1.0)
    assert np.allclose(batch[0, 94:], 0.0)


def test_himloco_policy_step_both_models() -> None:
    for onnx_file in (POLICY_ONNX, XZ2_ONNX):
        pol = HIMLocoPolicy(onnx_file, phase_clock=GaitPhaseClock(period_s=0.8))
        target_q, clipped_act, obs_47 = pol.step(
            base_ang_vel_body=np.zeros(3),
            projected_gravity_body=np.array([0.0, 0.0, -1.0]),
            command_twist=np.array([0.5, 0.0, 0.0]),
            sim_time_s=0.02,
            joint_pos_policy_order=pol.meta.default_joint_pos.copy(),
            joint_vel_policy_order=np.zeros(12),
        )
        assert target_q.shape == (12,)
        assert clipped_act.shape == (12,)
        assert obs_47.shape == (47,)
        assert np.isfinite(target_q).all()
        assert np.all(np.abs(clipped_act) <= 10.0 + 1e-6)
        assert np.allclose(target_q, pol.meta.default_joint_pos + 0.25 * clipped_act)

        # 下一步构建观测时，[35:47] 必须严格等于上一步裁剪后的原始策略动作
        _, _, next_obs_47 = pol.step(
            base_ang_vel_body=np.zeros(3),
            projected_gravity_body=np.array([0.0, 0.0, -1.0]),
            command_twist=np.array([0.5, 0.0, 0.0]),
            sim_time_s=0.04,
            joint_pos_policy_order=target_q,
            joint_vel_policy_order=np.zeros(12),
        )
        assert np.allclose(next_obs_47[35:47], clipped_act.astype(np.float32), atol=1e-5)


def test_motion_controller_and_keyboard_teleop() -> None:
    ctrl = MotionController(vx_range=(-0.8, 1.2), vy_range=(-0.6, 0.6), wz_range=(-1.2, 1.2), deadband=0.02)
    # 死区过滤
    cmd = ctrl.set_command(0.01, -0.015, 0.0)
    assert (cmd.vx, cmd.vy, cmd.wz) == (0.0, 0.0, 0.0)

    # 超界裁剪
    cmd = ctrl.set_command(2.5, -1.5, 3.0)
    assert (cmd.vx, cmd.vy, cmd.wz) == (1.2, -0.6, 1.2)
    assert ctrl.was_clamped is True

    # 非法 NaN 拒绝
    with pytest.raises(ValueError):
        ctrl.set_command(float("nan"), 0.0, 0.0)

    # 键盘 W/S/A/D/Q/E/Space/R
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
    # 在平坦地面 z=0 上方 z=0.50m 挂载俯仰角 30° 的相机，验证反投影到机体系地面点的高度精确等于 -0.50m
    composer = SceneComposer()
    cam_cfg = CameraConfig(
        width=160,
        height=120,
        fovy_deg=58.0,
        min_depth_m=0.10,
        max_depth_m=4.0,
        extrinsics=CameraExtrinsics(mount_pos_body_m=(0.20, 0.0, 0.15), pitch_down_deg=30.0),
    )
    # 虚拟基座位于世界 z = 0.35m -> 相机镜头位于世界 z = 0.35 + 0.15 = 0.50m，地面在世界 z = 0.0 -> 机体系地面 z_body = -0.35m
    composed = composer.compose("flat", robot_xml_path=None, camera_cfg=cam_cfg, spawn_pos=(0.0, 0.0, 0.35))
    data = mujoco.MjData(composed.mj_model)
    mujoco.mj_forward(composed.mj_model, data)

    cam = ForwardDepthCamera(composed.mj_model, cam_cfg)
    frame = cam.capture(data, step_index=1)
    assert frame.rgb.shape == (120, 160, 3)
    assert frame.depth_m.shape == (120, 160)
    assert frame.depth_64x64_c_scheme is not None and frame.depth_64x64_c_scheme.shape == (64, 64)

    pts_body = cam.depth_to_pointcloud(frame, target_frame="body", stride=2)
    assert pts_body.shape[0] > 500
    # 所有地面点在机体系下的 z 坐标必须恒等于 -0.35 m（容差 < 3 mm）
    z_err = np.max(np.abs(pts_body[:, 2] - (-0.35)))
    assert z_err < 3e-3, f"机体系地面点云高度误差过大: max_err={z_err:.5f}m"

    # 测试在线重配置（切换 C 方案 64x64 分辨率、安装高度与俯仰角）
    cam.reconfigure(width=64, height=64, fovy_deg=65.0, mount_height_m=0.25, pitch_down_deg=35.0)
    mujoco.mj_forward(composed.mj_model, data)
    frame2 = cam.capture(data, step_index=2)
    assert frame2.rgb.shape == (64, 64, 3)
    assert np.isclose(frame2.extrinsics.mount_height_m, 0.25)
    pts_body2 = cam.depth_to_pointcloud(frame2, target_frame="body")
    assert np.max(np.abs(pts_body2[:, 2] - (-0.35))) < 3e-3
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
                root_mod = node.module.split(".")[0]
                assert root_mod not in forbidden, f"{py_file.name} 导入了禁止的实机硬件模块: {root_mod}"
