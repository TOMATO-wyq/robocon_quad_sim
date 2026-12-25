"""
ROBOCON 阶段 1 硬验收自动化测试套件：
1. 18 秒（900 控制拍 / 450 深度帧）闭环同步、时间戳单调、空帧不复用、12 关节顺序与符号检验；
2. 理想平地与垂直墙反投影几何精度（P95 / Max <= 5 mm，平地落地约 z ≈ -0.303 m）；
3. 3 cm / 6 cm / 27 cm 近障盲区（后接 1 m 墙）0 假点泄漏，30 cm 靶有效且测距准确；
4. 真值隔离红线（移除/打乱离线真值日志时白名单流与命令序列逐字节不变 + 静态 AST 隔离守卫）；
5. C++17 核心 vs 纯 NumPy 参考实现逐点数值等价 (< 1e-5 m)、ROI/自体掩码/1cm 体素滤波及性能优势检验；
6. 非有限值 (NaN/Inf) 与非法输入拒绝校验。
"""
from __future__ import annotations

import ast
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from quad_nav import (
    CANONICAL_JOINT_NAMES,
    CppSensorStreamValidator,
    DepthFrame,
    ImuSample,
    JointSample,
    PointCloudConfig,
    VelocityCmd,
    compute_gravity_alignment_rotation,
    project_depth_cpp,
    project_depth_numpy_ref,
    strip_yaw_from_quat_wxyz,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.core_bindings import (
    EXPECTED_ABI_VERSION,
    _QncPointCloudConfig,
    _QncProjectionStats,
    get_core_lib,
    verify_core_abi,
)
from quad_nav.eval import TruthLogger
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig, CameraExtrinsics, ForwardDepthCamera

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ONNX = REPO_ROOT / "inputs" / "policy.onnx"


def _euler_zyx_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ],
        dtype=np.float64,
    )


def _quat_wxyz_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def test_stage1_18s_closed_loop_sync_and_joints() -> None:
    """18 秒（900 控制拍 / 450 深度帧）闭环一致性、空帧不复用与 12 关节顺序/符号验收。"""
    cam_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")
    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_ONNX,
        scene="flat",
        camera_cfg=cam_cfg,
        enable_gt_evaluation=False,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    try:
        schedule = [
            (0, VelocityCmd(0.0, 0.0, 0.0)),
            (150, VelocityCmd(0.35, 0.0, 0.0)),
            (400, VelocityCmd(0.20, 0.15, 0.25)),
            (650, VelocityCmd(0.30, -0.10, -0.20)),
            (800, VelocityCmd(0.0, 0.0, 0.0)),
        ]

        prev_t = -1.0
        prev_depth_t = -1.0
        prev_depth_obj_id = -1
        depth_frames = 0
        q_samples = []

        for step in range(900):
            cmd = schedule[0][1]
            for start_step, scmd in schedule:
                if step >= start_step:
                    cmd = scmd
            pkt = adapter.step(cmd)

            # 时间戳严格单调且 IMU / 关节同拍
            assert pkt.sim_time_s > prev_t
            assert pkt.control_step == step + 1
            assert pkt.physics_step == (step + 1) * 4
            assert pkt.imu.sim_time_s == pkt.sim_time_s
            assert pkt.joints.sim_time_s == pkt.sim_time_s
            assert pkt.imu.step_index == pkt.physics_step
            assert pkt.joints.step_index == pkt.physics_step
            prev_t = pkt.sim_time_s

            # 只读保护与偏航剥离检验（ZYX 欧拉 yaw 严格为 0）
            assert not pkt.imu.quat_wxyz.flags.writeable
            assert not pkt.joints.q.flags.writeable
            assert not pkt.joints.dq.flags.writeable
            assert abs(_quat_wxyz_to_yaw(pkt.imu.quat_wxyz)) < 1e-12

            # 12 关节规范顺序与有限性检验
            assert pkt.joints.joint_names == CANONICAL_JOINT_NAMES
            assert pkt.joints.q.shape == (12,)
            assert pkt.joints.dq.shape == (12,)
            assert np.all(np.isfinite(pkt.joints.q))
            assert np.all(np.isfinite(pkt.joints.dq))
            q_samples.append(pkt.joints.q.copy())

            # 50 Hz 控制 / 25 Hz 深度：偶数控制拍出帧、奇数拍严格 None（绝不复用旧帧）
            expect_depth = ((step + 1) % 2 == 0)
            if expect_depth:
                assert pkt.depth_frame is not None
                df = pkt.depth_frame
                assert df.sim_time_s == pkt.sim_time_s
                assert df.step_index == pkt.physics_step
                assert df.sim_time_s > prev_depth_t
                assert id(df) != prev_depth_obj_id
                assert df.depth_m.shape == (240, 424)
                assert df.valid_mask.shape == (240, 424)
                assert not df.depth_m.flags.writeable
                assert not df.valid_mask.flags.writeable
                # 无效像素必须为 NaN，绝不可被填成远距空地
                if np.any(~df.valid_mask):
                    assert np.all(np.isnan(df.depth_m[~df.valid_mask]))
                prev_depth_t = df.sim_time_s
                prev_depth_obj_id = id(df)
                depth_frames += 1
            else:
                assert pkt.depth_frame is None

        assert depth_frames == 450
        assert abs(prev_t - 18.0) < 1e-9

        # 核对 XZ2 12 关节物理符号：4 条腿 thigh 均为正 (~+0.98 rad)，shank 均为负 (~-1.84 rad)
        q_arr = np.stack(q_samples, axis=0)
        q_mean = q_arr.mean(axis=0)
        for leg_idx in range(4):
            hip_q = q_mean[leg_idx * 3 + 0]
            thigh_q = q_mean[leg_idx * 3 + 1]
            shank_q = q_mean[leg_idx * 3 + 2]
            assert abs(hip_q) < 0.35
            assert 0.5 < thigh_q < 1.5, f"leg {leg_idx} thigh sign/range unexpected: {thigh_q}"
            assert -2.4 < shank_q < -1.1, f"leg {leg_idx} shank sign/range unexpected: {shank_q}"
    finally:
        adapter.close()
        runner.close()


def test_stage1_flat_ground_and_vertical_wall_geometry_accuracy() -> None:
    """平地与垂直墙反投影几何精度 <= 5 mm，且平地落地于 base_link 下方约 -0.303 m。"""
    cam_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")

    # 1. 真实四足静立 + 行走平地精度验收
    runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="flat", camera_cfg=cam_cfg)
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    truth_logger = TruthLogger(purpose="evaluation_only")
    try:
        flat_errors_mm = []
        standing_z_medians = []
        for step in range(100):
            cmd = VelocityCmd(0.0, 0.0, 0.0) if step < 50 else VelocityCmd(0.4, 0.0, 0.25)
            pkt = adapter.step(cmd)
            truth = truth_logger.record_from_runner(runner)
            if pkt.depth_frame is not None and step >= 30:
                res = project_depth_cpp(pkt.depth_frame, pkt.imu.quat_wxyz, compute_base_link=True, compute_base_gravity=True)
                pts_bg = res.points_base_gravity
                assert pts_bg is not None and pts_bg.shape[0] > 10000
                if step < 50:
                    standing_z_medians.append(float(np.median(pts_bg[:, 2])))
                # 理论平地高程 z_bg = -pos_world_z
                err_mm = np.abs(pts_bg[:, 2] + truth.pos_world_m[2]) * 1000.0
                flat_errors_mm.append(err_mm)

        all_flat_err = np.concatenate(flat_errors_mm)
        flat_p95_mm = float(np.percentile(all_flat_err, 95))
        flat_max_mm = float(np.max(all_flat_err))
        mean_standing_z = float(np.mean(standing_z_medians))
        assert -0.320 <= mean_standing_z <= -0.285, f"静立平地高度异常: {mean_standing_z:.4f} m"
        assert flat_p95_mm <= 5.0, f"平地 P95 误差超标: {flat_p95_mm:.3f} mm"
        assert flat_max_mm <= 5.0, f"平地 Max 误差超标: {flat_max_mm:.3f} mm"
    finally:
        adapter.close()
        runner.close()

    # 2. 垂直墙（含非零机身 roll/pitch/yaw 倾角）几何精度验收
    wall_x_world = 1.40
    wall_half_thick = 0.01
    robot_roll = math.radians(6.0)
    robot_pitch = math.radians(-7.5)
    robot_yaw = math.radians(33.0)
    q_wb = _euler_zyx_to_quat_wxyz(robot_roll, robot_pitch, robot_yaw)
    # 旋转后垂直墙垂直于机器人朝向 yaw，距机身中心 1.40 m
    wx = math.cos(robot_yaw) * (wall_x_world + wall_half_thick)
    wy = math.sin(robot_yaw) * (wall_x_world + wall_half_thick)
    wall_quat = _euler_zyx_to_quat_wxyz(0.0, 0.0, robot_yaw)

    xml = f"""
    <mujoco model="vertical_wall_accuracy_test">
      <statistic center="0 0 0.5" extent="6.0"/>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <body name="base_link" pos="0 0 0.303" quat="{q_wb[0]:.8f} {q_wb[1]:.8f} {q_wb[2]:.8f} {q_wb[3]:.8f}">
          <camera name="front_depth_cam" pos="0.28 0 0.105" fovy="58"/>
        </body>
        <geom name="vertical_wall" type="box"
              pos="{wx:.6f} {wy:.6f} 0.5"
              quat="{wall_quat[0]:.8f} {wall_quat[1]:.8f} {wall_quat[2]:.8f} {wall_quat[3]:.8f}"
              size="{wall_half_thick} 2.5 2.0" rgba="0.6 0.6 0.8 1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    cam = ForwardDepthCamera(model, cam_cfg)
    try:
        mujoco.mj_forward(model, data)
        raw_frame = cam.capture(data, step_index=1)
        df = DepthFrame(
            sim_time_s=0.02,
            step_index=1,
            width=raw_frame.intrinsics.width,
            height=raw_frame.intrinsics.height,
            depth_m=raw_frame.depth_m,
            valid_mask=raw_frame.valid_mask,
            K=raw_frame.intrinsics.K,
            T_BC=raw_frame.T_body_optical,
            min_depth_m=cam_cfg.min_depth_m,
            max_depth_m=cam_cfg.max_depth_m,
        )
        q_tilt = strip_yaw_from_quat_wxyz(q_wb)
        res = project_depth_cpp(df, q_tilt, compute_base_link=True, compute_base_gravity=True)
        pts_bg = res.points_base_gravity
        assert pts_bg is not None and pts_bg.shape[0] > 20000
        # 严格校验倾斜机身下垂直墙在 base_gravity 中的 X 坐标精度（不得产生伪偏航，误差 <= 5 mm，实测 < 0.1 mm）
        wall_err_mm = np.abs(pts_bg[:, 0] - wall_x_world) * 1000.0
        assert float(np.percentile(wall_err_mm, 95)) <= 5.0
        assert float(np.max(wall_err_mm)) <= 5.0
        assert float(np.max(wall_err_mm)) < 0.5
    finally:
        cam.close()


@pytest.mark.parametrize("near_dist_m", [0.03, 0.06, 0.27])
def test_stage1_near_blind_zone_zero_leak_cpp(near_dist_m: float) -> None:
    """3 cm / 6 cm / 27 cm 近障（后接 1 m 墙）经 C++17 核心反投影必须 0 假点泄漏。"""
    half_thick = 0.002
    near_center_x = near_dist_m + half_thick
    xml = f"""
    <mujoco model="stage1_blind_zone_{int(near_dist_m * 100)}cm">
      <statistic center="0 0 0.5" extent="14.0"/>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <body name="base_link" pos="0 0 0.5">
          <camera name="front_depth_cam" pos="0 0 0" fovy="58"/>
        </body>
        <geom name="near_blocker" type="box" pos="{near_center_x:.6f} 0 0.5" size="{half_thick} 0.6 0.6"/>
        <geom name="back_wall" type="box" pos="1.01 0 0.5" size="0.01 2.0 2.0"/>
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
        raw_frame = cam.capture(data, step_index=1)
        df = DepthFrame(
            sim_time_s=0.02,
            step_index=1,
            width=raw_frame.intrinsics.width,
            height=raw_frame.intrinsics.height,
            depth_m=raw_frame.depth_m,
            valid_mask=raw_frame.valid_mask,
            K=raw_frame.intrinsics.K,
            T_BC=raw_frame.T_body_optical,
            min_depth_m=cfg.min_depth_m,
            max_depth_m=cfg.max_depth_m,
        )
        res = project_depth_cpp(df, np.array([1.0, 0.0, 0.0, 0.0]), compute_base_link=True, compute_base_gravity=True)
        assert res.valid_pixel_count == 0
        assert res.points_base_link is not None and res.points_base_link.shape == (0, 3)
        assert res.points_base_gravity is not None and res.points_base_gravity.shape == (0, 3)
    finally:
        cam.close()


def test_stage1_30cm_target_valid_and_accurate_cpp() -> None:
    """30 cm 目标板（高于 0.28 m 盲区阈值）必须有效输出且测距准确。"""
    target_dist = 0.30
    half_thick = 0.005
    xml = f"""
    <mujoco model="stage1_30cm_target">
      <statistic center="0 0 0.5" extent="14.0"/>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <body name="base_link" pos="0 0 0.5">
          <camera name="front_depth_cam" pos="0 0 0" fovy="58"/>
        </body>
        <geom name="target_30cm" type="box" pos="{target_dist + half_thick:.6f} 0 0.5" size="{half_thick} 0.6 0.6"/>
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
        raw_frame = cam.capture(data, step_index=1)
        df = DepthFrame(
            sim_time_s=0.02,
            step_index=1,
            width=raw_frame.intrinsics.width,
            height=raw_frame.intrinsics.height,
            depth_m=raw_frame.depth_m,
            valid_mask=raw_frame.valid_mask,
            K=raw_frame.intrinsics.K,
            T_BC=raw_frame.T_body_optical,
            min_depth_m=cfg.min_depth_m,
            max_depth_m=cfg.max_depth_m,
        )
        res = project_depth_cpp(df, np.array([1.0, 0.0, 0.0, 0.0]), compute_base_link=True, compute_base_gravity=True)
        pts_bg = res.points_base_gravity
        assert pts_bg is not None and pts_bg.shape[0] > 50000
        err_mm = np.abs(pts_bg[:, 0] - target_dist) * 1000.0
        assert float(np.percentile(err_mm, 95)) <= 2.0
        assert float(np.max(err_mm)) <= 5.0
    finally:
        cam.close()


def _closed_loop_whitelist_policy(prev_pkt, step_idx: int) -> VelocityCmd:
    """仅消费白名单传感包 (IMU / 12 关节 / 深度图) 的确定性闭环测试控制器。"""
    if prev_pkt is None or step_idx < 10:
        return VelocityCmd(0.0, 0.0, 0.0)
    wz_gyro = float(prev_pkt.imu.ang_vel_body_rad_s[2])
    thigh_avg = float(np.mean(prev_pkt.joints.q[1::3]))
    vx_base = 0.32 if step_idx < 60 else 0.18
    if prev_pkt.depth_frame is not None and np.any(prev_pkt.depth_frame.valid_mask):
        med_d = float(np.nanmedian(prev_pkt.depth_frame.depth_m))
        if med_d < 1.2:
            vx_base *= 0.6
    vy = max(-0.25, min(0.25, 0.08 * math.sin(0.12 * step_idx + thigh_avg)))
    wz = max(-0.45, min(0.45, 0.20 * math.cos(0.09 * step_idx) - 0.15 * wz_gyro))
    return VelocityCmd(vx_base, vy, wz)


def test_stage1_truth_isolation_bit_exact_and_ast_guard() -> None:
    """真值隔离红线：两轮独立传感器闭环（开启并打乱 TruthLogger vs 关闭真值）白名单流与命令流逐字节一致 + AST 静检。"""
    cam_cfg = CameraConfig(width=160, height=120, fps=25.0)
    n_steps = 100

    # Rollout A: 独立闭环运行，外部 TruthLogger 采集并在中途多次随机打乱
    runner_a = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_gt_evaluation=True)
    adapter_a = SimSensorAdapter(runner_a, include_rgb_for_vis=False)
    truth_a = TruthLogger(purpose="evaluation_only")
    digests_a, cmd_bytes_a = [], []
    try:
        prev_pkt = None
        for i in range(n_steps):
            cmd_a = _closed_loop_whitelist_policy(prev_pkt, i)
            cmd_bytes_a.append(cmd_a.to_bytes())
            prev_pkt = adapter_a.step(cmd_a)
            digests_a.append(prev_pkt.digest_bytes())
            truth_a.record_from_runner(runner_a)
            if i % 15 == 0 and len(truth_a.records) > 2:
                truth_a.shuffle_records_inplace(seed=i + 42)
    finally:
        adapter_a.close()
        runner_a.close()

    # Rollout B: 完全独立重跑，关闭 gt_eval 且不使用 TruthLogger
    runner_b = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_gt_evaluation=False)
    adapter_b = SimSensorAdapter(runner_b, include_rgb_for_vis=False)
    digests_b, cmd_bytes_b = [], []
    try:
        prev_pkt = None
        for i in range(n_steps):
            cmd_b = _closed_loop_whitelist_policy(prev_pkt, i)
            cmd_bytes_b.append(cmd_b.to_bytes())
            prev_pkt = adapter_b.step(cmd_b)
            digests_b.append(prev_pkt.digest_bytes())
    finally:
        adapter_b.close()
        runner_b.close()

    assert len(set(cmd_bytes_a)) > 20, "闭环反馈命令应随传感状态动态变化"
    assert digests_a == digests_b, "真值日志开启/打乱影响了白名单传感流逐字节一致性！"
    assert cmd_bytes_a == cmd_bytes_b, "真值日志开启/打乱影响了闭环命令流逐字节一致性！"
    assert len(truth_a.records) == n_steps

    # 静态 AST 隔离守卫：quad_nav/（除 quad_nav/eval/ 外）不得引用真值、仿真内部状态或实机硬件驱动
    forbidden_modules = {"serial", "pyserial", "can", "unitree_sdk2py", "lcm", "cybergear", "mujoco"}
    forbidden_attrs = {
        "gt_eval", "gt_evaluator", "GroundTruthEvaluator",
        "depth_raw_m", "qpos", "qvel", "xpos", "xmat", "cfrc_ext", "contact", "sensor_data",
    }
    nav_root = REPO_ROOT / "quad_nav"
    for py_file in nav_root.rglob("*.py"):
        if "eval" in py_file.relative_to(nav_root).parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules, f"{py_file} 导入禁止模块 {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_modules, f"{py_file} 导入禁止模块 {node.module}"
                assert "eval" not in node.module.split("."), f"{py_file} 禁止导入离线评估模块 {node.module}"
                for alias in node.names:
                    assert alias.name not in forbidden_attrs, f"{py_file} 导入禁止符号 {alias.name}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"{py_file} 访问禁止属性 .{node.attr}"


def test_stage1_cpp_vs_numpy_equivalence_and_speed() -> None:
    """校验 C++17 核心与纯 NumPy 参考实现逐点误差 < 1e-5 m，并验证滤波器与 C++ 速度优势。"""
    cam_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")
    runner = MuJoCoSim2SimRunner(onnx_path=POLICY_ONNX, scene="robocon2027", camera_cfg=cam_cfg, enable_gt_evaluation=False)
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=False)
    try:
        frames = []
        for i in range(40):
            pkt = adapter.step(VelocityCmd(0.3, 0.0, 0.15))
            if pkt.depth_frame is not None:
                frames.append((pkt.depth_frame, pkt.imu.quat_wxyz))
        assert len(frames) == 20

        cfg_raw = PointCloudConfig(
            min_depth_m=0.28,
            max_depth_m=3.50,
            enable_roi_crop=True,
            roi_min=(-0.5, -2.5, -1.0),
            roi_max=(3.5, 2.5, 1.5),
            enable_self_mask=True,
            enable_voxel_downsample=False,
        )
        cfg_vox = PointCloudConfig(
            min_depth_m=0.28,
            max_depth_m=3.50,
            enable_roi_crop=True,
            roi_min=(-0.5, -2.5, -1.0),
            roi_max=(3.5, 2.5, 1.5),
            enable_self_mask=True,
            enable_voxel_downsample=True,
            voxel_size_m=0.01,
        )

        # 全部 20 帧逐点数值等价检验（同时校验 ROI 模式与 1 cm 体素模式点数 100% 一致）
        for df, q in frames:
            r_cpp = project_depth_cpp(df, q, cfg_raw, compute_base_link=True, compute_base_gravity=True)
            r_np = project_depth_numpy_ref(df, q, cfg_raw, compute_base_link=True, compute_base_gravity=True)
            assert r_cpp.points_base_link is not None and r_np.points_base_link is not None
            assert r_cpp.points_base_gravity is not None and r_np.points_base_gravity is not None
            assert r_cpp.points_base_link.shape == r_np.points_base_link.shape
            assert r_cpp.points_base_gravity.shape == r_np.points_base_gravity.shape
            assert float(np.max(np.abs(r_cpp.points_base_link - r_np.points_base_link))) < 1e-5
            assert float(np.max(np.abs(r_cpp.points_base_gravity - r_np.points_base_gravity))) < 1e-5

            # 含 1cm 体素下采样逐点数值等价检验
            v_cpp = project_depth_cpp(df, q, cfg_vox, compute_base_link=False, compute_base_gravity=True)
            v_np = project_depth_numpy_ref(df, q, cfg_vox, compute_base_link=False, compute_base_gravity=True)
            assert v_cpp.points_base_gravity is not None and v_np.points_base_gravity is not None
            assert v_cpp.points_base_gravity.shape == v_np.points_base_gravity.shape
            assert v_cpp.points_base_gravity.shape[0] < r_cpp.points_base_gravity.shape[0]
            assert float(np.max(np.abs(v_cpp.points_base_gravity - v_np.points_base_gravity))) < 1e-5

        # 轻量性能基准（20 帧热身后测耗时）
        _ = project_depth_cpp(frames[0][0], frames[0][1], cfg_raw, compute_base_link=False, compute_base_gravity=True)
        t0 = time.perf_counter()
        for df, q in frames:
            project_depth_cpp(df, q, cfg_raw, compute_base_link=False, compute_base_gravity=True)
        cpp_ms = (time.perf_counter() - t0) * 1000.0 / len(frames)

        t1 = time.perf_counter()
        for df, q in frames:
            project_depth_numpy_ref(df, q, cfg_raw, compute_base_link=False, compute_base_gravity=True)
        np_ms = (time.perf_counter() - t1) * 1000.0 / len(frames)

        assert cpp_ms < 2.5, f"C++ 单帧耗时过高: {cpp_ms:.3f} ms"
        assert cpp_ms < np_ms, f"C++ ({cpp_ms:.3f} ms) 应显著快于 NumPy ({np_ms:.3f} ms)"
    finally:
        adapter.close()
        runner.close()


def test_stage1_rejects_nonfinite_and_invalid_stream() -> None:
    """校验 C++ 核心与适配器严格拒绝 NaN/Inf、非单调时间戳、极小体素及奇异点一致性。"""
    with pytest.raises(ValueError):
        VelocityCmd(float("nan"), 0.0, 0.0)
    with pytest.raises(ValueError):
        strip_yaw_from_quat_wxyz(np.array([0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        compute_gravity_alignment_rotation(np.array([float("nan"), 0.0, 0.0, 1.0]))

    # 1. 组合 roll/pitch (6 deg, -7.5 deg) 跨不同世界 yaw 校验：零世界 yaw 泄露 + ZYX 欧拉 yaw == 0 + R_align * g_body == [0,0,-1]
    r6, pm75 = math.radians(6.0), math.radians(-7.5)
    q_ref = strip_yaw_from_quat_wxyz(_euler_zyx_to_quat_wxyz(r6, pm75, 0.0))
    for yw in (-2.1, -0.4, 0.576, 1.95):
        q_in = _euler_zyx_to_quat_wxyz(r6, pm75, yw)
        q_cur = strip_yaw_from_quat_wxyz(q_in)
        assert float(np.max(np.abs(q_cur - q_ref))) < 1e-14
        assert abs(_quat_wxyz_to_yaw(q_cur)) < 1e-14
        R_align, r_out, p_out = compute_gravity_alignment_rotation(q_in)
        assert abs(r_out - r6) < 1e-14 and abs(p_out - pm75) < 1e-14
        R_wb = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_wb, q_in)
        g_body = R_wb.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        assert float(np.max(np.abs(R_align @ g_body - np.array([0.0, 0.0, -1.0])))) < 1e-14

    # 2. pitch = +/-90 deg 奇异点等同重力姿态唯一性检验 (< 1e-14)
    s2 = math.sqrt(0.5)
    qt_a = strip_yaw_from_quat_wxyz(np.array([s2, 0.0, s2, 0.0]))
    qt_b = strip_yaw_from_quat_wxyz(np.array([0.5, 0.5, 0.5, -0.5]))
    assert float(np.max(np.abs(qt_a - qt_b))) < 1e-14
    qtm_a = strip_yaw_from_quat_wxyz(np.array([s2, 0.0, -s2, 0.0]))
    qtm_b = strip_yaw_from_quat_wxyz(np.array([0.5, -0.5, -0.5, -0.5]))
    assert float(np.max(np.abs(qtm_a - qtm_b))) < 1e-14

    # 3. C ABI 版本与结构体字节大小校验
    import ctypes
    from types import SimpleNamespace

    real_lib = get_core_lib()
    verify_core_abi(real_lib)

    def _fn(val):
        f = lambda: val
        return f

    # 缺失符号 -> RuntimeError
    with pytest.raises(RuntimeError, match="缺少 ABI 校验符号"):
        verify_core_abi(SimpleNamespace())

    # 版本不匹配 -> RuntimeError
    fake_bad_ver = SimpleNamespace(
        quad_nav_abi_version=_fn(EXPECTED_ABI_VERSION + 99),
        quad_nav_projection_config_size=_fn(ctypes.sizeof(_QncPointCloudConfig)),
        quad_nav_projection_stats_size=_fn(ctypes.sizeof(_QncProjectionStats)),
    )
    with pytest.raises(RuntimeError, match="版本不匹配"):
        verify_core_abi(fake_bad_ver)

    # 结构体尺寸不匹配 (如旧 76 字节 vs 新尺寸) -> RuntimeError
    fake_bad_sz = SimpleNamespace(
        quad_nav_abi_version=_fn(EXPECTED_ABI_VERSION),
        quad_nav_projection_config_size=_fn(76),
        quad_nav_projection_stats_size=_fn(ctypes.sizeof(_QncProjectionStats)),
    )
    with pytest.raises(RuntimeError, match="字节大小不匹配"):
        verify_core_abi(fake_bad_sz)

    # 极小体素尺寸 (< 1e-4 m) 必须报错且零崩溃
    dummy_df = DepthFrame(
        sim_time_s=0.02,
        step_index=1,
        width=2,
        height=2,
        depth_m=np.full((2, 2), 1.0, dtype=np.float32),
        valid_mask=np.ones((2, 2), dtype=np.bool_),
        K=np.array([[100.0, 0.0, 0.5], [0.0, 100.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64),
        T_BC=np.eye(4, dtype=np.float64),
        min_depth_m=0.28,
        max_depth_m=3.50,
    )
    with pytest.raises(ValueError):
        project_depth_cpp(
            dummy_df,
            np.array([1.0, 0.0, 0.0, 0.0]),
            PointCloudConfig(enable_voxel_downsample=True, voxel_size_m=1e-20),
        )

    val = CppSensorStreamValidator()
    try:
        imu = ImuSample(
            sim_time_s=0.02,
            step_index=4,
            ang_vel_body_rad_s=np.zeros(3),
            lin_acc_body_m_s2=np.array([0.0, 0.0, 9.81]),
            quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            projected_gravity_body=np.array([0.0, 0.0, -1.0]),
        )
        joints = JointSample(
            sim_time_s=0.02,
            step_index=4,
            joint_names=CANONICAL_JOINT_NAMES,
            q=np.zeros(12),
            dq=np.zeros(12),
        )
        val.validate_step(packet_time_s=0.02, control_step=1, imu=imu, joints=joints, depth_frame=None)

        # 非单调时间戳必须拒绝
        with pytest.raises(ValueError):
            val.validate_step(packet_time_s=0.02, control_step=2, imu=imu, joints=joints, depth_frame=None)

        # NaN 关节必须拒绝
        bad_q = np.zeros(12)
        bad_q[3] = float("nan")
        bad_joints = JointSample(
            sim_time_s=0.04,
            step_index=8,
            joint_names=CANONICAL_JOINT_NAMES,
            q=bad_q,
            dq=np.zeros(12),
        )
        imu2 = ImuSample(
            sim_time_s=0.04,
            step_index=8,
            ang_vel_body_rad_s=np.zeros(3),
            lin_acc_body_m_s2=np.array([0.0, 0.0, 9.81]),
            quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            projected_gravity_body=np.array([0.0, 0.0, -1.0]),
        )
        with pytest.raises(ValueError):
            val.validate_step(packet_time_s=0.04, control_step=2, imu=imu2, joints=bad_joints, depth_frame=None)
    finally:
        val.close()
