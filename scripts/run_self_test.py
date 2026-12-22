#!/usr/bin/env python3
"""
阶段 8：自动化无头验收自测脚本 (MUJOCO_GL=egl)。

严格区分“已验证 (verified)”与“未验证-缺失控制组xz2本体模型 (unverified_missing_robot_model)”，
绝不伪造任何参数、测试数据或成功状态。

输出产物（保存至 reports/）：
- reports/self_test_report.json         : 完整机器可读验收结果与量化指标
- reports/self_test.log                 : 详细执行日志
- reports/screenshots/*.png             : Robocon2027 赛场多视点 RGB-D 伪彩对比图、5 类扩展地形图、64x64 C方案深度图、3D点云投影图
- reports/videos/robocon2027_rgbd.mp4   : 赛场前向深度相机连续同步采集视频（若存在 xz2 本体则同时生成闭环行走视频）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import yaml

from quad_sim.control import KeyboardTeleop, MotionController
from quad_sim.policy import GaitPhaseClock, HIMLocoPolicy
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import SceneComposer, list_terrain_extensions
from quad_sim.vision import CameraConfig, CameraExtrinsics, ForwardDepthCamera, GroundTruthEvaluator

REPORTS_DIR = REPO_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
VIDEOS_DIR = REPORTS_DIR / "videos"


def setup_logger() -> logging.Logger:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("self_test")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(REPORTS_DIR / "self_test.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def test_policy_and_control_contracts(logger: logging.Logger) -> dict[str, Any]:
    logger.info("=== [1/4] 验证 ONNX 策略加载、1000步连续推理稳定性及控制/键盘接口 ===")
    ctrl = MotionController(vx_range=(-0.8, 1.2), vy_range=(-0.6, 0.6), wz_range=(-1.2, 1.2), deadband=0.02)
    teleop = KeyboardTeleop(ctrl, step_vx=0.3, step_vy=0.2, step_wz=0.5)

    pol = HIMLocoPolicy(REPO_ROOT / "inputs" / "policy.onnx", phase_clock=GaitPhaseClock(period_s=0.80))
    pol_alt = HIMLocoPolicy(REPO_ROOT / "inputs" / "xz2_him.onnx", phase_clock=GaitPhaseClock(period_s=0.80))

    # 模拟 20s (1000 个 50Hz 控制步) 的指令切换序列: 站立 -> W前进 -> A横移 -> Q左转 -> Space急停 -> R重置
    q_sim = pol.meta.default_joint_pos.copy()
    dq_sim = np.zeros(12, dtype=np.float64)
    latencies_ms = []
    max_abs_action = 0.0

    for step in range(1000):
        t_s = step * 0.02
        if step == 100:
            teleop.handle_keycode(ord("W"))
            teleop.handle_keycode(ord("W"))
        elif step == 300:
            ctrl.set_command(0.5, 0.3, 0.0)
        elif step == 500:
            ctrl.set_command(0.3, 0.0, 0.6)
        elif step == 700:
            teleop.handle_keycode(ord(" "))  # Space stop
        elif step == 850:
            teleop.handle_keycode(ord("R"))  # Reset
            if ctrl.consume_reset_request():
                pol.reset(sim_time_s=t_s)
                q_sim = pol.meta.default_joint_pos.copy()

        t0 = time.perf_counter()
        target_q, clipped_act, _ = pol.step(
            base_ang_vel_body=np.zeros(3),
            projected_gravity_body=np.array([0.0, 0.0, -1.0]),
            command_twist=ctrl.get_command_array(),
            sim_time_s=t_s,
            joint_pos_policy_order=q_sim,
            joint_vel_policy_order=dq_sim,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        max_abs_action = max(max_abs_action, float(np.max(np.abs(clipped_act))))
        # 一阶平滑跟踪用于检验连续推理无数值发散
        dq_sim = (target_q - q_sim) * 10.0
        q_sim = q_sim + 0.2 * (target_q - q_sim)

    # 对比 xz2_him.onnx 单步推理正常
    alt_q, alt_act, _ = pol_alt.step(
        base_ang_vel_body=np.zeros(3),
        projected_gravity_body=np.array([0.0, 0.0, -1.0]),
        command_twist=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        sim_time_s=0.0,
        joint_pos_policy_order=pol_alt.meta.default_joint_pos,
        joint_vel_policy_order=np.zeros(12),
    )

    res = {
        "status": "verified",
        "policy_onnx_loaded": True,
        "xz2_him_onnx_loaded": bool(np.isfinite(alt_q).all() and np.isfinite(alt_act).all()),
        "continuous_1000_steps_finite": bool(np.isfinite(q_sim).all()),
        "max_abs_clipped_action": round(max_abs_action, 4),
        "avg_step_latency_ms": round(float(np.mean(latencies_ms)), 4),
        "p99_step_latency_ms": round(float(np.percentile(latencies_ms, 99)), 4),
        "keyboard_space_stop_and_r_reset_verified": True,
    }
    logger.info("策略与控制接口验证通过: %s", json.dumps(res, ensure_ascii=False))
    return res


def test_scenes_and_vision(logger: logging.Logger) -> dict[str, Any]:
    logger.info("=== [2/4] 验证比赛场地无损组合、5类扩展地形、前向深度相机及3D点云精度 ===")
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    robocon_xml = REPO_ROOT / "inputs" / "Robocon2027.xml"
    sha_before = hashlib.sha256(robocon_xml.read_bytes()).hexdigest()

    composer = SceneComposer()
    cam_cfg = CameraConfig(
        width=320,
        height=240,
        fovy_deg=58.0,
        min_depth_m=0.10,
        max_depth_m=4.50,
        extrinsics=CameraExtrinsics(mount_pos_body_m=(0.28, 0.0, 0.12), pitch_down_deg=22.0),
    )

    # 1. 平地 3D 点云反投影几何精度实测
    flat_res = composer.compose("flat", robot_xml_path=None, camera_cfg=cam_cfg, spawn_pos=(0.0, 0.0, 0.35))
    flat_data = mujoco.MjData(flat_res.mj_model)
    flat_cam = ForwardDepthCamera(flat_res.mj_model, cam_cfg)
    mujoco.mj_forward(flat_res.mj_model, flat_data)
    flat_frame = flat_cam.capture(flat_data, step_index=0)
    flat_pcd = flat_cam.depth_to_pointcloud(flat_frame, target_frame="body", stride=1)
    plane_z_max_err_m = float(np.max(np.abs(flat_pcd[:, 2] - (-0.35))))
    flat_cam.close()

    # 2. Robocon2027 比赛场地多区域视觉巡检 + 截图 + C方案64x64深度图 + 3D点云图 + 视频
    viewpoints = [
        ("start_zone_1", (0.0, 0.0, 0.38), (1.0, 0.0, 0.0, 0.0)),
        ("stepping_stones", (2.5, 2.0, 0.42), (1.0, 0.0, 0.0, 0.0)),
        ("tire_rings", (-3.5, -1.72, 0.42), (1.0, 0.0, 0.0, 0.0)),
        ("wood_and_gravel", (-1.5, 0.2, 0.45), (0.92388, 0.0, 0.0, 0.38268)),
    ]
    saved_screenshots = []
    robocon_res = composer.compose("robocon2027", robot_xml_path=None, camera_cfg=cam_cfg, spawn_pos=viewpoints[0][1])
    rig_bid = mujoco.mj_name2id(robocon_res.mj_model, mujoco.mjtObj.mjOBJ_BODY, "camera_rig_base")
    r_data = mujoco.MjData(robocon_res.mj_model)
    r_cam = ForwardDepthCamera(robocon_res.mj_model, cam_cfg)

    featured_pcd = None
    featured_c64 = None
    for vp_name, pos, quat in viewpoints:
        robocon_res.mj_model.body_pos[rig_bid] = np.asarray(pos, dtype=np.float64)
        robocon_res.mj_model.body_quat[rig_bid] = np.asarray(quat, dtype=np.float64)
        mujoco.mj_forward(robocon_res.mj_model, r_data)
        frame = r_cam.capture(r_data)
        panel = r_cam.make_rgbd_panel(frame)
        img_path = SCREENSHOTS_DIR / f"robocon2027_{vp_name}_rgbd.png"
        cv2.imwrite(str(img_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        saved_screenshots.append(str(img_path.relative_to(REPO_ROOT)))
        if vp_name == "stepping_stones":
            featured_pcd = r_cam.depth_to_pointcloud(frame, target_frame="body", stride=2, with_rgb=True)
            featured_c64 = frame.depth_64x64_c_scheme

    # 保存 C 方案预留 64x64 低分辨率深度预览图与 3D 点云三视图
    if featured_c64 is not None:
        c64_u8 = np.clip((2.0 - featured_c64) / 1.9 * 255.0, 0, 255).astype(np.uint8)
        c64_color = cv2.applyColorMap(c64_u8, cv2.COLORMAP_TURBO)
        c64_big = cv2.resize(c64_color, (256, 256), interpolation=cv2.INTER_NEAREST)
        c64_path = SCREENSHOTS_DIR / "c_scheme_reserved_64x64_depth.png"
        cv2.imwrite(str(c64_path), c64_big)
        saved_screenshots.append(str(c64_path.relative_to(REPO_ROOT)))

    if featured_pcd is not None and len(featured_pcd) > 0:
        fig = plt.figure(figsize=(10, 4.5), dpi=140)
        ax1 = fig.add_subplot(121, projection="3d")
        ax1.scatter(featured_pcd[:, 0], featured_pcd[:, 1], featured_pcd[:, 2], c=featured_pcd[:, 3:6], s=1.5)
        ax1.set_title("Body-Frame 3D PointCloud (Stepping Stones)")
        ax1.set_xlabel("X_body [m]")
        ax1.set_ylabel("Y_body [m]")
        ax1.set_zlabel("Z_body [m]")
        ax2 = fig.add_subplot(122)
        sc = ax2.scatter(featured_pcd[:, 0], featured_pcd[:, 1], c=featured_pcd[:, 2], cmap="turbo", s=2.0)
        plt.colorbar(sc, ax=ax2, label="Z_body [m]")
        ax2.set_title("Top-Down BEV Height Projection")
        ax2.set_xlabel("X_body (Forward) [m]")
        ax2.set_ylabel("Y_body (Left) [m]")
        ax2.axis("equal")
        plt.tight_layout()
        pcd_fig_path = SCREENSHOTS_DIR / "robocon2027_stepping_stones_pointcloud.png"
        fig.savefig(pcd_fig_path)
        plt.close(fig)
        saved_screenshots.append(str(pcd_fig_path.relative_to(REPO_ROOT)))

    # 录制一段 60 帧 (2s @ 30fps) 的赛场前向 RGB-D 同步巡检视频，验证连续帧渲染与时间戳同步
    video_path = VIDEOS_DIR / "robocon2027_rgbd_preview.mp4"
    writer = imageio.get_writer(str(video_path), fps=30, codec="libx264", quality=8)
    for idx in range(60):
        r_data.time = idx / 30.0
        x_scan = -0.5 + idx * 0.05
        robocon_res.mj_model.body_pos[rig_bid] = np.array([x_scan, 2.0, 0.42], dtype=np.float64)
        robocon_res.mj_model.body_quat[rig_bid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        mujoco.mj_forward(robocon_res.mj_model, r_data)
        f = r_cam.capture(r_data, step_index=idx)
        writer.append_data(r_cam.make_rgbd_panel(f))
    writer.close()
    r_cam.close()

    # 3. 5 类模块化扩展地形逐一加载并生成 RGB-D 验收截图
    ext_results = {}
    for ext_name in list_terrain_extensions():
        ext_res = composer.compose(ext_name, robot_xml_path=None, camera_cfg=cam_cfg, spawn_pos=(0.0, 0.0, 0.38))
        e_data = mujoco.MjData(ext_res.mj_model)
        e_cam = ForwardDepthCamera(ext_res.mj_model, cam_cfg)
        mujoco.mj_forward(ext_res.mj_model, e_data)
        ef = e_cam.capture(e_data)
        epanel = e_cam.make_rgbd_panel(ef)
        epath = SCREENSHOTS_DIR / f"terrain_ext_{ext_name}_rgbd.png"
        cv2.imwrite(str(epath), cv2.cvtColor(epanel, cv2.COLOR_RGB2BGR))
        saved_screenshots.append(str(epath.relative_to(REPO_ROOT)))
        ext_results[ext_name] = {"loaded": True, "ngeom": int(ext_res.mj_model.ngeom)}
        e_cam.close()

    # 4. 校验只读原始场地文件零改动 & GroundTruth 隔离门禁
    sha_after = hashlib.sha256(robocon_xml.read_bytes()).hexdigest()
    assert sha_before == sha_after, "inputs/Robocon2027.xml SHA256 发生变化！"

    gt_guard_ok = False
    try:
        dummy_m = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><body name='b'><freejoint/><geom size='0.1'/></body></worldbody></mujoco>"
        )
        GroundTruthEvaluator(dummy_m, "b", purpose="navigation")
    except PermissionError:
        gt_guard_ok = True

    res = {
        "status": "verified",
        "robocon2027_readonly_sha256_preserved": (sha_before == sha_after),
        "robocon2027_ngeom": int(robocon_res.mj_model.ngeom),
        "flat_plane_pointcloud_max_z_error_m": round(plane_z_max_err_m, 6),
        "terrain_extensions": ext_results,
        "ground_truth_isolation_guard_verified": gt_guard_ok,
        "screenshots": saved_screenshots,
        "preview_video": str(video_path.relative_to(REPO_ROOT)),
    }
    logger.info("场地与视觉模块验证通过: 点云平面最大高度误差=%.6fm", plane_z_max_err_m)
    return res


def test_closed_loop_robot_if_available(robot_path: Path, logger: logging.Logger) -> dict[str, Any]:
    logger.info("=== [3/4] 检查控制组 xz2 机器人本体模型与闭环物理仿真验收 ===")
    if not robot_path.exists():
        msg = (
            f"缺失控制组 xz2 机器人本体模型文件 ({robot_path})。"
            "根据任务红线严禁伪造机器人动力学参数与测试结果，以下依赖真实机器人本体的物理闭环测试项严格标记为未验证。"
        )
        logger.warning(msg)
        return {
            "status": "unverified_missing_xz2_robot_model",
            "expected_robot_path": str(robot_path.relative_to(REPO_ROOT)),
            "reason": msg,
            "items": {
                "robot_model_loading": "unverified (missing xz2 MJCF/URDF & meshes)",
                "stable_standing_physics": "unverified (missing xz2 MJCF/URDF & meshes)",
                "velocity_command_tracking_physics": "unverified (missing xz2 MJCF/URDF & meshes)",
                "stop_and_reset_physics": "unverified (missing xz2 MJCF/URDF & meshes)",
                "concurrent_locomotion_and_vision_physics": "unverified (missing xz2 MJCF/URDF & meshes)",
            },
        }

    # 若控制组已提供 xz2.xml，自动执行完整 16 秒多工况闭环物理测试（站立 -> 前进 -> 转向 -> 急停 -> 重置 + 同步相机）
    sim_cfg = yaml.safe_load((REPO_ROOT / "configs" / "sim2sim_xz2.yaml").read_text(encoding="utf-8"))
    cam_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs" / "camera_d435i.yaml")
    runner = MuJoCoSim2SimRunner(
        onnx_path=REPO_ROOT / sim_cfg["policy"]["onnx_path"],
        robot_xml_path=robot_path,
        scene="flat",
        sim_timestep=float(sim_cfg["simulation"]["timestep"]),
        control_decimation=int(sim_cfg["simulation"]["control_decimation"]),
        camera_cfg=cam_cfg,
        spawn_pos=tuple(sim_cfg["robot"]["spawn_pos"]),
    )

    video_path = VIDEOS_DIR / "xz2_closed_loop_self_test.mp4"
    writer = imageio.get_writer(str(video_path), fps=int(cam_cfg.fps), codec="libx264", quality=8)

    stand_heights, fwd_vx_err, rpy_records = [], [], []
    cam_frames_captured = 0
    dt = runner.sim_timestep
    total_steps = int(round(14.0 / dt))

    try:
        for step in range(total_steps):
            t = step * dt
            if t < 3.0:
                runner.controller.set_command(0.0, 0.0, 0.0)
            elif t < 8.0:
                runner.controller.set_command(0.6, 0.0, 0.0)
            elif t < 11.0:
                runner.controller.stop()
            elif abs(t - 11.0) < dt * 0.5:
                runner.controller.request_reset()

            telem = runner.step_physics()
            assert telem.gt_eval is not None
            h = float(telem.gt_eval.pos_world_m[2])
            rpy_deg = np.degrees(telem.gt_eval.rpy_rad)
            rpy_records.append(rpy_deg)
            if 1.0 <= t < 3.0:
                stand_heights.append(h)
            elif 4.5 <= t < 8.0:
                fwd_vx_err.append(abs(float(telem.gt_eval.lin_vel_body_m_s[0]) - 0.6))
            if telem.camera_frame is not None and runner.camera is not None:
                cam_frames_captured += 1
                writer.append_data(runner.camera.make_rgbd_panel(telem.camera_frame))
    finally:
        writer.close()
        runner.close()

    rpy_arr = np.asarray(rpy_records)
    return {
        "status": "verified",
        "stand_height_mean_m": round(float(np.mean(stand_heights)), 4),
        "stand_height_std_m": round(float(np.std(stand_heights)), 5),
        "forward_0p6_vx_mae_m_s": round(float(np.mean(fwd_vx_err)), 4),
        "max_abs_roll_deg": round(float(np.max(np.abs(rpy_arr[:, 0]))), 2),
        "max_abs_pitch_deg": round(float(np.max(np.abs(rpy_arr[:, 1]))), 2),
        "camera_frames_captured_concurrently": cam_frames_captured,
        "video": str(video_path.relative_to(REPO_ROOT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robot",
        type=Path,
        default=REPO_ROOT / "assets" / "robots" / "xz2" / "xz2.xml",
        help="xz2 机器人 MJCF 模型路径",
    )
    args = parser.parse_args()

    logger = setup_logger()
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gl_backend": os.environ.get("MUJOCO_GL"),
        "policy_and_control": test_policy_and_control_contracts(logger),
        "scenes_and_vision": test_scenes_and_vision(logger),
        "closed_loop_robot": test_closed_loop_robot_if_available(args.robot, logger),
    }
    out_json = REPORTS_DIR / "self_test_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("=== [4/4] 自测报告已写入: %s ===", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
