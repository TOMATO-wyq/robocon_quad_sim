#!/usr/bin/env python3
"""
ROBOCON 四足机器人 MuJoCo Sim2Sim 主启动入口。

支持：
1. 完整机器人闭环部署（交互式 MuJoCo Viewer + W/S/A/D/Q/E/Space/R 键盘控制，或无头录制）
2. 纯场地 + 独立前向深度相机预览模式（--scene-only，在控制组提供 xz2 本体前可直接检验比赛场地与 RGB-D 视觉点云链路）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import mujoco
import numpy as np
import yaml

from quad_sim.control import MotionController
from quad_sim.policy import GaitPhaseClock
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import SceneComposer, list_available_scenes, list_terrain_extensions
from quad_sim.vision import CameraConfig, CameraExtrinsics, ForwardDepthCamera


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROBOCON 四足机器人 MuJoCo Sim2Sim 部署启动器")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "sim2sim_xz2.yaml", help="Sim2Sim 配置文件")
    parser.add_argument("--camera-config", type=Path, default=REPO_ROOT / "configs" / "camera_d435i.yaml", help="前向深度相机配置")
    parser.add_argument("--onnx", type=Path, default=None, help="覆盖 ONNX 策略文件路径")
    parser.add_argument("--robot", type=Path, default=None, help="覆盖机器人 MJCF (.xml) 文件路径")
    parser.add_argument(
        "--scene",
        type=str,
        default="robocon2027",
        help=f"场地名称或 XML 路径，可选内置: {', '.join(list_available_scenes())}",
    )
    parser.add_argument(
        "--obstacles",
        type=str,
        default="",
        help=f"附加扩展障碍名逗号列表（可选: {', '.join(list_terrain_extensions())}）",
    )
    parser.add_argument("--headless", action="store_true", help="无头模式运行（不打开 GUI 窗口，保存日志与截图）")
    parser.add_argument("--duration", type=float, default=6.0, help="运行时长（秒，无头模式默认 6s）")
    parser.add_argument("--vx", type=float, default=0.0, help="初始期望前向速度 vx (m/s)")
    parser.add_argument("--vy", type=float, default=0.0, help="初始期望横移速度 vy (m/s)")
    parser.add_argument("--wz", type=float, default=0.0, help="初始期望偏航角速度 wz (rad/s)")
    parser.add_argument("--cam-width", type=int, default=None, help="覆盖深度相机宽度")
    parser.add_argument("--cam-height", type=int, default=None, help="覆盖深度相机高度")
    parser.add_argument("--cam-fovy", type=float, default=None, help="覆盖深度相机垂直 FOV (度)")
    parser.add_argument("--cam-mount-z", type=float, default=None, help="覆盖相机相对机身安装高度 z (m)")
    parser.add_argument("--cam-pitch", type=float, default=None, help="覆盖相机向下俯仰角 (度)")
    parser.add_argument("--show-depth", action="store_true", help="交互模式下同时打开深度伪彩色实时预览窗口")
    parser.add_argument("--scene-only", action="store_true", help="仅加载场地与前向深度相机模块（无需机器人本体模型）")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "latest_run", help="输出目录")
    return parser.parse_args()


def build_camera_config(args: argparse.Namespace) -> CameraConfig:
    cam_cfg = CameraConfig.from_yaml(args.camera_config)
    pos = list(cam_cfg.extrinsics.mount_pos_body_m)
    if args.cam_mount_z is not None:
        pos[2] = float(args.cam_mount_z)
    ext = CameraExtrinsics(
        mount_pos_body_m=(pos[0], pos[1], pos[2]),
        roll_deg=cam_cfg.extrinsics.roll_deg,
        pitch_down_deg=float(args.cam_pitch) if args.cam_pitch is not None else cam_cfg.extrinsics.pitch_down_deg,
        yaw_deg=cam_cfg.extrinsics.yaw_deg,
    )
    return CameraConfig(
        name=cam_cfg.name,
        width=int(args.cam_width) if args.cam_width is not None else cam_cfg.width,
        height=int(args.cam_height) if args.cam_height is not None else cam_cfg.height,
        fovy_deg=float(args.cam_fovy) if args.cam_fovy is not None else cam_cfg.fovy_deg,
        min_depth_m=cam_cfg.min_depth_m,
        max_depth_m=cam_cfg.max_depth_m,
        fps=cam_cfg.fps,
        extrinsics=ext,
        c_scheme_enabled=cam_cfg.c_scheme_enabled,
        c_scheme_width=cam_cfg.c_scheme_width,
        c_scheme_height=cam_cfg.c_scheme_height,
        c_scheme_clip_max_m=cam_cfg.c_scheme_clip_max_m,
    )


def parse_extra_obstacles(raw: str) -> list[tuple[str, tuple[float, float, float]]]:
    if not raw.strip():
        return []
    items = []
    for idx, name in enumerate(x.strip() for x in raw.split(",") if x.strip()):
        items.append((name, (1.5, idx * 1.6, 0.0)))
    return items


def run_scene_only_preview(args: argparse.Namespace, cam_cfg: CameraConfig) -> int:
    os.environ.setdefault("MUJOCO_GL", "egl")
    composer = SceneComposer()
    composed = composer.compose(
        scene=args.scene,
        robot_xml_path=None,
        camera_cfg=cam_cfg,
        extra_obstacles=parse_extra_obstacles(args.obstacles),
        spawn_pos=(0.0, 0.0, 0.35),
    )
    data = mujoco.MjData(composed.mj_model)
    mujoco.mj_forward(composed.mj_model, data)

    cam = ForwardDepthCamera(composed.mj_model, cam_cfg)
    frame = cam.capture(data, step_index=0)
    pts_body = cam.depth_to_pointcloud(frame, target_frame="body", stride=2, with_rgb=True)
    panel = cam.make_rgbd_panel(frame)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = args.output_dir / f"scene_{composed.scene_name}_rgbd.png"
    cv2.imwrite(str(panel_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    pcd_path = args.output_dir / f"scene_{composed.scene_name}_pointcloud_body.npy"
    np.save(pcd_path, pts_body)
    cam.close()

    print(
        json.dumps(
            {
                "mode": "scene_only_preview",
                "scene": composed.scene_name,
                "ngeom": int(composed.mj_model.ngeom),
                "rgbd_image": str(panel_path),
                "pointcloud_shape": list(pts_body.shape),
                "intrinsics_K": frame.intrinsics.K.tolist(),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main() -> int:
    args = parse_args()
    cam_cfg = build_camera_config(args)

    if args.scene_only:
        return run_scene_only_preview(args, cam_cfg)

    sim_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    onnx_path = args.onnx or (REPO_ROOT / sim_cfg["policy"]["onnx_path"])
    robot_path = args.robot or (REPO_ROOT / sim_cfg["robot"]["mjcf_path"])

    if not Path(robot_path).exists():
        print(
            f"[BLOCKED] 未找到机器人本体模型文件: {robot_path}\n"
            "原因说明：inputs/ 中仅包含场地 Robocon2027.xml 与策略 policy.onnx / xz2_him.onnx，"
            "不含 xz2（行者二代，含 FL_shank_joint 等 12 关节）的 URDF/MJCF 与网格文件。\n"
            "严禁伪造机器人动力学参数！请将控制组提供的 xz2 模型放置到该路径，或通过 --robot 指定路径；\n"
            "若需先行测试场地组合与独立前向深度相机模块，可添加 --scene-only 参数运行。",
            file=sys.stderr,
        )
        return 2

    if args.headless:
        os.environ.setdefault("MUJOCO_GL", "egl")

    g_cfg = sim_cfg.get("gait_phase", {})
    phase_clock = GaitPhaseClock(
        period_s=float(g_cfg.get("period_s", 0.80)),
        order=str(g_cfg.get("order", "sin_cos")),
        zero_when_stand=bool(g_cfg.get("zero_when_stand", False)),
    )
    c_cfg = sim_cfg.get("command", {})
    controller = MotionController(
        vx_range=tuple(c_cfg.get("vx_range", [-0.8, 1.2])),
        vy_range=tuple(c_cfg.get("vy_range", [-0.6, 0.6])),
        wz_range=tuple(c_cfg.get("wz_range", [-1.2, 1.2])),
        deadband=float(c_cfg.get("deadband", 0.02)),
    )
    controller.set_command(args.vx, args.vy, args.wz)

    runner = MuJoCoSim2SimRunner(
        onnx_path=onnx_path,
        robot_xml_path=robot_path,
        scene=args.scene,
        sim_timestep=float(sim_cfg["simulation"]["timestep"]),
        control_decimation=int(sim_cfg["simulation"]["control_decimation"]),
        phase_clock=phase_clock,
        controller=controller,
        camera_cfg=cam_cfg,
        extra_obstacles=parse_extra_obstacles(args.obstacles),
        spawn_pos=tuple(sim_cfg["robot"].get("spawn_pos", [0.0, 0.0, 0.38])),
        spawn_quat_wxyz=tuple(sim_cfg["robot"].get("spawn_quat_wxyz", [1.0, 0.0, 0.0, 0.0])),
    )

    try:
        if not args.headless:
            runner.run_interactive_viewer(
                duration_s=args.duration if args.duration > 0 else None,
                show_depth_window=args.show_depth,
            )
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            total_steps = int(round(args.duration / runner.sim_timestep))
            last_frame = None
            heights = []
            for _ in range(total_steps):
                telem = runner.step_physics()
                if telem.camera_frame is not None:
                    last_frame = telem.camera_frame
                if telem.gt_eval is not None:
                    heights.append(float(telem.gt_eval.pos_world_m[2]))
            if last_frame is not None and runner.camera is not None:
                panel = runner.camera.make_rgbd_panel(last_frame)
                cv2.imwrite(
                    str(args.output_dir / "headless_rgbd_last.png"),
                    cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
                )
            summary = {
                "scene": runner.composed.scene_name,
                "steps": total_steps,
                "sim_time_s": float(runner.data.time),
                "mean_base_height_m": float(np.mean(heights)) if heights else None,
            }
            (args.output_dir / "run_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
