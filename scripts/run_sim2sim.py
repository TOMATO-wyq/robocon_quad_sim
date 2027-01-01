#!/usr/bin/env python3
"""
ROBOCON XZ2 四足机器人 MuJoCo Sim2Sim 主启动入口。

支持：
1. 完整 XZ2 机器人闭环物理部署（交互式 MuJoCo Viewer + W/S/A/D/Q/E/Space/R 键盘控制，或无头录制）
2. 纯场地 + 独立前向深度相机预览模式（--scene-only）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if "--headless" in sys.argv or "--scene-only" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import yaml

from quad_sim.control import MotionController
from quad_sim.policy import GaitPhaseClock, detect_policy_format
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.scene_manager import SceneComposer, list_available_scenes, list_terrain_extensions
from quad_sim.vision import CameraConfig, CameraExtrinsics, ForwardDepthCamera


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROBOCON XZ2 四足机器人 MuJoCo Sim2Sim 部署启动器")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "sim2sim_xz2.yaml", help="Sim2Sim 配置文件")
    parser.add_argument("--camera-config", type=Path, default=REPO_ROOT / "configs" / "camera_d435i.yaml", help="前向深度相机配置")
    parser.add_argument(
        "--policy",
        "--onnx",
        dest="onnx",
        type=Path,
        default=None,
        help="覆盖 ONNX 策略文件路径（自动识别 HIMLoco V1 / SuperMimic-MoE v1）",
    )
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
    parser.add_argument("--duration", type=float, default=0.0, help="运行时长（秒；交互模式 0 表示不限时，无头模式默认 6s）")
    parser.add_argument("--vx", type=float, default=0.0, help="初始期望前向速度 vx (m/s)")
    parser.add_argument("--vy", type=float, default=0.0, help="初始期望横移速度 vy (m/s)")
    parser.add_argument("--wz", type=float, default=0.0, help="初始期望偏航角速度 wz (rad/s)")
    parser.add_argument("--max-vx", type=float, default=None, help="前向遥控速度上限 (m/s；MoE 默认 2.0，HIM 默认 1.0)")
    parser.add_argument("--max-vy", type=float, default=None, help="横移遥控速度上限 (m/s；MoE 默认 1.2，HIM 默认 1.0)")
    parser.add_argument("--max-yaw", type=float, default=None, help="偏航遥控角速度上限 (rad/s；MoE 默认 2.0，HIM 默认 1.0)")
    parser.add_argument("--cam-width", type=int, default=None, help="覆盖深度相机宽度")
    parser.add_argument("--cam-height", type=int, default=None, help="覆盖深度相机高度")
    parser.add_argument("--cam-fovy", type=float, default=None, help="覆盖深度相机垂直 FOV (度)")
    parser.add_argument("--cam-min-depth", type=float, default=None, help="覆盖深度相机最小有效测距下限 (m)")
    parser.add_argument("--cam-mount-x", type=float, default=None, help="覆盖相机相对机身前向安装位置 x (m)")
    parser.add_argument("--cam-mount-y", type=float, default=None, help="覆盖相机相对机身左向安装位置 y (m)")
    parser.add_argument("--cam-mount-z", type=float, default=None, help="覆盖相机相对机身安装高度 z (m)")
    parser.add_argument("--cam-roll", type=float, default=None, help="覆盖相机横滚角 roll (度)")
    parser.add_argument("--cam-pitch", type=float, default=None, help="覆盖相机向下俯仰角 pitch_down (度)")
    parser.add_argument("--cam-yaw", type=float, default=None, help="覆盖相机偏航角 yaw (度)")
    parser.add_argument("--no-camera", action="store_true", help="关闭相机及离屏渲染")
    parser.add_argument("--show-depth", action="store_true", help="交互模式下同时打开深度伪彩色实时预览窗口")
    parser.add_argument("--scene-only", action="store_true", help="仅加载场地与前向深度相机模块")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "latest_run", help="无头运行输出目录")
    args = parser.parse_args(argv)
    if args.no_camera and (args.scene_only or args.show_depth):
        parser.error("--no-camera 与 --scene-only、--show-depth 不可同时使用")
    if not np.isfinite(args.duration) or args.duration < 0:
        parser.error("duration 必须是非负有限值")
    for flag, val in (
        ("--vx", args.vx),
        ("--vy", args.vy),
        ("--wz", args.wz),
        ("--max-vx", args.max_vx),
        ("--max-vy", args.max_vy),
        ("--max-yaw", args.max_yaw),
        ("--cam-fovy", args.cam_fovy),
        ("--cam-min-depth", args.cam_min_depth),
        ("--cam-mount-x", args.cam_mount_x),
        ("--cam-mount-y", args.cam_mount_y),
        ("--cam-mount-z", args.cam_mount_z),
        ("--cam-roll", args.cam_roll),
        ("--cam-pitch", args.cam_pitch),
        ("--cam-yaw", args.cam_yaw),
    ):
        if val is not None and not np.isfinite(val):
            parser.error(f"{flag} 必须为有限实数，收到: {val}")
    for flag, val in (
        ("--max-vx", args.max_vx),
        ("--max-vy", args.max_vy),
        ("--max-yaw", args.max_yaw),
    ):
        if val is not None and val <= 0.0:
            parser.error(f"{flag} 必须为正实数，收到: {val}")
    return args


def build_camera_config(args: argparse.Namespace) -> CameraConfig:
    cam_cfg = CameraConfig.from_yaml(args.camera_config)
    pos = list(cam_cfg.extrinsics.mount_pos_body_m)
    if args.cam_mount_x is not None:
        pos[0] = float(args.cam_mount_x)
    if args.cam_mount_y is not None:
        pos[1] = float(args.cam_mount_y)
    if args.cam_mount_z is not None:
        pos[2] = float(args.cam_mount_z)
    ext = CameraExtrinsics(
        mount_pos_body_m=(pos[0], pos[1], pos[2]),
        roll_deg=float(args.cam_roll) if args.cam_roll is not None else cam_cfg.extrinsics.roll_deg,
        pitch_down_deg=float(args.cam_pitch) if args.cam_pitch is not None else cam_cfg.extrinsics.pitch_down_deg,
        yaw_deg=float(args.cam_yaw) if args.cam_yaw is not None else cam_cfg.extrinsics.yaw_deg,
    )
    return CameraConfig(
        name=cam_cfg.name,
        width=int(args.cam_width) if args.cam_width is not None else cam_cfg.width,
        height=int(args.cam_height) if args.cam_height is not None else cam_cfg.height,
        fovy_deg=float(args.cam_fovy) if args.cam_fovy is not None else cam_cfg.fovy_deg,
        min_depth_m=float(args.cam_min_depth) if args.cam_min_depth is not None else cam_cfg.min_depth_m,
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
        spawn_pos=(0.0, 0.0, 0.306),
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


def make_runner(
    sim_cfg: dict,
    scene,
    cam_cfg: CameraConfig | None,
    *,
    onnx_path=None,
    robot_path=None,
    extra_obstacles=None,
    max_vx: float | None = None,
    max_vy: float | None = None,
    max_yaw: float | None = None,
) -> MuJoCoSim2SimRunner:
    """命令行与验收使用同一配置入口。"""
    onnx_path = Path(onnx_path).expanduser().resolve() if onnx_path else (REPO_ROOT / sim_cfg["policy"]["onnx_path"])
    robot_path = Path(robot_path).expanduser().resolve() if robot_path else (REPO_ROOT / sim_cfg["robot"]["mjcf_path"])
    policy_fmt = detect_policy_format(onnx_path)
    g_cfg = sim_cfg.get("gait_phase", {})
    phase_clock = GaitPhaseClock(
        period_s=float(g_cfg.get("period_s", 0.60)),
        order=str(g_cfg.get("order", "sin_cos")),
        zero_when_stand=bool(g_cfg.get("zero_when_stand", True)),
        stand_vel_threshold=float(g_cfg.get("stand_vel_threshold", 0.10)),
    )
    c_cfg = sim_cfg.get("command", {})
    default_vx_range = (-2.0, 2.0) if policy_fmt == "supermimic_moe_v1" else tuple(c_cfg.get("vx_range", [-1.0, 1.0]))
    default_vy_range = (-1.2, 1.2) if policy_fmt == "supermimic_moe_v1" else tuple(c_cfg.get("vy_range", [-1.0, 1.0]))
    default_wz_range = (-2.0, 2.0) if policy_fmt == "supermimic_moe_v1" else tuple(c_cfg.get("wz_range", [-1.0, 1.0]))
    controller = MotionController(
        vx_range=default_vx_range,
        vy_range=default_vy_range,
        wz_range=default_wz_range,
        deadband=float(c_cfg.get("deadband", 0.0)),
        max_vx=max_vx,
        max_vy=max_vy,
        max_yaw=max_yaw,
    )

    act_cfg = sim_cfg.get("actuator", {})
    return MuJoCoSim2SimRunner(
        onnx_path=onnx_path,
        robot_xml_path=robot_path,
        scene=scene,
        sim_timestep=float(sim_cfg["simulation"]["timestep"]),
        control_decimation=int(sim_cfg["simulation"]["control_decimation"]),
        torque_limit_nm=float(act_cfg.get("torque_limit_nm", 31.7)),
        armature=float(act_cfg.get("armature", 0.025392063)),
        default_joint_pos_override=act_cfg.get("default_joint_pos"),
        action_offset_override=act_cfg.get("action_offset"),
        phase_clock=phase_clock,
        controller=controller,
        camera_cfg=cam_cfg,
        enable_camera=cam_cfg is not None,
        extra_obstacles=extra_obstacles,
        spawn_pos=tuple(sim_cfg["robot"].get("spawn_pos", [0.0, 0.0, 0.306])),
        spawn_quat_wxyz=tuple(sim_cfg["robot"].get("spawn_quat_wxyz", [1.0, 0.0, 0.0, 0.0])),
    )


def main() -> int:
    args = parse_args()
    cam_cfg = None if args.no_camera else build_camera_config(args)

    if args.scene_only:
        return run_scene_only_preview(args, cam_cfg)

    sim_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    onnx_path = args.onnx or (REPO_ROOT / sim_cfg["policy"]["onnx_path"])
    robot_path = args.robot or (REPO_ROOT / sim_cfg["robot"]["mjcf_path"])

    if not Path(robot_path).exists():
        print(
            f"[ERROR] 未找到 XZ2 机器人模型文件: {robot_path}\n"
            "请先初始化并同步控制组 submodule third_party/Nazarite-mjlab:\n"
            "  git submodule update --init --remote third_party/Nazarite-mjlab",
            file=sys.stderr,
        )
        return 2

    runner = make_runner(
        sim_cfg,
        args.scene,
        cam_cfg,
        onnx_path=onnx_path,
        robot_path=robot_path,
        extra_obstacles=parse_extra_obstacles(args.obstacles),
        max_vx=args.max_vx,
        max_vy=args.max_vy,
        max_yaw=args.max_yaw,
    )
    try:
        runner.set_command(args.vx, args.vy, args.wz)
        if not args.headless:
            runner.run_interactive_viewer(
                duration_s=args.duration if args.duration > 0 else None,
                show_depth_window=args.show_depth,
                keyboard_step=tuple(sim_cfg["command"]["keyboard_step"][axis] for axis in ("vx", "vy", "wz")),
            )
        else:
            duration = args.duration if args.duration > 0 else 6.0
            args.output_dir.mkdir(parents=True, exist_ok=True)
            total_ctrl_steps = max(1, int(round(duration / runner.control_dt)))
            last_frame = None
            heights = []
            vx_list = []
            for _ in range(total_ctrl_steps):
                telem = runner.step_control()
                if telem.camera_frame is not None:
                    last_frame = telem.camera_frame
                if telem.gt_eval is not None:
                    heights.append(float(telem.gt_eval.pos_world_m[2]))
                    vx_list.append(float(telem.gt_eval.lin_vel_body_m_s[0]))
            if last_frame is not None and runner.camera is not None:
                panel = runner.camera.make_rgbd_panel(last_frame)
                cv2.imwrite(
                    str(args.output_dir / "headless_rgbd_last.png"),
                    cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
                )
            final_pos = telem.gt_eval.pos_world_m.tolist()
            pinfo = runner.policy_info
            summary = {
                "scene": runner.composed.scene_name,
                "onnx": str(Path(onnx_path).name),
                "policy_type": pinfo["policy_type"],
                "policy_display_type": pinfo["display_type"],
                "using_upstream": pinfo["using_upstream"],
                "solver": pinfo["solver"],
                "ccd_iterations": pinfo["ccd_iterations"],
                "joint_velocity_limit_rad_s": pinfo["joint_velocity_limit_rad_s"],
                "speed_limits": {
                    "vx_range": list(runner.controller.vx_range),
                    "vy_range": list(runner.controller.vy_range),
                    "wz_range": list(runner.controller.wz_range),
                },
                "command": runner.controller.get_command_array().astype(float).round(6).tolist(),
                "control_steps": total_ctrl_steps,
                "physics_steps": runner.control_decimation * total_ctrl_steps,
                "sim_time_s": round(float(runner.data.time), 4),
                "final_base_pos_m": [round(float(x), 4) for x in final_pos],
                "mean_base_height_m": round(float(np.mean(heights)), 4) if heights else None,
                "mean_body_vx_m_s": round(float(np.mean(vx_list)), 4) if vx_list else None,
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
