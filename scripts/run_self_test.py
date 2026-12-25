#!/usr/bin/env python3
"""在原始 XZ2 模型上执行无头物理闭环，保存逐拍记录、视频和判据。"""
from __future__ import annotations

import csv
from contextlib import ExitStack
import hashlib
import json
import logging
import os
import sys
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

from scripts.run_sim2sim import make_runner
from quad_sim.control import KeyboardTeleop
from quad_sim.scene_manager import SceneComposer, list_terrain_extensions
from quad_sim.vision import CameraConfig, ForwardDepthCamera, GroundTruthEvaluator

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


def test_scenes_and_vision(logger: logging.Logger) -> dict[str, Any]:
    logger.info("=== [1/3] 验证比赛场地无损组合、5类扩展地形、前向深度相机及3D点云精度 ===")
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    robocon_xml = REPO_ROOT / "inputs" / "Robocon2027.xml"
    sha_before = hashlib.sha256(robocon_xml.read_bytes()).hexdigest()

    composer = SceneComposer()
    cam_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs/camera_d435i.yaml")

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
        ("wood_and_gravel", (-4.0, 1.4, 0.85), (0.0, 0.0, 0.0, 1.0)),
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
        c64_span = max(1e-6, cam_cfg.c_scheme_clip_max_m - cam_cfg.min_depth_m)
        c64_u8 = np.clip((cam_cfg.c_scheme_clip_max_m - featured_c64) / c64_span * 255.0, 0, 255).astype(np.uint8)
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

    assert gt_guard_ok and plane_z_max_err_m < 1e-3
    assert all((REPO_ROOT / name).stat().st_size > 0 for name in saved_screenshots)
    res = {
        "status": "verified",
        "robocon2027_readonly_sha256_preserved": (sha_before == sha_after),
        "robocon2027_ngeom": int(robocon_res.mj_model.ngeom),
        "flat_plane_pointcloud_max_z_error_m": round(plane_z_max_err_m, 6),
        "terrain_extensions": ext_results,
        "ground_truth_isolation_guard_verified": gt_guard_ok,
        "screenshots": saved_screenshots,
    }
    logger.info("场地与视觉模块验证通过: 点云平面最大高度误差=%.6fm", plane_z_max_err_m)
    return res


# 这些是本项目的回归工况与筛查阈值，不是训练参数或控制组验收标准。
ZERO = (0., 0., 0.)
FLAT = [
    ("stand", 4, ZERO), ("forward", 4, (.4, 0., 0.)), ("stop", 4, ZERO),
    ("back", 4, (-.35, 0., 0.)), ("left", 4, (0., .35, 0.)),
    ("right", 4, (0., -.35, 0.)), ("ccw", 4, (0., 0., .6)),
    ("cw", 4, (0., 0., -.6)), ("stop_turn", 4, ZERO),
]
ARENA = [("stand", 4, ZERO), ("forward", 10, (.4, 0., 0.)), ("stop", 4, ZERO)]
COLUMNS = (
    "time_s", "cmd_vx", "cmd_vy", "cmd_wz", "vx", "vy", "wz", "x", "y", "z",
    "roll_deg", "pitch_deg", "yaw_deg", "peak_torque_nm", "peak_joint_speed_rad_s",
    "min_limit_margin_rad", "rgbd",
)


def metrics(rows: list, command: tuple) -> dict:
    a = np.array(rows)
    assert np.isfinite(a).all()
    steady = a[50:]  # 仅跟踪误差和稳态波动剔除每段首秒
    errors = steady[:, 4:7] - command
    mean = steady[:, 4:7].mean(axis=0)
    rmse = np.sqrt(np.mean(errors ** 2, axis=0))
    height = a[:, 9]
    attitude = np.abs(a[:, 10:12]).max(axis=0)
    jitter = np.max(np.abs(np.diff(steady[:, 10:12], axis=0)), axis=0)
    metrics = {
        "command": list(command), "steps": len(a),
        "end_xyz_m": a[-1, 7:10].tolist(),
        "mean_body_twist": mean.tolist(), "rmse_twist": rmse.tolist(),
        "z_min_mean_max_m": [float(height.min()), float(height.mean()), float(height.max())],
        "steady_z_std_mm": float(steady[:, 9].std() * 1000),
        "max_abs_roll_pitch_deg": attitude.tolist(),
        "max_steady_delta_roll_pitch_deg": jitter.tolist(),
        "peak_torque_nm": float(a[:, 13].max()),
        "peak_joint_speed_rad_s": float(a[:, 14].max()),
        "min_joint_limit_margin_rad": float(a[:, 15].min()),
    }
    checks = {
        "height": bool(.20 < height.min() and height.max() < .42),
        "attitude": bool(attitude.max() < 15),
        "jitter": bool(metrics["steady_z_std_mm"] < 10 and jitter.max() < 3),
        "torque_and_limits": bool(a[:, 13].max() <= 31.7 + 1e-6 and a[:, 15].min() >= 0),
        "tracking": bool(np.all(rmse < ([.03, .03, .06] if command == ZERO else [.15, .15, .2]))),
    }
    return {**metrics, "checks": checks}


def record_frame(sim, sample, renderer, writer, name):
    frame, gt = sample.camera_frame, sample.gt_eval
    assert frame.step_index == sample.physics_step == sample.imu.step_index == gt.step_index
    assert frame.sim_time_s == gt.sim_time_s == sample.imu.sim_time_s == sample.sim_time_s
    assert frame.rgb.shape == (240, 424, 3) and frame.depth_m.shape == (240, 424)
    assert frame.rgb.shape[:2] == (sim.camera_cfg.height, sim.camera_cfg.width)
    assert frame.rgb.dtype == np.uint8 and frame.depth_m.dtype == np.float32
    assert np.isfinite(frame.depth_m[frame.valid_mask]).all() and frame.valid_mask.any()
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = gt.pos_world_m
    cam.distance, cam.azimuth, cam.elevation = 1.55, 115., -17.
    renderer.update_scene(sim.sensor_data, camera=cam)
    external = renderer.render()
    # 左侧第三人称评估视角，右侧是同一物理时刻的机载视觉。
    rgbd = np.vstack((frame.rgb, sim.camera.colorize_depth(frame)))
    video = np.hstack((external, rgbd))
    cv2.rectangle(video, (0, 0), (639, 35), (18, 28, 43), -1)
    cv2.putText(video, f"XZ2  |  {name}  |  t {sample.sim_time_s:.2f} s  |  "
                f"vx {gt.lin_vel_body_m_s[0]:+.2f} / {sample.cmd_vx:+.2f} m/s  |  "
                f"z {gt.pos_world_m[2]:.3f} m", (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .52, (236, 245, 255), 1, cv2.LINE_AA)
    writer.append_data(video)
    if sample.control_step in (150, 450, 850):
        path = SCREENSHOTS_DIR / f"xz2_{name}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(video, cv2.COLOR_RGB2BGR)):
            raise OSError(path)
    if sample.control_step == 450:
        np.savez_compressed(REPORTS_DIR / "rgbd_sample.npz", time_s=frame.sim_time_s,
                            rgb=frame.rgb, depth_m=frame.depth_m, K=frame.intrinsics.K,
                            T_body_optical=frame.T_body_optical,
                            points_body=sim.camera.depth_to_pointcloud(frame, stride=4, with_rgb=True),
                            gyro=sample.imu.ang_vel_body_rad_s, acc=sample.imu.lin_acc_body_m_s2,
                            imu_quat=sample.imu.quat_wxyz)
    return float(frame.valid_mask.mean())


def test_closed_loop(scene: str, schedule: list, logger: logging.Logger) -> dict:
    recording = scene == "robocon2027"
    cfg = yaml.safe_load((REPO_ROOT / "configs/sim2sim_xz2.yaml").read_text())
    camera_cfg = CameraConfig.from_yaml(REPO_ROOT / "configs/camera_d435i.yaml") if recording else None
    logger.info("[%d/3] %s，闭环控制 + RGB-D=%s", 3 if recording else 2, scene, recording)
    segments, valid_ratios = {}, []
    video_path = VIDEOS_DIR / "robocon2027_rgbd_preview.mp4"
    with ExitStack() as stack:
        sim = make_runner(cfg, scene, camera_cfg)
        stack.callback(sim.close)
        assert sim.policy_hz == 50 and sim.control_decimation == 4
        assert Path(sim.policy.meta.onnx_path) == REPO_ROOT / "inputs/policy.onnx"
        assert sim.model.nu == 12 and sim.model.nq == 19
        limits = np.array([sim.model.joint(n).range for n in sim.policy.meta.joint_names])
        teleop = KeyboardTeleop(sim.controller)
        if recording:
            renderer = mujoco.Renderer(sim.model, height=480, width=640, max_geom=4096)
            stack.callback(renderer.close)
            writer = stack.enter_context(
                imageio.get_writer(str(video_path), fps=25, codec="libx264", quality=8, macro_block_size=8)
            )
        log = stack.enter_context((REPORTS_DIR / f"{scene}.csv").open("w", newline=""))
        csv_out = csv.writer(log, lineterminator="\n")
        csv_out.writerow(["segment", *COLUMNS])
        expected_step = 0
        for name, seconds, command in schedule:
            rows = []
            if name.startswith("stop"):
                teleop.handle_keycode(ord(" "))
            else:
                sim.set_command(*command)
            for _ in range(seconds * 50):
                sample = sim.step_control()
                expected_step += 1
                gt = sample.gt_eval
                assert gt.FOR_EVALUATION_ONLY
                assert sample.control_step == expected_step and sample.physics_step == 4 * expected_step
                assert abs(sample.sim_time_s - expected_step * .02) < 1e-8
                assert (sample.cmd_vx, sample.cmd_vy, sample.cmd_wz) == command
                assert np.isfinite(sample.imu.lin_acc_body_m_s2).all()
                np.testing.assert_allclose(sample.imu.ang_vel_body_rad_s, gt.ang_vel_body_rad_s, atol=1e-9)
                np.testing.assert_allclose(sample.imu.quat_wxyz, gt.quat_world_wxyz, atol=1e-9)
                if expected_step == 1:
                    initial_q = sim.data.qpos.copy()
                    initial_v = sim.data.qvel.copy()
                has_frame = sample.camera_frame is not None
                assert has_frame == (recording and expected_step % 2 == 0)
                if has_frame:
                    valid_ratios.append(record_frame(sim, sample, renderer, writer, name))
                q = sample.joint_pos_policy
                margin = min(np.min(q - limits[:, 0]), np.min(limits[:, 1] - q))
                row = [sample.sim_time_s, sample.cmd_vx, sample.cmd_vy, sample.cmd_wz,
                       *gt.lin_vel_body_m_s[:2], gt.ang_vel_body_rad_s[2], *gt.pos_world_m,
                       *np.degrees(gt.rpy_rad), np.max(np.abs(sample.actuator_torques_nm)),
                       np.max(np.abs(sample.joint_vel_policy)), margin, int(has_frame)]
                rows.append(row)
                csv_out.writerow([name, *(f"{x:.9g}" for x in row)])
            result = metrics(rows, command)
            segments[name] = result
            logger.info("%s %s 指令=%s 均值=%s RMSE=%s 高度范围=%s", scene, name, command,
                        np.round(result["mean_body_twist"], 5), np.round(result["rmse_twist"], 5),
                        np.round(result["z_min_mean_max_m"], 5))
        assert not sim.data.warning.number.any()
        sim.set_command(.5, -.25, .3)
        teleop.handle_keycode(ord("R"))
        after = sim.step_control()
        assert after.control_step == 1 and not sim.controller.get_command_array().any()
        np.testing.assert_array_equal(sim.data.qpos, initial_q)
        np.testing.assert_array_equal(sim.data.qvel, initial_v)
        logger.info("%s 重置后首拍状态逐元素相等，警告计数=%s", scene, sim.data.warning.number)
    if recording:
        with imageio.get_reader(str(video_path)) as reader:
            assert reader.count_frames() == len(valid_ratios)
            assert reader.get_data(0).shape == (480, 640 + camera_cfg.width, 3) == (480, 1064, 3)
    return {
        "segments": segments, "steps_before_reset": expected_step,
        "reset_first_step_exact": True, "physics_warnings_before_reset": 0,
        "camera_frames": len(valid_ratios),
        "min_valid_fraction": min(valid_ratios, default=None),
        "video": str(video_path.relative_to(REPO_ROOT)) if recording else None,
    }


def draw_tracking_plot() -> None:
    data = np.genfromtxt(REPORTS_DIR / "flat.csv", names=True, delimiter=",")
    t = data["time_s"]
    # 使用系统已有中文字体，数值只读自本次 CSV。
    from matplotlib import font_manager
    chinese = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if chinese.is_file():
        font_manager.fontManager.addfont(str(chinese))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(chinese)).get_name()
    fig, axes = plt.subplots(4, 1, figsize=(11, 6.6), sharex=True)
    fig.subplots_adjust(left=.11, right=.98, bottom=.105, top=.86, hspace=.28)
    fig.text(.11, .925, "XZ2  平地速度跟踪与机身高度" if chinese.is_file() else "XZ2  Flat ground tracking",
             fontsize=16, weight="bold", color="#162d43")
    for ax, key, unit in zip(axes, ["vx", "vy", "wz", "z"], ["m/s", "m/s", "rad/s", "m"]):
        ax.set_axisbelow(True)
        ax.grid(color="#dce6eb", lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors="#435a69")
        ax.set_ylabel(f"{key} ({unit})", color="#162d43")
        ax.set_xticks(range(0, 37, 4))
        ax.set_xlim(0, 36)
        ax.plot(t, data[key], color="#007981", lw=1.25, label="实测" if chinese.is_file() else "Measured")
        if key != "z":
            ax.step(t, data["cmd_" + key], where="pre", color="#d45521", lw=1.5, linestyle="--",
                    label="指令" if chinese.is_file() else "Command")
        ax.margins(y=.15)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.15), ncol=2, frameon=False)
    axes[-1].set_xlabel("仿真时间 (s)" if chinese.is_file() else "Simulation time (s)")
    fig.savefig(SCREENSHOTS_DIR / "tracking.png", dpi=135)
    plt.close(fig)


def main() -> None:
    if not __debug__:
        raise RuntimeError("自测不可关闭断言")
    logger = setup_logger()
    path = REPORTS_DIR / "self_test_report.json"
    report = {
        "status": "running", "gl": os.environ["MUJOCO_GL"], "mujoco": mujoco.__version__,
        "sha256": {
            rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
            for rel in ("inputs/policy.onnx", "inputs/Robocon2027.xml",
                        "configs/sim2sim_xz2.yaml", "configs/camera_d435i.yaml")
        },
    }
    try:
        report["scenes"] = test_scenes_and_vision(logger)
        report["flat"] = test_closed_loop("flat", FLAT, logger)
        report["robocon2027"] = test_closed_loop("robocon2027", ARENA, logger)
        for scene in ("flat", "robocon2027"):
            for name, result in report[scene]["segments"].items():
                assert all(result["checks"].values()), (scene, name, result["checks"])
        draw_tracking_plot()
        report["status"] = "passed"
        logger.info("全部工况通过本项目筛查阈值。")
    except Exception:
        report["status"] = "failed"
        logger.exception("自测失败")
        raise
    finally:
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
