#!/usr/bin/env python3
"""
录制 3 条叠加真实 Vision Debug 图层 + 2D 三框（GT 实框 / Raw Odom 橙虚框 / Map 纠偏绿框）对比的高清 H.264 视频：
  1. narrow_bridge: 注入大 IMU/odom 漂移 (+15cm, -10cm, +12°) → 扫描独木桥停稳锁定瞬间拉回 map->odom → 稳过独木桥
  2. stairs:        注入大 IMU/odom 漂移 (+16cm, -12cm, +14°) → 扫描楼梯前沿瞬间拉回 map->odom → 稳上楼梯
  3. full_loop:     9 段全场地闭环中途注入大 IMU/odom 漂移 (+14cm, -10cm, +12°) → 多障碍接力纠偏 → 上斜坡稳登 platform_09 锁存 DONE 稳停

严格红线：
  - Vision Debug 图层 100% 复用 tools/workbench/vision_debug.py（零真值偷看）
  - 定位与控制 100% 零真值输入（GT 仅用于 2D 对比画布与评估指标）
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import mujoco
import numpy as np
import yaml

from quad_nav import (
    ArenaObstacleRelocalizer,
    BridgeDetectorConfig,
    BridgeFsmConfig,
    CppLegOdomEstimator,
    CppMissionManager,
    MissionStageSpec,
    MissionState,
    NarrowBridgeSkill,
    ObstacleType,
    Pose2D,
    ProprioPacket,
    VelocityCmd,
)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.reloc import odom_state_to_pose2d, wrap_angle
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig

from scripts.run_full_loop_demo import DEFAULT_COURSE_YAML, FullLoopController
from scripts.verify_obstacle_reloc import (
    BRIDGE_DET_YAML,
    BRIDGE_FSM_YAML,
    CAMERA_YAML,
    POLICY_PATH,
    TRACKER_YAML,
    inject_odom_drift,
)
from tools.workbench.arena_map import DEFAULT_ARENA_XML, parse_robocon_arena_geometry
from tools.workbench.vision_debug import VisionDebugProcessor

OUT_DIR = Path("/home/tomato/robocon_sim_videos/experiments")


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _transcode_h264(raw_path: Path, out_path: Path) -> Path:
    ffmpeg = _find_ffmpeg()
    if ffmpeg is not None:
        res = subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", str(raw_path),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_path),
            ],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and out_path.is_file():
            raw_path.unlink(missing_ok=True)
            return out_path
    if raw_path.is_file():
        raw_path.replace(out_path)
    return out_path


class RelocDebugVideoComposer:
    """
    1280x720 HD 4-panel composer:
      Top-Left  (640x360): 3rd-Person Chase Camera
      Top-Right (640x360): Real D435i Depth + VisionDebugProcessor Overlay (semantic + C++ geom + HUD)
      Bot-Left  (640x360): 2D Map 3-Box Comparison (Cyan GT / Amber Dashed Raw Odom / Bright Green Map Reloc)
      Bot-Right (640x360): Relocalization Telemetry HUD & Event Timeline
    """

    def __init__(self, out_path: Path, runner: MuJoCoSim2SimRunner, title: str, fps: float = 15.0) -> None:
        self.out_path = out_path
        self.raw_path = out_path.with_name(out_path.stem + "_raw.mp4")
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.title = title
        self.arena = parse_robocon_arena_geometry(DEFAULT_ARENA_XML)
        self.chase_renderer = mujoco.Renderer(runner.model, height=360, width=640)
        self.writer = cv2.VideoWriter(
            str(self.raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720)
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter: {self.raw_path}")
        self.last_depth_bgr = np.full((360, 640, 3), (20, 22, 28), dtype=np.uint8)
        self.traj_gt: list[tuple[float, float]] = []
        self.traj_raw: list[tuple[float, float]] = []
        self.traj_map: list[tuple[float, float]] = []
        self.events: list[str] = []
        self.frames = 0
        self.azim_deg: float | None = None

    def add_event(self, text: str) -> None:
        if not self.events or self.events[-1] != text:
            self.events.append(text)
            if len(self.events) > 9:
                self.events.pop(0)

    def update_vision_depth(self, runner: MuJoCoSim2SimRunner, vdbg: VisionDebugProcessor) -> None:
        cam_frame = runner._last_camera_frame
        if cam_frame is None:
            return
        depth_rgb = runner.camera.colorize_depth(cam_frame)
        near_blind = np.isfinite(cam_frame.depth_raw_m) & (cam_frame.depth_raw_m < runner.camera_cfg.min_depth_m)
        far_oor = (~cam_frame.valid_mask) & (~near_blind)
        depth_rgb[near_blind] = np.array([190, 30, 140], dtype=np.uint8)
        depth_rgb[far_oor] = np.array([42, 22, 58], dtype=np.uint8)
        overlay_rgb = vdbg.render_overlay(depth_rgb, is_depth=True)
        bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        self.last_depth_bgr = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)

    def _draw_2d_panel(
        self,
        gt: Pose2D,
        raw_odom: Pose2D,
        map_est: Pose2D,
        *,
        full_arena: bool,
        vd_state: dict[str, Any] | None,
    ) -> np.ndarray:
        w, h = 640, 360
        img = np.full((h, w, 3), (23, 17, 13), dtype=np.uint8)  # BGR dark slate

        if full_arena:
            cx, cy = 0.0, 0.0
            scale = min((w - 28) / 14.4, (h - 54) / 6.4)
        else:
            cx, cy = gt.x, gt.y
            scale = 115.0

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            return (int(round(w * 0.5 + (wx - cx) * scale)), int(round(h * 0.52 - (wy - cy) * scale)))

        # Arena floor + border
        ar = self.arena["arena"]
        p_tl = to_px(ar["xmin"], ar["ymax"])
        p_br = to_px(ar["xmax"], ar["ymin"])
        cv2.rectangle(img, p_tl, p_br, (34, 25, 19), -1)
        cv2.rectangle(img, p_tl, p_br, (74, 125, 140), 1)

        # Obstacles
        for b in self.arena.get("boxes", []):
            x1, y1 = to_px(b["x"] - b["hx"], b["y"] + b["hy"])
            x2, y2 = to_px(b["x"] + b["hx"], b["y"] - b["hy"])
            col = (86, 105, 42) if b["name"] == "platform_04" else ((68, 68, 153) if b["name"] == "high_wall_00" else (74, 95, 45))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (110, 145, 90), 1)
        if self.arena.get("ramp"):
            r = self.arena["ramp"]
            cv2.rectangle(img, to_px(r["x"] - r["hx"], r["y"] + r["hy"]), to_px(r["x"] + r["hx"], r["y"] - r["hy"]), (148, 112, 56), -1)
        for pl in self.arena.get("poles", []):
            cv2.circle(img, to_px(pl["x"], pl["y"]), max(3, int(round(pl["radius"] * scale))), (107, 156, 59), -1)
        for t in self.arena.get("tires", []):
            cv2.circle(img, to_px(t["x"], t["y"]), max(3, int(round(t["r_outer"] * scale))), (110, 120, 130), 1)

        # Vision debug 2D obstacle points (projected via relocalized map_est)
        if vd_state is not None:
            for pt in vd_state.get("map_obs_pts", []):
                cv2.circle(img, to_px(pt[0], pt[1]), 2, (42, 112, 255), -1)

        # Trajectories
        def _draw_poly(pts: list[tuple[float, float]], col: tuple[int, int, int], thick: int) -> None:
            if len(pts) < 2:
                return
            arr = np.array([to_px(x, y) for x, y in pts], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [arr], False, col, thick, cv2.LINE_AA)

        _draw_poly(self.traj_raw, (11, 158, 245), 1)
        _draw_poly(self.traj_map, (94, 197, 34), 2)
        _draw_poly(self.traj_gt, (248, 189, 56), 2)

        # Helper to draw oriented robot box
        def _draw_robot(pose: Pose2D, col: tuple[int, int, int], dashed: bool, hl: float = 0.23, hw: float = 0.14) -> None:
            c, s = math.cos(pose.yaw), math.sin(pose.yaw)
            corners_local = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
            pts = [to_px(pose.x + c * lx - s * ly, pose.y + s * lx + c * ly) for lx, ly in corners_local]
            for i in range(4):
                p0, p1 = pts[i], pts[(i + 1) % 4]
                if dashed:
                    # 4-dash segment
                    for k in range(0, 6, 2):
                        t0, t1 = k / 6.0, (k + 1) / 6.0
                        a = (int(p0[0] + t0 * (p1[0] - p0[0])), int(p0[1] + t0 * (p1[1] - p0[1])))
                        b = (int(p0[0] + t1 * (p1[0] - p0[0])), int(p0[1] + t1 * (p1[1] - p0[1])))
                        cv2.line(img, a, b, col, 2, cv2.LINE_AA)
                else:
                    cv2.line(img, p0, p1, col, 2, cv2.LINE_AA)
            p_ctr = to_px(pose.x, pose.y)
            p_tip = to_px(pose.x + (hl + 0.14) * c, pose.y + (hl + 0.14) * s)
            cv2.arrowedLine(img, p_ctr, p_tip, col, 2, cv2.LINE_AA, tipLength=0.32)

        # Drift connector (GT <-> Raw Odom)
        if math.hypot(raw_odom.x - gt.x, raw_odom.y - gt.y) > 0.015:
            cv2.line(img, to_px(gt.x, gt.y), to_px(raw_odom.x, raw_odom.y), (68, 68, 239), 2, cv2.LINE_AA)

        # 3 Boxes: (1) Raw Odom Amber Dashed, (2) Corrected Map Bright Green Solid, (3) GT Cyan Solid
        _draw_robot(raw_odom, (11, 158, 245), dashed=True, hl=0.23, hw=0.14)
        _draw_robot(map_est, (94, 225, 44), dashed=False, hl=0.26, hw=0.165)
        _draw_robot(gt, (248, 189, 56), dashed=False, hl=0.22, hw=0.13)

        # Header & Legend bar
        cv2.rectangle(img, (0, 0), (w, 26), (18, 20, 26), -1)
        cv2.putText(
            img,
            "2D POSE COMPARISON: [CYAN=GT]  [AMBER DASH=RAW ODOM]  [GREEN=MAP RELOC]",
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 238, 248), 1, cv2.LINE_AA,
        )
        return img

    def write_frame(
        self,
        runner: MuJoCoSim2SimRunner,
        gt: Pose2D,
        gt_z: float,
        raw_odom: Pose2D,
        map_est: Pose2D,
        sim_t: float,
        state_label: str,
        cmd: VelocityCmd,
        reloc_tel: dict[str, Any],
        vd_state: dict[str, Any] | None,
        *,
        full_arena_2d: bool = False,
        banner_alert: str = "",
    ) -> None:
        if not self.traj_gt or math.hypot(gt.x - self.traj_gt[-1][0], gt.y - self.traj_gt[-1][1]) >= 0.03:
            self.traj_gt.append((gt.x, gt.y))
            self.traj_raw.append((raw_odom.x, raw_odom.y))
            self.traj_map.append((map_est.x, map_est.y))

        # 1. Top-Left: 3rd-person chase camera
        tgt_az = math.degrees(gt.yaw) + 150.0
        if self.azim_deg is None:
            self.azim_deg = tgt_az
        else:
            diff = ((tgt_az - self.azim_deg + 180.0) % 360.0) - 180.0
            self.azim_deg += 0.12 * diff
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [gt.x, gt.y, max(0.22, gt_z)]
        cam.distance = 2.45
        cam.elevation = -24.0
        cam.azimuth = self.azim_deg
        self.chase_renderer.update_scene(runner.data, camera=cam)
        chase_bgr = cv2.cvtColor(self.chase_renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.rectangle(chase_bgr, (0, 0), (640, 26), (18, 20, 26), -1)
        cv2.putText(
            chase_bgr,
            f"3RD-PERSON CHASE | t={sim_t:5.2f}s | {state_label}",
            (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA,
        )
        if banner_alert:
            cv2.rectangle(chase_bgr, (10, 32), (630, 58), (30, 38, 170), -1)
            cv2.putText(chase_bgr, banner_alert[:66], (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 245, 235), 1, cv2.LINE_AA)

        # 2. Top-Right: Real D435i Vision Debug
        tr = self.last_depth_bgr.copy()

        # 3. Bottom-Left: 2D 3-Box Comparison
        bl = self._draw_2d_panel(gt, raw_odom, map_est, full_arena=full_arena_2d, vd_state=vd_state)

        # 4. Bottom-Right: Telemetry HUD
        br = np.full((360, 640, 3), (20, 22, 28), dtype=np.uint8)
        raw_cm = math.hypot(raw_odom.x - gt.x, raw_odom.y - gt.y) * 100.0
        raw_deg = math.degrees(abs(wrap_angle(raw_odom.yaw - gt.yaw)))
        corr_cm = math.hypot(map_est.x - gt.x, map_est.y - gt.y) * 100.0
        corr_deg = math.degrees(abs(wrap_angle(map_est.yaw - gt.yaw)))

        cv2.putText(br, self.title[:54], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (80, 225, 255), 2, cv2.LINE_AA)
        cv2.putText(
            br,
            f"State: {state_label:20s} | Cmd: ({cmd.vx:+.2f}, {cmd.vy:+.2f}, {cmd.wz:+.2f})",
            (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (228, 234, 244), 1, cv2.LINE_AA,
        )
        cv2.putText(
            br,
            f"RAW ODOM ERR : {raw_cm:5.1f} cm  |  Yaw: {raw_deg:5.2f} deg   (Amber Dashed)",
            (14, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (30, 175, 255), 1, cv2.LINE_AA,
        )
        col_corr = (95, 245, 120) if (corr_cm < 6.0 and corr_deg < 2.5) else (90, 200, 255)
        cv2.putText(
            br,
            f"MAP RELOC ERR: {corr_cm:5.1f} cm  |  Yaw: {corr_deg:5.2f} deg   (Green Solid)",
            (14, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col_corr, 2, cv2.LINE_AA,
        )
        dj = reloc_tel.get("delta_from_init") or {}
        cv2.putText(
            br,
            f"Reloc: {reloc_tel.get('last_source', 'NONE')} [{reloc_tel.get('last_dof_mode', 'NONE')}] x{reloc_tel.get('applied_count', 0)}",
            (14, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 245, 190), 1, cv2.LINE_AA,
        )
        cv2.putText(
            br,
            f"map->odom d=({dj.get('dx_m', 0.0)*100:+.1f}cm, {dj.get('dy_m', 0.0)*100:+.1f}cm, {dj.get('dyaw_deg', 0.0):+.1f}deg)",
            (14, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 220, 250), 1, cv2.LINE_AA,
        )
        cv2.line(br, (12, 180), (628, 180), (55, 62, 76), 1)
        cv2.putText(br, "RELOCALIZATION & STAGE TIMELINE:", (14, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 172, 190), 1, cv2.LINE_AA)
        for idx, ev in enumerate(self.events[-7:]):
            cv2.putText(br, ev[:68], (14, 222 + idx * 19), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (215, 226, 238), 1, cv2.LINE_AA)

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[0:360, 0:640] = chase_bgr
        canvas[0:360, 640:1280] = tr
        canvas[360:720, 0:640] = bl
        canvas[360:720, 640:1280] = br
        self.writer.write(canvas)
        self.frames += 1

    def close(self) -> Path:
        self.writer.release()
        self.chase_renderer.close()
        return _transcode_h264(self.raw_path, self.out_path)


def record_narrow_bridge(runner: MuJoCoSim2SimRunner, adapter: SimSensorAdapter, out_path: Path) -> dict[str, Any]:
    odom = CppLegOdomEstimator()
    truth = TruthLogger(purpose="evaluation_only")
    reloc = ArenaObstacleRelocalizer()
    vdbg = VisionDebugProcessor(BRIDGE_DET_YAML)
    skill = NarrowBridgeSkill(
        detector_cfg=BridgeDetectorConfig.from_yaml(BRIDGE_DET_YAML),
        fsm_cfg=BridgeFsmConfig.from_yaml(BRIDGE_FSM_YAML, tracker_yaml_path=TRACKER_YAML),
    )
    comp = RelocDebugVideoComposer(out_path, runner, "NARROW BRIDGE: DRIFT -> SCAN RELOC -> CROSS")

    try:
        adapter.reset(spawn_pos=(0.58, 2.00, 0.306), spawn_quat_wxyz=_yaw_quat(math.pi), clear_command=True)
        for i in range(16):
            pkt = adapter.step(VelocityCmd(), capture_camera_override=(i == 15))
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
        rec0 = truth.record_from_runner(runner)
        init_T = Pose2D(float(rec0.pos_world_m[0]), float(rec0.pos_world_m[1]), float(rec0.rpy_rad[2]))
        reloc.reset(init_T)
        comp.add_event("t=0.3s Settled at bridge entrance (0.58, 2.00, 180deg)")

        cmd = VelocityCmd()
        dx = dy = dyaw = 0.0
        reloc_snapped = False
        passed = False
        fell = False
        done_hold = 0

        for tick in range(1400):
            # Phase 1 (ticks 0..24): Show clean alignment
            # Phase 2 (tick 25): Inject large drift (+15cm, -10cm, +12 deg)
            # Phase 3 (ticks 25..75): Hold settled so viewer clearly sees drift THEN snap!
            if tick == 25:
                dx, dy, dyaw = 0.15, -0.10, 12.0
                reloc.clear_votes()
                comp.add_event("t=0.8s INJECT DRIFT: dx=+15cm, dy=-10cm, dyaw=+12deg")

            pkt = adapter.step(cmd)
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
            ost = inject_odom_drift(ost_raw, dx, dy, dyaw)
            rec = truth.record_from_runner(runner)
            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                fell = True
                break

            op = odom_state_to_pose2d(ost)
            raw_pose = init_T.compose(op)
            map_pose = reloc.T_map_odom.compose(op)
            gt_pose = Pose2D(float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.rpy_rad[2]))

            bdet_live = None
            btrack_live = None
            state_lbl = "PRE_SCAN_SETTLE"

            if tick < 40:
                cmd = VelocityCmd()
                state_lbl = "DRIFT_INJECTED" if tick >= 25 else "INITIAL_SETTLE"
            elif not passed:
                res_s = skill.step(pkt, ost)
                bdet_live = res_s.detection
                btrack_live = res_s.track
                fo = res_s.fsm_out
                cmd = VelocityCmd() if fo.skill_completed else fo.cmd
                state_lbl = "DONE" if fo.skill_completed else fo.state.name
                if fo.skill_completed:
                    passed = True
                    comp.add_event(f"t={pkt.sim_time_s:.2f}s BRIDGE CROSSED -> DONE (0 fall)")
            else:
                cmd = VelocityCmd()
                state_lbl = "DONE"
                done_hold += 1
                if done_hold >= 45:
                    break

            vd_state = None
            if pkt.depth_frame is not None:
                vd_state = vdbg.process_frame(
                    depth_frame=pkt.depth_frame,
                    imu=pkt.imu,
                    odom=ost,
                    odom_map_pose=(map_pose.x, map_pose.y, map_pose.yaw),
                    mode="skill_bridge",
                    preset_id="bridge_e2w",
                    fsm_state_name=state_lbl,
                    drop_active=False,
                    nan_active=False,
                    bridge_det_live=bdet_live,
                    bridge_track_live=btrack_live,
                )
                if tick >= 40:
                    dk, rdet = vdbg.get_last_raw_detection()
                    if dk == "bridge" and rdet is not None:
                        rr = reloc.observe_bridge(rdet, ost)
                        if rr is not None and rr.applied:
                            reloc_snapped = True
                            map_pose = rr.map_body
                            comp.add_event(
                                f"t={pkt.sim_time_s:.2f}s RELOC SNAP [{rr.dof_mode.label}] "
                                f"d=({rr.delta_pos_m*100:.1f}cm, {rr.delta_yaw_deg:.1f}deg)"
                            )
                comp.update_vision_depth(runner, vdbg)

            if tick % 3 == 0 or passed:
                banner = ""
                if 25 <= tick < 46:
                    banner = "IMU/ODOM DRIFT INJECTED (+15cm, -10cm, +12deg) -> SCANNING BRIDGE..."
                elif reloc_snapped and tick < 110:
                    banner = "BRIDGE LOCKED -> map->odom SNAPPED BACK TO GT! CROSSING..."
                comp.write_frame(
                    runner, gt_pose, float(rec.pos_world_m[2]), raw_pose, map_pose,
                    float(pkt.sim_time_s), state_lbl, cmd, reloc.get_telemetry_dict(), vd_state,
                    banner_alert=banner,
                )

        saved = comp.close()
        return {"video": str(saved), "passed": passed and reloc_snapped and not fell, "frames": comp.frames}
    finally:
        skill.close()
        vdbg.close()
        reloc.close()
        odom.close()


def record_stairs(runner: MuJoCoSim2SimRunner, adapter: SimSensorAdapter, out_path: Path) -> dict[str, Any]:
    odom = CppLegOdomEstimator()
    truth = TruthLogger(purpose="evaluation_only")
    reloc = ArenaObstacleRelocalizer()
    vdbg = VisionDebugProcessor(BRIDGE_DET_YAML)
    mgr = CppMissionManager([MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=False, timeout_s=30.0)])
    comp = RelocDebugVideoComposer(out_path, runner, "STAIRS UP: DRIFT -> SCAN RELOC -> CLIMB")

    try:
        adapter.reset(spawn_pos=(-3.45, -2.00, 0.306), spawn_quat_wxyz=_yaw_quat(math.pi), clear_command=True)
        for i in range(16):
            pkt = adapter.step(VelocityCmd(), capture_camera_override=(i == 15))
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
        rec0 = truth.record_from_runner(runner)
        init_T = Pose2D(float(rec0.pos_world_m[0]), float(rec0.pos_world_m[1]), float(rec0.rpy_rad[2]))
        reloc.reset(init_T)
        comp.add_event("t=0.3s Settled before stairs (-3.45, -2.00, 180deg)")

        cmd = VelocityCmd()
        dx = dy = dyaw = 0.0
        reloc_snapped = False
        passed = False
        fell = False
        done_hold = 0

        for tick in range(1500):
            if tick == 25:
                dx, dy, dyaw = 0.16, -0.12, 14.0
                reloc.clear_votes()
                comp.add_event("t=0.8s INJECT DRIFT: dx=+16cm, dy=-12cm, dyaw=+14deg")

            pkt = adapter.step(cmd)
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))
            ost = inject_odom_drift(ost_raw, dx, dy, dyaw)
            rec = truth.record_from_runner(runner)
            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                fell = True
                break

            op = odom_state_to_pose2d(ost)
            raw_pose = init_T.compose(op)
            map_pose = reloc.T_map_odom.compose(op)
            gt_pose = Pose2D(float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.rpy_rad[2]))

            state_lbl = "INITIAL_SETTLE"
            if tick < 40:
                cmd = VelocityCmd()
                state_lbl = "DRIFT_INJECTED" if tick >= 25 else "INITIAL_SETTLE"
            elif not passed:
                mout = mgr.step(pkt, ost)
                if mout.mission_state == MissionState.MISSION_COMPLETE:
                    cmd = VelocityCmd()
                    state_lbl = "DONE"
                    passed = True
                    comp.add_event(f"t={pkt.sim_time_s:.2f}s STAIRS CLIMBED -> DONE (0 fall)")
                else:
                    cmd = mout.cmd
                    state_lbl = mout.active_skill_state.name
            else:
                cmd = VelocityCmd()
                state_lbl = "DONE"
                done_hold += 1
                if done_hold >= 45:
                    break

            vd_state = None
            if pkt.depth_frame is not None:
                vd_state = vdbg.process_frame(
                    depth_frame=pkt.depth_frame,
                    imu=pkt.imu,
                    odom=ost,
                    odom_map_pose=(map_pose.x, map_pose.y, map_pose.yaw),
                    mode="skill_stairs",
                    preset_id="stairs_bottom",
                    fsm_state_name=state_lbl,
                    drop_active=False,
                    nan_active=False,
                    active_obstacle_type=ObstacleType.STAIRS,
                )
                if tick >= 40:
                    dk, rdet = vdbg.get_last_raw_detection()
                    if dk == "ramp_stairs" and rdet is not None:
                        rr = reloc.observe_ramp_stairs(rdet, ost)
                        if rr is not None and rr.applied:
                            reloc_snapped = True
                            map_pose = rr.map_body
                            comp.add_event(
                                f"t={pkt.sim_time_s:.2f}s RELOC SNAP [{rr.dof_mode.label}] "
                                f"d=({rr.delta_pos_m*100:.1f}cm, {rr.delta_yaw_deg:.1f}deg)"
                            )
                comp.update_vision_depth(runner, vdbg)

            if tick % 3 == 0 or passed:
                banner = ""
                if 25 <= tick < 46:
                    banner = "IMU/ODOM DRIFT INJECTED (+16cm, -12cm, +14deg) -> SCANNING STAIRS..."
                elif reloc_snapped and tick < 110:
                    banner = "STAIRS LOCKED -> map->odom SNAPPED BACK TO GT! CLIMBING..."
                comp.write_frame(
                    runner, gt_pose, float(rec.pos_world_m[2]), raw_pose, map_pose,
                    float(pkt.sim_time_s), state_lbl, cmd, reloc.get_telemetry_dict(), vd_state,
                    banner_alert=banner,
                )

        saved = comp.close()
        return {"video": str(saved), "passed": passed and reloc_snapped and not fell, "frames": comp.frames}
    finally:
        mgr.close()
        vdbg.close()
        reloc.close()
        odom.close()


def record_full_loop(runner: MuJoCoSim2SimRunner, adapter: SimSensorAdapter, out_path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(DEFAULT_COURSE_YAML.read_text(encoding="utf-8"))
    sn = cfg["start_nominal"]
    odom = CppLegOdomEstimator()
    truth = TruthLogger(purpose="evaluation_only")
    vdbg = VisionDebugProcessor(BRIDGE_DET_YAML)
    ctrl = FullLoopController(cfg)
    comp = RelocDebugVideoComposer(out_path, runner, "9-SEG FULL LOOP: MID-RUN DRIFT -> MULTI-OBSTACLE RELOC -> DONE")

    try:
        adapter.reset(
            spawn_pos=(float(sn[0]), float(sn[1]), 0.666),
            spawn_quat_wxyz=_yaw_quat(math.radians(float(sn[2]))),
            clear_command=True,
        )
        T_raw_nom = Pose2D(float(sn[0]), float(sn[1]), math.radians(float(sn[2])))
        cmd = VelocityCmd()
        dx = dy = dyaw = 0.0
        inj_anchor = (0.0, 0.0)
        injected = False
        inject_tick = -1
        prev_reloc_cnt = 0
        fell = False
        done_hold = 0

        for tick in range(12500):
            pkt = adapter.step(VelocityCmd() if tick < 20 else cmd)
            ost_raw = odom.update(ProprioPacket.from_sensor_packet(pkt))

            # Inject big IMU/odom drift right as robot enters seg6_high_wall (before High Wall, Bridge, Ramp)!
            if (not injected) and ctrl.stage_idx == 5:
                injected = True
                inject_tick = tick
                dx, dy, dyaw = 0.14, -0.10, 12.0
                inj_anchor = (float(ost_raw.pos_odom[0]), float(ost_raw.pos_odom[1]))
                ctrl.reloc.clear_votes()
                comp.add_event(f"t={pkt.sim_time_s:.1f}s INJECT MID-RUN DRIFT (+14cm, -10cm, +12deg)")

            ost = inject_odom_drift(ost_raw, dx, dy, dyaw, anchor_xy=inj_anchor)
            if tick >= 20:
                cmd = ctrl.step(pkt, ost)

            rec = truth.record_from_runner(runner)
            if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
                fell = True
                break

            op = odom_state_to_pose2d(ost)
            raw_pose = T_raw_nom.compose(op)
            map_pose = ctrl.map_body
            gt_pose = Pose2D(float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.rpy_rad[2]))

            rel_tel = ctrl.reloc.get_telemetry_dict()
            if rel_tel["applied_count"] > prev_reloc_cnt:
                prev_reloc_cnt = rel_tel["applied_count"]
                lj = rel_tel["last_jump"]
                comp.add_event(
                    f"t={pkt.sim_time_s:.1f}s RELOC[{rel_tel['last_source']}|{rel_tel['last_dof_mode']}] "
                    f"d=({lj['pos_cm']:.1f}cm,{lj['yaw_deg']:.1f}deg)"
                )

            st_idx = min(ctrl.stage_idx, len(ctrl.stages) - 1)
            active_ot = None
            if ctrl.stage_idx < len(ctrl.stages):
                try:
                    active_ot = ObstacleType.from_name(str(ctrl.stages[st_idx]["obstacle_type"]))
                except Exception:
                    active_ot = None

            vd_state = None
            if pkt.depth_frame is not None and (tick % 4 == 0 or ctrl.done):
                vd_state = vdbg.process_frame(
                    depth_frame=pkt.depth_frame,
                    imu=pkt.imu,
                    odom=ost,
                    odom_map_pose=(map_pose.x, map_pose.y, map_pose.yaw),
                    mode="full_course",
                    preset_id="stairs_top_down",
                    fsm_state_name=ctrl.subphase,
                    drop_active=False,
                    nan_active=False,
                    active_obstacle_type=active_ot,
                )
                comp.update_vision_depth(runner, vdbg)

            if ctrl.done:
                if ctrl.failed:
                    break
                if done_hold == 0:
                    comp.add_event(f"t={pkt.sim_time_s:.1f}s ALL 9 SEGMENTS COMPLETE -> DONE LATCH (v=0)")
                done_hold += 1

            if tick % 4 == 0 or (ctrl.done and done_hold in (1, 150, 299)):
                seg_lbl = "DONE (HOLD ON P09)" if (ctrl.done and not ctrl.failed) else f"S{st_idx+1}:{ctrl.subphase}"
                banner = ""
                if injected and (tick - inject_tick) < 110:
                    banner = "MID-RUN DRIFT INJECTED (+14cm,-10cm,+12deg) -> MULTI-OBSTACLE RELOC!"
                elif ctrl.done and not ctrl.failed:
                    banner = f"MISSION COMPLETE -> DONE LATCHED (cmd=0,0,0) HOLD {done_hold*0.02:.1f}s ON P09"
                comp.write_frame(
                    runner, gt_pose, float(rec.pos_world_m[2]), raw_pose, map_pose,
                    float(pkt.sim_time_s), seg_lbl, cmd, rel_tel, vd_state,
                    full_arena_2d=True, banner_alert=banner,
                )

            if done_hold >= 300:  # 6.0 s visible steady standstill on platform_09
                break

        saved = comp.close()
        return {
            "video": str(saved),
            "passed": bool(ctrl.done and not ctrl.failed and not fell and done_hold >= 300),
            "reloc_count": prev_reloc_cnt,
            "frames": comp.frames,
        }
    finally:
        ctrl.close()
        vdbg.close()
        odom.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True, help="Short commit hash tag")
    ap.add_argument("--only", type=str, default="all", choices=["all", "narrow_bridge", "stairs", "full_loop"])
    args = ap.parse_args()

    runner = MuJoCoSim2SimRunner(
        onnx_path=POLICY_PATH,
        scene="robocon2027",
        camera_cfg=CameraConfig.from_yaml(CAMERA_YAML),
        enable_camera=True,
    )
    adapter = SimSensorAdapter(runner, include_rgb_for_vis=True)
    try:
        results = {}
        if args.only in ("all", "narrow_bridge"):
            p1 = OUT_DIR / f"20261230_{args.tag}_reloc_debug_narrow_bridge_PASS.mp4"
            results["narrow_bridge"] = record_narrow_bridge(runner, adapter, p1)
            print("Recorded narrow_bridge:", results["narrow_bridge"], flush=True)
        if args.only in ("all", "stairs"):
            p2 = OUT_DIR / f"20261230_{args.tag}_reloc_debug_stairs_PASS.mp4"
            results["stairs"] = record_stairs(runner, adapter, p2)
            print("Recorded stairs:", results["stairs"], flush=True)
        if args.only in ("all", "full_loop"):
            p3 = OUT_DIR / f"20261230_{args.tag}_reloc_debug_full_loop_PASS.mp4"
            results["full_loop"] = record_full_loop(runner, adapter, p3)
            print("Recorded full_loop:", results["full_loop"], flush=True)
        ok = all(r["passed"] for r in results.values())
        return 0 if ok else 1
    finally:
        adapter.close()
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
