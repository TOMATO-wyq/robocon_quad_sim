"""
独立视觉与传感器接口模块（与 RL 运动控制完全解耦）。

功能覆盖：
1. 可配置前向深度相机 (ForwardDepthCamera):
   - RGB 图像输出 (uint8 [H, W, 3])
   - 米制光轴深度图输出 (float32 [H, W]，单位 m，超量程严格置 NaN)
   - 精确针孔相机内参 K 与水平/垂直 FOV 计算
   - 相对机身 6-DoF 外参 (T_body_optical，支持安装位置/高度、俯仰角、FOV、分辨率配置与在线重配)
   - 深度实时伪彩可视化 (colorize_depth / show_realtime_window)
   - 深度转 3D 点云 (支持 optical 相机光学系与 body 机体系，可选带 RGB 颜色)
   - C 方案预留接口 (64×64 低分辨率深度图重采样输出，A 方案绝不输入策略网络)
2. 机载 IMU 读取器 (ImuReader):
   - 机体系三轴角速度、三轴比力加速度、姿态四元数、重力投影，带严格同步仿真时间戳
3. 显式隔离的真值评估读取器 (GroundTruthEvaluator):
   - FOR_EVALUATION_ONLY = True：仅用于测试评估指标（机身高度、真实速度跟踪误差、欧拉角统计）
   - 严禁传入 RL 策略观测构建、定位或运动控制指令生成模块！
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
import yaml


def _euler_zyx_to_rot(roll_rad: float, pitch_down_rad: float, yaw_rad: float) -> np.ndarray:
    """
    机体系安装旋转矩阵 R_{body <- mount} = Rz(yaw) @ Ry(pitch_down) @ Rx(roll)
    机体系约定: +X 前, +Y 左, +Z 上；pitch_down > 0 表示绕 +Y 轴使镜头向下俯视。
    """
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_down_rad), math.sin(pitch_down_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


# 光学相机系 (+X 右, +Y 下, +Z 前) 到水平机身安装系 (+X 前, +Y 左, +Z 上) 的固定旋转
_R_MOUNT_FROM_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# MuJoCo/OpenGL 相机系 (+X 右, +Y 上, -Z 前) 到光学相机系 (+X 右, +Y 下, +Z 前) 的固定旋转
_R_OPTICAL_FROM_MJCAM = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fovy_deg: float
    fovx_deg: float
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_fovy(cls, width: int, height: int, fovy_deg: float) -> "CameraIntrinsics":
        if width <= 0 or height <= 0:
            raise ValueError(f"相机分辨率必须为正整数: {width}x{height}")
        if not math.isfinite(fovy_deg) or not (1.0 < fovy_deg < 175.0):
            raise ValueError(f"垂直视场角 fovy_deg 必须为 (1, 175) 度内的有限实数: {fovy_deg}")
        fovy_rad = math.radians(float(fovy_deg))
        fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
        fx = fy  # OpenGL/MuJoCo 透视投影为正方形像素
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        fovx_deg = math.degrees(2.0 * math.atan((width / 2.0) / fx))
        return cls(
            width=int(width),
            height=int(height),
            fovy_deg=float(fovy_deg),
            fovx_deg=float(fovx_deg),
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
        )


@dataclass(frozen=True)
class CameraExtrinsics:
    """相机相对机器人机身的 6-DoF 安装外参（默认对齐 XZ2 实机 D435i：STL 顶板前框上沿前 12cm、上 4cm、下倾 20°）。"""

    mount_pos_body_m: tuple[float, float, float] = (0.2800, 0.0, 0.1050)
    roll_deg: float = 0.0
    pitch_down_deg: float = 20.0
    yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        if len(self.mount_pos_body_m) != 3 or not all(
            math.isfinite(float(v)) for v in self.mount_pos_body_m
        ):
            raise ValueError(f"mount_pos_body_m 必须包含 3 个有限实数: {self.mount_pos_body_m}")
        for fname, val in (
            ("roll_deg", self.roll_deg),
            ("pitch_down_deg", self.pitch_down_deg),
            ("yaw_deg", self.yaw_deg),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"相机姿态外参 {fname} 必须为有限实数: {val}")

    @property
    def mount_height_m(self) -> float:
        """相对机身参考中心的安装高度 z (m)。"""
        return float(self.mount_pos_body_m[2])

    @property
    def R_body_optical(self) -> np.ndarray:
        r_bm = _euler_zyx_to_rot(
            math.radians(self.roll_deg),
            math.radians(self.pitch_down_deg),
            math.radians(self.yaw_deg),
        )
        return r_bm @ _R_MOUNT_FROM_OPTICAL

    @property
    def T_body_optical(self) -> np.ndarray:
        """4x4 齐次变换矩阵：将光学系点 p_opt 变换到机体系 p_body = T_body_optical @ p_opt。"""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R_body_optical
        T[:3, 3] = np.asarray(self.mount_pos_body_m, dtype=np.float64)
        return T

    @property
    def T_optical_body(self) -> np.ndarray:
        return np.linalg.inv(self.T_body_optical)

    @property
    def R_body_mjcam(self) -> np.ndarray:
        return self.R_body_optical @ _R_OPTICAL_FROM_MJCAM

    def to_mujoco_pos_xyaxes(self) -> tuple[str, str]:
        pos_s = f"{self.mount_pos_body_m[0]:.6f} {self.mount_pos_body_m[1]:.6f} {self.mount_pos_body_m[2]:.6f}"
        r = self.R_body_mjcam
        x_axis = r[:, 0]
        y_axis = r[:, 1]
        xy_s = (
            f"{x_axis[0]:.6f} {x_axis[1]:.6f} {x_axis[2]:.6f} "
            f"{y_axis[0]:.6f} {y_axis[1]:.6f} {y_axis[2]:.6f}"
        )
        return pos_s, xy_s

    def to_mujoco_quat_wxyz(self) -> np.ndarray:
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.R_body_mjcam.reshape(-1))
        return quat


@dataclass
class CameraConfig:
    name: str = "front_depth_cam"
    width: int = 424
    height: int = 240
    fovy_deg: float = 58.0
    min_depth_m: float = 0.28
    max_depth_m: float = 3.50
    fps: float = 25.0
    extrinsics: CameraExtrinsics = field(default_factory=CameraExtrinsics)
    c_scheme_enabled: bool = True
    c_scheme_width: int = 64
    c_scheme_height: int = 64
    c_scheme_clip_max_m: float = 2.0

    def __post_init__(self) -> None:
        CameraIntrinsics.from_fovy(self.width, self.height, self.fovy_deg)
        if (
            not math.isfinite(self.min_depth_m)
            or not math.isfinite(self.max_depth_m)
            or not (0.0 < self.min_depth_m < self.max_depth_m)
        ):
            raise ValueError("深度范围须为正、有限、递增")
        if not math.isfinite(self.fps) or not (0.0 < self.fps):
            raise ValueError("fps 必须为正有限数")
        if self.c_scheme_enabled and (
            min(self.c_scheme_width, self.c_scheme_height) < 1
            or not math.isfinite(self.c_scheme_clip_max_m)
            or self.c_scheme_clip_max_m <= self.min_depth_m
        ):
            raise ValueError("无效的 C 方案预览分辨率或深度上限")

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "CameraConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        cam = raw.get("camera", raw)
        ext = cam.get("extrinsics", {})
        c_cfg = cam.get("c_scheme_preview", {})
        pos_raw = ext.get("mount_pos_body_m", [0.2800, 0.0, 0.1050])
        if len(pos_raw) != 3:
            raise ValueError(f"mount_pos_body_m 必须包含 3 个数值: {pos_raw}")
        pos = tuple(float(x) for x in pos_raw)
        return cls(
            name=str(cam.get("name", "front_depth_cam")),
            width=int(cam.get("width", 424)),
            height=int(cam.get("height", 240)),
            fovy_deg=float(cam.get("fovy_deg", 58.0)),
            min_depth_m=float(cam.get("min_depth_m", 0.28)),
            max_depth_m=float(cam.get("max_depth_m", 3.50)),
            fps=float(cam.get("fps", 25.0)),
            extrinsics=CameraExtrinsics(
                mount_pos_body_m=(pos[0], pos[1], pos[2]),
                roll_deg=float(ext.get("roll_deg", 0.0)),
                pitch_down_deg=float(ext.get("pitch_down_deg", 20.0)),
                yaw_deg=float(ext.get("yaw_deg", 0.0)),
            ),
            c_scheme_enabled=bool(c_cfg.get("enabled", True)),
            c_scheme_width=int(c_cfg.get("width", 64)),
            c_scheme_height=int(c_cfg.get("height", 64)),
            c_scheme_clip_max_m=float(c_cfg.get("clip_max_m", 2.0)),
        )


@dataclass
class CameraFrame:
    """单帧同步视觉数据包。"""

    sim_time_s: float
    step_index: int
    rgb: np.ndarray                         # uint8 [H, W, 3]
    depth_m: np.ndarray                     # float32 [H, W]，有效米制深度，超量程为 NaN
    depth_raw_m: np.ndarray                 # float32 [H, W]，未裁剪原始米制深度
    valid_mask: np.ndarray                  # bool [H, W]
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics
    T_body_optical: np.ndarray              # float64 [4, 4]
    depth_64x64_c_scheme: np.ndarray | None # float32 [64, 64]，仅预留给未来 C 方案


class ForwardDepthCamera:
    """
    独立可配置前向深度相机模块（MuJoCo 离屏渲染，支持有头/无头 EGL 运行）。
    与 RL 控制完全解耦：不修改机器人控制状态，也不将深度图送入 A 方案策略。
    """

    def __init__(self, mj_model: mujoco.MjModel, config: CameraConfig | None = None) -> None:
        self.model = mj_model
        self.cfg = config if config is not None else CameraConfig()
        self._preview_windows: set[str] = set()
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self.cfg.name)
        if self.cam_id < 0:
            raise ValueError(f"MuJoCo 模型中未找到相机 '{self.cfg.name}'，请通过 SceneComposer 自动挂载相机")

        self.intrinsics = CameraIntrinsics.from_fovy(self.cfg.width, self.cfg.height, self.cfg.fovy_deg)
        # 关闭离屏多重采样 (MSAA offsamples=0)，避免 OpenGL 深度缓冲解析偏移 0.375 像素导致点云亚像素倾斜误差
        self.model.vis.quality.offsamples = 0
        self._apply_camera_params_to_model()
        self._renderer = mujoco.Renderer(self.model, height=self.cfg.height, width=self.cfg.width)

    def _apply_camera_params_to_model(self) -> None:
        # MuJoCo 的近远裁剪面以场景 extent 为单位，将近面压至 <=0.002 m，防止贴近镜头的近障被近裁剪面穿透泄露后方背景，同时在有效量程内维持亚毫米级深度缓冲精度。
        vis = self.model.vis
        extent = max(1e-6, float(self.model.stat.extent))
        vis.map.znear = min(vis.map.znear, min(0.002, self.cfg.min_depth_m * 0.5) / extent)
        vis.map.zfar = max(vis.map.zfar, self.cfg.max_depth_m * 2 / extent)
        vis.global_.offwidth = max(vis.global_.offwidth, self.cfg.width)
        vis.global_.offheight = max(vis.global_.offheight, self.cfg.height)
        self.model.cam_pos[self.cam_id] = np.asarray(self.cfg.extrinsics.mount_pos_body_m, dtype=np.float64)
        self.model.cam_quat[self.cam_id] = self.cfg.extrinsics.to_mujoco_quat_wxyz()
        self.model.cam_fovy[self.cam_id] = float(self.cfg.fovy_deg)

    def reconfigure(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        fovy_deg: float | None = None,
        mount_height_m: float | None = None,
        mount_pos_body_m: tuple[float, float, float] | None = None,
        pitch_down_deg: float | None = None,
        roll_deg: float | None = None,
        yaw_deg: float | None = None,
        min_depth_m: float | None = None,
        max_depth_m: float | None = None,
    ) -> None:
        """支持运行时在线调整分辨率、安装高度、俯仰角、FOV 与深度量程。"""
        new_w = int(width) if width is not None else self.cfg.width
        new_h = int(height) if height is not None else self.cfg.height
        new_fov = float(fovy_deg) if fovy_deg is not None else self.cfg.fovy_deg

        old_pos = self.cfg.extrinsics.mount_pos_body_m
        if mount_pos_body_m is not None:
            new_pos = (float(mount_pos_body_m[0]), float(mount_pos_body_m[1]), float(mount_pos_body_m[2]))
        elif mount_height_m is not None:
            new_pos = (old_pos[0], old_pos[1], float(mount_height_m))
        else:
            new_pos = old_pos

        new_ext = CameraExtrinsics(
            mount_pos_body_m=new_pos,
            roll_deg=float(roll_deg) if roll_deg is not None else self.cfg.extrinsics.roll_deg,
            pitch_down_deg=float(pitch_down_deg) if pitch_down_deg is not None else self.cfg.extrinsics.pitch_down_deg,
            yaw_deg=float(yaw_deg) if yaw_deg is not None else self.cfg.extrinsics.yaw_deg,
        )

        resize_needed = (new_w != self.cfg.width) or (new_h != self.cfg.height)
        self.cfg = CameraConfig(
            name=self.cfg.name,
            width=new_w,
            height=new_h,
            fovy_deg=new_fov,
            min_depth_m=float(min_depth_m) if min_depth_m is not None else self.cfg.min_depth_m,
            max_depth_m=float(max_depth_m) if max_depth_m is not None else self.cfg.max_depth_m,
            fps=self.cfg.fps,
            extrinsics=new_ext,
            c_scheme_enabled=self.cfg.c_scheme_enabled,
            c_scheme_width=self.cfg.c_scheme_width,
            c_scheme_height=self.cfg.c_scheme_height,
            c_scheme_clip_max_m=self.cfg.c_scheme_clip_max_m,
        )
        self.intrinsics = CameraIntrinsics.from_fovy(self.cfg.width, self.cfg.height, self.cfg.fovy_deg)
        self._apply_camera_params_to_model()
        if resize_needed:
            self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=self.cfg.height, width=self.cfg.width)

    def _build_c_scheme_64x64(self, depth_raw_m: np.ndarray) -> np.ndarray:
        """生成 C 方案预留的 64×64 米制截断深度图（不送入 A 方案网络）。"""
        clipped = np.clip(depth_raw_m, self.cfg.min_depth_m, self.cfg.c_scheme_clip_max_m).astype(np.float32)
        resized = cv2.resize(
            clipped,
            (self.cfg.c_scheme_width, self.cfg.c_scheme_height),
            interpolation=cv2.INTER_AREA,
        )
        return resized.astype(np.float32)

    def capture(self, mj_data: mujoco.MjData, step_index: int = 0) -> CameraFrame:
        """与当前物理状态严格同步采集一帧 RGB + 米制深度图。"""
        sim_time = float(mj_data.time)
        mujoco.mj_camlight(self.model, mj_data)

        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(mj_data, camera=self.cfg.name)
        rgb = self._renderer.render().copy()

        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(mj_data, camera=self.cfg.name)
        depth_raw = self._renderer.render().astype(np.float32).copy()
        self._renderer.disable_depth_rendering()

        valid = np.isfinite(depth_raw) & (depth_raw >= self.cfg.min_depth_m) & (depth_raw <= self.cfg.max_depth_m)
        depth_m = np.where(valid, depth_raw, np.nan).astype(np.float32)
        c_depth = self._build_c_scheme_64x64(depth_raw) if self.cfg.c_scheme_enabled else None

        return CameraFrame(
            sim_time_s=sim_time,
            step_index=int(step_index),
            rgb=rgb,
            depth_m=depth_m,
            depth_raw_m=depth_raw,
            valid_mask=valid,
            intrinsics=self.intrinsics,
            extrinsics=self.cfg.extrinsics,
            T_body_optical=self.cfg.extrinsics.T_body_optical,
            depth_64x64_c_scheme=c_depth,
        )

    def colorize_depth(self, frame: CameraFrame) -> np.ndarray:
        """
        将米制深度图渲染为直观的伪彩色可视化图 (uint8 [H, W, 3], RGB 顺序)：
        - 有效深度 [min_depth_m, max_depth_m] 映射为 TURBO 渐变色（近暖远冷）
        - 无效/超量程 NaN 像素统一标记为深紫灰色，与有效近距像素严格区分
        - 左上角叠加时间戳、分辨率、有效率与中心深度读数
        """
        span = max(1e-6, self.cfg.max_depth_m - self.cfg.min_depth_m)
        norm = (frame.depth_m - self.cfg.min_depth_m) / span
        norm_u8 = np.clip(np.nan_to_num(norm, nan=1.0) * 255.0, 0, 255).astype(np.uint8)
        # 反转使近处呈红/黄色、远处呈深蓝色，更符合越障视觉直觉
        bgr = cv2.applyColorMap(255 - norm_u8, cv2.COLORMAP_TURBO)
        rgb_vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_vis[~frame.valid_mask] = np.array([48, 24, 56], dtype=np.uint8)

        cy, cx = frame.depth_m.shape[0] // 2, frame.depth_m.shape[1] // 2
        c_val = frame.depth_m[cy, cx]
        c_str = f"{c_val:.2f}m" if np.isfinite(c_val) else "NaN"
        valid_pct = float(frame.valid_mask.mean()) * 100.0
        hud = f"t={frame.sim_time_s:.2f}s | {frame.intrinsics.width}x{frame.intrinsics.height} | center={c_str} | valid={valid_pct:.0f}%"
        cv2.putText(
            rgb_vis,
            hud if frame.intrinsics.width >= 160 else f"{frame.sim_time_s:.2f}s",
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            min(0.38, (frame.intrinsics.width - 8) / 970) if frame.intrinsics.width >= 160 else 0.22,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return rgb_vis

    def make_rgbd_panel(self, frame: CameraFrame) -> np.ndarray:
        """生成左 RGB + 右米制深度伪彩色的并排实时监控图 (uint8 [H, 2*W, 3])。"""
        depth_vis = self.colorize_depth(frame)
        return np.concatenate([frame.rgb, depth_vis], axis=1)

    def show_realtime_window(self, frame: CameraFrame, window_name: str = "QuadSim Front RGB-D") -> None:
        """在桌面环境下弹出 OpenCV 实时 RGB-D 可视化窗口（需图形显示）。"""
        panel_rgb = self.make_rgbd_panel(frame)
        panel_bgr = cv2.cvtColor(panel_rgb, cv2.COLOR_RGB2BGR)
        cv2.imshow(window_name, panel_bgr)
        self._preview_windows.add(window_name)
        cv2.waitKey(1)

    @staticmethod
    def depth_to_pointcloud(
        frame: CameraFrame,
        target_frame: str = "body",
        stride: int = 1,
        with_rgb: bool = False,
    ) -> np.ndarray:
        """
        将米制深度图反投影为 3D 点云：
        - target_frame="optical": 标准光学相机坐标系 (+X 右, +Y 下, +Z 光轴向前)
        - target_frame="body"   : 通过外参 T_body_optical 变换至机器人机体系 (+X 前, +Y 左, +Z 上)
        - with_rgb=False 返回 float32 [N, 3] (x, y, z)
        - with_rgb=True  返回 float32 [N, 6] (x, y, z, r, g, b in [0, 1])
        """
        if target_frame not in ("optical", "body"):
            raise ValueError(f"target_frame 仅支持 'optical' 或 'body'，收到: {target_frame}")
        step = max(1, int(stride))
        depth = frame.depth_m[::step, ::step]
        valid = frame.valid_mask[::step, ::step]
        if not np.any(valid):
            return np.zeros((0, 6 if with_rgb else 3), dtype=np.float32)

        v_idx, u_idx = np.nonzero(valid)
        u = u_idx.astype(np.float64) * step
        v = v_idx.astype(np.float64) * step
        z = depth[valid].astype(np.float64)

        intr = frame.intrinsics
        x_opt = (u - intr.cx) * z / intr.fx
        y_opt = (v - intr.cy) * z / intr.fy
        pts_opt = np.stack([x_opt, y_opt, z], axis=-1)

        if target_frame == "body":
            R = frame.T_body_optical[:3, :3]
            t = frame.T_body_optical[:3, 3]
            pts = (pts_opt @ R.T) + t
        else:
            pts = pts_opt

        if not with_rgb:
            return pts.astype(np.float32)

        rgb_sub = frame.rgb[::step, ::step][valid].astype(np.float32) / 255.0
        return np.concatenate([pts.astype(np.float32), rgb_sub], axis=-1)

    def close(self) -> None:
        try:
            while self._preview_windows:
                cv2.destroyWindow(self._preview_windows.pop())
        finally:
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None


@dataclass(frozen=True)
class ImuReading:
    sim_time_s: float
    step_index: int
    ang_vel_body_rad_s: np.ndarray     # float64 [3], (wx, wy, wz) in body frame
    lin_acc_body_m_s2: np.ndarray      # float64 [3], accelerometer specific force in body frame
    quat_wxyz: np.ndarray              # float64 [4], body orientation (w, x, y, z) in world
    projected_gravity_body: np.ndarray # float64 [3], R_WB^T @ [0, 0, -1]


class ImuReader:
    """
    机载 IMU 传感器同步读取器。
    优先读取挂载在机体 imu site 上的 MuJoCo <gyro> / <accelerometer> / <framequat> 传感器，
    若机器人模型未定义显式传感器标签，则从浮动基座局部状态精确计算等效 IMU 读数。
    绝不返回任何世界系位置或世界系线速度。
    """

    def __init__(self, mj_model: mujoco.MjModel, base_body_name: str) -> None:
        self.model = mj_model
        self.base_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
        if self.base_body_id < 0:
            raise ValueError(f"未找到机器人基座 body: {base_body_name}")

        self._gyro_adr = self._find_sensor_adr("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO)
        self._acc_adr = self._find_sensor_adr("imu_acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER)
        self._quat_adr = self._find_sensor_adr("imu_quat", mujoco.mjtSensor.mjSENS_FRAMEQUAT)

        # 查找浮动基座 freejoint 的 qpos / qvel 起始偏移
        jnt_adr = int(mj_model.body_jntadr[self.base_body_id])
        if jnt_adr < 0 or mj_model.jnt_type[jnt_adr] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"机器人基座 {base_body_name} 必须包含 free joint")
        self._qpos_adr = int(mj_model.jnt_qposadr[jnt_adr])
        self._dof_adr = int(mj_model.jnt_dofadr[jnt_adr])

    def _find_sensor_adr(self, name: str, sens_type: int) -> int:
        # 只读取本体传感器，不依赖自定义场地中其他传感器的插入顺序。
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            return -1
        if self.model.sensor_type[sid] != sens_type:
            raise ValueError(f"传感器 {name} 类型不匹配")
        return int(self.model.sensor_adr[sid])

    def read(self, mj_data: mujoco.MjData, step_index: int = 0) -> ImuReading:
        sim_time = float(mj_data.time)
        if self._quat_adr >= 0:
            quat_wxyz = mj_data.sensordata[self._quat_adr : self._quat_adr + 4].astype(np.float64).copy()
        else:
            quat_wxyz = mj_data.qpos[self._qpos_adr + 3 : self._qpos_adr + 7].astype(np.float64).copy()

        norm_q = np.linalg.norm(quat_wxyz)
        if norm_q > 1e-12:
            quat_wxyz /= norm_q

        R_wb = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_wb, quat_wxyz)
        R_wb = R_wb.reshape(3, 3)
        proj_grav = R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        if self._gyro_adr >= 0:
            omega = mj_data.sensordata[self._gyro_adr : self._gyro_adr + 3].astype(np.float64).copy()
        else:
            # MuJoCo freejoint 的 qvel[dof+3:dof+6] 原生定义即为机体系局部角速度
            omega = mj_data.qvel[self._dof_adr + 3 : self._dof_adr + 6].astype(np.float64).copy()

        if self._acc_adr >= 0:
            acc = mj_data.sensordata[self._acc_adr : self._acc_adr + 3].astype(np.float64).copy()
        else:
            # 等效比力加速度: R_WB^T (a_world - g_world)
            cacc_world = mj_data.qacc[self._dof_adr : self._dof_adr + 3].astype(np.float64)
            g_world = self.model.opt.gravity.astype(np.float64)
            acc = R_wb.T @ (cacc_world - g_world)

        return ImuReading(
            sim_time_s=sim_time,
            step_index=int(step_index),
            ang_vel_body_rad_s=omega,
            lin_acc_body_m_s2=acc,
            quat_wxyz=quat_wxyz,
            projected_gravity_body=proj_grav,
        )


@dataclass(frozen=True)
class GroundTruthEvalSnapshot:
    """
    [仅限离线评估与测试报告使用] 仿真真值快照。
    严禁传入 RL 策略推理、里程计定位或控制指令生成模块！
    """

    FOR_EVALUATION_ONLY: bool
    sim_time_s: float
    step_index: int
    pos_world_m: np.ndarray        # float64 [3], (x, y, z) in world frame
    quat_world_wxyz: np.ndarray    # float64 [4], (w, x, y, z)
    rpy_rad: np.ndarray            # float64 [3], (roll, pitch, yaw) in rad
    lin_vel_world_m_s: np.ndarray  # float64 [3], world linear velocity
    lin_vel_body_m_s: np.ndarray   # float64 [3], true body-frame linear velocity (for vx/vy tracking eval)
    ang_vel_body_rad_s: np.ndarray # float64 [3], true body-frame angular velocity (for wz tracking eval)


class GroundTruthEvaluator:
    """
    显式隔离的 Ground Truth 位姿/速度评估读取器。
    设计约束：
    - 构造时必须显式声明 purpose="evaluation_only"，否则拒绝实例化；
    - 与 HIMLocoPolicy / MotionController 无任何引用耦合，仅由自测评估与日志记录器调用。
    """

    FOR_EVALUATION_ONLY: bool = True

    def __init__(self, mj_model: mujoco.MjModel, base_body_name: str, *, purpose: str) -> None:
        if purpose != "evaluation_only":
            raise PermissionError(
                "GroundTruthEvaluator 严格限定仅用于评估 (purpose='evaluation_only')，"
                "严禁用于视觉定位、状态估计或控制指令生成！"
            )
        self.model = mj_model
        self.base_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
        if self.base_body_id < 0:
            raise ValueError(f"未找到机器人基座 body: {base_body_name}")
        jnt_adr = int(mj_model.body_jntadr[self.base_body_id])
        self._qpos_adr = int(mj_model.jnt_qposadr[jnt_adr])
        self._dof_adr = int(mj_model.jnt_dofadr[jnt_adr])

    @staticmethod
    def _quat_wxyz_to_rpy(q: np.ndarray) -> np.ndarray:
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        pitch = math.asin(sinp)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return np.array([roll, pitch, yaw], dtype=np.float64)

    def read_for_evaluation(self, mj_data: mujoco.MjData, step_index: int = 0) -> GroundTruthEvalSnapshot:
        pos_w = mj_data.qpos[self._qpos_adr : self._qpos_adr + 3].astype(np.float64).copy()
        quat_wxyz = mj_data.qpos[self._qpos_adr + 3 : self._qpos_adr + 7].astype(np.float64).copy()
        quat_wxyz /= max(1e-12, float(np.linalg.norm(quat_wxyz)))

        R_wb = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_wb, quat_wxyz)
        R_wb = R_wb.reshape(3, 3)

        # MuJoCo freejoint 的 qvel[0:3] 为世界系线速度，乘以 R_WB^T 转为机体系真实线速度以评估指令跟踪误差
        vel_w = mj_data.qvel[self._dof_adr : self._dof_adr + 3].astype(np.float64).copy()
        vel_b = R_wb.T @ vel_w
        omega_b = mj_data.qvel[self._dof_adr + 3 : self._dof_adr + 6].astype(np.float64).copy()

        return GroundTruthEvalSnapshot(
            FOR_EVALUATION_ONLY=True,
            sim_time_s=float(mj_data.time),
            step_index=int(step_index),
            pos_world_m=pos_w,
            quat_world_wxyz=quat_wxyz,
            rpy_rad=self._quat_wxyz_to_rpy(quat_wxyz),
            lin_vel_world_m_s=vel_w,
            lin_vel_body_m_s=vel_b,
            ang_vel_body_rad_s=omega_b,
        )
