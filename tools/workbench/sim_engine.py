"""
ROBOCON 四足仿真本地 Web 调参工作台核心仿真与多视角渲染引擎。

设计原则：
1. 零侵入核心 C++17 与阶段 1-6 代码，直接复用 MuJoCoSim2SimRunner / SimSensorAdapter /
   CppLegOdomEstimator / NarrowBridgeSkill (CppBridgeSkillFSM) / CppMissionManager；
2. 全部 MuJoCo 步进与 EGL 离屏渲染均在单一专用线程执行，彻底规避 OpenGL 上下文跨线程崩溃；
3. 真值 (gt_eval / runner.data) 仅用于工作台 2D 态势对比可视化、净空与异常接触告警，
   严格不向任何导航估计器或 FSM 泄露。
"""
from __future__ import annotations

import ctypes
import datetime as _dt
import importlib.util
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

# Ensure headless EGL & single-threaded numerical kernels before heavy imports
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from quad_nav import (
    ArenaObstacleRelocalizer,
    BridgeDetectorConfig,
    BridgeFsmConfig,
    BridgeFsmState,
    BridgeHoldReason,
    CppLegOdomEstimator,
    CppMissionManager,
    DepthFrame,
    LegOdomState,
    MissionStageSpec,
    MissionState,
    NarrowBridgeSkill,
    ObstacleType,
    Pose2D,
    ProprioPacket,
    SensorPacket,
    TransitionHint,
    VelocityCmd,
)
from quad_nav.adapters import (
    D435iDebugSink,
    D435iNoiseConfig,
    PerturbedSensorAdapter,
    SimSensorAdapter,
    make_sensor_adapter,
)
from quad_nav.core_bindings import _QncMissionCourseConfig, get_core_lib
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_sim.control import MotionController
from quad_sim.policy import detect_policy_format
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig, CameraFrame

from .arena_map import (
    DEFAULT_ARENA_XML,
    TP_PRESET_MAP,
    TP_PRESETS,
    compute_clearances_mm,
    parse_robocon_arena_geometry,
)
from .params import (
    DEFAULT_FULL_LOOP_YAML,
    FULL_LOOP_PROFILES,
    SPEED_PRESETS,
    VALID_D435I_NOISE_PRESETS,
    VALID_FULL_LOOP_PROFILES,
    VALID_SLALOM_CURVE_MODES,
    TuningParams,
    default_params,
    load_default_course_stages,
)
from .vision_debug import VisionDebugProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_POLICY_ONNX = Path(
    os.environ.get("QUAD_NAV_POLICY_ONNX", str(REPO_ROOT / "inputs" / "policy.onnx"))
).expanduser().resolve()
DEFAULT_CAMERA_YAML = REPO_ROOT / "configs" / "camera_d435i.yaml"
DEFAULT_BRIDGE_FSM_YAML = REPO_ROOT / "configs" / "bridge_fsm.yaml"
DEFAULT_TRACKER_YAML = REPO_ROOT / "configs" / "nav_tracker.yaml"
DEFAULT_BRIDGE_DET_YAML = REPO_ROOT / "configs" / "bridge_detector.yaml"
DEFAULT_VIDEO_DIR = Path("/home/tomato/robocon_sim_videos/experiments")

_FULL_LOOP_MODULE_CACHE: Any = None


def _load_full_loop_module() -> Any:
    global _FULL_LOOP_MODULE_CACHE
    if _FULL_LOOP_MODULE_CACHE is None:
        script_path = REPO_ROOT / "scripts" / "run_full_loop_demo.py"
        mod_name = "_workbench_full_loop_demo"
        spec = importlib.util.spec_from_file_location(mod_name, str(script_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载全场地控制器模块: {script_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _FULL_LOOP_MODULE_CACHE = mod
    return _FULL_LOOP_MODULE_CACHE

VALID_VIEWS = ("third_person", "top_down", "foot_closeup", "d435i_rgb", "d435i_depth")
VALID_MODES = (
    "manual",
    "skill_bridge",
    "skill_slalom",
    "skill_stairs",
    "skill_ramp",
    "skill_rough_pit",
    "full_course",
)


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_to_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _quat_wxyz_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    out = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(out))
    return out / max(1e-12, n)


def _encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return bytes(buf)


def _make_all_nan_depth_frame(ref: DepthFrame) -> DepthFrame:
    nan_depth = np.full(ref.depth_m.shape, np.nan, dtype=np.float32)
    nan_depth.setflags(write=False)
    empty_mask = np.zeros(ref.valid_mask.shape, dtype=np.bool_)
    empty_mask.setflags(write=False)
    return DepthFrame(
        sim_time_s=ref.sim_time_s,
        step_index=ref.step_index,
        width=ref.width,
        height=ref.height,
        depth_m=nan_depth,
        valid_mask=empty_mask,
        K=ref.K,
        T_BC=ref.T_BC,
        min_depth_m=ref.min_depth_m,
        max_depth_m=ref.max_depth_m,
        rgb=ref.rgb,
    )


@dataclass
class _CommandItem:
    op: str
    payload: dict[str, Any]
    done: threading.Event
    result: dict[str, Any] | None = None
    error: str | None = None


class WorkbenchSimEngine:
    """
    单线程 MuJoCo + 导航栈 + 多视角渲染引擎，对外提供线程安全控制/查询/视频流接口。
    """

    def __init__(
        self,
        *,
        policy_onnx: Path = DEFAULT_POLICY_ONNX,
        initial_preset: str = "start_zone_1",
        start_paused: bool = False,
        video_dir: Path = DEFAULT_VIDEO_DIR,
        max_vx: float | None = None,
        max_vy: float | None = None,
        max_yaw: float | None = None,
    ) -> None:
        self.policy_onnx = Path(policy_onnx).expanduser().resolve()
        self.video_dir = Path(video_dir)
        self.arena_geometry = parse_robocon_arena_geometry(DEFAULT_ARENA_XML)

        self._initial_preset = initial_preset if initial_preset in TP_PRESET_MAP else "start_zone_1"
        self._start_paused = bool(start_paused)
        init_fmt = detect_policy_format(self.policy_onnx)
        self._teleop_max_vx: float = float(max_vx) if max_vx is not None else (2.0 if init_fmt == "supermimic_moe_v1" else 1.0)
        self._teleop_max_vy: float = float(max_vy) if max_vy is not None else (1.2 if init_fmt == "supermimic_moe_v1" else 1.0)
        self._teleop_max_wz: float = float(max_yaw) if max_yaw is not None else (2.0 if init_fmt == "supermimic_moe_v1" else 1.0)

        self._cmd_q: queue.Queue[_CommandItem] = queue.Queue()
        self._stop_evt = threading.Event()
        self._ready_evt = threading.Event()
        self._init_error: BaseException | None = None

        # Shared read-only snapshots guarded by _lock
        self._lock = threading.RLock()
        self._state_snapshot: dict[str, Any] = {}
        self._state_seq: int = 0
        self._state_cond = threading.Condition(self._lock)

        # Latest JPEG bytes per camera view
        self._jpeg_frames: dict[str, bytes] = {}
        self._frame_seq: dict[str, int] = {v: 0 for v in VALID_VIEWS}
        self._active_views: set[str] = {"third_person", "d435i_depth", "d435i_rgb"}
        self._view_last_access: dict[str, float] = {v: 0.0 for v in VALID_VIEWS}

        # Sim thread internal state (only mutated on sim thread)
        self._runner: MuJoCoSim2SimRunner | None = None
        self._adapter: SimSensorAdapter | PerturbedSensorAdapter | None = None
        self._d435i_noise_preset: str = "ideal"
        self._d435i_noise_seed: int = 202705
        self._d435i_debug_sink: D435iDebugSink = D435iDebugSink(maxlen=8)
        self._last_delivered_depth: DepthFrame | None = None
        self._odom: CppLegOdomEstimator | None = None
        self._truth: TruthLogger | None = None
        self._ext_renderer: mujoco.Renderer | None = None
        self._bridge_skill: NarrowBridgeSkill | None = None
        self._mission_mgr: CppMissionManager | None = None
        self._full_loop_ctrl: Any = None
        self._reloc: ArenaObstacleRelocalizer | None = None
        self._exclusion_boxes_map: list[dict[str, Any]] = []
        self._vision_dbg: VisionDebugProcessor | None = None
        self._last_bridge_track: Any = None
        self._last_pkt: SensorPacket | None = None
        self._last_ost: LegOdomState | None = None
        self._last_odom_map_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_active_obstacle_type: ObstacleType | None = None
        self._last_mission_target_locked: bool = False

        self._running: bool = not self._start_paused
        self._speed_scale: float = 1.0
        self._mode: str = "manual"
        self._params: TuningParams = default_params()
        self._course_stages: list[dict[str, Any]] = load_default_course_stages()
        self._active_course_indices: list[int] = []

        self._manual_cmd = VelocityCmd(0.0, 0.0, 0.0)
        self._last_cmd = VelocityCmd(0.0, 0.0, 0.0)
        self._current_preset_id: str = self._initial_preset
        self._spawn_pos: tuple[float, float, float] = (0.0, 0.0, 0.306)
        self._spawn_yaw: float = 0.0

        # Map <-> Odom alignment:
        #   _init_map_origin_* stays frozen at reset/TP (shows raw un-corrected odom drift)
        #   _map_origin_* tracks live obstacle-relocalized T_map_odom
        self._init_map_origin_xyz = np.array([0.0, 0.0, 0.306], dtype=np.float64)
        self._init_map_origin_yaw: float = 0.0
        self._map_origin_xyz = np.array([0.0, 0.0, 0.306], dtype=np.float64)
        self._map_origin_yaw: float = 0.0

        # Fault injection state
        self._fault_nan_until_step: int = -1
        self._fault_nan_persistent: bool = False
        self._fault_cam_drop_until_step: int = -1
        self._fault_cam_drop_persistent: bool = False
        self._fault_odom_dx: float = 0.0
        self._fault_odom_dy: float = 0.0
        self._fault_odom_dyaw_deg: float = 0.0
        self._fault_odom_anchor_xy = np.zeros(2, dtype=np.float64)

        # Histories for waveforms (10s) and 2D trajectory
        self._wave_hist: deque[dict[str, float]] = deque(maxlen=250)
        self._traj_true: deque[list[float]] = deque(maxlen=600)
        self._traj_odom: deque[list[float]] = deque(maxlen=600)
        self._traj_raw_odom: deque[list[float]] = deque(maxlen=600)
        self._recent_abnormal: deque[dict[str, Any]] = deque(maxlen=8)
        self._planned_path_map: list[list[float]] = []

        # Cached telemetry labels
        self._fsm_state_name: str = "MANUAL"
        self._mission_state_name: str = "IDLE"
        self._hold_reason_name: str = "NONE"
        self._action_gate_name: str = "PASSABLE_WALK"
        self._active_stage_index: int = -1
        self._completed_stages: int = 0
        self._stage_statuses: list[str] = []
        self._stage_elapsed_s: list[float] = []
        self._full_loop_elapsed_s: float = 0.0
        self._clearance_margin_m: float | None = None
        self._blind_mode_active: bool = False

        # Smooth chase camera azimuth
        self._chase_azim_deg: float = 145.0

        # Recording state
        self._rec_writer: Any = None
        self._rec_path: Path | None = None
        self._rec_frames: int = 0
        self._rec_start_sim_t: float = 0.0
        self._last_saved_video: str | None = None

        # Pre-indexed robot geom IDs (filled on sim thread)
        self._foot_geom_ids: dict[str, int] = {}
        self._shank_geom_ids: dict[str, int] = {}
        self._robot_non_foot_geom_ids: set[int] = set()
        self._robot_all_geom_ids: set[int] = set()
        self._pole_geom_ids: set[int] = set()

        self._last_cam_rgb: np.ndarray | None = None
        self._last_cam_depth_vis: np.ndarray | None = None
        self._last_ext_rgb: dict[str, np.ndarray] = {}

        self._rng = np.random.default_rng(20270501)
        self._rtf_estimate: float = 1.0

        self._thread = threading.Thread(target=self._run_loop, name="WorkbenchSimEngine", daemon=True)
        self._thread.start()
        if not self._ready_evt.wait(timeout=30.0):
            raise TimeoutError("WorkbenchSimEngine 初始化超时 (30s)")
        if self._init_error is not None:
            raise RuntimeError(f"WorkbenchSimEngine 初始化失败: {self._init_error}") from self._init_error

    # ------------------------------------------------------------------
    # Public thread-safe API (called from HTTP server / tests)
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._stop_evt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=8.0)

    def _submit(self, op: str, payload: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
        item = _CommandItem(op=op, payload=payload or {}, done=threading.Event())
        self._cmd_q.put(item)
        if not item.done.wait(timeout=timeout):
            raise TimeoutError(f"命令 {op} 执行超时")
        if item.error is not None:
            raise RuntimeError(item.error)
        return item.result or {"ok": True}

    def _discover_policy_presets(self) -> list[dict[str, str]]:
        candidates = [
            ("inputs/policy.onnx (HIMLoco V1 默认)", REPO_ROOT / "inputs" / "policy.onnx"),
            ("inputs/xz2_him.onnx (HIMLoco V1)", REPO_ROOT / "inputs" / "xz2_him.onnx"),
            (
                "policy_70000.onnx (SuperMimic-MoE v1)",
                Path("/home/tomato/文档/xwechat_files/wxid_fp3e5bkumovs22_6351/msg/file/2027-01/policy_70000.onnx"),
            ),
        ]
        presets: list[dict[str, str]] = []
        seen: set[str] = set()
        for label, p in candidates:
            rp = p.expanduser().resolve()
            if rp.is_file() and str(rp) not in seen:
                seen.add(str(rp))
                try:
                    fmt = detect_policy_format(rp)
                except Exception:
                    fmt = "unknown"
                presets.append({"label": label, "path": str(rp), "name": rp.name, "policy_type": fmt})
        cur = str(self.policy_onnx)
        if cur not in seen and self.policy_onnx.is_file():
            presets.append({
                "label": f"{self.policy_onnx.name} (当前)",
                "path": cur,
                "name": self.policy_onnx.name,
                "policy_type": self._policy_info_dict().get("policy_type", "unknown"),
            })
        return presets

    def _policy_info_dict(self) -> dict[str, Any]:
        if self._runner is not None:
            info = dict(self._runner.policy_info)
        else:
            info = {
                "path": str(self.policy_onnx),
                "name": self.policy_onnx.name,
                "policy_type": "unknown",
                "display_type": "Unknown",
                "using_upstream": False,
                "solver": "NEWTON",
                "ccd_iterations": 0,
                "joint_velocity_limit_rad_s": None,
            }
        info["teleop_limits"] = {
            "max_vx": round(float(self._teleop_max_vx), 3),
            "max_vy": round(float(self._teleop_max_vy), 3),
            "max_wz": round(float(self._teleop_max_wz), 3),
        }
        return info

    def get_policy_info(self) -> dict[str, Any]:
        with self._lock:
            snap = self._state_snapshot.get("policy")
            if isinstance(snap, dict):
                return dict(snap)
            return self._policy_info_dict()

    def switch_policy(
        self,
        *,
        onnx_path: str | Path | None = None,
        max_vx: float | None = None,
        max_vy: float | None = None,
        max_wz: float | None = None,
    ) -> dict[str, Any]:
        return self._submit(
            "policy",
            {
                "onnx_path": str(onnx_path) if onnx_path is not None else None,
                "max_vx": max_vx,
                "max_vy": max_vy,
                "max_wz": max_wz,
            },
            timeout=25.0,
        )

    def get_static_arena_info(self) -> dict[str, Any]:
        return {
            "geometry": self.arena_geometry,
            "tp_presets": [p.to_dict() for p in TP_PRESETS],
            "speed_presets": {k: v.to_dict() for k, v in SPEED_PRESETS.items()},
            "full_loop_profiles": FULL_LOOP_PROFILES,
            "slalom_curve_modes": list(VALID_SLALOM_CURVE_MODES),
            "d435i_noise_presets": list(VALID_D435I_NOISE_PRESETS),
            "default_params": default_params().to_dict(),
            "policy": self.get_policy_info(),
            "policy_presets": self._discover_policy_presets(),
            "views": list(VALID_VIEWS),
            "modes": list(VALID_MODES),
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state_snapshot)

    def wait_next_state(self, last_seq: int, timeout: float = 0.5) -> tuple[int, dict[str, Any]]:
        with self._state_cond:
            if self._state_seq == last_seq:
                self._state_cond.wait(timeout=timeout)
            return self._state_seq, dict(self._state_snapshot)

    def get_jpeg_frame(self, view: str) -> bytes | None:
        if view not in VALID_VIEWS:
            return None
        with self._lock:
            self._view_last_access[view] = time.monotonic()
            return self._jpeg_frames.get(view)

    def wait_next_jpeg(self, view: str, last_seq: int, timeout: float = 0.4) -> tuple[int, bytes | None]:
        if view not in VALID_VIEWS:
            return last_seq, None
        deadline = time.monotonic() + timeout
        with self._lock:
            self._view_last_access[view] = time.monotonic()
        while time.monotonic() < deadline:
            with self._lock:
                seq = self._frame_seq.get(view, 0)
                if seq != last_seq and view in self._jpeg_frames:
                    return seq, self._jpeg_frames[view]
            time.sleep(0.025)
        with self._lock:
            return self._frame_seq.get(view, 0), self._jpeg_frames.get(view)

    def control(self, action: str, speed_scale: float | None = None) -> dict[str, Any]:
        return self._submit("control", {"action": action, "speed_scale": speed_scale})

    def set_teleop(self, vx: float, vy: float, wz: float) -> dict[str, Any]:
        return self._submit("teleop", {"vx": vx, "vy": vy, "wz": wz})

    def teleport(
        self,
        preset_id: str | None = None,
        *,
        random_perturb: bool = False,
        custom_pose: dict[str, float] | None = None,
        auto_switch_mode: bool = False,
    ) -> dict[str, Any]:
        return self._submit(
            "tp",
            {
                "preset_id": preset_id,
                "random_perturb": bool(random_perturb),
                "custom_pose": custom_pose,
                "auto_switch_mode": bool(auto_switch_mode),
            },
        )

    def set_mode(
        self,
        mode: str,
        course_stages: list[dict[str, Any]] | None = None,
        full_loop_profile: str | None = None,
    ) -> dict[str, Any]:
        return self._submit(
            "mode",
            {
                "mode": mode,
                "course_stages": course_stages,
                "full_loop_profile": full_loop_profile,
            },
        )

    def update_params(
        self,
        *,
        preset: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._submit("params", {"preset": preset, "params": params})

    def export_params_yaml(self) -> str:
        with self._lock:
            return self._params.to_yaml_text()

    def set_fault(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._submit("fault", payload)

    def record(self, action: str, *, tag: str = "", output_path: str | None = None) -> dict[str, Any]:
        return self._submit("record", {"action": action, "tag": tag, "output_path": output_path})

    def set_active_views(self, views: list[str]) -> dict[str, Any]:
        valid = [v for v in views if v in VALID_VIEWS]
        with self._lock:
            now = time.monotonic()
            for v in valid:
                self._view_last_access[v] = now
            self._active_views = set(valid) if valid else {"third_person", "d435i_depth"}
        return {"ok": True, "active_views": sorted(self._active_views)}

    def set_vision_debug(self, patch: dict[str, Any]) -> dict[str, Any]:
        return self._submit("vision_debug", dict(patch or {}))

    # ------------------------------------------------------------------
    # Sim thread lifecycle & main loop
    # ------------------------------------------------------------------

    def _index_robot_geoms(self) -> None:
        assert self._runner is not None
        self._foot_geom_ids.clear()
        self._shank_geom_ids.clear()
        self._robot_non_foot_geom_ids.clear()
        self._robot_all_geom_ids.clear()
        self._pole_geom_ids.clear()
        m = self._runner.model
        for i in range(m.ngeom):
            gname = m.geom(i).name
            if not gname:
                continue
            if gname.startswith("L_pile_"):
                self._pole_geom_ids.add(i)
            if gname.endswith("foot_link_collision"):
                prefix = gname.split("_")[0]
                self._foot_geom_ids[prefix] = i
                self._robot_all_geom_ids.add(i)
            elif gname.endswith("shank_link_collision"):
                prefix = gname.split("_")[0]
                self._shank_geom_ids[prefix] = i
                self._robot_all_geom_ids.add(i)
                self._robot_non_foot_geom_ids.add(i)
            elif gname.endswith("_collision") and any(
                gname.startswith(p) for p in ("base_link", "FL_", "FR_", "RR_", "RL_", "mid360", "imu_site")
            ):
                self._robot_all_geom_ids.add(i)
                self._robot_non_foot_geom_ids.add(i)

    def _sync_runner_controller_limits(self) -> None:
        if self._runner is None:
            return
        self._runner.controller.set_limits(
            max_vx=max(self._teleop_max_vx, self._params.vx_max),
            max_vy=max(self._teleop_max_vy, self._params.vy_max),
            max_yaw=max(self._teleop_max_wz, self._params.wz_max),
        )

    def _init_sim_resources(self) -> None:
        cam_cfg = CameraConfig.from_yaml(DEFAULT_CAMERA_YAML)
        ctrl = MotionController(
            max_vx=max(self._teleop_max_vx, self._params.vx_max),
            max_vy=max(self._teleop_max_vy, self._params.vy_max),
            max_yaw=max(self._teleop_max_wz, self._params.wz_max),
        )
        self._runner = MuJoCoSim2SimRunner(
            onnx_path=self.policy_onnx,
            scene="robocon2027",
            controller=ctrl,
            camera_cfg=cam_cfg,
            enable_camera=True,
            enable_gt_evaluation=True,
        )
        self._adapter = self._build_sensor_adapter()
        self._odom = CppLegOdomEstimator()
        self._truth = TruthLogger(purpose="evaluation_only")
        self._ext_renderer = mujoco.Renderer(self._runner.model, height=288, width=448)
        self._vision_dbg = VisionDebugProcessor(DEFAULT_BRIDGE_DET_YAML)
        self._reloc = ArenaObstacleRelocalizer()
        self._index_robot_geoms()

        self._do_teleport(self._initial_preset, random_perturb=False, custom_pose=None, auto_switch_mode=False)
        # Render all 5 views once on startup so every snapshot/MJPEG endpoint is immediately warm
        self._render_all_views(force_all=True)

    def _build_sensor_adapter(self) -> SimSensorAdapter | PerturbedSensorAdapter:
        assert self._runner is not None
        self._d435i_debug_sink.clear()
        if self._d435i_noise_preset == "ideal":
            return make_sensor_adapter(
                self._runner,
                noise_cfg="ideal",
                debug_sink=None,
                include_rgb_for_vis=True,
            )
        ncfg = D435iNoiseConfig.from_preset(
            self._d435i_noise_preset,
            seed=int(self._d435i_noise_seed),
        )
        return make_sensor_adapter(
            self._runner,
            noise_cfg=ncfg,
            debug_sink=self._d435i_debug_sink,
            include_rgb_for_vis=True,
        )

    def _d435i_noise_dict(self) -> dict[str, Any]:
        rec = self._d435i_debug_sink.latest if self._d435i_noise_preset != "ideal" else None
        diag_d: dict[str, Any] | None = None
        if rec is not None and rec.diagnostics is not None:
            d = rec.diagnostics
            diag_d = {
                "valid_ratio_in": round(float(d.valid_ratio_in), 4),
                "valid_ratio_out": round(float(d.valid_ratio_out), 4),
                "loss_left_fov_frac": round(float(d.loss_left_fov_frac), 4),
                "loss_occlusion_frac": round(float(d.loss_occlusion_frac), 4),
                "loss_connected_hole_frac": round(float(d.loss_connected_hole_frac), 4),
                "flying_hits": int(d.flying_hits),
                "pitch_err_deg": round(float(d.pitch_err_deg), 3),
                "scale_bias": round(float(d.scale_bias), 4),
                "apply_ms": round(float(d.apply_ms), 2),
            }
        return {
            "preset": self._d435i_noise_preset,
            "seed": int(self._d435i_noise_seed),
            "active": self._d435i_noise_preset != "ideal",
            "diagnostics": diag_d,
        }

    def _cleanup_sim_resources(self) -> None:
        self._stop_recording_internal()
        if self._full_loop_ctrl is not None:
            self._full_loop_ctrl.close()
            self._full_loop_ctrl = None
        if self._bridge_skill is not None:
            self._bridge_skill.close()
            self._bridge_skill = None
        if self._mission_mgr is not None:
            self._mission_mgr.close()
            self._mission_mgr = None
        if self._vision_dbg is not None:
            self._vision_dbg.close()
            self._vision_dbg = None
        if self._reloc is not None:
            self._reloc.close()
            self._reloc = None
        if self._ext_renderer is not None:
            self._ext_renderer.close()
            self._ext_renderer = None
        if self._odom is not None:
            self._odom.close()
            self._odom = None
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
        if self._runner is not None:
            self._runner.close()
            self._runner = None

    def _run_loop(self) -> None:
        try:
            self._init_sim_resources()
            self._ready_evt.set()
        except BaseException as exc:
            self._init_error = exc
            self._ready_evt.set()
            return

        last_wall = time.perf_counter()
        last_sim_t = 0.0
        step_counter = 0
        next_step_deadline = time.perf_counter()

        try:
            while not self._stop_evt.is_set():
                # 1. Drain all queued commands immediately
                processed_cmd = False
                while True:
                    try:
                        item = self._cmd_q.get_nowait()
                    except queue.Empty:
                        break
                    processed_cmd = True
                    try:
                        item.result = self._handle_command(item.op, item.payload)
                    except BaseException as exc:
                        item.error = f"{type(exc).__name__}: {exc}"
                    finally:
                        item.done.set()

                if not self._running:
                    if processed_cmd:
                        self._render_all_views(force_all=False)
                    # Sleep briefly waiting for next command
                    try:
                        item = self._cmd_q.get(timeout=0.04)
                        try:
                            item.result = self._handle_command(item.op, item.payload)
                        except BaseException as exc:
                            item.error = f"{type(exc).__name__}: {exc}"
                        finally:
                            item.done.set()
                        self._render_all_views(force_all=False)
                    except queue.Empty:
                        pass
                    next_step_deadline = time.perf_counter()
                    last_wall = next_step_deadline
                    continue

                # 2. Step simulation by 1 control cycle (20 ms sim time)
                self._step_once(render_views=(step_counter % 3 == 0))
                step_counter += 1

                # Update RTF estimate every ~25 steps
                if step_counter % 25 == 0 and self._runner is not None:
                    now_w = time.perf_counter()
                    dt_w = max(1e-4, now_w - last_wall)
                    cur_sim_t = float(self._runner.data.time)
                    dt_s = max(0.0, cur_sim_t - last_sim_t)
                    self._rtf_estimate = round(dt_s / dt_w, 2)
                    last_wall = now_w
                    last_sim_t = cur_sim_t

                # Pace according to speed_scale (0.25x / 0.5x / 1.0x)
                target_wall_dt = 0.02 / max(0.1, float(self._speed_scale))
                next_step_deadline += target_wall_dt
                sleep_s = next_step_deadline - time.perf_counter()
                if sleep_s > 0.0:
                    time.sleep(min(sleep_s, 0.08))
                else:
                    # Don't accumulate drift if machine is slower than target
                    next_step_deadline = time.perf_counter()
        finally:
            self._cleanup_sim_resources()

    # ------------------------------------------------------------------
    # Command handlers (sim thread only)
    # ------------------------------------------------------------------

    def _handle_command(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        if op == "control":
            act = str(payload.get("action", "")).lower()
            if payload.get("speed_scale") is not None:
                sc = float(payload["speed_scale"])
                if sc in (0.25, 0.5, 1.0):
                    self._speed_scale = sc
                else:
                    self._speed_scale = max(0.1, min(2.0, sc))
            if act == "play":
                self._running = True
            elif act == "pause":
                self._running = False
            elif act == "step":
                self._running = False
                self._step_once(render_views=True)
            elif act == "reset":
                self._reset_at_current_spawn()
                self._render_all_views(force_all=True)
            elif act == "speed":
                pass
            else:
                raise ValueError(f"未知 control 动作: {act}")
            self._publish_state()
            return {"ok": True, "running": self._running, "speed_scale": self._speed_scale}

        if op == "teleop":
            vx = float(payload.get("vx", 0.0))
            vy = float(payload.get("vy", 0.0))
            wz = float(payload.get("wz", 0.0))
            vx_lim = max(self._teleop_max_vx, self._params.vx_max)
            vy_lim = max(self._teleop_max_vy, self._params.vy_max)
            wz_lim = max(self._teleop_max_wz, self._params.wz_max)
            vx = max(-vx_lim, min(vx_lim, vx))
            vy = max(-vy_lim, min(vy_lim, vy))
            wz = max(-wz_lim, min(wz_lim, wz))
            self._manual_cmd = VelocityCmd(vx, vy, wz)
            self._publish_state()
            return {"ok": True, "cmd": [vx, vy, wz]}

        if op == "tp":
            return self._do_teleport(
                payload.get("preset_id"),
                random_perturb=bool(payload.get("random_perturb", False)),
                custom_pose=payload.get("custom_pose"),
                auto_switch_mode=bool(payload.get("auto_switch_mode", False)),
            )

        if op == "mode":
            mode = str(payload.get("mode", "manual"))
            if mode not in VALID_MODES:
                raise ValueError(f"未知控制模式: {mode}")
            prev_mode = self._mode
            if payload.get("course_stages") is not None:
                self._update_course_stages(payload["course_stages"])
            if payload.get("full_loop_profile") is not None:
                self._params = self._params.update_from_dict(
                    {"full_loop_profile": str(payload["full_loop_profile"])}
                )
            self._mode = mode
            self._manual_cmd = VelocityCmd(0.0, 0.0, 0.0)
            self._last_bridge_track = None
            self._last_active_obstacle_type = None
            self._last_mission_target_locked = False
            # Entering 9-segment full_course from elsewhere auto-places robot on platform_08
            # (start_nominal = [-5.04, -2.00, 0.666, 0°]) so clicking "全赛道" immediately runs
            # the real smooth 9-segment loop (down stairs -> bypass tire_array -> ... -> ramp up).
            if mode == "full_course" and prev_mode != "full_course":
                gx = float(self._runner.data.qpos[0]) if self._runner is not None else 0.0
                gy = float(self._runner.data.qpos[1]) if self._runner is not None else 0.0
                gz = float(self._runner.data.qpos[2]) if self._runner is not None else 0.0
                if math.hypot(gx - (-5.04), gy - (-2.00)) > 0.60 or gz < 0.50:
                    self._current_preset_id = "stairs_top_down"
                    self._spawn_pos = (-5.04, -2.00, 0.666)
                    self._spawn_yaw = 0.0
                    self._reset_at_current_spawn()
                    self._render_all_views(force_all=True)
                    return {"ok": True, "mode": self._mode, "course_stages": self._course_stages}
            self._rebuild_active_controller()
            self._refresh_vision_debug_on_pause()
            self._render_all_views(force_all=True)
            self._publish_state()
            return {"ok": True, "mode": self._mode, "course_stages": self._course_stages}

        if op == "params":
            preset = payload.get("preset")
            if preset == "default":
                self._params = default_params()
            elif preset in SPEED_PRESETS:
                self._params = TuningParams(**SPEED_PRESETS[str(preset)].to_dict())
            if isinstance(payload.get("params"), dict) and payload["params"]:
                self._params = self._params.update_from_dict(payload["params"])
            # Clamp manual cmd immediately to new limits
            vx_lim = max(self._teleop_max_vx, self._params.vx_max)
            vy_lim = max(self._teleop_max_vy, self._params.vy_max)
            wz_lim = max(self._teleop_max_wz, self._params.wz_max)
            self._sync_runner_controller_limits()
            self._manual_cmd = VelocityCmd(
                max(-vx_lim, min(vx_lim, self._manual_cmd.vx)),
                max(-vy_lim, min(vy_lim, self._manual_cmd.vy)),
                max(-wz_lim, min(wz_lim, self._manual_cmd.wz)),
            )
            if self._mode != "manual":
                self._rebuild_active_controller()
            self._publish_state()
            return {"ok": True, "params": self._params.to_dict()}

        if op == "policy":
            return self._do_switch_policy(payload)

        if op == "fault":
            res = self._apply_fault(payload)
            self._refresh_vision_debug_on_pause()
            self._render_all_views(force_all=True)
            self._publish_state()
            return res

        if op == "vision_debug":
            if self._vision_dbg is not None:
                self._vision_dbg.config = self._vision_dbg.config.update(payload)
                self._refresh_vision_debug_on_pause()
                self._render_all_views(force_all=True)
                self._publish_state()
                return {"ok": True, "vision_debug": self._vision_dbg.get_state_dict()}
            return {"ok": False, "error": "VisionDebugProcessor 未初始化"}

        if op == "record":
            act = str(payload.get("action", "")).lower()
            if act == "start":
                path = self._start_recording_internal(
                    tag=str(payload.get("tag", "")),
                    output_path=payload.get("output_path"),
                )
                self._publish_state()
                return {"ok": True, "recording": True, "path": str(path)}
            if act == "stop":
                saved = self._stop_recording_internal()
                self._publish_state()
                return {"ok": True, "recording": False, "path": str(saved) if saved else None}
            raise ValueError(f"未知 record 动作: {act}")

        raise ValueError(f"未知指令: {op}")

    def _do_switch_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_path = payload.get("onnx_path")
        max_vx = payload.get("max_vx")
        max_vy = payload.get("max_vy")
        max_wz = payload.get("max_wz")

        new_path: Path | None = None
        new_fmt: str | None = None
        if raw_path is not None and str(raw_path).strip():
            cand = Path(str(raw_path).strip()).expanduser()
            if not cand.is_absolute():
                cand = (REPO_ROOT / cand).resolve()
            else:
                cand = cand.resolve()
            new_fmt = detect_policy_format(cand)  # raises FileNotFoundError / ValueError before mutating state
            new_path = cand

        def _parse_lim(val: Any, name: str, upper: float = 3.5) -> float:
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.05 or fv > upper:
                raise ValueError(f"{name} 必须在 (0.05, {upper}] 范围内，收到: {val}")
            return fv

        reloaded = False
        if new_path is not None and new_path != self.policy_onnx:
            # Auto-select reasonable teleop defaults when switching models unless explicitly provided
            next_vx = _parse_lim(max_vx, "max_vx") if max_vx is not None else (2.0 if new_fmt == "supermimic_moe_v1" else 1.0)
            next_vy = _parse_lim(max_vy, "max_vy", 2.0) if max_vy is not None else (1.2 if new_fmt == "supermimic_moe_v1" else 1.0)
            next_wz = _parse_lim(max_wz, "max_wz", 3.5) if max_wz is not None else (2.0 if new_fmt == "supermimic_moe_v1" else 1.0)

            cam_cfg = CameraConfig.from_yaml(DEFAULT_CAMERA_YAML)
            ctrl = MotionController(
                max_vx=max(next_vx, self._params.vx_max),
                max_vy=max(next_vy, self._params.vy_max),
                max_yaw=max(next_wz, self._params.wz_max),
            )
            # Construct new runner first so any ONNX/contract error leaves current sim untouched
            new_runner = MuJoCoSim2SimRunner(
                onnx_path=new_path,
                scene="robocon2027",
                controller=ctrl,
                camera_cfg=cam_cfg,
                enable_camera=True,
                enable_gt_evaluation=True,
            )
            self._stop_recording_internal()
            if self._ext_renderer is not None:
                self._ext_renderer.close()
                self._ext_renderer = None
            if self._adapter is not None:
                self._adapter.close()
                self._adapter = None
            if self._runner is not None:
                self._runner.close()
            self._runner = new_runner
            self.policy_onnx = new_path
            self._teleop_max_vx = next_vx
            self._teleop_max_vy = next_vy
            self._teleop_max_wz = next_wz
            self._adapter = self._build_sensor_adapter()
            self._ext_renderer = mujoco.Renderer(self._runner.model, height=288, width=448)
            self._index_robot_geoms()
            self._reset_at_current_spawn()
            self._render_all_views(force_all=True)
            reloaded = True
        else:
            if max_vx is not None:
                self._teleop_max_vx = _parse_lim(max_vx, "max_vx")
            if max_vy is not None:
                self._teleop_max_vy = _parse_lim(max_vy, "max_vy", 2.0)
            if max_wz is not None:
                self._teleop_max_wz = _parse_lim(max_wz, "max_wz", 3.5)
            self._sync_runner_controller_limits()
            vx_lim = max(self._teleop_max_vx, self._params.vx_max)
            vy_lim = max(self._teleop_max_vy, self._params.vy_max)
            wz_lim = max(self._teleop_max_wz, self._params.wz_max)
            self._manual_cmd = VelocityCmd(
                max(-vx_lim, min(vx_lim, self._manual_cmd.vx)),
                max(-vy_lim, min(vy_lim, self._manual_cmd.vy)),
                max(-wz_lim, min(wz_lim, self._manual_cmd.wz)),
            )
            self._publish_state()

        return {
            "ok": True,
            "reloaded": reloaded,
            "policy": self._policy_info_dict(),
            "policy_presets": self._discover_policy_presets(),
        }

    def _update_course_stages(self, stages_in: list[dict[str, Any]]) -> None:
        by_idx = {int(s["index"]): s for s in stages_in if "index" in s}
        for st in self._course_stages:
            upd = by_idx.get(st["index"])
            if upd is not None and upd.get("action") in ("traverse", "bypass"):
                st["action"] = str(upd["action"])

    def _apply_fault(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._runner is not None
        cur_step = int(self._runner._control_step_count)
        act = str(payload.get("action", "")).lower()
        if act == "nan_1s":
            self._fault_nan_until_step = cur_step + 50
        elif act == "nan_toggle":
            self._fault_nan_persistent = not self._fault_nan_persistent
            if not self._fault_nan_persistent:
                self._fault_nan_until_step = -1
        elif act == "drop_1s":
            self._fault_cam_drop_until_step = cur_step + 50
        elif act == "drop_toggle":
            self._fault_cam_drop_persistent = not self._fault_cam_drop_persistent
            if not self._fault_cam_drop_persistent:
                self._fault_cam_drop_until_step = -1
        elif act == "odom_offset":
            if self._last_ost is not None and (
                abs(self._fault_odom_dx) < 1e-9
                and abs(self._fault_odom_dy) < 1e-9
                and abs(self._fault_odom_dyaw_deg) < 1e-9
            ):
                self._fault_odom_anchor_xy = self._last_ost.pos_odom[:2].copy()
            self._fault_odom_dx += float(payload.get("dx", 0.0))
            self._fault_odom_dy += float(payload.get("dy", 0.0))
            self._fault_odom_dyaw_deg += float(payload.get("dyaw_deg", 0.0))
            if self._reloc is not None:
                self._reloc.clear_votes()
            if self._full_loop_ctrl is not None and hasattr(self._full_loop_ctrl, "reloc"):
                self._full_loop_ctrl.reloc.clear_votes()
        elif act == "odom_offset_set":
            if self._last_ost is not None:
                self._fault_odom_anchor_xy = self._last_ost.pos_odom[:2].copy()
            self._fault_odom_dx = float(payload.get("dx", 0.0))
            self._fault_odom_dy = float(payload.get("dy", 0.0))
            self._fault_odom_dyaw_deg = float(payload.get("dyaw_deg", 0.0))
            if self._reloc is not None:
                self._reloc.clear_votes()
            if self._full_loop_ctrl is not None and hasattr(self._full_loop_ctrl, "reloc"):
                self._full_loop_ctrl.reloc.clear_votes()
        elif act == "d435i_noise":
            preset = str(payload.get("preset", self._d435i_noise_preset)).strip().lower()
            if preset not in VALID_D435I_NOISE_PRESETS:
                raise ValueError(f"未知 D435i 噪声预设: {preset}")
            seed_val = payload.get("seed")
            if seed_val is not None:
                self._d435i_noise_seed = int(seed_val)
            self._d435i_noise_preset = preset
            if self._adapter is not None:
                self._adapter.close()
            self._adapter = self._build_sensor_adapter()
            # Re-apply new D435i noise preset to the current camera frame immediately so
            # both d435i_depth preview and Vision Debug reflect the change even while paused!
            if self._last_pkt is not None and self._last_pkt.depth_frame is not None:
                self._refresh_last_delivered_depth_from_noise()
        elif act == "clear_all":
            self._fault_nan_until_step = -1
            self._fault_nan_persistent = False
            self._fault_cam_drop_until_step = -1
            self._fault_cam_drop_persistent = False
            self._fault_odom_dx = 0.0
            self._fault_odom_dy = 0.0
            self._fault_odom_dyaw_deg = 0.0
            self._fault_odom_anchor_xy = np.zeros(2, dtype=np.float64)
            if self._mode != "full_course":
                self._map_origin_xyz = self._init_map_origin_xyz.copy()
                self._map_origin_yaw = float(self._init_map_origin_yaw)
                if self._reloc is not None:
                    self._reloc.reset(
                        Pose2D(
                            float(self._init_map_origin_xyz[0]),
                            float(self._init_map_origin_xyz[1]),
                            float(self._init_map_origin_yaw),
                        )
                    )
            elif self._full_loop_ctrl is not None and hasattr(self._full_loop_ctrl, "reloc"):
                self._full_loop_ctrl.reloc.clear_votes()
            if self._d435i_noise_preset != "ideal":
                self._d435i_noise_preset = "ideal"
                if self._adapter is not None:
                    self._adapter.close()
                self._adapter = self._build_sensor_adapter()
                self._refresh_last_delivered_depth_from_noise()
        else:
            raise ValueError(f"未知故障注入动作: {act}")
        self._publish_state()
        return {"ok": True, "faults": self._faults_dict(), "d435i_noise": self._d435i_noise_dict()}

    def _refresh_last_delivered_depth_from_noise(self) -> None:
        """Apply active D435i noise model directly to the latest clean camera frame (when paused)."""
        if self._runner is None or self._runner.camera is None:
            return
        frame = self._runner._last_camera_frame
        if frame is None:
            return
        clean_df = DepthFrame(
            sim_time_s=float(frame.sim_time_s),
            step_index=int(frame.step_index),
            width=int(frame.intrinsics.width),
            height=int(frame.intrinsics.height),
            depth_m=frame.depth_m.copy(),
            valid_mask=frame.valid_mask.copy(),
            K=frame.intrinsics.K.copy(),
            T_BC=frame.T_body_optical.copy(),
            min_depth_m=float(self._runner.camera_cfg.min_depth_m),
            max_depth_m=float(self._runner.camera_cfg.max_depth_m),
            rgb=frame.rgb.copy(),
        )
        if self._d435i_noise_preset == "ideal":
            self._d435i_debug_sink.clear()
            self._last_delivered_depth = clean_df
        elif isinstance(self._adapter, PerturbedSensorAdapter) and self._adapter.d435i_model is not None:
            noisy, diag = self._adapter.d435i_model.apply(clean_df, return_diagnostics=True)
            self._d435i_debug_sink.cache(clean_df, noisy, diag, episode_id=0)
            self._last_delivered_depth = noisy
        if self._last_pkt is not None and self._last_delivered_depth is not None:
            self._last_pkt = replace(self._last_pkt, depth_frame=self._last_delivered_depth)

    def _faults_dict(self) -> dict[str, Any]:
        cur_step = int(self._runner._control_step_count) if self._runner is not None else 0
        nan_rem = max(0, self._fault_nan_until_step - cur_step)
        drop_rem = max(0, self._fault_cam_drop_until_step - cur_step)
        return {
            "nan_blind_active": bool(self._fault_nan_persistent or nan_rem > 0),
            "nan_blind_persistent": bool(self._fault_nan_persistent),
            "nan_blind_remaining_s": round(nan_rem * 0.02, 2),
            "cam_drop_active": bool(self._fault_cam_drop_persistent or drop_rem > 0),
            "cam_drop_persistent": bool(self._fault_cam_drop_persistent),
            "cam_drop_remaining_s": round(drop_rem * 0.02, 2),
            "odom_offset_dx_m": round(self._fault_odom_dx, 3),
            "odom_offset_dy_m": round(self._fault_odom_dy, 3),
            "odom_offset_dyaw_deg": round(self._fault_odom_dyaw_deg, 1),
            "d435i_noise_preset": self._d435i_noise_preset,
            "d435i_noise_seed": int(self._d435i_noise_seed),
            "d435i_noise_active": self._d435i_noise_preset != "ideal",
        }

    # ------------------------------------------------------------------
    # Teleport, reset, and autonomous controller construction
    # ------------------------------------------------------------------

    def _do_teleport(
        self,
        preset_id: str | None,
        *,
        random_perturb: bool,
        custom_pose: dict[str, float] | None,
        auto_switch_mode: bool,
    ) -> dict[str, Any]:
        if custom_pose is not None:
            x = float(custom_pose["x"])
            y = float(custom_pose["y"])
            z = float(custom_pose.get("z", 0.306))
            yaw_deg = float(custom_pose.get("yaw_deg", 0.0))
            max_xy = 0.10
            max_yaw = 10.0
            self._current_preset_id = "custom"
            suggested_mode = None
        else:
            pid = str(preset_id or "start_zone_1")
            if pid not in TP_PRESET_MAP:
                raise ValueError(f"未知 TP 预设: {pid}")
            preset = TP_PRESET_MAP[pid]
            x, y, z, yaw_deg = preset.x, preset.y, preset.z, preset.yaw_deg
            max_xy = preset.max_perturb_xy_m
            max_yaw = preset.max_perturb_yaw_deg
            self._current_preset_id = pid
            suggested_mode = preset.suggested_mode

        dx = dy = dyaw = 0.0
        if random_perturb:
            dx = float(self._rng.uniform(-max_xy, max_xy))
            dy = float(self._rng.uniform(-max_xy, max_xy))
            dyaw = float(self._rng.uniform(-max_yaw, max_yaw))
            x += dx
            y += dy
            yaw_deg += dyaw

        self._spawn_pos = (x, y, z)
        self._spawn_yaw = math.radians(yaw_deg)
        if auto_switch_mode and suggested_mode is not None:
            self._mode = suggested_mode
        self._reset_at_current_spawn()
        self._render_all_views(force_all=True)
        return {
            "ok": True,
            "preset_id": self._current_preset_id,
            "spawn": {"x": round(x, 4), "y": round(y, 4), "z": round(z, 4), "yaw_deg": round(yaw_deg, 2)},
            "perturbation": {"dx": round(dx, 4), "dy": round(dy, 4), "dyaw_deg": round(dyaw, 2)},
        }

    def _reset_at_current_spawn(self) -> None:
        assert self._adapter is not None and self._odom is not None and self._truth is not None
        assert self._runner is not None
        self._manual_cmd = VelocityCmd(0.0, 0.0, 0.0)
        self._last_cmd = VelocityCmd(0.0, 0.0, 0.0)
        self._adapter.reset(
            spawn_pos=self._spawn_pos,
            spawn_quat_wxyz=_yaw_to_quat_wxyz(self._spawn_yaw),
            clear_command=True,
        )
        self._odom.reset()
        self._truth.clear()
        self._wave_hist.clear()
        self._traj_true.clear()
        self._traj_odom.clear()
        self._traj_raw_odom.clear()
        self._recent_abnormal.clear()
        self._planned_path_map = []
        self._fault_nan_until_step = -1
        self._fault_cam_drop_until_step = -1
        self._chase_azim_deg = math.degrees(self._spawn_yaw) + 145.0

        # Take 1 settle tick with zero command so odom initializes and camera captures a valid initial frame
        pkt = self._adapter.step(VelocityCmd(0.0, 0.0, 0.0), capture_camera_override=True)
        if pkt.depth_frame is not None:
            self._last_delivered_depth = pkt.depth_frame
        else:
            self._last_delivered_depth = None
            self._refresh_last_delivered_depth_from_noise()
            if self._last_delivered_depth is not None:
                pkt = replace(pkt, depth_frame=self._last_delivered_depth)
        ost = self._odom.update(ProprioPacket.from_sensor_packet(pkt))
        rec = self._truth.record_from_runner(self._runner)
        # Strictly initialize map->odom prior from declared nominal spawn pose (ZERO TruthLogger/GT leakage!)
        self._init_map_origin_xyz = np.array(self._spawn_pos, dtype=np.float64)
        self._init_map_origin_yaw = float(self._spawn_yaw)
        self._map_origin_xyz = self._init_map_origin_xyz.copy()
        self._map_origin_yaw = float(self._init_map_origin_yaw)
        if self._reloc is not None:
            self._reloc.reset(
                Pose2D(
                    float(self._init_map_origin_xyz[0]),
                    float(self._init_map_origin_xyz[1]),
                    float(self._init_map_origin_yaw),
                )
            )
        self._last_bridge_track = None
        self._last_active_obstacle_type = None
        self._last_mission_target_locked = False
        if self._vision_dbg is not None:
            self._vision_dbg.reset()

        self._last_pkt = pkt
        self._last_ost = ost
        self._rebuild_active_controller()
        self._record_step_telemetry(pkt, ost, rec, abnormal_contacts=[])
        self._update_vision_debug_step(
            pkt=pkt,
            ost=ost,
            depth_override=None,
            drop_active=False,
            nan_active=False,
            bridge_det_live=None,
            bridge_track_live=None,
        )
        self._publish_state()

    def _build_mission_tracker_overrides(self) -> dict[str, Any]:
        """构造保留各关卡默认 C++ 跟踪器字段、仅覆盖工作台滑块参数的配置字典。"""
        lib = get_core_lib()
        base = _QncMissionCourseConfig()
        lib.qnc_default_mission_course_config(ctypes.byref(base))
        p = self._params

        def _patch_tracker(tr):
            tr.max_vx_fwd_m_s = float(p.vx_max)
            tr.max_vy_m_s = float(p.vy_max)
            tr.max_wz_rad_s = float(p.wz_max)
            tr.brief_flight_max_ticks = int(p.brief_flight_max_ticks)
            tr.brief_flight_min_speed_m_s = float(p.brief_flight_min_speed_m_s)
            return tr

        return {
            "bridge_fsm_overrides": {
                "cross_speed_m_s": float(min(p.bridge_cross_speed, p.vx_max)),
                "tracker": _patch_tracker(base.bridge_fsm.tracker),
            },
            "pole_fsm_overrides": {
                "curve_mode": str(p.slalom_curve_mode),
                "slalom_cruise_speed_m_s": float(min(p.slalom_cruise_speed, p.vx_max)),
                "slalom_lateral_offset_m": float(p.slalom_lateral_offset),
                "heading_max_dev_deg": float(p.slalom_heading_max_dev_deg),
                "tracker": _patch_tracker(base.pole_fsm.tracker),
            },
            "ramp_fsm_overrides": {
                "cross_speed_descend_m_s": float(min(p.ramp_descend_speed, p.vx_max)),
                "tracker": _patch_tracker(base.ramp_fsm.tracker),
            },
            "stairs_fsm_overrides": {
                "cross_speed_ascend_m_s": float(min(p.stairs_ascend_speed, p.vx_max)),
                "tracker": _patch_tracker(base.stairs_fsm.tracker),
            },
            "rough_pit_fsm_overrides": {
                "cross_speed_m_s": float(min(p.rough_pit_cross_speed, p.vx_max)),
                "tracker": _patch_tracker(base.rough_pit_fsm.tracker),
            },
        }

    def _rebuild_active_controller(self) -> None:
        if self._full_loop_ctrl is not None:
            self._full_loop_ctrl.close()
            self._full_loop_ctrl = None
        if self._bridge_skill is not None:
            self._bridge_skill.close()
            self._bridge_skill = None
        if self._mission_mgr is not None:
            self._mission_mgr.close()
            self._mission_mgr = None

        self._planned_path_map = []
        self._exclusion_boxes_map = []
        self._clearance_margin_m = None
        self._blind_mode_active = False
        self._hold_reason_name = "NONE"
        self._action_gate_name = "PASSABLE_WALK"
        self._active_stage_index = -1
        self._completed_stages = 0
        self._stage_statuses = [
            "bypassed" if s["action"] == "bypass" else "pending" for s in self._course_stages
        ]

        if self._mode == "manual":
            self._fsm_state_name = "MANUAL"
            self._mission_state_name = "MANUAL"
            return

        p = self._params
        if self._mode == "skill_bridge":
            det_cfg = BridgeDetectorConfig.from_yaml(DEFAULT_BRIDGE_DET_YAML)
            base_fsm = BridgeFsmConfig.from_yaml(DEFAULT_BRIDGE_FSM_YAML, tracker_yaml_path=DEFAULT_TRACKER_YAML)
            patched_tr = replace(
                base_fsm.tracker,
                max_vx_fwd_m_s=float(p.vx_max),
                max_vy_m_s=float(p.vy_max),
                max_wz_rad_s=float(p.wz_max),
                brief_flight_max_ticks=int(p.brief_flight_max_ticks),
                brief_flight_min_speed_m_s=float(p.brief_flight_min_speed_m_s),
            )
            fsm_cfg = replace(
                base_fsm,
                cross_speed_m_s=float(min(p.bridge_cross_speed, p.vx_max)),
                tracker=patched_tr,
            )
            self._bridge_skill = NarrowBridgeSkill(detector_cfg=det_cfg, fsm_cfg=fsm_cfg)
            self._fsm_state_name = "SEARCH"
            self._mission_state_name = "RUNNING_SKILL"
            return

        ov = self._build_mission_tracker_overrides()

        if self._mode == "skill_slalom":
            specs = [MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, 0.90, l_turn_deg=90.0, timeout_s=45.0)]
            self._mission_mgr = CppMissionManager(specs, **ov)
            self._fsm_state_name = "SEARCH"
            self._mission_state_name = "RUNNING_STAGE"
            return

        if self._mode == "skill_stairs":
            specs = [MissionStageSpec(ObstacleType.STAIRS, 0.64, 0.80, expect_descending=False, timeout_s=30.0)]
            self._mission_mgr = CppMissionManager(specs, **ov)
            self._fsm_state_name = "SEARCH"
            self._mission_state_name = "RUNNING_STAGE"
            return

        if self._mode == "skill_ramp":
            specs = [
                MissionStageSpec(
                    ObstacleType.RAMP,
                    1.00,
                    0.80,
                    expect_descending=True,
                    timeout_s=30.0,
                    transition_hint=TransitionHint(max_safe_advance_m=0.15),
                )
            ]
            self._mission_mgr = CppMissionManager(specs, **ov)
            self._fsm_state_name = "SEARCH"
            self._mission_state_name = "RUNNING_STAGE"
            return

        if self._mode == "skill_rough_pit":
            specs = [
                MissionStageSpec(
                    ObstacleType.ROUGH_PIT,
                    1.48,
                    0.95,
                    arm2_length_m=1.48,
                    l_turn_deg=90.0,
                    timeout_s=35.0,
                )
            ]
            self._mission_mgr = CppMissionManager(specs, **ov)
            self._fsm_state_name = "SEARCH"
            self._mission_state_name = "RUNNING_STAGE"
            return

        if self._mode == "full_course":
            mod = _load_full_loop_module()
            cfg = yaml.safe_load(DEFAULT_FULL_LOOP_YAML.read_text(encoding="utf-8")) or {}
            # Apply user per-stage traverse/bypass choices where supported (e.g. high_wall)
            by_idx = {int(s["index"]): s for s in self._course_stages}
            for i, st_cfg in enumerate(cfg.get("stages", [])):
                ui_st = by_idx.get(i)
                if ui_st is not None and ui_st.get("action") in ("traverse", "bypass"):
                    want = str(ui_st["action"])
                    if want == "bypass" and st_cfg.get("bypass_corridor"):
                        st_cfg["mode"] = "bypass"
                    elif want == "traverse" and st_cfg.get("obstacle_type") in (
                        "stairs",
                        "l_piles_slalom",
                        "high_wall",
                        "narrow_bridge",
                        "ramp",
                    ):
                        st_cfg["mode"] = "traverse"
            # Pass full_loop_profile (safe / race_60s) cleanly into FullLoopController.
            # Strictly use YAML start_nominal prior (zero ground truth fed to controller!).
            fl_profile = str(self._params.full_loop_profile)
            fl_overrides: dict[str, Any] = {}
            if fl_profile == "safe":
                fl_overrides["pole_fsm_overrides"] = {"curve_mode": str(self._params.slalom_curve_mode)}
            self._full_loop_ctrl = mod.FullLoopController(
                cfg,
                profile=fl_profile,
                mission_overrides=fl_overrides,
            )
            self._map_origin_xyz[0] = float(self._full_loop_ctrl.T_map_odom.x)
            self._map_origin_xyz[1] = float(self._full_loop_ctrl.T_map_odom.y)
            self._map_origin_yaw = float(self._full_loop_ctrl.T_map_odom.yaw)
            self._exclusion_boxes_map = self._full_loop_ctrl.get_exclusion_boxes_map()
            self._fsm_state_name = str(self._full_loop_ctrl.subphase)
            self._mission_state_name = "RUNNING_FULL_LOOP"
            self._active_stage_index = 0
            self._stage_statuses = [
                "running" if i == 0 else ("bypassed" if s["action"] == "bypass" else "pending")
                for i, s in enumerate(self._course_stages)
            ]
            self._stage_elapsed_s = [0.0 for _ in self._course_stages]
            self._full_loop_elapsed_s = 0.0

    # ------------------------------------------------------------------
    # Single 50 Hz control step & fault injection
    # ------------------------------------------------------------------

    def _apply_odom_fault(self, ost: LegOdomState) -> LegOdomState:
        if (
            abs(self._fault_odom_dx) < 1e-9
            and abs(self._fault_odom_dy) < 1e-9
            and abs(self._fault_odom_dyaw_deg) < 1e-9
        ):
            return ost
        # Kinematically consistent SE(2) drift around injection anchor:
        #   pos' = anchor + R(dyaw)*(pos - anchor) + [dx, dy]
        #   vel_odom' = R(dyaw)*vel_odom
        #   quat' = qz(dyaw) * quat
        dyaw = math.radians(self._fault_odom_dyaw_deg)
        c, s = math.cos(dyaw), math.sin(dyaw)
        pos = ost.pos_odom.copy()
        rx = float(pos[0] - self._fault_odom_anchor_xy[0])
        ry = float(pos[1] - self._fault_odom_anchor_xy[1])
        pos[0] = float(self._fault_odom_anchor_xy[0]) + c * rx - s * ry + self._fault_odom_dx
        pos[1] = float(self._fault_odom_anchor_xy[1]) + s * rx + c * ry + self._fault_odom_dy
        pos.setflags(write=False)
        vel_o = ost.vel_odom.copy()
        vx_o, vy_o = float(vel_o[0]), float(vel_o[1])
        vel_o[0] = c * vx_o - s * vy_o
        vel_o[1] = s * vx_o + c * vy_o
        vel_o.setflags(write=False)
        qz = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=np.float64)
        quat = _quat_mul_wxyz(qz, ost.quat_odom_body_wxyz)
        quat.setflags(write=False)
        return replace(ost, pos_odom=pos, vel_odom=vel_o, quat_odom_body_wxyz=quat)

    def _detect_abnormal_contacts(self) -> list[str]:
        assert self._runner is not None
        m = self._runner.model
        d = self._runner.data
        issues: list[str] = []
        seen: set[str] = set()
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            r1 = g1 in self._robot_all_geom_ids
            r2 = g2 in self._robot_all_geom_ids
            if r1 == r2:
                continue  # Ignore env-env or self-self
            rg, eg = (g1, g2) if r1 else (g2, g1)
            rname = m.geom(rg).name or f"geom_{rg}"
            ename = m.geom(eg).name or f"geom_{eg}"
            tag = None
            if eg in self._pole_geom_ids:
                tag = f"POLE_HIT: {rname} <-> {ename}"
            elif rg in self._robot_non_foot_geom_ids:
                tag = f"BODY_CONTACT: {rname} <-> {ename}"
            if tag and tag not in seen:
                seen.add(tag)
                issues.append(tag)
        return issues

    def _odom_xy_to_map(self, ox: float, oy: float) -> list[float]:
        c = math.cos(self._map_origin_yaw)
        s = math.sin(self._map_origin_yaw)
        mx = float(self._map_origin_xyz[0]) + c * ox - s * oy
        my = float(self._map_origin_xyz[1]) + s * ox + c * oy
        return [round(mx, 4), round(my, 4)]

    def _step_once(self, *, render_views: bool) -> None:
        assert self._runner is not None and self._adapter is not None
        assert self._odom is not None and self._truth is not None

        cmd_to_apply = self._manual_cmd if self._mode == "manual" else self._last_cmd
        pkt = self._adapter.step(cmd_to_apply)
        if pkt.depth_frame is not None:
            self._last_delivered_depth = pkt.depth_frame
        ost_raw = self._odom.update(ProprioPacket.from_sensor_packet(pkt))
        ost = self._apply_odom_fault(ost_raw)
        rec = self._truth.record_from_runner(self._runner)

        # Check vision fault injections
        cur_step = int(self._runner._control_step_count)
        nan_active = self._fault_nan_persistent or (cur_step <= self._fault_nan_until_step)
        drop_active = self._fault_cam_drop_persistent or (cur_step <= self._fault_cam_drop_until_step)
        depth_override: DepthFrame | None = None
        if pkt.depth_frame is not None and nan_active and not drop_active:
            depth_override = _make_all_nan_depth_frame(pkt.depth_frame)

        # Run autonomous skill / mission manager (strictly whitelist SensorPacket + LegOdomState!)
        bridge_det_live = None
        if self._mode == "manual":
            self._last_cmd = self._manual_cmd
            self._fsm_state_name = "MANUAL"
            self._mission_state_name = "MANUAL"
            self._hold_reason_name = "NONE"
            self._planned_path_map = []
        elif self._mode == "skill_bridge" and self._bridge_skill is not None:
            res = self._bridge_skill.step(
                pkt,
                ost,
                depth_override=depth_override,
                force_drop_vision=drop_active,
            )
            fo = res.fsm_out
            bridge_det_live = res.detection
            if res.track is not None and res.track.is_locked:
                self._last_bridge_track = res.track
            self._last_cmd = VelocityCmd(0.0, 0.0, 0.0) if fo.skill_completed else fo.cmd
            self._fsm_state_name = "DONE" if fo.skill_completed else fo.state.name
            self._mission_state_name = "COMPLETED" if fo.skill_completed else "RUNNING_BRIDGE"
            self._hold_reason_name = fo.hold_reason.name
            self._clearance_margin_m = round(float(fo.clearance_margin_m), 4)
            self._blind_mode_active = bool(fo.blind_mode_active)
            if cur_step % 5 == 0:
                path = self._bridge_skill.fsm.get_active_path()
                if path is not None and len(path.points) >= 2:
                    step_n = max(1, len(path.points) // 60)
                    self._planned_path_map = [
                        self._odom_xy_to_map(pt.x, pt.y) for pt in path.points[::step_n]
                    ]
                else:
                    self._planned_path_map = []
        elif self._mode == "full_course" and self._full_loop_ctrl is not None:
            fl = self._full_loop_ctrl
            if fl.done and not fl.failed:
                # Defensive terminal latch: keep zero velocity & DONE forever on platform_09
                self._last_cmd = VelocityCmd(0.0, 0.0, 0.0)
                fl.step(pkt, ost, depth_override=depth_override, force_drop_vision=drop_active)
            else:
                self._last_cmd = fl.step(
                    pkt,
                    ost,
                    depth_override=depth_override,
                    force_drop_vision=drop_active,
                )
            # Sync map->odom origin from FullLoopController relocalization (pure sensor-side!)
            self._map_origin_xyz[0] = float(fl.T_map_odom.x)
            self._map_origin_xyz[1] = float(fl.T_map_odom.y)
            self._map_origin_yaw = float(fl.T_map_odom.yaw)
            if fl.done and not fl.failed:
                self._last_cmd = VelocityCmd(0.0, 0.0, 0.0)
                self._fsm_state_name = "DONE"
                self._mission_state_name = "MISSION_COMPLETE"
                self._hold_reason_name = "NONE"
                self._planned_path_map = []
            else:
                self._fsm_state_name = str(fl.subphase)
                self._mission_state_name = (
                    "SAFETY_HOLD" if fl.failed else "RUNNING_FULL_LOOP"
                )
                self._hold_reason_name = str(fl.fail_reason) if fl.failed else "NONE"
            self._active_stage_index = int(min(fl.stage_idx, len(fl.stages) - 1)) if fl.stages else -1
            self._completed_stages = sum(1 for oc in fl.outcomes if oc.status == "PASSED")
            if 0 <= fl.stage_idx < len(fl.stages):
                st_cur = fl.stages[fl.stage_idx]
                try:
                    self._last_active_obstacle_type = ObstacleType.from_name(str(st_cur["obstacle_type"]))
                except Exception:
                    self._last_active_obstacle_type = None
                self._last_mission_target_locked = bool(fl.outcomes[fl.stage_idx].detected)
                self._action_gate_name = (
                    "BYPASS_SMOOTH_CURVE" if fl.subphase == "BYPASS_ROUTE"
                    else ("HIGH_WALL_SPRINT" if fl.subphase == "HW_ATTEMPT" else "PASSABLE_WALK")
                )
            else:
                self._last_active_obstacle_type = None
                self._last_mission_target_locked = False
            status_map = {
                "PENDING": "pending",
                "ACTIVE": "running",
                "PASSED": "completed",
                "BYPASSED": "bypassed",
                "FAILED": "hold",
            }
            self._stage_statuses = [status_map.get(oc.status, "pending") for oc in fl.outcomes]
            sim_t_now = float(pkt.sim_time_s)
            elapsed_list: list[float] = []
            for oc in fl.outcomes:
                if oc.end_time_s > oc.start_time_s:
                    elapsed_list.append(round(float(oc.end_time_s - oc.start_time_s), 2))
                elif oc.status == "ACTIVE":
                    elapsed_list.append(round(max(0.0, sim_t_now - float(oc.start_time_s)), 2))
                else:
                    elapsed_list.append(0.0)
            self._stage_elapsed_s = elapsed_list
            if fl.done and fl.outcomes:
                done_end = max((float(oc.end_time_s) for oc in fl.outcomes if oc.end_time_s > 0.0), default=sim_t_now)
                self._full_loop_elapsed_s = round(done_end, 2)
            else:
                self._full_loop_elapsed_s = round(sim_t_now, 2)
            if not fl.done and cur_step % 3 == 0:
                self._planned_path_map = fl.get_planned_path_map()
        elif self._mission_mgr is not None:
            mout = self._mission_mgr.step(
                pkt,
                ost,
                depth_override=depth_override,
                force_drop_vision=drop_active,
            )
            if mout.mission_state == MissionState.MISSION_COMPLETE:
                self._last_cmd = VelocityCmd(0.0, 0.0, 0.0)
                self._fsm_state_name = "DONE"
            else:
                self._last_cmd = mout.cmd
                self._fsm_state_name = mout.active_skill_state.name
            self._mission_state_name = mout.mission_state.name
            self._hold_reason_name = mout.hold_reason.name
            self._action_gate_name = mout.action_gate.name
            self._active_stage_index = int(mout.active_stage_index)
            self._completed_stages = int(mout.completed_stages)
            self._last_active_obstacle_type = mout.active_obstacle_type
            self._last_mission_target_locked = bool(mout.active_target_locked)
            if self._mode == "full_course":
                logs = self._mission_mgr.get_stage_logs()
                statuses = ["bypassed" if s["action"] == "bypass" else "pending" for s in self._course_stages]
                for sub_i, course_i in enumerate(self._active_course_indices):
                    if sub_i < len(logs):
                        lg = logs[sub_i]
                        if lg.completed:
                            statuses[course_i] = "completed"
                        elif sub_i == mout.active_stage_index:
                            if mout.mission_state == MissionState.CAPABILITY_HOLD:
                                statuses[course_i] = "capability_hold"
                            elif mout.mission_state in (MissionState.SAFETY_HOLD, MissionState.FAILED):
                                statuses[course_i] = "hold"
                            else:
                                statuses[course_i] = "running"
                self._stage_statuses = statuses
            if cur_step % 5 == 0:
                path = self._mission_mgr.get_active_path()
                if path is not None and len(path.points) >= 2:
                    step_n = max(1, len(path.points) // 60)
                    self._planned_path_map = [
                        self._odom_xy_to_map(pt.x, pt.y) for pt in path.points[::step_n]
                    ]
                else:
                    self._planned_path_map = []
        else:
            self._last_cmd = VelocityCmd(0.0, 0.0, 0.0)

        abnormal = self._detect_abnormal_contacts()
        if is_robot_fallen(rec.pos_world_m, rec.rpy_rad):
            abnormal.append("FALLEN: tilt/height out of envelope")
        if abnormal:
            self._recent_abnormal.append({
                "t": round(float(rec.sim_time_s), 2),
                "events": abnormal[:3],
            })

        # Smooth chase camera azimuth toward robot yaw + 145 deg
        target_az = math.degrees(float(rec.rpy_rad[2])) + 145.0
        diff_az = ((target_az - self._chase_azim_deg + 180.0) % 360.0) - 180.0
        self._chase_azim_deg += 0.06 * diff_az

        self._record_step_telemetry(pkt, ost, rec, abnormal_contacts=abnormal)

        # Update real Vision Debug processor on camera frames (or fault/forced render ticks)
        if self._vision_dbg is not None and (pkt.depth_frame is not None or drop_active or nan_active or render_views):
            if pkt.depth_frame is not None or drop_active or nan_active:
                self._last_ost = ost_raw
                self._update_vision_debug_step(
                    pkt=pkt,
                    ost=ost,
                    depth_override=depth_override,
                    drop_active=drop_active,
                    nan_active=nan_active,
                    bridge_det_live=bridge_det_live,
                    bridge_track_live=self._last_bridge_track,
                )
                # Unified obstacle scan -> map->odom relocalization in single-stage & manual modes!
                if (
                    self._mode != "full_course"
                    and pkt.depth_frame is not None
                    and not drop_active
                    and not nan_active
                    and self._try_workbench_obstacle_reloc(ost)
                ):
                    # Immediately refresh telemetry so 2D corrected map box & drift snap on the same tick
                    self._record_step_telemetry(pkt, ost, rec, abnormal_contacts=abnormal)
                else:
                    self._publish_state()

        if render_views or self._rec_writer is not None:
            # Render at ~16 Hz (every 3 steps @ 50Hz)
            if render_views or (cur_step % 3 == 0):
                self._render_all_views(force_all=(self._rec_writer is not None))
                if self._rec_writer is not None:
                    self._write_recording_frame()

    def _try_workbench_obstacle_reloc(self, ost: LegOdomState) -> bool:
        """Feed live C++17 detector output into ArenaObstacleRelocalizer (zero GT, HEALTHY + low-speed)."""
        if self._reloc is None or self._vision_dbg is None:
            return False
        det_kind, raw_det = self._vision_dbg.get_last_raw_detection()
        if raw_det is None or det_kind == "none":
            return False
        res = None
        if det_kind == "bridge":
            res = self._reloc.observe_bridge(raw_det, ost)
        elif det_kind == "ramp_stairs":
            res = self._reloc.observe_ramp_stairs(raw_det, ost)
        elif det_kind == "ext":
            res = self._reloc.observe_ext_obstacle(raw_det, ost)
        elif det_kind == "pole_slalom":
            res = self._reloc.observe_pole_slalom(raw_det, ost)
        if res is not None and res.applied:
            self._map_origin_xyz[0] = float(res.T_map_odom.x)
            self._map_origin_xyz[1] = float(res.T_map_odom.y)
            self._map_origin_yaw = float(res.T_map_odom.yaw)
            return True
        return False

    def _get_reloc_telemetry(self) -> dict[str, Any]:
        if self._mode == "full_course" and self._full_loop_ctrl is not None and hasattr(self._full_loop_ctrl, "reloc"):
            return self._full_loop_ctrl.reloc.get_telemetry_dict()
        if self._reloc is not None:
            return self._reloc.get_telemetry_dict()
        return {
            "applied_count": 0,
            "last_source": "NONE",
            "last_dof_mode": "NONE",
            "last_time_s": None,
            "last_status": "IDLE",
            "pending_votes": 0,
            "required_votes": 3,
            "T_map_odom": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
            "delta_from_init": {"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0},
            "last_jump": {"pos_cm": 0.0, "dx_cm": 0.0, "dy_cm": 0.0, "yaw_deg": 0.0},
        }

    def _get_live_pole_slots_map(self) -> list[list[float]] | None:
        """Extract live locked P0..P5 global pole slot coordinates in odom_map (zero GT)."""
        pout: dict[str, Any] | None = None
        if self._mode == "full_course" and self._full_loop_ctrl is not None and hasattr(self._full_loop_ctrl, "get_active_pole_slalom_output"):
            pout = self._full_loop_ctrl.get_active_pole_slalom_output()
        elif self._mode == "skill_slalom" and self._mission_mgr is not None:
            try:
                pout = self._mission_mgr.get_pole_slalom_output()
            except Exception:
                pout = None
        if not pout or int(pout.get("confirmed_pole_count", 0)) < 2:
            return None
        raw_poles = pout.get("estimated_poles_odom")
        if not raw_poles or len(raw_poles) != 6:
            return None
        return [self._odom_xy_to_map(float(pt[0]), float(pt[1])) for pt in raw_poles]

    def _update_vision_debug_step(
        self,
        *,
        pkt: SensorPacket,
        ost: LegOdomState,
        depth_override: DepthFrame | None,
        drop_active: bool,
        nan_active: bool,
        bridge_det_live: Any,
        bridge_track_live: Any,
    ) -> None:
        if self._vision_dbg is None:
            return
        self._last_pkt = pkt
        eff_depth = None if drop_active else (depth_override if depth_override is not None else pkt.depth_frame)
        self._vision_dbg.process_frame(
            depth_frame=eff_depth,
            imu=pkt.imu,
            odom=ost,
            odom_map_pose=self._last_odom_map_pose,
            mode=self._mode,
            preset_id=self._current_preset_id,
            fsm_state_name=self._fsm_state_name,
            drop_active=drop_active,
            nan_active=nan_active,
            bridge_det_live=bridge_det_live,
            bridge_track_live=bridge_track_live,
            mission_target_locked=self._last_mission_target_locked,
            active_obstacle_type=self._last_active_obstacle_type,
            live_pole_slots_map=self._get_live_pole_slots_map(),
        )

    def _refresh_vision_debug_on_pause(self) -> None:
        if self._vision_dbg is None or self._last_pkt is None or self._last_ost is None or self._runner is None:
            return
        cur_step = int(self._runner._control_step_count)
        nan_active = self._fault_nan_persistent or (cur_step <= self._fault_nan_until_step)
        drop_active = self._fault_cam_drop_persistent or (cur_step <= self._fault_cam_drop_until_step)
        # Apply current odom fault offset if active
        ost_eff = self._apply_odom_fault(self._last_ost)
        c0 = math.cos(self._map_origin_yaw)
        s0 = math.sin(self._map_origin_yaw)
        ox, oy = float(ost_eff.pos_odom[0]), float(ost_eff.pos_odom[1])
        self._last_odom_map_pose = (
            float(self._map_origin_xyz[0]) + c0 * ox - s0 * oy,
            float(self._map_origin_xyz[1]) + s0 * ox + c0 * oy,
            _wrap_pi(self._map_origin_yaw + _quat_wxyz_to_yaw(ost_eff.quat_odom_body_wxyz)),
        )
        # Obtain fresh DepthFrame from last packet (or synthesize NaN if nan_active)
        df = self._last_pkt.depth_frame
        if df is not None and nan_active and not drop_active:
            df = _make_all_nan_depth_frame(df)
        self._vision_dbg.process_frame(
            depth_frame=None if drop_active else df,
            imu=self._last_pkt.imu,
            odom=ost_eff,
            odom_map_pose=self._last_odom_map_pose,
            mode=self._mode,
            preset_id=self._current_preset_id,
            fsm_state_name=self._fsm_state_name,
            drop_active=drop_active,
            nan_active=nan_active,
            bridge_det_live=None,
            bridge_track_live=self._last_bridge_track,
            mission_target_locked=self._last_mission_target_locked,
            active_obstacle_type=self._last_active_obstacle_type,
            live_pole_slots_map=self._get_live_pole_slots_map(),
        )

    def _record_step_telemetry(
        self,
        pkt: SensorPacket,
        ost: LegOdomState,
        rec: Any,
        *,
        abnormal_contacts: list[str],
    ) -> None:
        assert self._runner is not None
        d = self._runner.sensor_data

        # True foot & shank XY positions (for faithful 2D footprint & rear-bent shank envelope)
        feet_map: dict[str, list[float]] = {}
        foot_xy_list: list[tuple[float, float]] = []
        for leg, gid in self._foot_geom_ids.items():
            xy = d.geom_xpos[gid, :2]
            feet_map[leg] = [round(float(xy[0]), 4), round(float(xy[1]), 4)]
            foot_xy_list.append((float(xy[0]), float(xy[1])))

        shanks_map: dict[str, list[float]] = {}
        shank_xy_list: list[tuple[float, float]] = []
        for leg, gid in self._shank_geom_ids.items():
            xy = d.geom_xpos[gid, :2]
            shanks_map[leg] = [round(float(xy[0]), 4), round(float(xy[1]), 4)]
            shank_xy_list.append((float(xy[0]), float(xy[1])))

        # 1. Raw uncorrected odom in map frame (frozen initial origin -> shows true IMU/odom drift)
        ci = math.cos(self._init_map_origin_yaw)
        si = math.sin(self._init_map_origin_yaw)
        ox, oy, oz = float(ost.pos_odom[0]), float(ost.pos_odom[1]), float(ost.pos_odom[2])
        odom_yaw_local = _quat_wxyz_to_yaw(ost.quat_odom_body_wxyz)
        raw_map_x = float(self._init_map_origin_xyz[0]) + ci * ox - si * oy
        raw_map_y = float(self._init_map_origin_xyz[1]) + si * ox + ci * oy
        raw_map_z = float(self._init_map_origin_xyz[2]) + oz
        raw_map_yaw = _wrap_pi(self._init_map_origin_yaw + odom_yaw_local)

        # 2. Relocalized map estimate (T_map_odom * T_odom_body)
        c0 = math.cos(self._map_origin_yaw)
        s0 = math.sin(self._map_origin_yaw)
        odom_map_x = float(self._map_origin_xyz[0]) + c0 * ox - s0 * oy
        odom_map_y = float(self._map_origin_xyz[1]) + s0 * ox + c0 * oy
        odom_map_z = float(self._map_origin_xyz[2]) + oz
        odom_map_yaw = _wrap_pi(self._map_origin_yaw + odom_yaw_local)
        self._last_odom_map_pose = (odom_map_x, odom_map_y, odom_map_yaw)

        gt_x, gt_y, gt_z = float(rec.pos_world_m[0]), float(rec.pos_world_m[1]), float(rec.pos_world_m[2])
        gt_roll, gt_pitch, gt_yaw = float(rec.rpy_rad[0]), float(rec.rpy_rad[1]), float(rec.rpy_rad[2])
        drift_2d_cm = math.hypot(odom_map_x - gt_x, odom_map_y - gt_y) * 100.0
        drift_3d_cm = math.sqrt((odom_map_x - gt_x) ** 2 + (odom_map_y - gt_y) ** 2 + (odom_map_z - gt_z) ** 2) * 100.0
        drift_yaw_deg = math.degrees(_wrap_pi(odom_map_yaw - gt_yaw))
        raw_d2_cm = math.hypot(raw_map_x - gt_x, raw_map_y - gt_y) * 100.0
        raw_dyaw_deg = math.degrees(_wrap_pi(raw_map_yaw - gt_yaw))

        clearances = compute_clearances_mm(rec.pos_world_m, foot_xy_list, shank_xy_list)

        cur_step = int(self._runner._control_step_count)
        if cur_step % 2 == 0 or len(self._wave_hist) == 0:
            self._wave_hist.append({
                "t": round(float(rec.sim_time_s), 3),
                "vx_cmd": round(float(self._last_cmd.vx), 3),
                "vx_act": round(float(rec.lin_vel_body_m_s[0]), 3),
                "vy_cmd": round(float(self._last_cmd.vy), 3),
                "vy_act": round(float(rec.lin_vel_body_m_s[1]), 3),
                "pitch_deg": round(math.degrees(gt_pitch), 2),
                "roll_deg": round(math.degrees(gt_roll), 2),
                "odom_conf": round(float(ost.confidence), 3),
                "stance_legs": int(ost.active_stance_legs),
                "drift_2d_cm": round(drift_2d_cm, 2),
            })

        if not self._traj_true or math.hypot(gt_x - self._traj_true[-1][0], gt_y - self._traj_true[-1][1]) >= 0.025:
            self._traj_true.append([round(gt_x, 4), round(gt_y, 4)])
            self._traj_odom.append([round(odom_map_x, 4), round(odom_map_y, 4)])
            self._traj_raw_odom.append([round(raw_map_x, 4), round(raw_map_y, 4)])

        self._publish_state(
            sim_time_s=float(rec.sim_time_s),
            control_step=cur_step,
            gt_pose={
                "x": round(gt_x, 4),
                "y": round(gt_y, 4),
                "z": round(gt_z, 4),
                "roll_deg": round(math.degrees(gt_roll), 2),
                "pitch_deg": round(math.degrees(gt_pitch), 2),
                "yaw_deg": round(math.degrees(gt_yaw), 2),
                "yaw_rad": round(gt_yaw, 5),
                "vx": round(float(rec.lin_vel_body_m_s[0]), 3),
                "vy": round(float(rec.lin_vel_body_m_s[1]), 3),
                "wz": round(float(rec.ang_vel_body_rad_s[2]), 3),
            },
            raw_odom_pose={
                "x": round(raw_map_x, 4),
                "y": round(raw_map_y, 4),
                "z": round(raw_map_z, 4),
                "yaw_deg": round(math.degrees(raw_map_yaw), 2),
                "yaw_rad": round(raw_map_yaw, 5),
            },
            map_pose={
                "x": round(odom_map_x, 4),
                "y": round(odom_map_y, 4),
                "z": round(odom_map_z, 4),
                "yaw_deg": round(math.degrees(odom_map_yaw), 2),
                "yaw_rad": round(odom_map_yaw, 5),
            },
            odom_pose={
                "x": round(odom_map_x, 4),
                "y": round(odom_map_y, 4),
                "z": round(odom_map_z, 4),
                "yaw_deg": round(math.degrees(odom_map_yaw), 2),
                "yaw_rad": round(odom_map_yaw, 5),
                "local_x": round(ox, 4),
                "local_y": round(oy, 4),
                "local_z": round(oz, 4),
                "confidence": round(float(ost.confidence), 3),
                "health": ost.health.name,
                "active_stance_legs": int(ost.active_stance_legs),
                "stance_prob": [round(float(v), 2) for v in ost.stance_prob],
                "zupt": bool(ost.zupt_active),
            },
            drift={
                "d2_cm": round(drift_2d_cm, 2),
                "d3_cm": round(drift_3d_cm, 2),
                "dyaw_deg": round(drift_yaw_deg, 2),
                "raw_d2_cm": round(raw_d2_cm, 2),
                "raw_dyaw_deg": round(raw_dyaw_deg, 2),
                "corr_d2_cm": round(drift_2d_cm, 2),
                "corr_dyaw_deg": round(drift_yaw_deg, 2),
            },
            feet_map=feet_map,
            shanks_map=shanks_map,
            clearances=clearances,
            abnormal_contacts=abnormal_contacts,
        )

    def _publish_state(self, **overrides: Any) -> None:
        with self._lock:
            base = dict(self._state_snapshot)
            base.update(overrides)
            base["running"] = self._running
            base["speed_scale"] = self._speed_scale
            base["rtf"] = self._rtf_estimate
            base["mode"] = self._mode
            base["preset_id"] = self._current_preset_id
            base["fsm_state"] = self._fsm_state_name
            base["mission_state"] = self._mission_state_name
            base["hold_reason"] = self._hold_reason_name
            base["action_gate"] = self._action_gate_name
            base["active_stage_index"] = self._active_stage_index
            base["completed_stages"] = self._completed_stages
            base["clearance_margin_m"] = self._clearance_margin_m
            base["blind_mode_active"] = self._blind_mode_active
            base["cmd"] = {
                "vx": round(float(self._last_cmd.vx), 3),
                "vy": round(float(self._last_cmd.vy), 3),
                "wz": round(float(self._last_cmd.wz), 3),
            }
            base["params"] = self._params.to_dict()
            base["policy"] = self._policy_info_dict()
            base["full_loop_profile"] = self._params.full_loop_profile
            base["full_loop_elapsed_s"] = round(float(self._full_loop_elapsed_s), 2)
            base["faults"] = self._faults_dict()
            base["d435i_noise"] = self._d435i_noise_dict()
            base["exclusion_boxes"] = list(self._exclusion_boxes_map)
            base["course_stages"] = [
                {
                    **s,
                    "status": self._stage_statuses[i] if i < len(self._stage_statuses) else "pending",
                    "elapsed_s": self._stage_elapsed_s[i] if i < len(self._stage_elapsed_s) else 0.0,
                }
                for i, s in enumerate(self._course_stages)
            ]
            base["waveforms"] = list(self._wave_hist)
            base["traj_true"] = list(self._traj_true)
            base["traj_odom"] = list(self._traj_odom)
            base["traj_raw_odom"] = list(self._traj_raw_odom)
            base["reloc"] = self._get_reloc_telemetry()
            base["planned_path"] = list(self._planned_path_map)
            base["recent_abnormal"] = list(self._recent_abnormal)
            base["recording"] = {
                "active": self._rec_writer is not None,
                "path": str(self._rec_path) if self._rec_path else None,
                "frames": self._rec_frames,
                "duration_s": round(
                    max(0.0, float(base.get("sim_time_s", 0.0)) - self._rec_start_sim_t), 2
                ) if self._rec_writer is not None else 0.0,
                "last_saved": self._last_saved_video,
            }
            if self._vision_dbg is not None:
                base["vision_debug"] = self._vision_dbg.get_state_dict()
            self._state_snapshot = base
            self._state_seq += 1
            self._state_cond.notify_all()

    # ------------------------------------------------------------------
    # Multi-view camera rendering & MP4 recording
    # ------------------------------------------------------------------

    def _should_render_view(self, view: str, force_all: bool) -> bool:
        if force_all:
            return True
        now = time.monotonic()
        with self._lock:
            if view in self._active_views:
                return True
            if (now - self._view_last_access.get(view, 0.0)) < 5.0:
                return True
        return False

    def _render_ext_camera(
        self,
        lookat: tuple[float, float, float],
        distance: float,
        azimuth: float,
        elevation: float,
        label: str,
    ) -> np.ndarray:
        assert self._runner is not None and self._ext_renderer is not None
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = np.asarray(lookat, dtype=np.float64)
        cam.distance = float(distance)
        cam.azimuth = float(azimuth)
        cam.elevation = float(elevation)
        self._ext_renderer.update_scene(self._runner.sensor_data, camera=cam)
        rgb = self._ext_renderer.render().copy()
        cv2.rectangle(rgb, (0, 0), (rgb.shape[1], 22), (14, 18, 26), -1)
        cv2.putText(
            rgb,
            label,
            (8, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return rgb

    def _render_d435i_views(self) -> tuple[np.ndarray, np.ndarray]:
        assert self._runner is not None and self._runner.camera is not None
        cur_step = int(self._runner._control_step_count)
        nan_active = self._fault_nan_persistent or (cur_step <= self._fault_nan_until_step)
        drop_active = self._fault_cam_drop_persistent or (cur_step <= self._fault_cam_drop_until_step)

        frame: CameraFrame | None = self._runner._last_camera_frame
        if frame is None:
            frame = self._runner.camera.capture(self._runner.sensor_data, step_index=self._runner._physics_step_count)

        dbg_on = self._vision_dbg is not None and self._vision_dbg.config.enabled
        dbg_hud = dbg_on and self._vision_dbg.config.hud

        rgb = frame.rgb.copy()
        if drop_active:
            rgb = (rgb * 0.25).astype(np.uint8)
            cv2.putText(rgb, "FAULT: CAMERA FRAME DROP", (22, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 72, 72), 2, cv2.LINE_AA)
            depth_vis = np.full_like(rgb, (38, 18, 48))
            cv2.putText(depth_vis, "NO DEPTH FRAME (DROPPED)", (26, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 96, 96), 2, cv2.LINE_AA)
        elif nan_active:
            # Synthesize all-NaN depth visualization clearly showing blind zone
            nan_frame = CameraFrame(
                sim_time_s=frame.sim_time_s,
                step_index=frame.step_index,
                rgb=frame.rgb,
                depth_m=np.full_like(frame.depth_m, np.nan),
                depth_raw_m=np.full_like(frame.depth_raw_m, np.nan),
                valid_mask=np.zeros_like(frame.valid_mask),
                intrinsics=frame.intrinsics,
                extrinsics=frame.extrinsics,
                T_body_optical=frame.T_body_optical,
                depth_64x64_c_scheme=None,
            )
            depth_vis = self._runner.camera.colorize_depth(nan_frame)
            cv2.putText(depth_vis, "FAULT: ALL-NaN BLIND ZONE", (22, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 80, 180), 2, cv2.LINE_AA)
        else:
            # CRITICAL: Colorize the EXACT delivered (potentially D435i-noised) DepthFrame that
            # feeds the controller & VisionDebugProcessor — NEVER preview un-noised raw depth!
            eff_df = self._last_delivered_depth
            if eff_df is not None:
                eff_cam = CameraFrame(
                    sim_time_s=eff_df.sim_time_s,
                    step_index=eff_df.step_index,
                    rgb=frame.rgb,
                    depth_m=eff_df.depth_m,
                    depth_raw_m=eff_df.depth_m,
                    valid_mask=eff_df.valid_mask,
                    intrinsics=frame.intrinsics,
                    extrinsics=frame.extrinsics,
                    T_body_optical=frame.T_body_optical,
                    depth_64x64_c_scheme=None,
                )
                depth_vis = self._runner.camera.colorize_depth(eff_cam)
                near_blind = np.isfinite(frame.depth_raw_m) & (frame.depth_raw_m < self._runner.camera_cfg.min_depth_m) & (~eff_df.valid_mask)
                far_oor = (~eff_df.valid_mask) & (~near_blind)
                depth_vis[near_blind] = np.array([190, 30, 140], dtype=np.uint8)
                depth_vis[far_oor] = np.array([42, 22, 58], dtype=np.uint8)
                vis_valid_mask = eff_df.valid_mask
            else:
                depth_vis = self._runner.camera.colorize_depth(frame)
                near_blind = np.isfinite(frame.depth_raw_m) & (frame.depth_raw_m < self._runner.camera_cfg.min_depth_m)
                far_oor = (~frame.valid_mask) & (~near_blind)
                depth_vis[near_blind] = np.array([190, 30, 140], dtype=np.uint8)
                depth_vis[far_oor] = np.array([42, 22, 58], dtype=np.uint8)
                vis_valid_mask = frame.valid_mask
            if not dbg_hud:
                nan_pct = float((~vis_valid_mask).mean()) * 100.0
                noise_lbl = f"  [{self._d435i_noise_preset}]" if self._d435i_noise_preset != "ideal" else ""
                cv2.rectangle(depth_vis, (0, depth_vis.shape[0] - 20), (depth_vis.shape[1], depth_vis.shape[0]), (14, 18, 26), -1)
                cv2.putText(
                    depth_vis,
                    f"NaN/OOR:{nan_pct:4.1f}%{noise_lbl}  [Violet=Hole/NaN  Magenta<0.28m]",
                    (6, depth_vis.shape[0] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (216, 180, 254),
                    1,
                    cv2.LINE_AA,
                )

        if dbg_on and self._vision_dbg is not None:
            rgb = self._vision_dbg.render_overlay(rgb, is_depth=False)
            depth_vis = self._vision_dbg.render_overlay(depth_vis, is_depth=True)
        else:
            cv2.rectangle(rgb, (0, 0), (rgb.shape[1], 20), (14, 18, 26), -1)
            cv2.putText(
                rgb,
                f"D435i RGB  t={frame.sim_time_s:.2f}s  FOV=88.8deg",
                (6, 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )
        return rgb, depth_vis

    def _render_all_views(self, *, force_all: bool) -> None:
        assert self._runner is not None
        snap = self.get_state()
        gt = snap.get("gt_pose") or {"x": self._spawn_pos[0], "y": self._spawn_pos[1], "z": self._spawn_pos[2], "yaw_rad": self._spawn_yaw}
        rx, ry, rz = float(gt["x"]), float(gt["y"]), float(gt["z"])
        ryaw = float(gt["yaw_rad"])
        sim_t = float(snap.get("sim_time_s", 0.0))

        rendered_jpegs: dict[str, bytes] = {}

        if self._should_render_view("third_person", force_all):
            rgb = self._render_ext_camera(
                (rx, ry, max(0.22, rz)),
                distance=2.35,
                azimuth=self._chase_azim_deg,
                elevation=-22.0,
                label=f"3rd-Person Chase  t={sim_t:.2f}s  [{self._mode} | {self._fsm_state_name}]",
            )
            self._last_ext_rgb["third_person"] = rgb
            rendered_jpegs["third_person"] = _encode_jpeg(rgb, 80)

        if self._should_render_view("top_down", force_all):
            look_x = rx + 0.35 * math.cos(ryaw)
            look_y = ry + 0.35 * math.sin(ryaw)
            rgb = self._render_ext_camera(
                (look_x, look_y, max(0.10, rz - 0.15)),
                distance=4.2,
                azimuth=90.0,
                elevation=-88.0,
                label=f"Top-Down (+X E/+Y N) ({rx:+.2f},{ry:+.2f},z={rz:.2f}m)",
            )
            self._last_ext_rgb["top_down"] = rgb
            rendered_jpegs["top_down"] = _encode_jpeg(rgb, 80)

        if self._should_render_view("foot_closeup", force_all):
            rgb = self._render_ext_camera(
                (rx, ry, max(0.10, rz - 0.14)),
                distance=0.98,
                azimuth=math.degrees(ryaw) + 115.0,
                elevation=-14.0,
                label=f"Foot & Shank Close-Up  t={sim_t:.2f}s",
            )
            self._last_ext_rgb["foot_closeup"] = rgb
            rendered_jpegs["foot_closeup"] = _encode_jpeg(rgb, 80)

        if self._should_render_view("d435i_rgb", force_all) or self._should_render_view("d435i_depth", force_all):
            rgb_cam, depth_vis = self._render_d435i_views()
            self._last_cam_rgb = rgb_cam
            self._last_cam_depth_vis = depth_vis
            rendered_jpegs["d435i_rgb"] = _encode_jpeg(rgb_cam, 82)
            rendered_jpegs["d435i_depth"] = _encode_jpeg(depth_vis, 84)

        if rendered_jpegs:
            with self._lock:
                for k, jb in rendered_jpegs.items():
                    self._jpeg_frames[k] = jb
                    self._frame_seq[k] = self._frame_seq.get(k, 0) + 1

    def _start_recording_internal(self, *, tag: str = "", output_path: str | None = None) -> Path:
        if self._rec_writer is not None:
            self._stop_recording_internal()
        if output_path:
            out_p = Path(output_path).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
        else:
            self.video_dir.mkdir(parents=True, exist_ok=True)
            ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_tag = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (tag or f"{self._mode}_{self._current_preset_id}"))
            out_p = self.video_dir / f"{ts}_workbench_{safe_tag}.mp4"

        self._rec_writer = imageio.get_writer(
            str(out_p),
            fps=15,
            codec="libx264",
            quality=7,
            macro_block_size=16,
            ffmpeg_log_level="error",
        )
        self._rec_path = out_p
        self._rec_frames = 0
        self._rec_start_sim_t = float(self._runner.data.time) if self._runner is not None else 0.0
        # Capture immediate frame so even short recordings have valid frames
        self._render_all_views(force_all=True)
        self._write_recording_frame()
        return out_p

    def _write_recording_frame(self) -> None:
        if self._rec_writer is None:
            return
        # Compose 960x576 (480x270 x 2x2 + 36px top HUD)
        pw, ph = 480, 270
        hud_h = 36
        canvas = np.full((hud_h + 2 * ph, 2 * pw, 3), (15, 23, 42), dtype=np.uint8)

        def _fit(img: np.ndarray | None) -> np.ndarray:
            if img is None:
                return np.full((ph, pw, 3), (30, 41, 59), dtype=np.uint8)
            return cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)

        canvas[hud_h : hud_h + ph, 0:pw] = _fit(self._last_ext_rgb.get("third_person"))
        canvas[hud_h : hud_h + ph, pw : 2 * pw] = _fit(self._last_ext_rgb.get("top_down"))
        canvas[hud_h + ph : hud_h + 2 * ph, 0:pw] = _fit(self._last_cam_rgb)
        canvas[hud_h + ph : hud_h + 2 * ph, pw : 2 * pw] = _fit(self._last_cam_depth_vis)

        snap = self.get_state()
        gt = snap.get("gt_pose") or {}
        odom = snap.get("odom_pose") or {}
        drift = snap.get("drift") or {}
        cmd = snap.get("cmd") or {}
        hud_txt = (
            f"ROBOCON Workbench | t={snap.get('sim_time_s', 0.0):.2f}s | {self._mode} | "
            f"FSM={self._fsm_state_name} | HOLD={self._hold_reason_name} | "
            f"vx={cmd.get('vx', 0.0):+.2f}/{gt.get('vx', 0.0):+.2f} | "
            f"drift={drift.get('d2_cm', 0.0):.1f}cm | legs={odom.get('active_stance_legs', 0)}/4"
        )
        cv2.putText(canvas, hud_txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (226, 232, 240), 1, cv2.LINE_AA)
        self._rec_writer.append_data(canvas)
        self._rec_frames += 1

    def _stop_recording_internal(self) -> Path | None:
        if self._rec_writer is None:
            return None
        saved = self._rec_path
        try:
            self._rec_writer.close()
        finally:
            self._rec_writer = None
            self._rec_path = None
            if saved is not None:
                self._last_saved_video = str(saved)
        return saved
