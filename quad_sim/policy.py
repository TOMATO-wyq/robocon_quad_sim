"""
ONNX 强化学习策略解析与推理模块（HIMLoco 架构，严格对齐 Nazarite-mjlab XZ2 训练与部署契约）。

从 inputs/policy.onnx / inputs/xz2_him.onnx 内嵌 metadata_props 与控制组 Nazarite-mjlab 仓库确认：
- 单帧观测维度 47，历史长度 6，总输入维度 282
- 历史顺序 frame_major_current_first: [obs(t), obs(t-1), ..., obs(t-5)]
  且 reset 后首帧推理将首帧复制填满全部 6 帧历史（与 HIMObservationBuilder 一致）
- 单帧顺序: base_ang_vel(3), projected_gravity(3), command(3), phase(2),
            joint_pos_rel(12), joint_vel(12), last_clipped_action(12)
- 步态相位 phase: 周期 T = 0.6 s，当 ||command||_2 < 0.1 时输出 [0, 0]，否则输出 [sin(2πφ), cos(2πφ)]，
  每控制步 (0.02 s) 推进 φ <- (φ + dt / 0.6) mod 1.0
- 动作目标映射: target_q = action_offset + 0.25 * action（其中 action_offset 含 XZ2 静态重力负载 PD 预补偿，
  而观测中的 joint_pos_rel 仍相对于训练初始姿态 default_joint_pos 计算）
- 安全红线：严禁导入任何实机硬件通信驱动；严禁接入世界系真值位姿。
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnx
import onnxruntime as ort


def _parse_csv_floats(raw: str) -> np.ndarray:
    return np.array([float(x.strip()) for x in raw.split(",") if x.strip()], dtype=np.float64)


def _parse_csv_strings(raw: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _parse_clip_pairs(raw: str) -> tuple[tuple[float, float], ...]:
    pairs = []
    for item in raw.split(","):
        lo_s, hi_s = item.strip().split(";")
        pairs.append((float(lo_s), float(hi_s)))
    return tuple(pairs)


@dataclass(frozen=True)
class OnnxPolicyMetadata:
    """从 ONNX metadata_props 原样提取的策略契约参数。"""

    onnx_path: str
    joint_names: tuple[str, ...]
    joint_stiffness: np.ndarray        # shape (12,), Kp [N*m/rad]
    joint_damping: np.ndarray          # shape (12,), Kd [N*m*s/rad]
    default_joint_pos: np.ndarray      # shape (12,), [rad] (3位小数导出值)
    action_scale: np.ndarray           # shape (12,)
    command_names: tuple[str, ...]
    observation_names: tuple[str, ...]
    observation_terms_scale: tuple[float, ...]
    observation_terms_history_length: tuple[int, ...]
    observation_terms_clip: tuple[tuple[float, float], ...]
    him_version: int
    him_action_clip: float
    him_observation_clip: float
    him_action_observation_slice: tuple[int, int]
    him_history_size: int
    him_frame_size: int
    him_export_history_order: str
    him_last_action: str
    input_name: str
    output_name: str

    @classmethod
    def from_onnx(cls, onnx_path: str | Path) -> "OnnxPolicyMetadata":
        path = Path(onnx_path).resolve()
        model = onnx.load(str(path))
        meta = {p.key: p.value for p in model.metadata_props}
        if len(model.graph.input) != 1 or len(model.graph.output) != 1:
            raise ValueError("需要单输入、单输出的 HIM ONNX")
        for endpoint, size in ((model.graph.input[0], 282), (model.graph.output[0], 12)):
            tensor = endpoint.type.tensor_type
            dims = tensor.shape.dim
            if tensor.elem_type != onnx.TensorProto.FLOAT or len(dims) != 2 or dims[1].dim_value != size:
                raise ValueError(f"{endpoint.name} 应为 float32 [batch, {size}]")
        required_keys = [
            "command_names",
            "him_version",
            "joint_names",
            "joint_stiffness",
            "joint_damping",
            "default_joint_pos",
            "action_scale",
            "observation_names",
            "observation_terms_scale",
            "observation_terms_history_length",
            "observation_terms_clip",
            "him_action_clip",
            "him_observation_clip",
            "him_action_observation_slice",
            "him_history_size",
            "him_frame_size",
            "him_export_history_order",
            "him_last_action",
        ]
        missing = [k for k in required_keys if k not in meta]
        if missing:
            raise ValueError(f"ONNX 模型 {path.name} 缺少必要 metadata_props: {missing}")

        act_slice = tuple(int(x) for x in ast.literal_eval(meta["him_action_observation_slice"]))
        joint_names = _parse_csv_strings(meta["joint_names"])
        if len(joint_names) != 12:
            raise ValueError(f"期望 12 个关节名，实际解析到 {len(joint_names)}: {joint_names}")

        return cls(
            onnx_path=str(path),
            joint_names=joint_names,
            joint_stiffness=_parse_csv_floats(meta["joint_stiffness"]),
            joint_damping=_parse_csv_floats(meta["joint_damping"]),
            default_joint_pos=_parse_csv_floats(meta["default_joint_pos"]),
            action_scale=_parse_csv_floats(meta["action_scale"]),
            command_names=_parse_csv_strings(meta["command_names"]),
            observation_names=_parse_csv_strings(meta["observation_names"]),
            observation_terms_scale=tuple(float(x) for x in _parse_csv_floats(meta["observation_terms_scale"])),
            observation_terms_history_length=tuple(
                int(round(x)) for x in _parse_csv_floats(meta["observation_terms_history_length"])
            ),
            observation_terms_clip=_parse_clip_pairs(meta["observation_terms_clip"]),
            him_version=int(meta["him_version"]),
            him_action_clip=float(meta["him_action_clip"]),
            him_observation_clip=float(meta["him_observation_clip"]),
            him_action_observation_slice=(act_slice[0], act_slice[1]),
            him_history_size=int(meta["him_history_size"]),
            him_frame_size=int(meta["him_frame_size"]),
            him_export_history_order=meta["him_export_history_order"].strip(),
            him_last_action=meta["him_last_action"].strip(),
            input_name=model.graph.input[0].name,
            output_name=model.graph.output[0].name,
        )


class FrameMajorHistoryBuffer:
    """
    帧主序历史观测环形移位缓存：
    frame_major_current_first: [frame(t), frame(t-1), ..., frame(t-(H-1))]
    当 fill_on_first_push=True（默认，与 Nazarite-mjlab HIMObservationBuilder 一致）时，
    reset 后的第一次 push 会用首帧填满全部 H 帧，避免重力投影等非零稳态观测在起步瞬间出现假零值阶跃。
    """

    def __init__(self, history_size: int, frame_size: int, fill_on_first_push: bool = True) -> None:
        if history_size < 1 or frame_size < 1:
            raise ValueError("history_size 与 frame_size 必须为正整数")
        self.history_size = history_size
        self.frame_size = frame_size
        self.fill_on_first_push = bool(fill_on_first_push)
        self._buf = np.zeros((history_size, frame_size), dtype=np.float32)
        self._empty = True

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._empty = True

    def push(self, frame: np.ndarray) -> None:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.frame_size:
            raise ValueError(f"单帧观测维度不匹配: 期望 {self.frame_size}, 实际 {arr.shape[0]}")
        if self._empty and self.fill_on_first_push:
            self._buf[:] = arr
            self._empty = False
            return
        self._empty = False
        if self.history_size > 1:
            self._buf[1:] = self._buf[:-1].copy()
        self._buf[0] = arr

    def get_batch(self) -> np.ndarray:
        return self._buf.reshape(1, -1).copy()


class GaitPhaseClock:
    """
    2 维步态周期相位时钟生成器（严格对齐 Nazarite-mjlab custom_observations.phase 与 HIMObservationBuilder）：
    - 默认步态周期 period_s = 0.6 s (XZ2_HIM_GAIT_PERIOD = 0.6)
    - 当 ||command||_2 < stand_vel_threshold (0.1) 时，输出 [0.0, 0.0]
    - 否则输出 [sin(2 * pi * phase), cos(2 * pi * phase)]
    - 每次控制周期结束后调用 advance(control_dt) 将内部相位推进 (phase + dt / period_s) % 1.0
    """

    def __init__(
        self,
        period_s: float = 0.60,
        order: str = "sin_cos",
        zero_when_stand: bool = True,
        stand_vel_threshold: float = 0.10,
    ) -> None:
        if period_s <= 0.0:
            raise ValueError(f"period_s 必须 > 0，当前为 {period_s}")
        if order not in ("sin_cos", "cos_sin"):
            raise ValueError(f"order 必须为 'sin_cos' 或 'cos_sin'，当前为 {order}")
        self.period_s = float(period_s)
        self.order = order
        self.zero_when_stand = bool(zero_when_stand)
        self.stand_vel_threshold = float(stand_vel_threshold)
        self.phase = 0.0

    def reset(self) -> None:
        self.phase = 0.0

    def current_obs(self, cmd_twist: Sequence[float]) -> np.ndarray:
        cmd_arr = np.asarray(cmd_twist, dtype=np.float32)
        if self.zero_when_stand and float(np.linalg.norm(cmd_arr)) < self.stand_vel_threshold:
            return np.zeros(2, dtype=np.float32)
        angle = 2.0 * math.pi * self.phase
        s = np.sin(np.float64(angle))
        c = np.cos(np.float64(angle))
        if self.order == "sin_cos":
            return np.array([s, c], dtype=np.float32)
        return np.array([c, s], dtype=np.float32)

    def advance(self, control_dt: float) -> None:
        self.phase = (self.phase + float(control_dt) / self.period_s) % 1.0


# Nazarite-mjlab XZ2 精确标定参数（来自 xz2_cfg.py / env_cfg.py / sim2sim/xz2/him/main.py）
XZ2_EXACT_DEFAULT_JOINT_POS = np.array(
    [
        0.0,
        0.97798,
        -1.84901,
        0.0,
        0.97798,
        -1.83671,
        0.0,
        0.97798,
        -1.84941,
        0.0,
        0.97798,
        -1.84096,
    ],
    dtype=np.float32,
)

XZ2_EXACT_ACTION_OFFSET = np.array(
    [
        -0.087352,
        0.983335,
        -1.660784,
        0.079653,
        0.980668,
        -1.664093,
        0.078949,
        0.984251,
        -1.673540,
        -0.085212,
        0.981507,
        -1.655811,
    ],
    dtype=np.float32,
)


class HIMLocoPolicy:
    """
    HIMLoco ONNX 策略推理引擎（A 方案：纯本体感知 + 速度指令 -> 12 关节期望伺服位置）。
    """

    EXPECTED_OBS_NAMES = (
        "base_ang_vel",
        "projected_gravity",
        "command",
        "phase",
        "joint_pos",
        "joint_vel",
        "actions",
    )

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        phase_clock: GaitPhaseClock | None = None,
        default_joint_pos_override: Sequence[float] | None = None,
        action_offset_override: Sequence[float] | None = None,
        fill_history_on_first_step: bool = True,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.meta = OnnxPolicyMetadata.from_onnx(onnx_path)
        if self.meta.observation_names != self.EXPECTED_OBS_NAMES:
            raise ValueError(
                f"观测项顺序与预期不符: 期望 {self.EXPECTED_OBS_NAMES}, 实际 {self.meta.observation_names}"
            )
        if self.meta.him_export_history_order != "frame_major_current_first":
            raise ValueError(f"不支持的历史帧排列方式: {self.meta.him_export_history_order}")
        if self.meta.him_frame_size != 47 or self.meta.him_history_size != 6:
            raise ValueError(
                f"HIM 帧尺寸异常: history={self.meta.him_history_size}, frame={self.meta.him_frame_size}"
            )

        expected_joints = tuple(
            f"{leg}_{part}_joint" for leg in ("FL", "FR", "RR", "RL")
            for part in ("hip", "thigh", "shank")
        )
        meta = self.meta
        if meta.joint_names != expected_joints:
            raise ValueError(f"XZ2 关节顺序不符: {meta.joint_names}")
        if (meta.command_names != ("twist",) or meta.him_version != 1
                or meta.observation_terms_scale != (1.0,) * 7
                or meta.observation_terms_history_length != (6,) * 7
                or meta.observation_terms_clip != ((-100., 100.),) * 6 + ((-10., 10.),)
                or meta.him_action_clip != 10 or meta.him_observation_clip != 100
                or meta.him_action_observation_slice != (35, 47)
                or meta.him_last_action != "clipped_policy_action_before_joint_scale_and_offset"):
            raise ValueError("不支持的 XZ2 HIM 观测或动作定义")
        for name, actual, expected in (
            ("Kp", meta.joint_stiffness, [32.5, 32.5, 35.5] * 4),
            ("Kd", meta.joint_damping, [1.9, 1.9, 1.8] * 4),
            ("action_scale", meta.action_scale, [0.25] * 12),
        ):
            if not np.array_equal(actual, expected):
                raise ValueError(f"XZ2 {name} 不匹配: {actual}")
        self.default_joint_pos = XZ2_EXACT_DEFAULT_JOINT_POS.copy()
        self.action_offset = XZ2_EXACT_ACTION_OFFSET.copy()
        if not np.allclose(self.default_joint_pos, meta.default_joint_pos, atol=5e-4, rtol=0):
            raise ValueError("ONNX 默认角与 XZ2 三位小数导出值不一致")
        for name, supplied, expected in (
            ("default_joint_pos", default_joint_pos_override, self.default_joint_pos),
            ("action_offset", action_offset_override, self.action_offset),
        ):
            if supplied is not None and not np.array_equal(np.asarray(supplied, dtype=np.float32), expected):
                raise ValueError(f"配置中的 {name} 与 XZ2IO 不一致")

        self.action_scale = self.meta.action_scale.astype(np.float32).copy()

        prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.meta.onnx_path, providers=prov)
        self.history = FrameMajorHistoryBuffer(
            self.meta.him_history_size,
            self.meta.him_frame_size,
            fill_on_first_push=fill_history_on_first_step,
        )
        self.phase_clock = phase_clock if phase_clock is not None else GaitPhaseClock()
        self.last_clipped_action = np.zeros(12, dtype=np.float32)

    def reset(self) -> None:
        self.history.reset()
        self.last_clipped_action.fill(0.0)
        self.phase_clock.reset()

    def build_single_frame_obs(
        self,
        base_ang_vel_body: np.ndarray,
        projected_gravity_body: np.ndarray,
        command_twist: np.ndarray,
        joint_pos_policy_order: np.ndarray,
        joint_vel_policy_order: np.ndarray,
    ) -> np.ndarray:
        """
        严格按 Nazarite-mjlab HIM 顺序构建单帧 47 维观测（禁止传入任何世界系真值位姿/线速度）。
        """
        cmd_f32 = np.asarray(command_twist, dtype=np.float32).reshape(3)
        phase = self.phase_clock.current_obs(cmd_f32)
        rel_joint_pos = (np.asarray(joint_pos_policy_order).reshape(12) - self.default_joint_pos).astype(np.float32)

        obs_47 = np.concatenate(
            [
                np.asarray(base_ang_vel_body, dtype=np.float32).reshape(3),
                np.asarray(projected_gravity_body, dtype=np.float32).reshape(3),
                cmd_f32,
                phase.reshape(2),
                rel_joint_pos,
                np.asarray(joint_vel_policy_order, dtype=np.float32).reshape(12),
                self.last_clipped_action.copy().reshape(12),
            ],
            axis=0,
        ).astype(np.float32)
        if not np.isfinite(obs_47).all():
            raise FloatingPointError(f"构建的单帧观测包含非有限数值 (NaN/Inf): {obs_47}")
        return obs_47

    def step(
        self,
        base_ang_vel_body: np.ndarray,
        projected_gravity_body: np.ndarray,
        command_twist: np.ndarray,
        control_dt: float,
        joint_pos_policy_order: np.ndarray,
        joint_vel_policy_order: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        执行一次 50 Hz 策略推理并推进步态相位：
        返回: (target_joint_pos[12], clipped_action[12], single_frame_obs[47])，均为策略关节顺序。
        """
        obs_47 = self.build_single_frame_obs(
            base_ang_vel_body=base_ang_vel_body,
            projected_gravity_body=projected_gravity_body,
            command_twist=command_twist,
            joint_pos_policy_order=joint_pos_policy_order,
            joint_vel_policy_order=joint_vel_policy_order,
        )
        self.history.push(obs_47)
        obs_hist_batch = self.history.get_batch()

        raw_out = self.session.run([self.meta.output_name], {self.meta.input_name: obs_hist_batch})[0][0]
        action_f32 = np.asarray(raw_out, dtype=np.float32)
        if not np.isfinite(action_f32).all():
            raise FloatingPointError(f"ONNX 策略输出包含 NaN/Inf: {action_f32}")

        clipped_action = np.clip(action_f32, -np.float32(self.meta.him_action_clip), np.float32(self.meta.him_action_clip))
        self.last_clipped_action = clipped_action.copy()
        self.phase_clock.advance(control_dt)

        target_joint_pos = self.action_offset + self.action_scale * clipped_action
        return target_joint_pos.astype(np.float64), clipped_action.astype(np.float64), obs_47


# ============================================================================
# SuperMimic-MoE v1 上游联动适配层与 ONNX 自动路由工厂
# （严禁改动上方 HIMLocoPolicy 一字，确保 inputs/policy.onnx V3 零回归）
# ============================================================================

XZ2_JOINT_NAMES: tuple[str, ...] = tuple(
    f"{leg}_{part}_joint"
    for leg in ("FL", "FR", "RR", "RL")
    for part in ("hip", "thigh", "shank")
)

UPSTREAM_SUPERMIMIC_POLICY_PY = (
    Path(__file__).resolve().parent.parent
    / "third_party"
    / "Nazarite-mjlab"
    / "Train"
    / "Nazarite"
    / "sim2sim"
    / "xz2"
    / "supermimic_moe"
    / "policy.py"
)

_UPSTREAM_SUPERMIMIC_CLS_CACHE: type | None = None
_UPSTREAM_SUPERMIMIC_PROBED: bool = False


def _load_upstream_supermimic_policy_cls() -> type | None:
    """优先直接复用上游 submodule 的 SuperMimicMoEPolicy，不污染全局 sys.path。"""
    global _UPSTREAM_SUPERMIMIC_CLS_CACHE, _UPSTREAM_SUPERMIMIC_PROBED
    if _UPSTREAM_SUPERMIMIC_PROBED:
        return _UPSTREAM_SUPERMIMIC_CLS_CACHE
    _UPSTREAM_SUPERMIMIC_PROBED = True
    if not UPSTREAM_SUPERMIMIC_POLICY_PY.is_file():
        return None
    spec = importlib.util.spec_from_file_location(
        "_nazarite_upstream_supermimic_moe_policy",
        str(UPSTREAM_SUPERMIMIC_POLICY_PY),
    )
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, "SuperMimicMoEPolicy", None)
    _UPSTREAM_SUPERMIMIC_CLS_CACHE = cls
    return cls


@dataclass(frozen=True)
class PolicyPhysicsContract:
    """策略声明的 MuJoCo 物理与执行器契约（仅对 SuperMimic-MoE 等新策略激活）。"""

    solver: str | None = None                      # e.g. "CG" -> mjSOL_CG
    ccd_iterations: int | None = None              # e.g. 50
    joint_stiffness: np.ndarray | None = None      # float64 (12,)
    joint_damping: np.ndarray | None = None        # float64 (12,)
    joint_armature: np.ndarray | None = None       # float64 (12,)
    joint_effort_limit: np.ndarray | None = None   # float64 (12,)
    joint_velocity_limit_rad_s: float | None = None  # e.g. 15.0 rad/s per 200Hz substep
    use_float64_ctrl: bool = True


@dataclass(frozen=True)
class SuperMimicMoEMetadata:
    """从 SuperMimic-MoE ONNX custom_metadata_map 提取的策略元数据。"""

    onnx_path: str
    joint_names: tuple[str, ...]
    joint_stiffness: np.ndarray        # float64 (12,)
    joint_damping: np.ndarray          # float64 (12,)
    default_joint_pos: np.ndarray      # float64 (12,)
    action_scale: np.ndarray           # float64 (12,)
    joint_armature: np.ndarray | None
    joint_effort_limit: np.ndarray | None
    joint_velocity_limit_rad_s: float | None
    joint_target_lower: np.ndarray | None
    joint_target_upper: np.ndarray | None
    format_name: str
    iteration: int | None
    frame_dim: int
    history_length: int
    gait_period_s: float | None
    standing_command_threshold: float
    input_name: str
    output_name: str


class _FallbackSuperMimicMoEPolicy:
    """仅当上游 third_party/Nazarite-mjlab submodule 未初始化时的内置等价回退实现。"""

    HISTORY_LENGTH = 5
    FRAME_DIM = 47
    LEGACY_FRAME_DIM = 45
    ACTION_DIM = 12

    def __init__(
        self,
        path: str | Path,
        *,
        joint_names: list[str],
        providers: Sequence[str] | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Policy not found: {self.path}")
        prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.path), providers=prov)
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("SuperMimic policy must have one input and one output")
        width = inputs[0].shape[-1]
        if (
            width not in (self.FRAME_DIM * self.HISTORY_LENGTH, self.LEGACY_FRAME_DIM * self.HISTORY_LENGTH)
            or outputs[0].shape[-1] != self.ACTION_DIM
        ):
            raise ValueError(
                f"Expected 225 or 235 inputs and 12 actions, got {inputs[0].shape}-to-{outputs[0].shape}"
            )
        self.frame_dim = int(width) // self.HISTORY_LENGTH
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        if json.loads(metadata.get("history_order", '""')) != "frame_major_oldest_first":
            raise ValueError("SuperMimic policy must use oldest-first frame history")
        exported_joints = metadata.get("joint_names")
        if exported_joints is not None and json.loads(exported_joints) != joint_names:
            raise ValueError("SuperMimic policy joint order does not match XZ2")
        self.action_scales = np.asarray(
            json.loads(metadata["action_scales"]) if "action_scales" in metadata else [0.25] * self.ACTION_DIM,
            dtype=np.float32,
        )
        self.velocity_limit = json.loads(metadata.get("joint_velocity_limit_rad_s", "null"))
        self.joint_gains = None
        if "joint_stiffness" in metadata or "joint_damping" in metadata:
            self.joint_gains = np.asarray(
                [json.loads(metadata[k]) for k in ("joint_stiffness", "joint_damping")],
                dtype=np.float64,
            )
        self.actuator_limits = None
        if "joint_armature" in metadata or "joint_effort_limit" in metadata:
            armature = np.asarray(json.loads(metadata.get("joint_armature", "null")), dtype=np.float64)
            effort = np.asarray(json.loads(metadata.get("joint_effort_limit", "null")), dtype=np.float64)
            self.actuator_limits = (armature, effort)
        phase = json.loads(metadata.get("gait_phase", "{}"))
        self.period = float(phase.get("period_seconds", 0.6)) if self.frame_dim == self.FRAME_DIM else None
        self.threshold = float(phase.get("standing_command_threshold", 0.1)) if self.frame_dim == self.FRAME_DIM else 0.1
        self.episode_step = 0
        self.history: np.ndarray | None = None
        self.last_action = np.zeros(self.ACTION_DIM, dtype=np.float32)

    def reset(self) -> None:
        self.episode_step = 0
        self.history = None
        self.last_action.fill(0.0)

    def step(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (self.frame_dim,) or not np.isfinite(frame).all():
            raise ValueError(f"SuperMimic frame must be finite and {(self.frame_dim,)}")
        if self.history is None:
            self.history = np.repeat(frame[None, :], self.HISTORY_LENGTH, axis=0)
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        result = self.session.run(
            [self.output_name],
            {self.input_name: self.history.reshape(1, -1)},
        )
        action = np.asarray(result[0], dtype=np.float32)[0]
        if action.shape != (self.ACTION_DIM,) or not np.isfinite(action).all():
            raise FloatingPointError("SuperMimic-MoE policy returned an invalid action")
        self.episode_step += 1
        self.last_action = action.copy()
        return self.last_action


class SuperMimicMoEAdapter:
    """
    薄适配层：优先直接复用上游 third_party/Nazarite-mjlab 的 SuperMimicMoEPolicy，
    严格对齐上游 SuperMimicXZ2IO 的 5×47 oldest-first 观测构造、无重力预补偿目标映射
    与官方物理契约（mjSOL_CG + ccd_iterations=50 + 元数据 Kp/Kd/armature/effort + ±15 rad/s 子步限速）。
    """

    policy_type = "supermimic_moe_v1"
    policy_display_type = "SuperMimic-MoE v1"

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        force_fallback: bool = False,
    ) -> None:
        resolved = Path(onnx_path).expanduser().resolve()
        upstream_cls = None if force_fallback else _load_upstream_supermimic_policy_cls()
        if upstream_cls is not None and (providers is None or list(providers) == ["CPUExecutionProvider"]):
            self._core: Any = upstream_cls(resolved, joint_names=list(XZ2_JOINT_NAMES))
            self.using_upstream_policy = True
        else:
            self._core = _FallbackSuperMimicMoEPolicy(
                resolved,
                joint_names=list(XZ2_JOINT_NAMES),
                providers=providers,
            )
            self.using_upstream_policy = False

        raw_meta = self._core.session.get_modelmeta().custom_metadata_map
        default_q = (
            np.asarray(json.loads(raw_meta["default_joint_positions"]), dtype=np.float32)
            if "default_joint_positions" in raw_meta
            else XZ2_EXACT_DEFAULT_JOINT_POS.copy()
        )
        if default_q.shape != (12,) or not np.isfinite(default_q).all():
            raise ValueError(f"SuperMimic default_joint_positions 异常: {default_q.shape}")

        if self._core.joint_gains is not None:
            kp = np.asarray(self._core.joint_gains[0], dtype=np.float64)
            kd = np.asarray(self._core.joint_gains[1], dtype=np.float64)
        else:
            kp = np.array([32.5, 32.5, 35.5] * 4, dtype=np.float64)
            kd = np.array([1.9, 1.9, 1.8] * 4, dtype=np.float64)

        armature = None
        effort_limit = None
        if self._core.actuator_limits is not None:
            armature = np.asarray(self._core.actuator_limits[0], dtype=np.float64)
            effort_limit = np.asarray(self._core.actuator_limits[1], dtype=np.float64)

        target_lower = (
            np.asarray(json.loads(raw_meta["joint_target_lower"]), dtype=np.float64)
            if "joint_target_lower" in raw_meta
            else None
        )
        target_upper = (
            np.asarray(json.loads(raw_meta["joint_target_upper"]), dtype=np.float64)
            if "joint_target_upper" in raw_meta
            else None
        )

        iter_val: int | None = None
        if "iteration" in raw_meta:
            try:
                iter_val = int(json.loads(raw_meta["iteration"]))
            except Exception:
                iter_val = None

        self.meta = SuperMimicMoEMetadata(
            onnx_path=str(resolved),
            joint_names=XZ2_JOINT_NAMES,
            joint_stiffness=kp,
            joint_damping=kd,
            default_joint_pos=default_q.astype(np.float64),
            action_scale=np.asarray(self._core.action_scales, dtype=np.float64),
            joint_armature=armature,
            joint_effort_limit=effort_limit,
            joint_velocity_limit_rad_s=(
                float(self._core.velocity_limit) if self._core.velocity_limit is not None else None
            ),
            joint_target_lower=target_lower,
            joint_target_upper=target_upper,
            format_name=str(raw_meta.get("format", "supermimic_moe_velocity_policy_v1")).strip('"'),
            iteration=iter_val,
            frame_dim=int(self._core.frame_dim),
            history_length=5,
            gait_period_s=float(self._core.period) if self._core.period is not None else None,
            standing_command_threshold=float(self._core.threshold),
            input_name=str(self._core.input_name),
            output_name=str(self._core.output_name),
        )

        self.default_joint_pos = default_q.astype(np.float32).copy()
        # 官方 SuperMimic-MoE 去除 STANCE_PRECOMPENSATION，动作偏置严格等于 default_joint_pos
        self.action_offset = self.default_joint_pos.copy()
        self.action_scale = np.asarray(self._core.action_scales, dtype=np.float32).copy()
        self.joint_target_lower = target_lower.copy() if target_lower is not None else None
        self.joint_target_upper = target_upper.copy() if target_upper is not None else None
        self.last_clipped_action = np.zeros(12, dtype=np.float32)

        self.physics_contract = PolicyPhysicsContract(
            solver="CG",
            ccd_iterations=50,
            joint_stiffness=kp.copy(),
            joint_damping=kd.copy(),
            joint_armature=armature.copy() if armature is not None else None,
            joint_effort_limit=effort_limit.copy() if effort_limit is not None else None,
            joint_velocity_limit_rad_s=self.meta.joint_velocity_limit_rad_s,
            use_float64_ctrl=True,
        )

    def bind_model_joint_limits(self, lower: np.ndarray, upper: np.ndarray) -> None:
        """若旧版 MoE ONNX 缺少 joint_target_lower/upper，则按上游 XZ2IO 绑定模型限位。"""
        if self.joint_target_lower is None or self.joint_target_upper is None:
            self.joint_target_lower = np.round(np.asarray(lower, dtype=np.float64), 6)
            self.joint_target_upper = np.round(np.asarray(upper, dtype=np.float64), 6)

    def reset(self) -> None:
        self._core.reset()
        self.last_clipped_action.fill(0.0)

    def build_single_frame_obs(
        self,
        base_ang_vel_body: np.ndarray,
        projected_gravity_body: np.ndarray,
        command_twist: np.ndarray,
        joint_pos_policy_order: np.ndarray,
        joint_vel_policy_order: np.ndarray,
        control_dt: float = 0.02,
    ) -> np.ndarray:
        """严格对齐上游 supermimic_moe/main.py::build_observation。"""
        ang_vel = np.asarray(base_ang_vel_body, dtype=np.float32).reshape(3)
        proj_grav = np.asarray(projected_gravity_body, dtype=np.float32).reshape(3)
        cmd = np.asarray(command_twist, dtype=np.float32).reshape(3)
        q_rel = (np.asarray(joint_pos_policy_order).reshape(12) - self.default_joint_pos).astype(np.float32)
        dq = np.asarray(joint_vel_policy_order, dtype=np.float32).reshape(12)
        last_act = np.asarray(self._core.last_action, dtype=np.float32).reshape(12)

        if self._core.period is None:
            parts = (
                ang_vel * 0.25,
                proj_grav,
                cmd * np.array([0.5, 1.0, 1.0], dtype=np.float32),
                q_rel,
                dq * 0.05,
                last_act,
            )
        else:
            phase = np.zeros(2, dtype=np.float32)
            if float(np.linalg.norm(cmd[:2]) + abs(float(cmd[2]))) > self._core.threshold:
                cycle_steps = self._core.period / float(control_dt)
                angle = 2.0 * math.pi * ((self._core.episode_step % cycle_steps) / cycle_steps)
                phase[:] = (np.sin(angle), np.cos(angle))
            parts = (
                ang_vel,
                proj_grav,
                q_rel,
                dq,
                last_act,
                cmd,
                phase,
            )
        frame = np.concatenate(parts).astype(np.float32)
        if frame.shape != (self._core.frame_dim,) or not np.isfinite(frame).all():
            raise FloatingPointError(f"SuperMimic 单帧观测异常: shape={frame.shape}")
        return frame

    def step(
        self,
        base_ang_vel_body: np.ndarray,
        projected_gravity_body: np.ndarray,
        command_twist: np.ndarray,
        control_dt: float,
        joint_pos_policy_order: np.ndarray,
        joint_vel_policy_order: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """执行 50 Hz SuperMimic-MoE 推理，返回 (target_q[12], raw_action[12], frame_obs)。"""
        frame = self.build_single_frame_obs(
            base_ang_vel_body=base_ang_vel_body,
            projected_gravity_body=projected_gravity_body,
            command_twist=command_twist,
            joint_pos_policy_order=joint_pos_policy_order,
            joint_vel_policy_order=joint_vel_policy_order,
            control_dt=control_dt,
        )
        action = np.asarray(self._core.step(frame), dtype=np.float32)
        self.last_clipped_action = action.copy()
        raw_target = (self.action_offset + self.action_scale * action).astype(np.float32)
        if self.joint_target_lower is not None and self.joint_target_upper is not None:
            target_q = np.clip(raw_target, self.joint_target_lower, self.joint_target_upper)
        else:
            target_q = raw_target.astype(np.float64)
        return target_q.astype(np.float64), action.astype(np.float64), frame


def detect_policy_format(onnx_path: str | Path) -> str:
    """根据 ONNX metadata_props 与输入维度自动识别策略类型（himloco_v1 / supermimic_moe_v1）。"""
    path = Path(onnx_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ONNX 策略文件不存在: {path}")
    model = onnx.load(str(path), load_external_data=False)
    meta = {p.key: p.value for p in model.metadata_props}
    fmt = meta.get("format", "").strip().strip('"').lower()
    algo = meta.get("algorithm", "").strip().strip('"').lower()
    in_dim = None
    if len(model.graph.input) == 1:
        dims = model.graph.input[0].type.tensor_type.shape.dim
        if len(dims) >= 2:
            in_dim = int(dims[-1].dim_value)

    if fmt.startswith("supermimic_moe") or algo == "moe_history_encoder":
        return "supermimic_moe_v1"
    if "him_version" in meta or in_dim == 282:
        return "himloco_v1"
    if in_dim in (235, 225):
        return "supermimic_moe_v1"
    raise ValueError(
        f"无法识别 ONNX 策略类型: {path.name} (format={fmt!r}, algorithm={algo!r}, input_dim={in_dim})"
    )


def load_policy(
    onnx_path: str | Path,
    *,
    phase_clock: GaitPhaseClock | None = None,
    default_joint_pos_override: Sequence[float] | None = None,
    action_offset_override: Sequence[float] | None = None,
    fill_history_on_first_step: bool = True,
    providers: Sequence[str] | None = None,
) -> HIMLocoPolicy | SuperMimicMoEAdapter:
    """统一策略加载工厂：自动路由旧版 HIMLoco V1（零改动）与新版 SuperMimic-MoE v1。"""
    fmt = detect_policy_format(onnx_path)
    if fmt == "supermimic_moe_v1":
        return SuperMimicMoEAdapter(onnx_path, providers=providers)
    return HIMLocoPolicy(
        onnx_path=onnx_path,
        phase_clock=phase_clock,
        default_joint_pos_override=default_joint_pos_override,
        action_offset_override=action_offset_override,
        fill_history_on_first_step=fill_history_on_first_step,
        providers=providers,
    )


def describe_policy(policy: HIMLocoPolicy | SuperMimicMoEAdapter) -> dict[str, Any]:
    """提取统一策略元信息字典（供 CLI、Web 工作台 API 与单测使用）。"""
    path = Path(policy.meta.onnx_path)
    if isinstance(policy, SuperMimicMoEAdapter):
        return {
            "path": str(path),
            "name": path.name,
            "policy_type": policy.policy_type,
            "display_type": policy.policy_display_type,
            "format": policy.meta.format_name,
            "iteration": policy.meta.iteration,
            "using_upstream": bool(policy.using_upstream_policy),
            "frame_dim": int(policy.meta.frame_dim),
            "history_length": int(policy.meta.history_length),
            "joint_velocity_limit_rad_s": policy.meta.joint_velocity_limit_rad_s,
            "action_scale": [round(float(x), 4) for x in policy.action_scale],
        }
    return {
        "path": str(path),
        "name": path.name,
        "policy_type": "himloco_v1",
        "display_type": "HIMLoco V1",
        "format": f"him_v{policy.meta.him_version}",
        "iteration": None,
        "using_upstream": False,
        "frame_dim": int(policy.meta.him_frame_size),
        "history_length": int(policy.meta.him_history_size),
        "joint_velocity_limit_rad_s": None,
        "action_scale": [round(float(x), 4) for x in policy.action_scale],
    }
