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
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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
        # ORT's default worker affinity can expand beyond the launcher's taskset.
        # Honor the simulator's explicit budgets, keeping ORT defaults when unset.
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("ORT_INTRA_OP_NUM_THREADS", "0"))
        options.inter_op_num_threads = int(os.environ.get("ORT_INTER_OP_NUM_THREADS", "0"))
        self.session = ort.InferenceSession(self.meta.onnx_path, sess_options=options, providers=prov)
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
