"""
ONNX 强化学习策略解析与推理模块（HIMLoco 架构）。

严格基于 inputs/policy.onnx 与 inputs/xz2_him.onnx 内嵌 metadata_props 构建：
- 单帧观测维度 47，历史长度 6，总输入维度 282
- 历史顺序 frame_major_current_first: [obs(t), obs(t-1), ..., obs(t-5)]
- 单帧顺序: base_ang_vel(3), projected_gravity(3), command(3), phase(2),
            joint_pos_rel(12), joint_vel(12), last_clipped_action(12)
- 图内已包含 Max/Min 裁剪与 obs_normalizer ((x - mean) / std) 及输出 Clip(-10, 10)
- 安全红线：严禁导入或调用任何实机串口/CAN/SDK 电机驱动模块；严禁接入世界系真值位姿。
"""
from __future__ import annotations

import ast
import math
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
    """从 ONNX metadata_props 原样提取的策略契约参数（零人工硬编码）。"""

    onnx_path: str
    joint_names: tuple[str, ...]
    joint_stiffness: np.ndarray        # shape (12,), Kp [N*m/rad]
    joint_damping: np.ndarray          # shape (12,), Kd [N*m*s/rad]
    default_joint_pos: np.ndarray      # shape (12,), [rad]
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
        required_keys = [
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
            command_names=_parse_csv_strings(meta.get("command_names", "twist")),
            observation_names=_parse_csv_strings(meta["observation_names"]),
            observation_terms_scale=tuple(float(x) for x in _parse_csv_floats(meta["observation_terms_scale"])),
            observation_terms_history_length=tuple(
                int(round(x)) for x in _parse_csv_floats(meta["observation_terms_history_length"])
            ),
            observation_terms_clip=_parse_clip_pairs(meta["observation_terms_clip"]),
            him_version=int(meta.get("him_version", "1")),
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
    """

    def __init__(self, history_size: int, frame_size: int) -> None:
        if history_size < 1 or frame_size < 1:
            raise ValueError("history_size 与 frame_size 必须为正整数")
        self.history_size = history_size
        self.frame_size = frame_size
        self._buf = np.zeros(history_size * frame_size, dtype=np.float32)

    def reset(self) -> None:
        self._buf.fill(0.0)

    def push(self, frame: np.ndarray) -> None:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.frame_size:
            raise ValueError(f"单帧观测维度不匹配: 期望 {self.frame_size}, 实际 {arr.shape[0]}")
        if self.history_size > 1:
            self._buf[self.frame_size :] = self._buf[: -self.frame_size]
        self._buf[: self.frame_size] = arr

    def get_batch(self) -> np.ndarray:
        return self._buf.reshape(1, -1).copy()


class GaitPhaseClock:
    """
    2 维步态周期相位时钟生成器（对应单帧观测 [9:11] 的 phase 项）。
    注意：period_s、order、zero_when_stand 未嵌入 ONNX metadata，属于待控制组确认参数，
    通过配置文件显式注入，不做隐式假定。
    """

    def __init__(
        self,
        period_s: float = 0.80,
        order: str = "sin_cos",
        zero_when_stand: bool = False,
        stand_vel_threshold: float = 0.05,
        phase_offset_rad: float = 0.0,
    ) -> None:
        if period_s <= 0.0:
            raise ValueError(f"period_s 必须 > 0，当前为 {period_s}")
        if order not in ("sin_cos", "cos_sin"):
            raise ValueError(f"order 必须为 'sin_cos' 或 'cos_sin'，当前为 {order}")
        self.period_s = float(period_s)
        self.order = order
        self.zero_when_stand = bool(zero_when_stand)
        self.stand_vel_threshold = float(stand_vel_threshold)
        self.phase_offset_rad = float(phase_offset_rad)
        self._t0 = 0.0

    def reset(self, sim_time_s: float = 0.0) -> None:
        self._t0 = float(sim_time_s)

    def compute(self, sim_time_s: float, cmd_twist: Sequence[float]) -> np.ndarray:
        if self.zero_when_stand:
            cmd_norm = math.sqrt(cmd_twist[0] ** 2 + cmd_twist[1] ** 2 + cmd_twist[2] ** 2)
            if cmd_norm < self.stand_vel_threshold:
                return np.zeros(2, dtype=np.float32)
        angle = 2.0 * math.pi * ((float(sim_time_s) - self._t0) / self.period_s) + self.phase_offset_rad
        s, c = math.sin(angle), math.cos(angle)
        if self.order == "sin_cos":
            return np.array([s, c], dtype=np.float32)
        return np.array([c, s], dtype=np.float32)


class HIMLocoPolicy:
    """
    HIMLoco ONNX 策略推理引擎（A 方案：纯本体感知 + 速度指令 -> 12 关节期望位置）。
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
        phase_clock: GaitPhaseClock | None = None,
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

        prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.meta.onnx_path, providers=prov)
        self.history = FrameMajorHistoryBuffer(self.meta.him_history_size, self.meta.him_frame_size)
        self.phase_clock = phase_clock if phase_clock is not None else GaitPhaseClock()
        self.last_clipped_action = np.zeros(12, dtype=np.float32)

    def reset(self, sim_time_s: float = 0.0) -> None:
        self.history.reset()
        self.last_clipped_action.fill(0.0)
        self.phase_clock.reset(sim_time_s)

    def build_single_frame_obs(
        self,
        base_ang_vel_body: np.ndarray,
        projected_gravity_body: np.ndarray,
        command_twist: np.ndarray,
        sim_time_s: float,
        joint_pos_policy_order: np.ndarray,
        joint_vel_policy_order: np.ndarray,
    ) -> np.ndarray:
        """
        严格按 ONNX metadata 顺序、缩放与裁剪构建单帧 47 维观测（禁止传入任何世界系真值位姿/线速度）。
        """
        phase = self.phase_clock.compute(sim_time_s, command_twist)
        rel_joint_pos = np.asarray(joint_pos_policy_order, dtype=np.float64) - self.meta.default_joint_pos

        raw_terms = [
            np.asarray(base_ang_vel_body, dtype=np.float32).reshape(3),
            np.asarray(projected_gravity_body, dtype=np.float32).reshape(3),
            np.asarray(command_twist, dtype=np.float32).reshape(3),
            phase.reshape(2),
            rel_joint_pos.astype(np.float32).reshape(12),
            np.asarray(joint_vel_policy_order, dtype=np.float32).reshape(12),
            self.last_clipped_action.copy().reshape(12),
        ]

        scaled_clipped_terms = []
        for term, scale, (clip_lo, clip_hi) in zip(
            raw_terms,
            self.meta.observation_terms_scale,
            self.meta.observation_terms_clip,
        ):
            t = term * np.float32(scale)
            t = np.clip(t, np.float32(clip_lo), np.float32(clip_hi))
            scaled_clipped_terms.append(t)

        obs_47 = np.concatenate(scaled_clipped_terms, axis=0).astype(np.float32)
        if not np.isfinite(obs_47).all():
            raise FloatingPointError(f"构建的单帧观测包含非有限数值 (NaN/Inf): {obs_47}")
        return obs_47

    def step(
        self,
        base_ang_vel_body: np.ndarray,
        projected_gravity_body: np.ndarray,
        command_twist: np.ndarray,
        sim_time_s: float,
        joint_pos_policy_order: np.ndarray,
        joint_vel_policy_order: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        执行一次策略推理（控制频率调用，例如 50 Hz）：
        返回: (target_joint_pos[12], clipped_action[12], single_frame_obs[47])，均为策略关节顺序。
        """
        obs_47 = self.build_single_frame_obs(
            base_ang_vel_body=base_ang_vel_body,
            projected_gravity_body=projected_gravity_body,
            command_twist=command_twist,
            sim_time_s=sim_time_s,
            joint_pos_policy_order=joint_pos_policy_order,
            joint_vel_policy_order=joint_vel_policy_order,
        )
        self.history.push(obs_47)
        obs_hist_batch = self.history.get_batch()

        raw_out = self.session.run([self.meta.output_name], {self.meta.input_name: obs_hist_batch})[0][0]
        if not np.isfinite(raw_out).all():
            raise FloatingPointError(f"ONNX 策略输出包含 NaN/Inf: {raw_out}")

        clipped_action = np.clip(
            raw_out.astype(np.float64),
            -self.meta.him_action_clip,
            self.meta.him_action_clip,
        )
        # him_last_action = clipped_policy_action_before_joint_scale_and_offset
        self.last_clipped_action = clipped_action.astype(np.float32)

        target_joint_pos = self.meta.default_joint_pos + self.meta.action_scale * clipped_action
        return target_joint_pos, clipped_action, obs_47
