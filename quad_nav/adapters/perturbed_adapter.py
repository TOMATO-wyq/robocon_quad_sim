"""
分层鲁棒性扰动外包装饰器 (PerturbedSensorAdapter) 与共享传感器适配器工厂 (make_sensor_adapter)。

严格遵循架构约束：
- 绝不修改 SimSensorAdapter 内部逻辑与 C++ SensorStreamValidator；
- 在 SimSensorAdapter 外部对白名单 SensorPacket 与 VelocityCmd 注入独立可控扰动：
  - 新一代真实非线性 D435i 物理深度退化模型（D435iNoiseModel，与 legacy 块状空洞严格互斥）；
  - 兼容原有 legacy 扰动（视觉延迟、连续突发丢帧、边缘膨胀 + 随机块洞、IMU 偏置、速度指令延迟）；
- 旁路调试流（D435iDebugSink）仅旁听，绝不向 SensorPacket 或检测器注入额外字段。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from quad_sim.runner import MuJoCoSim2SimRunner

from ..types import DepthFrame, ImuSample, SensorPacket, VelocityCmd, make_readonly_copy
from .d435i_noise import D435iDebugSink, D435iNoiseConfig, D435iNoiseModel
from .sim_adapter import SimSensorAdapter


@dataclass(frozen=True)
class PerturbationConfig:
    vision_delay_s: float = 0.0          # legacy vision delay (retains true t_capture!)
    burst_drop_prob: float = 0.0         # probability of starting a consecutive drop burst per camera frame
    burst_drop_len: int = 0              # consecutive dropped camera frames per burst
    hole_block_count: int = 0            # legacy random rectangular depth holes per frame
    hole_block_size_px: int = 12         # legacy side length of each depth hole block
    edge_dilation_prob: float = 0.0      # legacy dropout probability on depth discontinuity edges
    imu_gyro_bias_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imu_acc_bias_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cmd_delay_ticks: int = 0             # 0, 1, or 2 ticks velocity command lag
    seed: int = 42
    # 新物理 D435i 深度退化模型（与 legacy 深度洞/视觉延迟严格互斥，禁止重复叠洞或叠加排队）
    d435i_noise: D435iNoiseConfig | None = None

    def __post_init__(self) -> None:
        if self.d435i_noise is not None and not self.d435i_noise.is_passthrough:
            if self.hole_block_count > 0 or self.edge_dilation_prob > 0.0:
                raise ValueError(
                    "严禁将 D435iNoiseConfig 与 legacy 深度洞/边缘膨胀同时启用，避免重复叠洞！"
                )
            if self.vision_delay_s > 0.0 and self.d435i_noise.delivery_delay_s > 0.0:
                raise ValueError(
                    "严禁同时配置 PerturbationConfig.vision_delay_s 与 D435iNoiseConfig.delivery_delay_s！"
                )


class PerturbedSensorAdapter:
    """围绕 SimSensorAdapter 的零污染外包装饰器，仅操作白名单 SensorPacket 与 VelocityCmd。"""

    def __init__(
        self,
        base_adapter: SimSensorAdapter,
        cfg: PerturbationConfig,
        *,
        debug_sink: D435iDebugSink | None = None,
    ) -> None:
        self._base = base_adapter
        self._cfg = cfg
        self._debug_sink = debug_sink
        self._rng = np.random.default_rng(int(cfg.seed))
        self._depth_queue: deque[tuple[float, DepthFrame]] = deque()
        self._cmd_queue: deque[VelocityCmd] = deque()
        self._drop_remaining: int = 0
        self._last_capture_s: float | None = None
        self._episode_id: int = 0
        self._overwritten_frames: int = 0

        if cfg.d435i_noise is not None:
            self._d435i_model: D435iNoiseModel | None = D435iNoiseModel(cfg.d435i_noise)
        else:
            self._d435i_model = None

    @property
    def control_dt(self) -> float:
        return self._base.control_dt

    @property
    def policy_hz(self) -> float:
        return self._base.policy_hz

    @property
    def d435i_model(self) -> D435iNoiseModel | None:
        return self._d435i_model

    @property
    def overwritten_frames(self) -> int:
        return self._overwritten_frames

    def reset(
        self,
        spawn_pos: Sequence[float] | None = None,
        spawn_quat_wxyz: Sequence[float] | None = None,
        *,
        clear_command: bool = True,
    ) -> None:
        self._base.reset(
            spawn_pos=spawn_pos,
            spawn_quat_wxyz=spawn_quat_wxyz,
            clear_command=clear_command,
        )
        self._episode_id += 1
        self._rng = np.random.default_rng(int(self._cfg.seed))
        self._depth_queue.clear()
        self._cmd_queue.clear()
        self._drop_remaining = 0
        self._last_capture_s = None
        self._overwritten_frames = 0
        if self._d435i_model is not None:
            self._d435i_model.reset(episode_id=self._episode_id)
        if self._debug_sink is not None:
            self._debug_sink.clear()

    def _corrupt_depth_legacy(self, frame: DepthFrame) -> DepthFrame:
        if self._cfg.hole_block_count <= 0 and self._cfg.edge_dilation_prob <= 0.0:
            return frame
        depth = np.array(frame.depth_m, dtype=np.float32, copy=True)
        mask = np.array(frame.valid_mask, dtype=np.bool_, copy=True)
        h, w = depth.shape

        # Legacy edge-discontinuity dilation dropout
        if self._cfg.edge_dilation_prob > 0.0:
            d_safe = np.where(mask & np.isfinite(depth), depth, 0.0)
            gx = np.abs(np.diff(d_safe, axis=1, prepend=d_safe[:, :1]))
            gy = np.abs(np.diff(d_safe, axis=0, prepend=d_safe[:1, :]))
            edge = (gx > 0.08) | (gy > 0.08)
            drop_edge = edge & (self._rng.random((h, w)) < float(self._cfg.edge_dilation_prob))
            depth[drop_edge] = np.nan
            mask[drop_edge] = False

        # Legacy random blocky depth holes
        if self._cfg.hole_block_count > 0 and self._cfg.hole_block_size_px > 0:
            bs = max(1, min(int(self._cfg.hole_block_size_px), min(h, w) // 2))
            for _ in range(int(self._cfg.hole_block_count)):
                r0 = int(self._rng.integers(0, max(1, h - bs)))
                c0 = int(self._rng.integers(0, max(1, w - bs)))
                depth[r0 : r0 + bs, c0 : c0 + bs] = np.nan
                mask[r0 : r0 + bs, c0 : c0 + bs] = False

        return replace(
            frame,
            depth_m=make_readonly_copy(depth, np.float32),
            valid_mask=make_readonly_copy(mask, np.bool_),
        )

    def _corrupt_imu(self, imu: ImuSample) -> ImuSample:
        gb = np.asarray(self._cfg.imu_gyro_bias_rad_s, dtype=np.float64)
        ab = np.asarray(self._cfg.imu_acc_bias_m_s2, dtype=np.float64)
        if not (np.any(gb != 0.0) or np.any(ab != 0.0)):
            return imu
        return ImuSample(
            sim_time_s=imu.sim_time_s,
            step_index=imu.step_index,
            ang_vel_body_rad_s=make_readonly_copy(imu.ang_vel_body_rad_s + gb, np.float64),
            lin_acc_body_m_s2=make_readonly_copy(imu.lin_acc_body_m_s2 + ab, np.float64),
            quat_wxyz=imu.quat_wxyz,
            projected_gravity_body=imu.projected_gravity_body,
        )

    def _should_drop_transport(self) -> bool:
        if self._drop_remaining > 0:
            self._drop_remaining -= 1
            return True
        if self._cfg.burst_drop_prob > 0.0 and self._cfg.burst_drop_len > 0:
            if float(self._rng.random()) < float(self._cfg.burst_drop_prob):
                self._drop_remaining = max(0, int(self._cfg.burst_drop_len) - 1)
                return True
        return False

    def step(
        self,
        cmd: VelocityCmd | tuple[float, float, float],
        *,
        capture_camera_override: bool | None = None,
    ) -> SensorPacket:
        vcmd = cmd if isinstance(cmd, VelocityCmd) else VelocityCmd(float(cmd[0]), float(cmd[1]), float(cmd[2]))

        # Optional 1-2 tick velocity command lag
        lag = max(0, int(self._cfg.cmd_delay_ticks))
        if lag > 0:
            self._cmd_queue.append(vcmd)
            if len(self._cmd_queue) <= lag:
                exec_cmd = VelocityCmd(0.0, 0.0, 0.0)
            else:
                exec_cmd = self._cmd_queue.popleft()
        else:
            exec_cmd = vcmd

        pkt = self._base.step(exec_cmd, capture_camera_override=capture_camera_override)
        t_now = float(pkt.sim_time_s)
        f = pkt.depth_frame

        if self._d435i_model is not None:
            # 仅在新曝光时推进 D435i AR(1) 噪声状态；若启用额外传输丢包则先推进状态再丢包
            if f is not None and (self._last_capture_s is None or f.sim_time_s > self._last_capture_s):
                self._last_capture_s = float(f.sim_time_s)
                noisy, diag = self._d435i_model.apply(
                    f, return_diagnostics=(self._debug_sink is not None)
                )
                if self._debug_sink is not None:
                    self._debug_sink.cache(f, noisy, diag, episode_id=self._episode_id)
                dropped = self._should_drop_transport()
                if dropped:
                    if self._debug_sink is not None:
                        self._debug_sink.dropped_transport_frames += 1
                else:
                    delay_s = max(
                        0.0,
                        float(self._cfg.d435i_noise.delivery_delay_s)
                        if self._cfg.d435i_noise is not None
                        else 0.0,
                        float(self._cfg.vision_delay_s),
                    )
                    self._depth_queue.append((float(f.sim_time_s) + delay_s, noisy))
        else:
            # Legacy path (exact backwards-compatible semantics)
            if f is not None:
                dropped = self._should_drop_transport()
                if not dropped:
                    corrupted = self._corrupt_depth_legacy(f)
                    deliver_at = t_now + max(0.0, float(self._cfg.vision_delay_s))
                    self._depth_queue.append((deliver_at, corrupted))

        delivered_depth: DepthFrame | None = None
        while self._depth_queue and self._depth_queue[0][0] <= t_now + 1e-9:
            if delivered_depth is not None:
                self._overwritten_frames += 1
                if self._debug_sink is not None:
                    self._debug_sink.overwritten_deliveries += 1
            _, delivered_depth = self._depth_queue.popleft()

        imu_out = self._corrupt_imu(pkt.imu)
        return replace(pkt, imu=imu_out, depth_frame=delivered_depth)

    def close(self) -> None:
        self._base.close()


def make_sensor_adapter(
    runner: MuJoCoSim2SimRunner,
    noise_cfg: str | D435iNoiseConfig | PerturbationConfig | None = None,
    debug_sink: D435iDebugSink | None = None,
    *,
    include_rgb_for_vis: bool = False,
) -> SimSensorAdapter | PerturbedSensorAdapter:
    """
    共享传感器适配器工厂（唯一干净注入点）。

    - noise_cfg 为 None / "ideal" / passthrough 且无额外扰动时直接返回 SimSensorAdapter（零开销直通）；
    - 支持传入预设名（如 "d435i_nominal", "d435i_harsh", "white_gaussian_matched", "random_nan_matched"）、
      D435iNoiseConfig 或 PerturbationConfig。
    """
    base = SimSensorAdapter(runner, include_rgb_for_vis=include_rgb_for_vis)
    if noise_cfg is None:
        return base

    if isinstance(noise_cfg, str):
        d435i_cfg = D435iNoiseConfig.from_preset(noise_cfg)
        if d435i_cfg.is_passthrough and debug_sink is None:
            return base
        return PerturbedSensorAdapter(
            base,
            PerturbationConfig(seed=d435i_cfg.seed, d435i_noise=d435i_cfg),
            debug_sink=debug_sink,
        )

    if isinstance(noise_cfg, D435iNoiseConfig):
        if noise_cfg.is_passthrough and debug_sink is None:
            return base
        return PerturbedSensorAdapter(
            base,
            PerturbationConfig(seed=noise_cfg.seed, d435i_noise=noise_cfg),
            debug_sink=debug_sink,
        )

    if isinstance(noise_cfg, PerturbationConfig):
        has_legacy = (
            noise_cfg.vision_delay_s > 0.0
            or noise_cfg.burst_drop_prob > 0.0
            or noise_cfg.hole_block_count > 0
            or noise_cfg.edge_dilation_prob > 0.0
            or any(v != 0.0 for v in noise_cfg.imu_gyro_bias_rad_s)
            or any(v != 0.0 for v in noise_cfg.imu_acc_bias_m_s2)
            or noise_cfg.cmd_delay_ticks > 0
        )
        has_d435i = noise_cfg.d435i_noise is not None and not noise_cfg.d435i_noise.is_passthrough
        if not has_legacy and not has_d435i and debug_sink is None:
            return base
        return PerturbedSensorAdapter(base, noise_cfg, debug_sink=debug_sink)

    raise TypeError(f"不支持的 noise_cfg 类型: {type(noise_cfg).__name__}")
