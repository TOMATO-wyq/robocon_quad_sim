"""
分层鲁棒性扰动外包装饰器 (PerturbedSensorAdapter)。

严格遵循架构约束：
- 绝不修改 SimSensorAdapter 内部逻辑与 C++ SensorStreamValidator；
- 在 SimSensorAdapter 外部对白名单 SensorPacket 与 VelocityCmd 注入独立可控扰动：
  1. 视觉延迟 40–100 ms（保留原始曝光戳 t_capture 以验证 T_OB(t_capture) 插值对齐）；
  2. 连续突发丢帧（burst frame drop）；
  3. 边缘膨胀 + 随机块状深度空洞（NaN + valid_mask=False）；
  4. IMU 陀螺零偏与加速度零偏；
  5. 1–2 拍速度指令执行延迟。
- 物理摩擦系数 μ 仅在压测场景初始化 MjModel 时独立注入，绝不污染无扰动基线。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..types import DepthFrame, ImuSample, SensorPacket, VelocityCmd, make_readonly_copy
from .sim_adapter import SimSensorAdapter


@dataclass(frozen=True)
class PerturbationConfig:
    vision_delay_s: float = 0.0          # e.g. 0.04 .. 0.10 s (retains true t_capture!)
    burst_drop_prob: float = 0.0         # probability of starting a consecutive drop burst per camera frame
    burst_drop_len: int = 0              # consecutive dropped camera frames per burst
    hole_block_count: int = 0            # random rectangular depth holes per frame
    hole_block_size_px: int = 12         # side length of each depth hole block
    edge_dilation_prob: float = 0.0      # dropout probability on depth discontinuity edges
    imu_gyro_bias_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imu_acc_bias_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cmd_delay_ticks: int = 0             # 0, 1, or 2 ticks velocity command lag
    seed: int = 42


class PerturbedSensorAdapter:
    """围绕 SimSensorAdapter 的零污染外包装饰器，仅操作白名单 SensorPacket 与 VelocityCmd。"""

    def __init__(self, base_adapter: SimSensorAdapter, cfg: PerturbationConfig) -> None:
        self._base = base_adapter
        self._cfg = cfg
        self._rng = np.random.default_rng(int(cfg.seed))
        self._depth_queue: deque[tuple[float, DepthFrame]] = deque()
        self._cmd_queue: deque[VelocityCmd] = deque()
        self._drop_remaining: int = 0

    @property
    def control_dt(self) -> float:
        return self._base.control_dt

    @property
    def policy_hz(self) -> float:
        return self._base.policy_hz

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
        self._rng = np.random.default_rng(int(self._cfg.seed))
        self._depth_queue.clear()
        self._cmd_queue.clear()
        self._drop_remaining = 0

    def _corrupt_depth(self, frame: DepthFrame) -> DepthFrame:
        if self._cfg.hole_block_count <= 0 and self._cfg.edge_dilation_prob <= 0.0:
            return frame
        depth = np.array(frame.depth_m, dtype=np.float32, copy=True)
        mask = np.array(frame.valid_mask, dtype=np.bool_, copy=True)
        h, w = depth.shape

        # Edge-discontinuity dilation dropout (simulates real D435i stereo flying-pixel masking)
        if self._cfg.edge_dilation_prob > 0.0:
            d_safe = np.where(mask & np.isfinite(depth), depth, 0.0)
            gx = np.abs(np.diff(d_safe, axis=1, prepend=d_safe[:, :1]))
            gy = np.abs(np.diff(d_safe, axis=0, prepend=d_safe[:1, :]))
            edge = (gx > 0.08) | (gy > 0.08)
            drop_edge = edge & (self._rng.random((h, w)) < float(self._cfg.edge_dilation_prob))
            depth[drop_edge] = np.nan
            mask[drop_edge] = False

        # Random blocky depth holes (NaN + valid_mask=False — tests NaN-safety!)
        if self._cfg.hole_block_count > 0 and self._cfg.hole_block_size_px > 0:
            bs = max(1, min(int(self._cfg.hole_block_size_px), min(h, w) // 2))
            for _ in range(int(self._cfg.hole_block_count)):
                r0 = int(self._rng.integers(0, max(1, h - bs)))
                c0 = int(self._rng.integers(0, max(1, w - bs)))
                depth[r0 : r0 + bs, c0 : c0 + bs] = np.nan
                mask[r0 : r0 + bs, c0 : c0 + bs] = False

        return DepthFrame(
            sim_time_s=frame.sim_time_s,  # Preserve true capture exposure timestamp!
            step_index=frame.step_index,
            width=frame.width,
            height=frame.height,
            depth_m=make_readonly_copy(depth, np.float32),
            valid_mask=make_readonly_copy(mask, np.bool_),
            K=frame.K,
            T_BC=frame.T_BC,
            min_depth_m=frame.min_depth_m,
            max_depth_m=frame.max_depth_m,
            rgb=frame.rgb,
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

        # Ingest fresh depth frame with burst drop + depth holes + vision delay queue
        if pkt.depth_frame is not None:
            dropped = False
            if self._drop_remaining > 0:
                self._drop_remaining -= 1
                dropped = True
            elif self._cfg.burst_drop_prob > 0.0 and self._cfg.burst_drop_len > 0:
                if float(self._rng.random()) < float(self._cfg.burst_drop_prob):
                    self._drop_remaining = max(0, int(self._cfg.burst_drop_len) - 1)
                    dropped = True
            if not dropped:
                corrupted = self._corrupt_depth(pkt.depth_frame)
                deliver_at = t_now + max(0.0, float(self._cfg.vision_delay_s))
                self._depth_queue.append((deliver_at, corrupted))

        delivered_depth: DepthFrame | None = None
        while self._depth_queue and self._depth_queue[0][0] <= t_now + 1e-9:
            _, delivered_depth = self._depth_queue.popleft()

        imu_out = self._corrupt_imu(pkt.imu)
        return SensorPacket(
            sim_time_s=pkt.sim_time_s,
            control_step=pkt.control_step,
            physics_step=pkt.physics_step,
            imu=imu_out,
            joints=pkt.joints,
            depth_frame=delivered_depth,
        )

    def close(self) -> None:
        self._base.close()
