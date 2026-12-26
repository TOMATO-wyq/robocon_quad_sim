"""
阶段 5 独木桥单关自主技能封装（NarrowBridgeSkill）。

将阶段 2 本体里程计（外部或内部白名单输入）、阶段 4 统一几何校验与多帧锁点、
以及阶段 5 纯 C++17 BridgeSkillFSM 串联成单一白名单闭环接口：
  step(packet: SensorPacket, odom_state: LegOdomState) -> BridgeSkillStepResult

严格红线：
- 严禁读取任何 sim 对象、世界位姿、接触真值、场地 XML 坐标或 gt_eval；
- 所有核心检测、多帧锁点、净空放行门控、盲区边线冻结与 FK(q) 后足清线全部由同一份 C++17 核心库执行。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..detect_bridge import (
    BridgeDetectionResult,
    BridgeDetectorConfig,
    CppBridgeDetector,
)
from ..fsm import (
    BridgeDeckAheadObs,
    BridgeFsmConfig,
    BridgeFsmOutput,
    BridgeFsmState,
    CppBridgeSkillFSM,
    observe_bridge_deck_ahead_cpp,
)
from ..track import (
    BridgeTrackState,
    CppObstacleTrackBank,
    ObstacleTrackConfig,
)
from ..types import DepthFrame, LegOdomState, SensorPacket, VelocityCmd


@dataclass(frozen=True)
class BridgeSkillStepResult:
    """单拍 50 Hz 独木桥单关技能闭环输出。"""

    fsm_out: BridgeFsmOutput
    detection: BridgeDetectionResult | None
    track: BridgeTrackState | None
    deck_obs: BridgeDeckAheadObs | None

    @property
    def cmd(self) -> VelocityCmd:
        return self.fsm_out.cmd

    @property
    def state(self) -> BridgeFsmState:
        return self.fsm_out.state

    def digest_bytes(self) -> bytes:
        return self.fsm_out.digest_bytes()


def _depth_frame_valid_ratio(frame: DepthFrame) -> float:
    """快速估算深度帧有效像素比例（用于识别全 NaN / 完全遮挡异常帧）。"""
    # Sample every 4th pixel for O(1) overhead while catching all-NaN / near-occluded frames
    sub_mask = frame.valid_mask[::4, ::4]
    sub_depth = frame.depth_m[::4, ::4]
    valid = sub_mask & np.isfinite(sub_depth) & (sub_depth >= frame.min_depth_m) & (sub_depth <= frame.max_depth_m)
    return float(np.mean(valid)) if valid.size > 0 else 0.0


class NarrowBridgeSkill:
    """
    单关独木桥自主过桥闭环技能（纯白名单传感输入 -> 纯 C++17 核心计算 -> 50 Hz 速度指令）。
    """

    def __init__(
        self,
        *,
        detector_cfg: BridgeDetectorConfig | None = None,
        track_cfg: ObstacleTrackConfig | None = None,
        fsm_cfg: BridgeFsmConfig | None = None,
    ) -> None:
        self._det_cfg = detector_cfg or BridgeDetectorConfig()
        self._track_cfg = track_cfg or ObstacleTrackConfig()
        self._fsm_cfg = fsm_cfg or BridgeFsmConfig()

        self._detector = CppBridgeDetector(self._det_cfg)
        self._track_bank = CppObstacleTrackBank(self._track_cfg)
        self._fsm = CppBridgeSkillFSM(self._fsm_cfg)
        self._last_fsm_out: BridgeFsmOutput | None = None

    @property
    def fsm(self) -> CppBridgeSkillFSM:
        return self._fsm

    @property
    def detector(self) -> CppBridgeDetector:
        return self._detector

    @property
    def track_bank(self) -> CppObstacleTrackBank:
        return self._track_bank

    def reset(self) -> None:
        self._detector.reset()
        self._track_bank.reset()
        self._fsm.reset()
        self._last_fsm_out = None

    def step(
        self,
        packet: SensorPacket,
        odom_state: LegOdomState,
        *,
        odom_age_s: float = 0.0,
        depth_override: DepthFrame | None = None,
        force_drop_vision: bool = False,
    ) -> BridgeSkillStepResult:
        """
        推进单拍 50 Hz 自主过桥闭环：
        - 仅消费白名单 SensorPacket + Stage 2 LegOdomState；
        - depth_override / force_drop_vision 仅用于外部传感故障注入（例如递进 3 末段强制遮挡、递进 4 异常丢帧测试）。
        """
        if not isinstance(packet, SensorPacket):
            raise TypeError(f"NarrowBridgeSkill.step 仅接受白名单 SensorPacket，收到: {type(packet).__name__}")
        if not isinstance(odom_state, LegOdomState):
            raise TypeError(f"NarrowBridgeSkill.step 仅接受白名单 LegOdomState，收到: {type(odom_state).__name__}")

        det_res: BridgeDetectionResult | None = None
        tr_res: BridgeTrackState | None = None
        deck_obs: BridgeDeckAheadObs | None = None

        depth_frame = None if force_drop_vision else (
            depth_override if depth_override is not None else packet.depth_frame
        )

        has_new_vision = False
        vision_valid = False

        if depth_frame is not None:
            has_new_vision = True
            valid_ratio = _depth_frame_valid_ratio(depth_frame)
            vision_valid = valid_ratio >= 0.08

            # Stage 4 detection & odom track bank update (active during SEARCH / LOCK / ALIGN / REACQUIRE)
            cur_state = self._last_fsm_out.state if self._last_fsm_out is not None else BridgeFsmState.SEARCH
            if cur_state in (
                BridgeFsmState.SEARCH,
                BridgeFsmState.LOCK,
                BridgeFsmState.ALIGN,
                BridgeFsmState.REACQUIRE,
                BridgeFsmState.HOLD,
            ):
                det_res = self._detector.detect(depth_frame, packet.imu)
                tr_res = self._track_bank.update(det_res, odom_state)
            elif cur_state == BridgeFsmState.CROSS and self._last_fsm_out is not None:
                # On-deck far-edge lateral correction & far-end exit P4 observer during CROSS
                expected_yaw_bg = -float(self._last_fsm_out.robot_yaw_in_h_rad)
                expected_lat_bg = -float(self._last_fsm_out.robot_y_in_h_m)
                deck_obs = observe_bridge_deck_ahead_cpp(
                    depth_frame,
                    packet.imu,
                    expected_width_m=float(self._last_fsm_out.bridge_width_m),
                    expected_height_m=float(self._det_cfg.nominal_height_m),
                    expected_yaw_bg_rad=expected_yaw_bg,
                    expected_lat_bg_m=expected_lat_bg,
                )
                vision_valid = bool(deck_obs.valid_frame)

        fsm_out = self._fsm.step(
            sim_time_s=float(packet.sim_time_s),
            odom_state=odom_state,
            q_joints=packet.joints.q,
            odom_age_s=float(odom_age_s),
            track=tr_res,
            has_new_vision_frame=has_new_vision,
            vision_frame_valid=vision_valid,
            deck_obs=deck_obs,
        )
        self._last_fsm_out = fsm_out

        return BridgeSkillStepResult(
            fsm_out=fsm_out,
            detection=det_res,
            track=tr_res,
            deck_obs=deck_obs,
        )

    def close(self) -> None:
        self._detector.close()
        self._track_bank.close()
        self._fsm.close()

    def __del__(self) -> None:
        self.close()
