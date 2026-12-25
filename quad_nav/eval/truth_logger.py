"""
独立离线真值采集器 (TruthLogger)。

FOR_EVALUATION_ONLY = True：
- 与白名单传感流 (SimSensorAdapter) 及所有导航算法完全隔离；
- 仅在测试与离线评测脚本中从外部只读采集 runner 的隔离真值快照；
- 移除、禁用或随机打乱本日志器不得对白名单传感流或控制序列产生任何影响。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import GroundTruthEvaluator


@dataclass(frozen=True)
class TruthRecord:
    """单拍离线评估真值记录（FOR_EVALUATION_ONLY）。"""

    FOR_EVALUATION_ONLY: bool
    sim_time_s: float
    physics_step: int
    pos_world_m: np.ndarray        # float64 [3]
    quat_world_wxyz: np.ndarray    # float64 [4]
    rpy_rad: np.ndarray            # float64 [3]
    lin_vel_world_m_s: np.ndarray  # float64 [3]
    lin_vel_body_m_s: np.ndarray   # float64 [3]
    ang_vel_body_rad_s: np.ndarray # float64 [3]


class TruthLogger:
    """独立离线真值日志器，严禁注入导航模块或传感器白名单适配器。"""

    FOR_EVALUATION_ONLY: bool = True

    def __init__(self, *, purpose: str = "evaluation_only") -> None:
        if purpose != "evaluation_only":
            raise PermissionError("TruthLogger 仅限离线评测使用 (purpose='evaluation_only')")
        self._records: list[TruthRecord] = []
        self._evaluator_cache: dict[int, GroundTruthEvaluator] = {}

    def _get_evaluator(self, runner: MuJoCoSim2SimRunner) -> GroundTruthEvaluator:
        key = id(runner)
        ev = self._evaluator_cache.get(key)
        if ev is None:
            ev = GroundTruthEvaluator(runner.model, runner.base_body_name, purpose="evaluation_only")
            self._evaluator_cache[key] = ev
        return ev

    def record_from_runner(self, runner: MuJoCoSim2SimRunner) -> TruthRecord:
        """从 runner 的只读副本 sensor_data 采集当拍真值，绝不修改仿真主状态。"""
        ev = self._get_evaluator(runner)
        snap = ev.read_for_evaluation(runner.sensor_data, step_index=runner._physics_step_count)
        rec = TruthRecord(
            FOR_EVALUATION_ONLY=True,
            sim_time_s=float(snap.sim_time_s),
            physics_step=int(snap.step_index),
            pos_world_m=snap.pos_world_m.copy(),
            quat_world_wxyz=snap.quat_world_wxyz.copy(),
            rpy_rad=snap.rpy_rad.copy(),
            lin_vel_world_m_s=snap.lin_vel_world_m_s.copy(),
            lin_vel_body_m_s=snap.lin_vel_body_m_s.copy(),
            ang_vel_body_rad_s=snap.ang_vel_body_rad_s.copy(),
        )
        self._records.append(rec)
        return rec

    @property
    def records(self) -> tuple[TruthRecord, ...]:
        return tuple(self._records)

    def clear(self) -> None:
        self._records.clear()

    def shuffle_records_inplace(self, seed: int = 0) -> None:
        """用于真值隔离红线测试：随机打乱离线真值记录，验证白名单流逐字节不变。"""
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self._records))
        self._records = [self._records[int(i)] for i in perm]
