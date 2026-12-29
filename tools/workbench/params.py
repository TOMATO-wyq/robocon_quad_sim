"""
工作台调参参数模型、三档速度预设、YAML 导出与全赛道 traverse/bypass 配置。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_COURSE_YAML = REPO_ROOT / "configs" / "course.yaml"


@dataclass
class TuningParams:
    """工作台在线可调核心参数（统一覆盖手控限幅与自主技能/跟踪器参数）。"""

    preset_name: str = "standard"

    # 全局速度限幅（手控 & 自主 PathTracker 统一生效）
    vx_max: float = 0.55
    vy_max: float = 0.30
    wz_max: float = 0.55

    # 阶段 3 / 阶段 5 快步态短腾空去抖拍数（0 = 阶段 3 默认零支撑当拍停机；1~3 = 容忍 20~60ms 腾空）
    brief_flight_max_ticks: int = 0
    brief_flight_min_speed_m_s: float = 0.45

    # 单关速度与绕桩几何调参
    bridge_cross_speed: float = 0.66
    slalom_cruise_speed: float = 0.46
    slalom_lateral_offset: float = 0.38
    slalom_heading_max_dev_deg: float = 35.0
    ramp_descend_speed: float = 0.36
    stairs_ascend_speed: float = 0.36
    rough_pit_cross_speed: float = 0.36

    def clamped(self) -> "TuningParams":
        return TuningParams(
            preset_name=str(self.preset_name),
            vx_max=max(0.15, min(0.85, float(self.vx_max))),
            vy_max=max(0.10, min(0.50, float(self.vy_max))),
            wz_max=max(0.20, min(1.20, float(self.wz_max))),
            brief_flight_max_ticks=max(0, min(3, int(round(self.brief_flight_max_ticks)))),
            brief_flight_min_speed_m_s=max(0.20, min(0.80, float(self.brief_flight_min_speed_m_s))),
            bridge_cross_speed=max(0.20, min(0.80, float(self.bridge_cross_speed))),
            slalom_cruise_speed=max(0.20, min(0.70, float(self.slalom_cruise_speed))),
            slalom_lateral_offset=max(0.24, min(0.55, float(self.slalom_lateral_offset))),
            slalom_heading_max_dev_deg=max(10.0, min(60.0, float(self.slalom_heading_max_dev_deg))),
            ramp_descend_speed=max(0.15, min(0.60, float(self.ramp_descend_speed))),
            stairs_ascend_speed=max(0.15, min(0.60, float(self.stairs_ascend_speed))),
            rough_pit_cross_speed=max(0.15, min(0.60, float(self.rough_pit_cross_speed))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def update_from_dict(self, data: dict[str, Any]) -> "TuningParams":
        merged = self.to_dict()
        valid_keys = {f.name for f in fields(self)}
        changed_numeric = False
        for k, v in data.items():
            if k in valid_keys and v is not None:
                if k == "brief_flight_max_ticks":
                    merged[k] = int(round(float(v)))
                    changed_numeric = True
                elif k == "preset_name":
                    merged[k] = str(v)
                else:
                    merged[k] = float(v)
                    changed_numeric = True
        if changed_numeric and "preset_name" not in data:
            merged["preset_name"] = "custom"
        return TuningParams(**merged).clamped()

    def to_yaml_text(self) -> str:
        """导出为与本仓库 configs/ 风格兼容的可复用 YAML 参数文本。"""
        doc = {
            "workbench_profile": self.preset_name,
            "tracker": {
                "max_vx_fwd_m_s": round(self.vx_max, 3),
                "max_vy_m_s": round(self.vy_max, 3),
                "max_wz_rad_s": round(self.wz_max, 3),
                "brief_flight_max_ticks": int(self.brief_flight_max_ticks),
                "brief_flight_min_speed_m_s": round(self.brief_flight_min_speed_m_s, 3),
            },
            "bridge_fsm": {
                "cross_speed_m_s": round(self.bridge_cross_speed, 3),
            },
            "pole_slalom_fsm": {
                "slalom_cruise_speed_m_s": round(self.slalom_cruise_speed, 3),
                "slalom_lateral_offset_m": round(self.slalom_lateral_offset, 3),
                "heading_max_dev_deg": round(self.slalom_heading_max_dev_deg, 1),
            },
            "ramp_fsm": {
                "cross_speed_descend_m_s": round(self.ramp_descend_speed, 3),
            },
            "stairs_fsm": {
                "cross_speed_ascend_m_s": round(self.stairs_ascend_speed, 3),
            },
            "rough_pit_fsm": {
                "cross_speed_m_s": round(self.rough_pit_cross_speed, 3),
            },
        }
        header = (
            "# ROBOCON 四足仿真本地 Web 工作台导出参数\n"
            "# 注：brief_flight_max_ticks=0 为阶段 3 默认零支撑当拍停机契约\n"
        )
        return header + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


SPEED_PRESETS: dict[str, TuningParams] = {
    "conservative": TuningParams(
        preset_name="conservative",
        vx_max=0.38,
        vy_max=0.22,
        wz_max=0.45,
        brief_flight_max_ticks=0,
        brief_flight_min_speed_m_s=0.45,
        bridge_cross_speed=0.42,
        slalom_cruise_speed=0.34,
        slalom_lateral_offset=0.41,
        slalom_heading_max_dev_deg=28.0,
        ramp_descend_speed=0.28,
        stairs_ascend_speed=0.28,
        rough_pit_cross_speed=0.28,
    ),
    "standard": TuningParams(
        preset_name="standard",
        vx_max=0.55,
        vy_max=0.30,
        wz_max=0.55,
        brief_flight_max_ticks=0,
        brief_flight_min_speed_m_s=0.45,
        bridge_cross_speed=0.66,
        slalom_cruise_speed=0.46,
        slalom_lateral_offset=0.38,
        slalom_heading_max_dev_deg=35.0,
        ramp_descend_speed=0.36,
        stairs_ascend_speed=0.36,
        rough_pit_cross_speed=0.36,
    ),
    "racing": TuningParams(
        preset_name="racing",
        vx_max=0.72,
        vy_max=0.38,
        wz_max=0.80,
        brief_flight_max_ticks=2,
        brief_flight_min_speed_m_s=0.45,
        bridge_cross_speed=0.72,
        slalom_cruise_speed=0.56,
        slalom_lateral_offset=0.36,
        slalom_heading_max_dev_deg=42.0,
        ramp_descend_speed=0.45,
        stairs_ascend_speed=0.44,
        rough_pit_cross_speed=0.44,
    ),
}


def default_params() -> TuningParams:
    return TuningParams(**SPEED_PRESETS["standard"].to_dict())


def load_default_course_stages(course_yaml: Path = DEFAULT_COURSE_YAML) -> list[dict[str, Any]]:
    """读取 configs/course.yaml 并为每关附加前端 traverse / bypass 标记。"""
    raw = yaml.safe_load(course_yaml.read_text(encoding="utf-8")) or {}
    labels = {
        "stairs": "楼梯 (上 platform_08)",
        "platform_gap": "0.36m 高台断口",
        "ramp": "20° 下斜坡 (ramp_10)",
        "rough_pit": "L 形砖木坑",
        "narrow_bridge": "独木桥",
        "l_piles_slalom": "L 形 6 桩绕桩",
    }
    stages: list[dict[str, Any]] = []
    for idx, s in enumerate(raw.get("stages", [])):
        otype = str(s["obstacle_type"])
        stages.append({
            "index": idx,
            "obstacle_type": otype,
            "label": labels.get(otype, otype),
            "action": "traverse",  # "traverse" | "bypass"
            "capability_enabled": bool(s.get("capability_enabled", True)),
            "expect_descending": bool(s.get("expect_descending", False)),
            "nominal_length_m": float(s.get("nominal_length_m", 3.0)),
            "nominal_width_m": float(s.get("nominal_width_m", 0.40)),
            "arm2_length_m": float(s.get("arm2_length_m", 0.0)),
            "l_turn_deg": float(s.get("l_turn_deg", 90.0)),
            "timeout_s": float(s.get("timeout_s", 35.0)),
            "post_stage_turn_deg": float(s.get("post_stage_turn_deg", 0.0)),
            "transition_hint": dict(s.get("transition_hint") or {}),
        })
    return stages
