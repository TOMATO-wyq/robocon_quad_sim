"""Opt-in bridge to slalom relay. All decisions are made by the shared C++ core."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import json
from pathlib import Path
import yaml

from .mission import CppMissionManager, MissionStageSpec, ObstacleType


DEFAULT_ROUTE = Path(__file__).resolve().parents[1] / 'configs' / 'relay_2027.json'
DEFAULT_COURSE = Path(__file__).resolve().parents[1] / 'configs' / 'course.yaml'


@dataclass(frozen=True)
class BypassedStageRecord:
    """A stage explicitly marked mode=bypass in course.yaml (NEVER counted as passed)."""

    obstacle_type: str
    mode: str
    reason: str
    status: str = "BYPASSED"
    exclusion_box: tuple[float, float, float, float] | None = None


def load_course_bypass_plan(
    course_yaml: str | Path = DEFAULT_COURSE,
    base_route: dict | None = None,
) -> tuple[dict, list[BypassedStageRecord], list[str]]:
    """
    Parse course.yaml policy fields (mode: traverse | bypass, reason, exclusion_box)
    and build a verified static-exclusion relay route.

    - Traversed stages are listed in traversed_stages;
    - Bypassed stages are recorded explicitly as BYPASSED with their capability reason
      and NEVER counted toward completed_stages / pass counts;
    - Switching a stage from mode: bypass to mode: traverse requires ONLY a config change.
    """
    raw_course = yaml.safe_load(Path(course_yaml).read_text(encoding="utf-8")) or {}
    route = json.loads(DEFAULT_ROUTE.read_text(encoding="utf-8")) if base_route is None else json.loads(json.dumps(base_route))
    bypassed: list[BypassedStageRecord] = []
    traversed: list[str] = []
    occupied_types = {o["type"] for o in route.get("occupied", [])}
    for st in raw_course.get("stages", []):
        otype = str(st["obstacle_type"])
        mode = str(st.get("mode", "traverse" if st.get("capability_enabled", True) else "bypass"))
        if mode == "bypass":
            reason = str(st.get("reason", "gait_capability_gap"))
            ebox_raw = st.get("exclusion_box")
            ebox = tuple(float(v) for v in ebox_raw) if ebox_raw is not None else None
            bypassed.append(BypassedStageRecord(
                obstacle_type=otype,
                mode=mode,
                reason=reason,
                status="BYPASSED",
                exclusion_box=ebox,
            ))
            if ebox is not None and otype not in occupied_types:
                route.setdefault("occupied", []).append({
                    "type": otype,
                    "rect": list(ebox),
                    "reason": reason,
                })
                occupied_types.add(otype)
        else:
            traversed.append(otype)
    return route, bypassed, traversed


class Relay(CppMissionManager):
    def __init__(self, route=None, *, mode="search"):
        if route is None:
            route = json.loads(DEFAULT_ROUTE.read_text())
        modes = {"shadow": 0, "visual": 1, "search": 2}
        index = modes[mode]
        super().__init__([MissionStageSpec(ObstacleType.NARROW_BRIDGE, 3., .4),
                          MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, .9)])
        enable = self._lib.qnc_mission_enable_relay
        enable.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int32]
        enable.restype = ct.c_int32
        self._read = self._lib.qnc_mission_relay_report
        self._read.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_uint32]
        self._read.restype = ct.c_int32
        self._buf = ct.create_string_buffer(4096)
        if enable(self._handle, json.dumps(route, allow_nan=False).encode(), index):
            self.close()
            raise ValueError("Unsafe or invalid relay route")

    def report(self) -> dict:
        if self._read(self._handle, self._buf, len(self._buf)):
            raise RuntimeError("Cannot read relay state")
        return json.loads(self._buf.value)
