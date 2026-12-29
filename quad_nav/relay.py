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
    Parse course.yaml policy fields (mode: traverse | bypass, fallback, reason, exclusion_box)
    and build a verified static-exclusion relay route wired to C++ plan_static_bypass_route().

    - Traversed stages are listed in traversed_stages and removed from static occupied exclusions;
    - Bypassed stages (mode=bypass or capability_enabled=false with fallback=bypass) are recorded
      explicitly as BYPASSED with their capability reason, added/updated in route['occupied'], and
      NEVER counted toward completed_stages / pass counts;
    - route['auto_plan_bypass'] = True triggers C++ Route::parse() -> plan_static_bypass_route()
      whenever a static exclusion box blocks the nominal observation route;
    - Switching a stage from mode: bypass to mode: traverse requires ONLY a config change.
    """
    raw_course = yaml.safe_load(Path(course_yaml).read_text(encoding="utf-8")) or {}
    route = json.loads(DEFAULT_ROUTE.read_text(encoding="utf-8")) if base_route is None else json.loads(json.dumps(base_route))
    active_step_types: set[str] = set()
    for step in route.get("steps", []):
        st_type = str(step.get("type", ""))
        if st_type:
            active_step_types.add(st_type)
            if st_type == "l_piles_slalom":
                active_step_types.add("pole_slalom")
    bypassed: list[BypassedStageRecord] = []
    traversed: list[str] = []
    occupied: list[dict] = list(route.get("occupied", []))
    for st in raw_course.get("stages", []):
        otype = str(st["obstacle_type"])
        cap_en = bool(st.get("capability_enabled", True))
        mode = str(st.get("mode", "traverse" if cap_en else "bypass"))
        fallback = str(st.get("fallback", ""))
        is_bypass = (mode == "bypass") or (not cap_en and fallback == "bypass")
        if is_bypass:
            if otype in active_step_types:
                raise ValueError(
                    f"Active fixed-relay stage '{otype}' cannot be configured as bypass "
                    f"(mode={mode!r}, capability_enabled={cap_en}, fallback={fallback!r})"
                )
            reason = str(st.get("reason", "gait_capability_gap"))
            ebox_raw = st.get("exclusion_box")
            ebox = tuple(float(v) for v in ebox_raw) if ebox_raw is not None else None
            bypassed.append(BypassedStageRecord(
                obstacle_type=otype,
                mode="bypass",
                reason=reason,
                status="BYPASSED",
                exclusion_box=ebox,
            ))
            if ebox is not None:
                updated = False
                for item in occupied:
                    if item.get("type") == otype:
                        item["rect"] = list(ebox)
                        item["reason"] = reason
                        updated = True
                        break
                if not updated:
                    occupied.append({
                        "type": otype,
                        "rect": list(ebox),
                        "reason": reason,
                    })
        else:
            traversed.append(otype)
            # Switching a stage from bypass -> traverse removes its static exclusion box.
            occupied = [item for item in occupied if item.get("type") != otype]
    route["occupied"] = occupied
    route["bypassed_stages"] = [
        {"type": b.obstacle_type, "reason": b.reason, "status": b.status}
        for b in bypassed
    ]
    route["auto_plan_bypass"] = True
    return route, bypassed, traversed


class Relay(CppMissionManager):
    def __init__(self, route=None, *, mode="search"):
        if route is None:
            route = json.loads(DEFAULT_ROUTE.read_text())
        modes = {"shadow": 0, "visual": 1, "search": 2}
        index = modes[mode]
        super().__init__([MissionStageSpec(ObstacleType.NARROW_BRIDGE, 3., .4),
                          MissionStageSpec(ObstacleType.POLE_SLALOM, 2.70, .9)])
        self.bypassed_stages: list[BypassedStageRecord] = []
        self.traversed_stages: list[str] = ["narrow_bridge", "l_piles_slalom"]
        enable = self._lib.qnc_mission_enable_relay
        enable.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int32]
        enable.restype = ct.c_int32
        self._read = self._lib.qnc_mission_relay_report
        self._read.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_uint32]
        self._read.restype = ct.c_int32
        self._buf = ct.create_string_buffer(8192)
        if enable(self._handle, json.dumps(route, allow_nan=False).encode(), index):
            self.close()
            raise ValueError("Unsafe or invalid relay route")

    @classmethod
    def from_course_yaml(
        cls,
        course_yaml: str | Path = DEFAULT_COURSE,
        base_route: dict | None = None,
        *,
        mode: str = "search",
    ) -> "Relay":
        route, bypassed, traversed = load_course_bypass_plan(course_yaml, base_route=base_route)
        mgr = cls(route, mode=mode)
        mgr.bypassed_stages = bypassed
        mgr.traversed_stages = traversed
        return mgr

    def report(self) -> dict:
        if self._read(self._handle, self._buf, len(self._buf)):
            raise RuntimeError("Cannot read relay state")
        return json.loads(self._buf.value)
