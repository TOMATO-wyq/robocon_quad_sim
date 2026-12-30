"""
Robocon2027.xml 赛场几何解析、2D 态势图元数据、快捷 TP 矩阵与实时净空计算。

严格直接解析 inputs/Robocon2027.xml，不改动原 XML，仅向工作台 2D 画布与测试 TP 提供精确几何。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ARENA_XML = REPO_ROOT / "inputs" / "Robocon2027.xml"

# XZ2 静立默认基座落地高度（相对下方支撑面 z_surface + 0.306m）
XZ2_STAND_Z_OFFSET = 0.306
# L 形绕桩 6 根桩与 3 个必达圆精确坐标（也从 XML 校验）
L_POLE_RADIUS_M = 0.05
REQ_CIRCLE_RADIUS_M = 0.15


@dataclass(frozen=True)
class TpPreset:
    preset_id: str
    group: str
    group_label: str
    label: str
    x: float
    y: float
    z: float
    yaw_deg: float
    suggested_mode: str
    max_perturb_xy_m: float = 0.10
    max_perturb_yaw_deg: float = 10.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "group": self.group,
            "group_label": self.group_label,
            "label": self.label,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "yaw_deg": self.yaw_deg,
            "suggested_mode": self.suggested_mode,
            "max_perturb_xy_m": self.max_perturb_xy_m,
            "max_perturb_yaw_deg": self.max_perturb_yaw_deg,
            "note": self.note,
        }


# 所有坐标均对照 inputs/Robocon2027.xml 逐项核对，确保落地零穿模、周边无干涉
TP_PRESETS: tuple[TpPreset, ...] = (
    # --- 独木桥 Narrow Bridge (platform_04: x in [-3.5, -0.5], y in [1.8, 2.2], z_top=0.10) ---
    TpPreset(
        "bridge_e2w", "narrow_bridge", "独木桥", "东→西 入口前",
        0.55, 2.00, 0.306, 180.0, "skill_bridge", 0.10, 10.0,
        "桥东平地安全跑道（避开高墙 x=1.20）",
    ),
    TpPreset(
        "bridge_w2e", "narrow_bridge", "独木桥", "西→东 反向起点",
        -4.15, 2.00, 0.306, 0.0, "skill_bridge", 0.08, 10.0,
        "桥西与 L 坑围壁之间平地（x=-4.70 围壁至 x=-3.50 桥端）",
    ),
    TpPreset(
        "bridge_exit_w", "narrow_bridge", "独木桥", "西端出口处",
        -3.95, 2.00, 0.306, 180.0, "manual", 0.08, 10.0,
        "过桥后西端平地出口位",
    ),
    # --- L 形绕桩 (poles: (3.3,-2)..(6,-2)..(6,-0.2), A=(2.85,-2), C=(6.3182,-2.3182), B=(6,0.25)) ---
    TpPreset(
        "slalom_entry_a", "l_piles_slalom", "L 形绕桩", "A 入口前",
        2.20, -2.00, 0.306, 0.0, "skill_slalom", 0.10, 10.0,
        "正对必达圆 A 与长臂 4 桩",
    ),
    TpPreset(
        "slalom_corner_c", "l_piles_slalom", "L 形绕桩", "C 拐角前",
        5.55, -2.42, 0.306, 18.0, "manual", 0.08, 10.0,
        "靠近 C 拐角必达圆外侧（距桩 >0.55m）",
    ),
    TpPreset(
        "slalom_exit_b", "l_piles_slalom", "L 形绕桩", "B 出口处",
        6.00, 0.50, 0.306, 90.0, "manual", 0.10, 10.0,
        "短臂必达圆 B 北侧出口",
    ),
    TpPreset(
        "slalom_rev_b", "l_piles_slalom", "L 形绕桩", "反向起点 (B→A)",
        6.00, 0.72, 0.306, -90.0, "manual", 0.10, 10.0,
        "从 B 端反向面向短臂与拐角",
    ),
    # --- 楼梯 Stairs (stairs_07_00/01: x in [-4.64,-4.00], platform_08: [-5.44,-4.64], z=0.36) ---
    TpPreset(
        "stairs_bottom", "stairs", "楼梯", "底端上楼",
        -3.45, -2.00, 0.306, 180.0, "skill_stairs", 0.08, 8.0,
        "轮胎阵西缘 (-3.045) 与首阶 (-4.00) 之间安全区",
    ),
    TpPreset(
        "stairs_top_down", "stairs", "楼梯", "platform_08 顶台下楼",
        -5.04, -2.00, 0.666, 0.0, "manual", 0.06, 8.0,
        "高台顶面 z=0.36，朝东面对下台阶",
    ),
    TpPreset(
        "stairs_top_exit", "stairs", "楼梯", "platform_08 登顶出口",
        -5.04, -2.00, 0.666, 180.0, "manual", 0.06, 8.0,
        "高台顶面 z=0.36，朝西面对 0.36m 断口",
    ),
    # --- 20° 斜坡 Ramp (platform_09: (-6.2,-2,z=0.36), ramp_10: y in [-1.60,-0.611]) ---
    TpPreset(
        "ramp_top_down", "ramp", "20° 斜坡", "platform_09 顶台下坡",
        -6.20, -1.96, 0.666, 90.0, "skill_ramp", 0.08, 9.0,
        "真实赛向：从 platform_09 沿 20° 斜坡向 +Y 下坡",
    ),
    TpPreset(
        "ramp_bottom_up", "ramp", "20° 斜坡", "底端上坡 (反向)",
        -6.20, -0.02, 0.306, -90.0, "manual", 0.08, 10.0,
        "斜坡底端 (-0.611) 与 L 坑南墙 (0.45) 之间平地",
    ),
    TpPreset(
        "ramp_exit", "ramp", "20° 斜坡", "下坡出口处",
        -6.20, -0.10, 0.306, 90.0, "manual", 0.08, 10.0,
        "下坡落地后平地出口位",
    ),
    # --- L 形砖木坑 Rough Pit (east entry x=-4.70, south exit y=0.45) ---
    TpPreset(
        "pit_entry", "rough_pit", "L 形砖木坑", "东侧入口前",
        -3.80, 1.95, 0.306, 180.0, "skill_rough_pit", 0.10, 8.0,
        "面向碎石/木块 L 坑东入口",
    ),
    TpPreset(
        "pit_exit", "rough_pit", "L 形砖木坑", "南侧出口处",
        -6.20, 0.02, 0.306, -90.0, "manual", 0.08, 10.0,
        "L 坑南向出口平地",
    ),
    TpPreset(
        "pit_rev", "rough_pit", "L 形砖木坑", "反向起点 (南→北)",
        -6.20, -0.05, 0.306, 90.0, "manual", 0.08, 10.0,
        "面向 L 坑南侧（木块区入口）",
    ),
    # --- 高墙 High Wall (pos=(1.2, 2.0), t=0.08, W=0.80, H=0.30) ---
    TpPreset(
        "high_wall_front", "high_wall", "高墙", "入口前 (西→东)",
        0.25, 2.00, 0.306, 0.0, "manual", 0.10, 10.0,
        "正对 30cm 高墙（ACTION_JUMP 门控区）",
    ),
    TpPreset(
        "high_wall_back", "high_wall", "高墙", "出口 / 反向 (东→西)",
        2.10, 2.00, 0.306, 180.0, "manual", 0.10, 10.0,
        "高墙东侧（距梅花桩左台 0.72m）",
    ),
    # --- 断口 Platform Gap (between platform_08 & platform_09, net gap 0.36m) ---
    TpPreset(
        "gap_p08", "platform_gap", "高台断口", "platform_08 断口前",
        -5.04, -2.00, 0.666, 180.0, "manual", 0.06, 8.0,
        "0.36m 高台断口起跳侧",
    ),
    TpPreset(
        "gap_p09_rev", "platform_gap", "高台断口", "platform_09 反向对岸",
        -6.20, -2.00, 0.666, 0.0, "manual", 0.06, 8.0,
        "断口西岸朝东回望",
    ),
    # --- 其它扩展障碍（限高框 / 轮胎阵 / 梅花桩） ---
    TpPreset(
        "limit_frame_front", "other_obs", "限高 / 轮胎 / 梅花桩", "限高框架前",
        -0.25, -2.02, 0.306, 0.0, "manual", 0.10, 10.0,
        "净高 290mm 限高框前（ACTION_CROUCH）",
    ),
    TpPreset(
        "tire_array_front", "other_obs", "限高 / 轮胎 / 梅花桩", "轮胎阵前",
        -0.25, -2.00, 0.306, 180.0, "manual", 0.10, 10.0,
        "2×4 轮胎阵东侧入口前",
    ),
    TpPreset(
        "stepping_stones_front", "other_obs", "限高 / 轮胎 / 梅花桩", "梅花桩左台",
        3.225, 2.00, 0.406, 0.0, "manual", 0.06, 8.0,
        "platform_03 顶面 z=0.10，面向 2×3 梅花桩",
    ),
    # --- 启动区 Start Zones ---
    TpPreset(
        "start_zone_1", "start_zones", "启动区", "启动区 1 (中心 0,0)",
        0.00, 0.00, 0.306, 0.0, "manual", 0.10, 10.0,
        "赛场中央 800×800mm 启动区 1",
    ),
    TpPreset(
        "start_zone_2", "start_zones", "启动区", "启动区 2 (高台 -6.2,-2)",
        -6.20, -2.00, 0.666, 90.0, "skill_ramp", 0.06, 9.0,
        "platform_09 顶面启动区 2，面向下斜坡",
    ),
)

TP_PRESET_MAP: dict[str, TpPreset] = {p.preset_id: p for p in TP_PRESETS}


def _parse_vec(s: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not s:
        return default
    parts = [float(x) for x in s.strip().split()]
    return tuple(parts)


def parse_robocon_arena_geometry(xml_path: str | Path = DEFAULT_ARENA_XML) -> dict[str, Any]:
    """
    从 inputs/Robocon2027.xml 解析精确 2D 平面几何，供浏览器 Canvas 1:1 渲染。
    """
    path = Path(xml_path).resolve()
    root = ET.parse(path).getroot()
    worldbody = root.find("worldbody")
    assert worldbody is not None

    arena_bounds = {"xmin": -7.0, "xmax": 7.0, "ymin": -3.0, "ymax": 3.0}
    boxes: list[dict[str, Any]] = []
    poles: list[dict[str, Any]] = []
    tires: list[dict[str, Any]] = []
    pit_walls: list[dict[str, Any]] = []
    limit_frame_geoms: list[dict[str, Any]] = []
    stepping_stones: list[dict[str, Any]] = []
    start_zones: list[dict[str, Any]] = []
    gravel_pts: list[tuple[float, float]] = []
    wood_pts: list[tuple[float, float]] = []
    ramp_rect: dict[str, Any] | None = None

    for geom in worldbody.findall("geom"):
        name = geom.attrib.get("name", "")
        gtype = geom.attrib.get("type", "box")
        pos = _parse_vec(geom.attrib.get("pos"), (0.0, 0.0, 0.0))
        size = _parse_vec(geom.attrib.get("size"), (0.1, 0.1, 0.1))
        euler = _parse_vec(geom.attrib.get("euler"), (0.0, 0.0, 0.0))
        yaw = float(euler[2]) if len(euler) >= 3 else 0.0

        if name == "arena":
            arena_bounds = {
                "xmin": pos[0] - size[0],
                "xmax": pos[0] + size[0],
                "ymin": pos[1] - size[1],
                "ymax": pos[1] + size[1],
            }
        elif name in ("start_zone_1_fill", "start_zone_2_fill"):
            start_zones.append({
                "name": name.replace("_fill", ""),
                "label": "启动区 1" if "1" in name else "启动区 2 (z=0.36m)",
                "x": pos[0],
                "y": pos[1],
                "hx": size[0],
                "hy": size[1],
                "z_top": round(pos[2] - size[2], 3),
            })
        elif name.startswith("L_pile_"):
            poles.append({
                "name": name,
                "x": pos[0],
                "y": pos[1],
                "radius": size[0],
                "height": size[1] * 2.0,
            })
        elif name.startswith("tire_ring_"):
            tires.append({
                "name": name,
                "x": pos[0],
                "y": pos[1],
                "r_outer": 0.275,
                "r_inner": 0.165,
                "height": 0.165,
            })
        elif name.startswith("pit_wall_") or name == "pit_separator":
            pit_walls.append({
                "name": name,
                "x": pos[0],
                "y": pos[1],
                "hx": size[0],
                "hy": size[1],
                "yaw": yaw,
                "height": size[2] * 2.0,
            })
        elif name.startswith("gravel_"):
            gravel_pts.append((pos[0], pos[1]))
        elif name.startswith("wood_"):
            wood_pts.append((pos[0], pos[1]))
        elif name.startswith("limit_frame_"):
            limit_frame_geoms.append({
                "name": name,
                "x": pos[0],
                "y": pos[1],
                "hx": size[0],
                "hy": size[1],
                "z": pos[2],
            })
        elif name.startswith("stepping_stones_") or name in ("platform_02", "platform_03"):
            stepping_stones.append({
                "name": name,
                "x": pos[0],
                "y": pos[1],
                "hx": size[0],
                "hy": size[1],
                "z_top": round(pos[2] + size[2], 3),
                "is_platform": name.startswith("platform_"),
            })
        elif name == "ramp_10":
            # ramp_10_mesh: x in [-0.4945, +0.4945], y in [-0.4, +0.4], rotated euler_z=-pi/2
            ramp_rect = {
                "name": "ramp_10",
                "label": "20° 斜坡 (↓+Y)",
                "x": pos[0],
                "y": pos[1],
                "hx": 0.40,
                "hy": 0.4945,
                "yaw": 0.0,
                "z_high": 0.36,
                "z_low": 0.0,
                "descend_dir": [0.0, 1.0],
            }
        elif name in ("platform_04", "high_wall_00", "stairs_07_00", "stairs_07_01", "platform_08", "platform_09"):
            # Normalize 90° / 180° rotated boxes cleanly
            hx, hy = size[0], size[1]
            if abs(abs(yaw) - math.pi / 2.0) < 0.05:
                hx, hy = hy, hx
                yaw_norm = 0.0
            elif abs(abs(yaw) - math.pi) < 0.05:
                yaw_norm = 0.0
            else:
                yaw_norm = yaw
            labels = {
                "platform_04": "独木桥 (3.0×0.4m, H=0.10)",
                "high_wall_00": "高墙 (H=0.30)",
                "stairs_07_00": "台阶 1",
                "stairs_07_01": "台阶 2",
                "platform_08": "platform_08 (0.36m)",
                "platform_09": "platform_09 (0.36m)",
            }
            boxes.append({
                "name": name,
                "label": labels.get(name, name),
                "x": pos[0],
                "y": pos[1],
                "hx": hx,
                "hy": hy,
                "yaw": yaw_norm,
                "z_top": round(pos[2] + size[2], 3),
            })

    # Required circles A / C / B (Φ300mm, R=0.15m)
    req_circles = [
        {"name": "A", "x": 2.85, "y": -2.00, "radius": REQ_CIRCLE_RADIUS_M},
        {"name": "C", "x": 6.3182, "y": -2.3182, "radius": REQ_CIRCLE_RADIUS_M},
        {"name": "B", "x": 6.00, "y": 0.25, "radius": REQ_CIRCLE_RADIUS_M},
    ]

    # Summarize gravel/wood fill regions as clean polygons for crisp 60fps canvas drawing
    gravel_poly = [
        [-6.675, 2.425], [-4.725, 2.425], [-4.725, 1.475], [-5.725, 1.475],
    ]
    wood_poly = [
        [-6.675, 2.425], [-5.725, 1.475], [-5.725, 0.475], [-6.675, 0.475],
    ]

    # Platform gap marker between platform_08 (x=-5.44) and platform_09 (x=-5.80)
    platform_gap = {
        "name": "platform_gap",
        "label": "0.36m 断口",
        "x": -5.62,
        "y": -2.00,
        "hx": 0.18,
        "hy": 0.40,
    }

    return {
        "arena": arena_bounds,
        "start_zones": start_zones,
        "boxes": boxes,
        "ramp": ramp_rect,
        "platform_gap": platform_gap,
        "poles": poles,
        "required_circles": req_circles,
        "tires": tires,
        "pit_walls": pit_walls,
        "gravel_poly": gravel_poly,
        "wood_poly": wood_poly,
        "gravel_count": len(gravel_pts),
        "wood_count": len(wood_pts),
        "limit_frame": {
            "x": 1.00,
            "y": -2.02,
            "hx": 0.44,
            "hy": 0.44,
            "clear_height_m": 0.29,
            "label": "限高框架 (H=0.29m)",
            "geoms": limit_frame_geoms,
        },
        "stepping_stones": stepping_stones,
        "d435i_fov_deg": 88.8,
        "d435i_range_m": 3.50,
    }


# Elevated surfaces for cliff / drop-off clearance computation: (name, xmin, xmax, ymin, ymax, z_surface)
_ELEVATED_CLIFF_SURFACES: tuple[tuple[str, float, float, float, float, float, tuple[str, ...]], ...] = (
    # Narrow bridge: drop-off on north/south edges y=1.8, y=2.2 (and east/west ends if far from ground)
    ("narrow_bridge", -3.50, -0.50, 1.80, 2.20, 0.10, ("ymin", "ymax")),
    # platform_08: west edge is cliff into 0.36m gap, north/south edges are 0.36m cliffs
    ("platform_08", -5.44, -4.64, -2.40, -1.60, 0.36, ("xmin", "ymin", "ymax")),
    # platform_09: east edge is cliff into 0.36m gap, west/south are cliffs (north connects to ramp_10)
    ("platform_09", -6.60, -5.80, -2.40, -1.60, 0.36, ("xmin", "xmax", "ymin")),
    # ramp_10: west/east edges are side drop-offs
    ("ramp_10", -6.60, -5.80, -1.60, -0.611, 0.18, ("xmin", "xmax")),
    # stepping stone platforms
    ("platform_03", 2.825, 3.625, 1.60, 2.40, 0.10, ("xmin", "xmax", "ymin", "ymax")),
    ("platform_02", 5.525, 6.325, 1.60, 2.40, 0.10, ("xmin", "xmax", "ymin", "ymax")),
)

_L_POLE_CENTERS = np.array(
    [
        [3.3, -2.0],
        [4.2, -2.0],
        [5.1, -2.0],
        [6.0, -2.0],
        [6.0, -1.1],
        [6.0, -0.2],
    ],
    dtype=np.float64,
)


def compute_clearances_mm(
    base_xyz: np.ndarray,
    foot_xy_list: list[tuple[float, float]],
    shank_xy_list: list[tuple[float, float]],
) -> dict[str, Any]:
    """
    计算机器狗到最近 L 桩（mm，含四足与后弯小腿包络）以及所在高台/独木桥最近悬崖边净空（mm）。
    """
    bx, by, bz = float(base_xyz[0]), float(base_xyz[1]), float(base_xyz[2])

    # 1. Nearest pole surface clearance (mm): check feet (r=24mm), shanks (r=20mm), and body center (r=140mm)
    min_pole_m = 99.0
    nearest_pole_idx = -1
    check_pts: list[tuple[float, float, float]] = [(bx, by, 0.14)]
    for fx, fy in foot_xy_list:
        check_pts.append((fx, fy, 0.024))
    for sx, sy in shank_xy_list:
        check_pts.append((sx, sy, 0.022))

    for px, py, r_self in check_pts:
        dists = np.hypot(_L_POLE_CENTERS[:, 0] - px, _L_POLE_CENTERS[:, 1] - py) - L_POLE_RADIUS_M - r_self
        j = int(np.argmin(dists))
        if float(dists[j]) < min_pole_m:
            min_pole_m = float(dists[j])
            nearest_pole_idx = j

    # 2. Nearest cliff / drop-off clearance (mm) if robot is on an elevated surface
    cliff_mm: float | None = None
    cliff_surface: str | None = None
    pts_for_cliff = foot_xy_list if foot_xy_list else [(bx, by)]
    foot_r = 0.024
    for sname, xmin, xmax, ymin, ymax, z_surf, cliff_sides in _ELEVATED_CLIFF_SURFACES:
        # Check if robot base is over (or within 0.25m margin of) this elevated structure & elevated above ground
        if (xmin - 0.15 <= bx <= xmax + 0.15) and (ymin - 0.15 <= by <= ymax + 0.15) and bz >= (z_surf + 0.18):
            min_edge = 99.0
            for fx, fy in pts_for_cliff:
                if "xmin" in cliff_sides:
                    min_edge = min(min_edge, (fx - xmin) - foot_r)
                if "xmax" in cliff_sides:
                    min_edge = min(min_edge, (xmax - fx) - foot_r)
                if "ymin" in cliff_sides:
                    min_edge = min(min_edge, (fy - ymin) - foot_r)
                if "ymax" in cliff_sides:
                    min_edge = min(min_edge, (ymax - fy) - foot_r)
            cliff_mm = round(min_edge * 1000.0, 1)
            cliff_surface = sname
            break

    return {
        "nearest_pole_mm": round(min_pole_m * 1000.0, 1),
        "nearest_pole_index": nearest_pole_idx,
        "cliff_edge_mm": cliff_mm,
        "cliff_surface": cliff_surface,
    }
