#!/usr/bin/env python3
"""
Minimal, zero-cheat seam filler for the L-pit diagonal corner junction in inputs/Robocon2027.xml.

Preserves 100% of existing geoms:
- All 7 pit_wall_* and pit_separator geoms (height 150 mm, thickness 25 mm, width 0.95 m) UNCHANGED.
- All 532 gravel_* geoms (positions, sizes, heights 100.0-130.0 mm, friction) UNCHANGED.
- All 345 wood_* geoms (positions, sizes, heights 112.2-145.8 mm, friction) UNCHANGED.

Adds ONLY compact rotated box geoms (`pit_seam_gravel_*` and `pit_seam_wood_*`) strictly inside
the L-pit interior along both faces of `pit_separator` (x + y = -4.25), whose top Z matches
the minimum of neighboring real blocks (never higher than real blocks, never lowering real obstacles)
so the unrealistic 40-75 mm wide, 110-150 mm deep Z=0.000 m modeling trenches are sealed.
"""
from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


def build_seam_geoms(xml_path: Path) -> list[dict]:
    tree = ET.parse(xml_path)
    wb = tree.getroot().find("worldbody")
    assert wb is not None

    gravel = []
    wood = []
    for g in wb.findall("geom"):
        name = g.attrib.get("name", "")
        if name.startswith("gravel_"):
            p = [float(v) for v in g.attrib["pos"].split()]
            s = [float(v) for v in g.attrib["size"].split()]
            gravel.append((p[0], p[1], p[2] + s[2]))
        elif name.startswith("wood_"):
            p = [float(v) for v in g.attrib["pos"].split()]
            s = [float(v) for v in g.attrib["size"].split()]
            wood.append((p[0], p[1], p[2] + s[2]))

    # Separator coordinate frame:
    # Center C = (-6.20, 1.95), axis u along (cos(-pi/4), sin(-pi/4)) = (+s2, -s2),
    # normal n (NE, toward gravel) = (+s2, +s2).
    # Pit interior walls bound:
    #   x in [-6.675, -4.725] (arm1) / [-6.675, -5.725] (arm2)
    #   y in [1.475, 2.425] (arm1) / [0.475, 2.425] (arm2)
    # Along separator axis u:
    #   NW inner corner (-6.675, 2.425) -> u = -0.475 * sqrt(2) = -0.671751 m, n = 0
    #   SE inner corner (-5.725, 1.475) -> u = +0.475 * sqrt(2) = +0.671751 m, n = 0
    s2 = 1.0 / math.sqrt(2.0)
    cx0, cy0 = -6.20, 1.95

    def un_to_xy(u: float, n: float) -> tuple[float, float]:
        return (cx0 + (u + n) * s2, cy0 + (-u + n) * s2)

    def box_inside_pit_interior(u_c: float, n_c: float, hu: float, hn: float) -> bool:
        for du in (-hu, hu):
            for dn in (-hn, hn):
                x, y = un_to_xy(u_c + du, n_c + dn)
                # Must stay inside outer walls (allow 1mm tolerance against wall inner faces, never protrude outside)
                in_arm1 = (-6.676 <= x <= -4.724) and (1.474 <= y <= 2.426)
                in_arm2 = (-6.676 <= x <= -5.724) and (0.474 <= y <= 2.426)
                if not (in_arm1 or in_arm2):
                    return False
        return True

    def nearest_bed_z(x: float, y: float, blocks: list[tuple[float, float, float]], z_lo: float, z_hi: float) -> float:
        # Use minimum height of the 3 nearest real blocks minus 0.5 mm (prevents z-fighting
        # with overlapping real block corners and guarantees filler NEVER rises above real blocks!)
        dists = sorted(((x - bx) ** 2 + (y - by) ** 2, bz) for bx, by, bz in blocks)
        near_zs = [bz for _, bz in dists[:3]]
        z_val = min(near_zs) - 0.0005
        return max(z_lo, min(z_hi, z_val))

    geoms: list[dict] = []

    # 1. Gravel-side (NE, n > +0.0125) rotated seam tiles:
    # Real gravel corners reach n = +0.0354m, sawtooth valleys reach n = +0.0707m.
    # Use small rotated segments along u in [-0.671, +0.671] spanning n in [0.0125, 0.0715]
    # clipped automatically at NW & SE wall corners so nothing pokes outside pit walls!
    u_edges = np.linspace(-0.671, 0.671, 25)  # 24 segments (~56mm each, matching 50mm gravel scale)
    for i in range(len(u_edges) - 1):
        u0, u1 = float(u_edges[i]), float(u_edges[i + 1])
        uc = 0.5 * (u0 + u1)
        hu = 0.5 * (u1 - u0)
        # Compute maximum n_hi that keeps all 4 corners strictly inside pit interior!
        # Since n >= 0.0125, x = -6.2 + (u+n)*s2, y = 1.95 + (-u+n)*s2:
        #   y <= 2.425 => -u + n <= 0.475*sqrt(2) = 0.67175 => n <= 0.67175 + u (tightest at u0)
        #   x >= -6.675 => u + n >= -0.67175 (always true for u >= -0.671, n > 0)
        #   y >= 1.475 => -u + n >= -0.67175 (always true for u <= +0.671, n > 0)
        #   x <= -4.725 (always true near corner)
        n_lo = 0.0125
        n_hi_max = min(0.0720, 0.6715 + u0)
        if n_hi_max <= n_lo + 0.002:
            continue
        nc = 0.5 * (n_lo + n_hi_max)
        hn = 0.5 * (n_hi_max - n_lo)
        if not box_inside_pit_interior(uc, nc, hu, hn):
            continue
        x, y = un_to_xy(uc, nc)
        z_top = nearest_bed_z(x, y, gravel, 0.100, 0.118)
        hz = 0.5 * z_top
        geoms.append(
            {
                "name": f"pit_seam_gravel_{i:02d}",
                "pos": (x, y, hz),
                "size": (hu, hn, hz),
                "euler": (0.0, 0.0, -0.785398),
                "rgba": "0.6 0.6 0.6 1",
            }
        )

    # 2. Wood-side (SW, n < -0.0125) rotated seam tiles:
    # Real wood NE corners reach n in [-0.018, -0.035] and sawtooth valleys reach n = -0.088m.
    # Bound constraints for n < 0:
    #   x >= -6.675 => u + n >= -0.67175 => n >= -0.67175 - u (tightest at u0)
    #   x <= -5.725 => u + n <= +0.67175 (always true for u <= 0.671, n < 0)
    #   y <= 2.425  => -u + n <= +0.67175 (always true)
    #   y >= 1.475 not needed since arm2 continues down to y=0.475!
    u_edges_w = np.linspace(-0.671, 0.671, 23)  # 22 segments (~61mm each, matching 60mm wood scale)
    for i in range(len(u_edges_w) - 1):
        u0, u1 = float(u_edges_w[i]), float(u_edges_w[i + 1])
        uc = 0.5 * (u0 + u1)
        hu = 0.5 * (u1 - u0)
        n_hi = -0.0125
        n_lo_min = max(-0.0900, -0.6715 - u0)
        if n_lo_min >= n_hi - 0.002:
            continue
        nc = 0.5 * (n_lo_min + n_hi)
        hn = 0.5 * (n_hi - n_lo_min)
        if not box_inside_pit_interior(uc, nc, hu, hn):
            continue
        x, y = un_to_xy(uc, nc)
        z_top = nearest_bed_z(x, y, wood, 0.112, 0.130)
        hz = 0.5 * z_top
        geoms.append(
            {
                "name": f"pit_seam_wood_{i:02d}",
                "pos": (x, y, hz),
                "size": (hu, hn, hz),
                "euler": (0.0, 0.0, -0.785398),
                "rgba": "0.5 0.4 0.3 1",
            }
        )

    # 3. Tiny NW & SE triangle-tip pockets strictly inside each side's wall corner
    # (clipped so they never cross pit_separator or protrude outside pit_wall_*):
    geoms.append(
        {
            "name": "pit_seam_nw_gravel",
            "pos": (-6.6050, 2.4000, 0.0508),
            "size": (0.0350, 0.0250, 0.0508),
            "euler": None,
            "rgba": "0.6 0.6 0.6 1",
        }
    )
    geoms.append(
        {
            "name": "pit_seam_nw_wood",
            "pos": (-6.6450, 2.3520, 0.0580),
            "size": (0.0300, 0.0460, 0.0580),
            "euler": None,
            "rgba": "0.5 0.4 0.3 1",
        }
    )
    geoms.append(
        {
            "name": "pit_seam_se_gravel",
            "pos": (-5.7000, 1.5000, 0.0512),
            "size": (0.0250, 0.0250, 0.0512),
            "euler": None,
            "rgba": "0.6 0.6 0.6 1",
        }
    )
    geoms.append(
        {
            "name": "pit_seam_se_wood",
            "pos": (-5.7480, 1.4550, 0.0590),
            "size": (0.0230, 0.0200, 0.0590),
            "euler": None,
            "rgba": "0.5 0.4 0.3 1",
        }
    )
    return geoms


def apply_patch(src_xml: Path, dst_xml: Path) -> int:
    text = src_xml.read_text(encoding="utf-8")
    if "pit_seam_gravel_" in text:
        raise RuntimeError(f"{src_xml} already contains pit_seam_gravel_ geoms!")

    geoms = build_seam_geoms(src_xml)
    lines = ["    <!-- Minimal corner-seam fillers along pit_separator (preserves all official gravel/wood blocks & walls 100%) -->"]
    for g in geoms:
        px, py, pz = g["pos"]
        sx, sy, sz = g["size"]
        if g["euler"] is not None:
            ex, ey, ez = g["euler"]
            lines.append(
                f'    <geom name="{g["name"]}" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" '
                f'size="{sx:.4f} {sy:.4f} {sz:.4f}" euler="{ex:.0f} {ey:.0f} {ez:.6f}" rgba="{g["rgba"]}"/>'
            )
        else:
            lines.append(
                f'    <geom name="{g["name"]}" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" '
                f'size="{sx:.4f} {sy:.4f} {sz:.4f}" rgba="{g["rgba"]}"/>'
            )
    block = "\n".join(lines) + "\n"

    anchor = '    <geom name="pit_separator"'
    anchor2 = '<geom name="pit_separator"'
    idx = text.find(anchor)
    if idx < 0:
        idx = text.find(anchor2)
    assert idx >= 0, "Could not find pit_separator in XML!"
    line_end = text.find("\n", idx) + 1
    new_text = text[:line_end] + block + text[line_end:]
    dst_xml.write_text(new_text, encoding="utf-8")
    return len(geoms)


def verify_1mm_grid(xml_path: Path) -> None:
    tree = ET.parse(xml_path)
    wb = tree.getroot().find("worldbody")
    assert wb is not None
    res = 0.001
    xs = np.arange(-6.700 + res / 2, -5.600, res)
    ys = np.arange(1.400 + res / 2, 2.450, res)
    XX, YY = np.meshgrid(xs, ys)
    H = np.zeros_like(XX)
    CAT = np.zeros(XX.shape, dtype=np.int8)

    for g in wb.findall("geom"):
        name = g.attrib.get("name", "")
        if not (name.startswith("pit_") or name.startswith("gravel_") or name.startswith("wood_")):
            continue
        pos = np.array([float(v) for v in g.attrib.get("pos", "0 0 0").split()])
        size = np.array([float(v) for v in g.attrib.get("size", "0 0 0").split()])
        euler = np.array([float(v) for v in g.attrib.get("euler", "0 0 0").split()])
        if pos[0] - max(size[0], size[1]) > -5.55 or pos[1] + max(size[0], size[1]) < 1.35:
            continue
        ztop = pos[2] + size[2]
        cat = 5 if name.startswith("pit_seam_") else (2 if name == "pit_separator" else (1 if name.startswith("pit_wall") else (3 if name.startswith("gravel_") else 4)))
        if abs(euler[2]) < 1e-6:
            m = (np.abs(XX - pos[0]) <= size[0]) & (np.abs(YY - pos[1]) <= size[1])
        else:
            c, s = math.cos(-euler[2]), math.sin(-euler[2])
            lx = c * (XX - pos[0]) - s * (YY - pos[1])
            ly = s * (XX - pos[0]) + c * (YY - pos[1])
            m = (np.abs(lx) <= size[0]) & (np.abs(ly) <= size[1])
        upd = m & (ztop > H)
        H[upd] = ztop
        CAT[upd] = cat

    in_corner = (XX >= -6.675) & (XX <= -5.725) & (YY >= 1.475) & (YY <= 2.425)
    empty = in_corner & (CAT == 0)
    dist_mm = cv2.distanceTransform(empty.astype(np.uint8), cv2.DIST_L2, 5) * (res * 1000.0)
    max_dia = float(2.0 * dist_mm.max())
    iy, ix = np.unravel_index(np.argmax(dist_mm), dist_mm.shape)
    out_pit = ~(
        ((XX >= -6.700) & (XX <= -4.700) & (YY >= 1.450) & (YY <= 2.450))
        | ((XX >= -6.700) & (XX <= -5.700) & (YY >= 0.450) & (YY <= 1.450))
    )
    protrude_px = int((out_pit & (CAT == 5)).sum())
    print(f"Verified {xml_path.name}:")
    print(f"  Corner empty Z=0 area: {empty.sum()*res*res*1e4:.2f} cm^2 ({100*empty.sum()/in_corner.sum():.2f}%)")
    print(f"  Max inscribed cavity dia: {max_dia:.1f} mm at ({xs[ix]:.3f}, {ys[iy]:.3f}) (XZ2 foot dia=48.0mm)")
    print(f"  Seam filler pixels protruding outside pit walls: {protrude_px}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    n = apply_patch(args.src, args.dst)
    print(f"Added {n} minimal corner-seam geoms -> {args.dst}")
    verify_1mm_grid(args.dst)


if __name__ == "__main__":
    main()
