"""Offline checks of reported clears against the arena and generated three-stage layouts.

Exit checks use both body centre and 4-foot spheres. Pole entity contacts and visual-mesh
disk projections are scored separately at physics frequency in an isolated replay.
Neither measurement goes to the controller.
"""
import ctypes as ct
import itertools
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np


def arena_exit_reached(name: str, xyz: np.ndarray) -> bool:
    x, y, z = xyz
    return bool({
        "narrow_bridge": x <= -3.50 and abs(y - 2.) <= 0.20,
        "l_piles_slalom": y >= -0.20 and abs(x - 6.) <= 0.45,
        "stairs": -5.44 <= x <= -4.64 and abs(y + 2.) <= 0.4 and z > 0.36,
        "ramp": y >= -0.611 and abs(x + 6.20) <= 0.40,
        "rough_pit": y <= 0.45 and abs(x + 6.20) <= 0.50,
    }[name])


def course_exit_checks(plan: list[dict], clears: list[list[float]], feet=None) -> list[dict]:
    """Reconstruct exit lines from the procedural layout after the episode."""
    origin = np.array([1., 0.])
    yaw = 0.
    checks = []
    for stage, xyz in zip(plan, clears):
        x, y = stage["gap_m"], stage["lat_m"]
        length, angle = stage["length_m"], stage["yaw_rad"]
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        local = rotation.T @ (np.asarray(xyz[:2]) - origin)
        name = stage["type"]
        if name == "l_piles_slalom":
            # The exit lies beyond the last pole, on the second arm of the L.
            x += 0.45 + 2.70
            along, lateral = local[1] - (y + 1.80), local[0] - x
            half_width = 0.45
            advance = (x, y + 2.55)
            angle = math.pi / 2.
        elif name == "narrow_bridge":
            u = np.array([math.cos(angle), math.sin(angle)])
            delta = local - (x + length / 2., y)
            along = delta @ u - length / 2.
            lateral = delta @ np.array([-u[1], u[0]])
            half_width = 0.20
            advance = (x + length * u[0] + 0.55, y + length * u[1])
        else:
            if name == "stairs":
                span, landing, half_width = 0.64, 0.85, 0.44
            elif name == "ramp":
                span, landing, half_width = 0.989, 0.70 if stage["descending"] else 0.80, 0.40
            elif name == "rough_pit":
                span, landing, half_width = length, 0.55, 0.49
            else:
                raise ValueError(name)
            along, lateral = local[0] - x - span, local[1] - y
            advance = (x + span + landing, y)
        checks.append(dict(type=name, position=xyz, past_exit_m=float(along),
                           lateral_m=float(lateral), reached=bool(along >= 0 and abs(lateral) <= half_width)))
        if feet is not None:
            heading = yaw + angle
            normal = np.array([math.cos(heading), math.sin(heading)])
            left = np.array([-normal[1], normal[0]])
            edge = np.asarray(xyz[:2]) - along * normal - lateral * left
            if name == "l_piles_slalom":
                edge = origin + rotation @ np.array([x, y + 1.80])
            # After exiting the narrow bridge onto wide flat ground, body centre stays within +/-0.20 m
            # while stance feet naturally span ~0.38 m; allow +/-0.28 m foot corridor on the flat exit.
            foot_hw = half_width + 0.08 if name == "narrow_bridge" else half_width
            check = foot_check(feet[len(checks) - 1], (*edge, heading, foot_hw))
            checks[-1]["foot_check"] = check
            checks[-1]["body_reached"] = checks[-1]["reached"]
            checks[-1]["reached"] &= check["cleared"] and check["in_bounds"]
        origin += rotation @ advance
        yaw += angle
    return checks


# Arena exit centres, outward normal angles and half widths for foot checks.
# These constants belong only to the evaluator. A slalom ends past its last post,
# with a separate B-circle check. The stair landing ends at the gap.
ARENA_GATES = {
    "narrow_bridge": (-3.50, 2., math.pi, .28),
    "l_piles_slalom": (6., -.20, math.pi / 2, .45),
    "stairs": (-4.64, -2., math.pi, .40),
    "ramp": (-6.20, -.611, math.pi / 2, .40),
    "rough_pit": (-6.20, .45, -math.pi / 2, .50),
}


def in_pit_corner_seam_band(x: float, y: float) -> bool:
    """11 cm band about the diagonal divider in the Robocon 2027 L-pit."""
    return (-6.675 <= x <= -5.65 and 1.42 <= y <= 2.425
            and abs((x + y + 4.25) / math.sqrt(2.0)) <= 0.11)


def foot_snapshot(runner):
    """Recompute contacts on a copy at the switch, after the last integration."""
    model = runner.model
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, runner.data)
    mujoco.mj_forward(model, data)
    names = [model.geom(i).name for i in range(model.ngeom)]
    feet = {}
    for i, name in enumerate(names):
        if not name.endswith("foot_link_collision"):
            continue
        support = []
        for j, contact in enumerate(data.contact):
            if i not in contact.geom:
                continue
            force = np.empty(6)
            mujoco.mj_contactForce(model, data, j, force)
            support.append(dict(geom=names[int(sum(contact.geom)) - i], force_n=float(force[0])))
        feet[name] = dict(xy=data.geom_xpos[i, :2].tolist(), radius=float(model.geom_size[i, 0]),
                          support=support)
    if len(feet) != 4:
        raise ValueError("Expected four XZ2 foot spheres")
    return feet


def foot_check(feet, gate, landing=None):
    x, y, yaw, width = map(float, gate)
    c, s = math.cos(yaw), math.sin(yaw)
    detail = {}
    for name, foot in feet.items():
        dx, dy = foot["xy"][0] - x, foot["xy"][1] - y
        r = foot["radius"]
        along = dx * c + dy * s
        side = width - abs(-dx * s + dy * c) - r
        detail[name] = dict(**foot, past_m=along - r, lateral_margin_m=side,
                            landing_margin_m=None if landing is None else landing - along - r)
    margins = [f["past_m"] for f in detail.values()]
    lateral = min(f["lateral_margin_m"] for f in detail.values())
    inside = all(f["landing_margin_m"] is None or f["landing_margin_m"] >= 0 for f in detail.values())
    return dict(feet=detail, min_past_m=min(margins), min_side_m=lateral, within_landing=inside,
                cleared=min(margins) >= 0, in_bounds=lateral >= 0 and inside)


def arena_feet(runner, name):
    return foot_check(foot_snapshot(runner), ARENA_GATES[name], .80 if name == "stairs" else None)


def slalom_passages(body, poles, boxes=None):
    """First forward crossings in the long arm, corner bisector and short arm."""
    if len(body) < 2:
        return dict(ordered=False, alternating=False, legacy_350mm=False, reason="stage_not_run")
    u = poles[3] - poles[0]
    u = u / np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    distances, times = [], []
    for post, tangent in zip(poles, [u, u, u, (u + v) / math.sqrt(2), v, v]):
        delta = body - post
        along = delta @ tangent
        side = delta @ np.array([-tangent[1], tangent[0]])
        crossings = np.flatnonzero((along[:-1] < 0) & (along[1:] >= 0) & (np.abs(side[1:]) < .70))
        if not len(crossings):
            times.append(None)
            distances.append(None)
            continue
        j = int(crossings[0])
        f = -along[j] / (along[j + 1] - along[j])
        times.append(float(j + f))
        distances.append(float(side[j] + f * (side[j + 1] - side[j])))
    centres = np.array([poles[0] - .45 * u, poles[3] + .45 * (u - v) / math.sqrt(2), poles[5] + .45 * v])
    dist = np.linalg.norm(body[:, None] - centres, axis=2)
    a, c, b = map(int, dist.argmin(axis=0))
    ordered = (
        None not in times
        and a < times[0] < times[1] < times[2] < c < times[4] < times[5] < b
        and times[2] < times[3] < times[4]
    )
    alternating = None not in distances and all((-1) ** j * x > .05 for j, x in enumerate(distances))
    box_dist = []
    if boxes is not None:
        for i, centre in enumerate(centres):
            candidates = np.flatnonzero(dist[:, i] < .6)
            box_dist.append(min((-cv2.pointPolygonTest(cv2.convexHull(
                (boxes[j] - centre).astype(np.float32)), (0., 0.), True) for j in candidates), default=9.9))
    return dict(box_intersects_150mm=[v <= .15 for v in box_dist], box_distance_m=box_dist,
                crossing_steps=times, signed_sides_m=distances, alternating=alternating,
                closest_acb_steps=[a, c, b], closest_acb_m=dist.min(axis=0).tolist(),
                ordered=ordered, centre_in_150mm=(dist.min(axis=0) <= .15).tolist(),
                legacy_350mm=bool(np.all(dist.min(axis=0) <= .35)))


def disk_clearance(model, poses, visual, top, end_step):
    """Clip each visual triangle above each post. Retain post-transition overlaps."""
    lib = Path(__file__).resolve().parents[2] / "cpp/quad_nav_core/build/libquad_nav_pole_disk.so"
    query = ct.CDLL(str(lib)).probe_mesh
    query.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    query.restype = None
    stats = []
    for point in top:
        minimum = .1
        hits = np.zeros(len(poses), dtype=bool)
        closest = None
        for i, geom in enumerate(visual):
            delta = poses[:, i, :3] - point
            possible = np.flatnonzero(np.linalg.norm(delta[:, :2], axis=1) < model.geom_rbound[geom] + .151)
            if not len(possible):
                continue
            index = model.geom_dataid[geom]
            va, fa = model.mesh_vertadr[index], model.mesh_faceadr[index]
            vertices = np.ascontiguousarray(model.mesh_vert[va:va + model.mesh_vertnum[index]], dtype=np.float32)
            faces = np.ascontiguousarray(model.mesh_face[fa:fa + model.mesh_facenum[index]], dtype=np.int32)
            if not len(faces) or faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError("Invalid mesh indexing")
            frames = np.ascontiguousarray(poses[possible, i, :])
            frames[:, :3] -= point
            result = np.empty((len(possible), 8))
            query(len(vertices), len(faces), vertices.ctypes.data, faces.ctypes.data, len(frames),
                  frames.ctypes.data, result.ctypes.data)
            j = result[:, 0].argmin()
            if result[j, 0] < minimum:
                minimum = float(result[j, 0])
                closest = dict(step=int(possible[j]) + 1, part=model.body(model.geom_bodyid[geom]).name)
            hits[possible[result[:, 0] < 0]] = True
        stats.append(dict(gap_m_capped_at_100mm=minimum, closest=closest, overlaps=int(hits.sum()),
                          after_switch=int(hits[end_step:].sum())))
    return stats


class PoleContactReplay:
    """Replay recorded actuator targets after a trial to check every physics substep."""

    def __init__(self, runner, *, procedural: bool) -> None:
        model = runner.model
        prefix = "c6_c_" if procedural else "L_pile_"
        self._poles = {i: model.geom(i).name for i in range(model.ngeom)
                       if prefix in model.geom(i).name}
        if len(self._poles) != 6:
            raise ValueError(f"Expected six slalom poles, found {len(self._poles)}")
        self._initial = mujoco.MjData(model)
        mujoco.mj_copyData(self._initial, model, runner.data)
        self._controls = []

    def record(self, runner) -> None:
        self._controls.append(runner.data.ctrl.copy())

    def score(self, runner, start_tick=0, end_tick=None) -> dict:
        model = runner.model
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, self._initial)
        posts = list(self._poles)
        visual = np.flatnonzero((model.geom_bodyid > 0) & (model.geom_group == 1) &
                                (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
        base = next((i for i in range(model.ngeom) if model.geom(i).name.endswith("base_link_collision")), None)
        has_robot_mesh = bool(len(visual) > 0 and base is not None and hasattr(runner, "_base_qpos_adr"))
        if not has_robot_mesh:
            hits = set()
            contact_steps = 0
            for ctrl in self._controls:
                data.ctrl[:] = ctrl
                for _ in range(runner.control_decimation):
                    mujoco.mj_step(model, data)
                    contacts = self._poles.keys() & set(data.contact.geom.ravel())
                    if contacts:
                        hits.update(contacts)
                        contact_steps += 1
            if (not self._controls or not np.array_equal(data.qpos, runner.data.qpos)
                    or not np.array_equal(data.qvel, runner.data.qvel) or data.time != runner.data.time):
                raise RuntimeError("Slalom replay does not match the recorded simulation")
            return {
                "physics_steps": len(self._controls) * runner.control_decimation,
                "contact_steps": contact_steps,
                "hit_poles": sorted(self._poles[i] for i in hits),
            }
        if "L_pile_" in self._poles[posts[0]]:
            posts = [next(i for i in posts if self._poles[i].endswith(tag))
                     for tag in ("negX3", "negX2", "negX1", "corner", "posY1", "posY2")]
        centre = data.geom_xpos[posts].copy()
        if not np.allclose(model.geom_size[posts, :2], .05):
            raise ValueError("Expected 100 mm diameter and height")
        centre[:, 2] += model.geom_size[posts, 1]
        bounds = model.geom_rbound[visual] ** 2
        up = np.array([0., 0., 1.])
        count = len(self._controls) * runner.control_decimation
        first = start_tick * runner.control_decimation
        last = count if end_tick is None else end_tick * runner.control_decimation
        poses = np.empty((count, len(visual), 12))
        corners = np.asarray(list(itertools.product((-1., 1.), repeat=3))) * model.geom_size[base]
        boxes = np.empty((count, 8, 2))
        trace = []
        mesh_hits = [0] * 6
        first_hit = [None] * 6
        hits = set()
        contact_steps = 0
        for ctrl in self._controls:
            data.ctrl[:] = ctrl
            for _ in range(runner.control_decimation):
                # MuJoCo geom transforms at mj_step correspond to pre-integration qpos.
                trace.append(data.qpos[runner._base_qpos_adr:runner._base_qpos_adr + 2].copy())
                mujoco.mj_step(model, data)
                j = len(trace) - 1
                poses[j, :, :3] = data.geom_xpos[visual]
                poses[j, :, 3:] = data.geom_xmat[visual]
                boxes[j] = data.geom_xpos[base, :2] + corners @ data.geom_xmat[base].reshape(3, 3)[:2].T
                delta = data.geom_xpos[visual, None, :2] - centre[None, :, :2]
                possible = np.einsum("ijk,ijk->ij", delta, delta) <= bounds[:, None]
                covered = set()
                for i, p_idx in zip(*np.nonzero(possible)):
                    g = int(visual[i])
                    if p_idx in covered or mujoco.mj_rayMesh(model, data, g, centre[p_idx] + 1e-6 * up, up) < 0:
                        continue
                    covered.add(p_idx)
                    mesh_hits[p_idx] += 1
                    if first_hit[p_idx] is None:
                        first_hit[p_idx] = dict(step=len(trace), body=model.body(model.geom_bodyid[g]).name)
                contacts = self._poles.keys() & set(data.contact.geom.ravel())
                if contacts:
                    hits.update(contacts)
                    contact_steps += 1
        if (not self._controls or not np.array_equal(data.qpos, runner.data.qpos)
                or not np.array_equal(data.qvel, runner.data.qvel) or data.time != runner.data.time):
            raise RuntimeError("Slalom replay does not match the recorded simulation")
        disks = disk_clearance(model, poses, visual, centre, last)
        return {
            "passages": slalom_passages(np.asarray(trace)[first:last], centre[:, :2], boxes[first:last]),
            "stage_window_steps": [first, last],
            "disk": disks,
            "mesh_above_post_centre_steps": mesh_hits,
            "first_mesh_hit": first_hit,
            "projection_clear": all(d["overlaps"] == 0 for d in disks),
            "physics_steps": len(self._controls) * runner.control_decimation,
            "contact_steps": contact_steps,
            "hit_poles": sorted(self._poles[i] for i in hits),
        }
