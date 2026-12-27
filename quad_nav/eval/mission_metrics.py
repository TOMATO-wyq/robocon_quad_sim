"""Offline checks of reported clears against the arena and generated three-stage layouts.

Exit checks use the body centre. Pole contacts are scored separately at physics
frequency in an isolated replay. Neither measurement goes to the controller.
"""
import math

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


def course_exit_checks(plan: list[dict], clears: list[list[float]]) -> list[dict]:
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
        origin += rotation @ advance
        yaw += angle
    return checks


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

    def score(self, runner) -> dict:
        model = runner.model
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, self._initial)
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
