"""
场地与机器人模型独立组合管理器 (SceneComposer)。

基于 MuJoCo MjSpec 组合 API 实现（参照 Nazarite-mjlab XZ2IO）：
1. 机器人模型 (xz2.xml) 与场地模型 (inputs/Robocon2027.xml / flat_ground.xml) 完全独立存放、运行时内存组合；
2. 绝不修改 inputs/Robocon2027.xml 或 third_party/Nazarite-mjlab 原文件；
3. 自动按训练契约配置 XZ2 的关节输出惯量 (armature=0.025392063)、内置隐式阻尼位置执行器
   (BuiltinPositionActuator: Kp=32.5/35.5, Kd=1.9/1.8, forcerange=±31.7 N·m) 以及物理求解器参数
   (timestep=0.005, integrator=IMPLICITFAST, cone=PYRAMIDAL, iterations=10, ls_iterations=20)；
4. 动态在机器人基座 (base_link) 上挂载独立可配置前向深度相机；
5. 内置独木桥 (narrow_bridge)、斜坡 (ramp)、楼梯 (stairs)、梅花桩 (stepping_stones)、跨栏 (hurdles)
   五类模块化扩展地形注册表接口。
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import mujoco
import numpy as np

from .vision import CameraConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
FLAT_SCENE_XML = REPO_ROOT / "assets" / "scenes" / "flat_ground.xml"
ROBOCON2027_SCENE_XML = REPO_ROOT / "inputs" / "Robocon2027.xml"
DEFAULT_XZ2_XML = (
    REPO_ROOT
    / "third_party"
    / "Nazarite-mjlab"
    / "Train"
    / "Nazarite"
    / "MJCF-Manager"
    / "Robots"
    / "XZ2"
    / "xmls"
    / "xz2.xml"
)

TerrainBuilderFn = Callable[[ET.Element, tuple[float, float, float]], None]


def _add_narrow_bridge(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """独木桥扩展地形模块（缓坡和 0.56 m 宽的桥面）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_narrow_bridge", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_bridge_up_ramp",
            "type": "box",
            "pos": "0.40 0 0.04",
            "size": "0.42 0.35 0.02",
            "euler": "0 -0.19 0",
            "rgba": "0.62 0.44 0.24 1",
            "friction": "0.8 0.1 0.1",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_bridge_deck",
            "type": "box",
            "pos": "1.80 0 0.08",
            "size": "1.00 0.28 0.04",
            "rgba": "0.70 0.50 0.26 1",
            "friction": "0.8 0.1 0.1",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_bridge_down_ramp",
            "type": "box",
            "pos": "3.20 0 0.04",
            "size": "0.42 0.35 0.02",
            "euler": "0 0.19 0",
            "rgba": "0.62 0.44 0.24 1",
            "friction": "0.8 0.1 0.1",
        },
    )


def _add_ramp(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """斜坡扩展地形模块（14° 上坡 + 顶部平台 + 14° 下坡）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_ramp", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_ramp_up",
            "type": "box",
            "pos": "0.75 0 0.10",
            "size": "0.78 0.50 0.03",
            "euler": "0 -0.24 0",
            "rgba": "0.25 0.55 0.35 1",
            "friction": "0.8 0.1 0.1",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_ramp_top",
            "type": "box",
            "pos": "2.00 0 0.11",
            "size": "0.50 0.50 0.11",
            "rgba": "0.22 0.50 0.32 1",
            "friction": "0.8 0.1 0.1",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_ramp_down",
            "type": "box",
            "pos": "3.25 0 0.10",
            "size": "0.78 0.50 0.03",
            "euler": "0 0.24 0",
            "rgba": "0.25 0.55 0.35 1",
            "friction": "0.8 0.1 0.1",
        },
    )


def _add_stairs(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """楼梯扩展地形模块（4 级 8cm 台阶 + 顶部平台，踏面深 0.35m 对齐 XZ2_HIM_STAIR_WIDTH）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_stairs", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    step_h = 0.08
    step_d = 0.35
    for i in range(4):
        h = step_h * (i + 1)
        x = 0.4 + i * step_d
        ET.SubElement(
            grp,
            "geom",
            {
                "name": f"ext_stair_step_{i}",
                "type": "box",
                "pos": f"{x:.3f} 0 {h / 2.0:.3f}",
                "size": f"{step_d / 2.0:.3f} 0.55 {h / 2.0:.3f}",
                "rgba": "0.45 0.52 0.62 1",
                "friction": "0.8 0.1 0.1",
            },
        )
    top_h = step_h * 4
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_stair_landing",
            "type": "box",
            "pos": f"{0.4 + 4 * step_d + 0.40:.3f} 0 {top_h / 2.0:.3f}",
            "size": f"0.575 0.55 {top_h / 2.0:.3f}",
            "rgba": "0.38 0.45 0.55 1",
            "friction": "0.8 0.1 0.1",
        },
    )


def _add_stepping_stones(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """梅花桩扩展地形模块（起始平台 + 2x3 交错方桩阵 + 终点平台）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_stepping_stones", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_stone_start_pad",
            "type": "box",
            "pos": "0.40 0 0.05",
            "size": "0.40 0.40 0.05",
            "rgba": "0.20 0.50 0.25 1",
        },
    )
    coords = [
        (1.00, 0.20),
        (1.30, -0.20),
        (1.60, 0.20),
        (1.90, -0.20),
        (2.20, 0.20),
        (2.50, -0.20),
    ]
    for idx, (sx, sy) in enumerate(coords):
        ET.SubElement(
            grp,
            "geom",
            {
                "name": f"ext_stone_pillar_{idx}",
                "type": "box",
                "pos": f"{sx:.3f} {sy:.3f} 0.05",
                "size": "0.10 0.10 0.05",
                "rgba": "0.24 0.58 0.30 1",
                "friction": "0.8 0.1 0.1",
            },
        )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_stone_end_pad",
            "type": "box",
            "pos": "3.10 0 0.05",
            "size": "0.40 0.40 0.05",
            "rgba": "0.20 0.50 0.25 1",
        },
    )


def _add_hurdles(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """跨栏扩展地形模块（3 道渐进高度障碍：6cm / 10cm / 14cm）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_hurdles", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    heights = [0.06, 0.10, 0.14]
    for idx, h in enumerate(heights):
        x = 0.8 + idx * 1.0
        ET.SubElement(
            grp,
            "geom",
            {
                "name": f"ext_hurdle_bar_{idx}",
                "type": "box",
                "pos": f"{x:.3f} 0 {h / 2.0:.3f}",
                "size": f"0.04 0.55 {h / 2.0:.3f}",
                "rgba": "0.85 0.35 0.18 1",
                "friction": "0.8 0.1 0.1",
            },
        )


TERRAIN_EXTENSION_REGISTRY: dict[str, TerrainBuilderFn] = {
    "narrow_bridge": _add_narrow_bridge,
    "ramp": _add_ramp,
    "stairs": _add_stairs,
    "stepping_stones": _add_stepping_stones,
    "hurdles": _add_hurdles,
}


def list_available_scenes() -> tuple[str, ...]:
    return ("flat", "robocon2027", *TERRAIN_EXTENSION_REGISTRY.keys())


def list_terrain_extensions() -> tuple[str, ...]:
    return tuple(TERRAIN_EXTENSION_REGISTRY.keys())


def register_terrain_extension(name: str, builder_fn: TerrainBuilderFn) -> None:
    TERRAIN_EXTENSION_REGISTRY[name] = builder_fn


@dataclass
class ActuatorContractCfg:
    """机器人关节电机的 MuJoCo 内置隐式位置伺服契约参数（默认严格对齐 XZ2 训练参数）。"""

    joint_names: tuple[str, ...]
    kp: np.ndarray               # shape (12,)
    kd: np.ndarray               # shape (12,)
    torque_limit: float = 31.7   # XZ2_MOTOR_TORQUE_LIMIT = 31.7 N*m
    armature: float = 0.025392063  # XZ2_ARMATURE = 0.025392063 kg*m^2


@dataclass
class ComposedSceneResult:
    mj_model: mujoco.MjModel
    scene_name: str
    robot_base_body_name: str | None
    camera_name: str | None
    actuator_mode: str  # "position_builtin" or "original" or "none"


class SceneComposer:
    """
    独立场地与机器人 MJCF 组合器（基于 mujoco.MjSpec.attach 无损合并）。
    """

    def __init__(
        self,
        flat_scene_xml: str | Path = FLAT_SCENE_XML,
        robocon2027_xml: str | Path = ROBOCON2027_SCENE_XML,
    ) -> None:
        self.flat_scene_xml = Path(flat_scene_xml).resolve()
        self.robocon2027_xml = Path(robocon2027_xml).resolve()

    def _build_scene_spec(
        self,
        scene: str | Path,
        extra_obstacles: Sequence[tuple[str, tuple[float, float, float]]] | None,
    ) -> tuple[mujoco.MjSpec, str]:
        key = str(scene)
        obstacles = list(extra_obstacles or ())
        if key in TERRAIN_EXTENSION_REGISTRY:
            obstacles.insert(0, (key, (1.0, 0.0, 0.0)))
            base_path = self.flat_scene_xml
        elif key == "flat":
            base_path = self.flat_scene_xml
        elif key == "robocon2027":
            base_path = self.robocon2027_xml
        else:
            base_path = Path(key).expanduser().resolve()
            if not base_path.is_file():
                raise FileNotFoundError(f"未知场地 {key}，可用名称 {list_available_scenes()} 或场地 XML")
            key = base_path.stem

        # 从文件解析原场地，保留相对路径资源。扩展独立按弧度解析并允许同类多实例。
        scene = mujoco.MjSpec.from_file(str(base_path))
        for index, (name, origin) in enumerate(obstacles):
            if name not in TERRAIN_EXTENSION_REGISTRY:
                raise KeyError(f"未注册的地形扩展 {name}，可用名称 {list_terrain_extensions()}")
            root = ET.Element("mujoco")
            ET.SubElement(root, "compiler", angle="radian")
            TERRAIN_EXTENSION_REGISTRY[name](ET.SubElement(root, "worldbody"), origin)
            overlay = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
            scene.attach(overlay, prefix=f"terrain{index}_", frame=scene.worldbody.add_frame())
        return scene, key

    @staticmethod
    def _find_floating_base_name_in_spec(robot_spec: mujoco.MjSpec) -> str:
        for body in robot_spec.worldbody.bodies:
            for jnt in body.joints:
                if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
                    return body.name
        raise ValueError("机器人 MJCF 顶层 body 中未找到 freejoint")

    def compose(
        self,
        scene: str | Path = "robocon2027",
        *,
        robot_xml_path: str | Path | None = None,
        actuator_contract: ActuatorContractCfg | None = None,
        camera_cfg: CameraConfig | None = None,
        extra_obstacles: Sequence[tuple[str, tuple[float, float, float]]] | None = None,
        spawn_pos: Sequence[float] | None = None,
        spawn_quat_wxyz: Sequence[float] | None = None,
        sim_timestep: float = 0.005,
        attach_scene_preview_camera_if_no_robot: bool = True,
    ) -> ComposedSceneResult:
        """
        将场地 MjSpec、机器人 MjSpec、内置位置伺服执行器与独立前向深度相机无损组合并编译为 MjModel。
        """
        scene_spec, scene_label = self._build_scene_spec(scene, extra_obstacles)

        robot_base_name: str | None = None
        attached_cam_name: str | None = None
        actuator_mode = "none"

        if robot_xml_path is not None:
            r_path = Path(robot_xml_path).expanduser().resolve()
            if not r_path.is_file():
                raise FileNotFoundError(f"机器人本体模型文件不存在: {r_path}")
            robot_spec = mujoco.MjSpec.from_file(str(r_path))
            robot_base_name = self._find_floating_base_name_in_spec(robot_spec)
            base_body = robot_spec.body(robot_base_name)

            # 若提供了训练契约参数，则按 Nazarite-mjlab XZ2IO 替换执行器为隐式阻尼 BuiltinPositionActuator
            if actuator_contract is not None:
                for act in list(robot_spec.actuators):
                    robot_spec.delete(act)
                for idx, jname in enumerate(actuator_contract.joint_names):
                    joint = robot_spec.joint(jname)
                    if joint is None:
                        raise ValueError(f"机器人模型缺少策略要求的关节: {jname}")
                    joint.armature = float(actuator_contract.armature)
                    kp_i = float(actuator_contract.kp[idx])
                    kd_i = float(actuator_contract.kd[idx])
                    act = robot_spec.add_actuator(name=f"{jname}_position", target=jname)
                    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
                    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                    act.gainprm[0] = kp_i
                    act.biasprm[1] = -kp_i
                    act.biasprm[2] = -kd_i
                    act.forcelimited = True
                    act.forcerange[:] = [-float(actuator_contract.torque_limit), float(actuator_contract.torque_limit)]
                actuator_mode = "position_builtin"
            else:
                actuator_mode = "original"

            # 在机器人浮动基座挂载独立可配置前向深度相机（零质量零碰撞，绝不影响任何物理动力学）
            if camera_cfg is not None:
                cam = base_body.add_camera()
                cam.name = camera_cfg.name
                cam.pos = list(camera_cfg.extrinsics.mount_pos_body_m)
                cam.quat = camera_cfg.extrinsics.to_mujoco_quat_wxyz().tolist()
                cam.fovy = float(camera_cfg.fovy_deg)
                attached_cam_name = camera_cfg.name

            # 保留原始机器人名字供策略绑定。仅内存编译，不序列化合并后的 MJCF。
            scene_spec.attach(robot_spec, prefix="", frame=scene_spec.worldbody.add_frame())

            # 严格对齐 Nazarite-mjlab XZ2IO 物理求解器配置
            scene_spec.option.timestep = float(sim_timestep)
            scene_spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            scene_spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
            scene_spec.option.iterations = 10
            scene_spec.option.ls_iterations = 20

        elif camera_cfg is not None and attach_scene_preview_camera_if_no_robot:
            anchor_pos = list(spawn_pos) if spawn_pos is not None else [0.0, 0.0, 0.35]
            anchor_quat = list(spawn_quat_wxyz) if spawn_quat_wxyz is not None else [1.0, 0.0, 0.0, 0.0]
            anchor = scene_spec.worldbody.add_body()
            anchor.name = "camera_rig_base"
            anchor.pos = anchor_pos
            anchor.quat = anchor_quat
            cam = anchor.add_camera()
            cam.name = camera_cfg.name
            cam.pos = list(camera_cfg.extrinsics.mount_pos_body_m)
            cam.quat = camera_cfg.extrinsics.to_mujoco_quat_wxyz().tolist()
            cam.fovy = float(camera_cfg.fovy_deg)
            attached_cam_name = camera_cfg.name
            scene_spec.option.timestep = float(sim_timestep)

        req_w = max(1280, camera_cfg.width if camera_cfg else 640)
        req_h = max(960, camera_cfg.height if camera_cfg else 480)
        scene_spec.visual.global_.offwidth = max(int(scene_spec.visual.global_.offwidth), req_w)
        scene_spec.visual.global_.offheight = max(int(scene_spec.visual.global_.offheight), req_h)

        mj_model = scene_spec.compile()

        return ComposedSceneResult(
            mj_model=mj_model,
            scene_name=scene_label,
            robot_base_body_name=robot_base_name,
            camera_name=attached_cam_name,
            actuator_mode=actuator_mode,
        )
