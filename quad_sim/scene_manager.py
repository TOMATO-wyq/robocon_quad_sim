"""
场地与机器人模型独立组合管理器 (SceneComposer)。

设计准则（严格对应需求 7）：
1. 机器人模型与场地模型完全独立存放、运行时无损动态组合；
2. 原样兼容加载只读文件 inputs/Robocon2027.xml（不修改 inputs/ 下任何一字节）；
3. 内置标准平地测试场景 (flat)；
4. 提供独立地形扩展注册表接口，预留并内置独木桥 (narrow_bridge)、斜坡 (ramp)、
   楼梯 (stairs)、梅花桩 (stepping_stones)、跨栏 (hurdles) 五类专项测试地形扩展位，
   同时支持通过外部 MJCF 片段文件直接挂载新地形。
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import mujoco

from .vision import CameraConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
FLAT_SCENE_XML = REPO_ROOT / "assets" / "scenes" / "flat_ground.xml"
ROBOCON2027_SCENE_XML = REPO_ROOT / "inputs" / "Robocon2027.xml"


TerrainBuilderFn = Callable[[ET.Element, tuple[float, float, float]], None]


def _add_narrow_bridge(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """独木桥扩展地形模块（上桥缓坡 + 窄桥面 + 下桥缓坡）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_narrow_bridge", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_bridge_up_ramp",
            "type": "box",
            "pos": "0.40 0 0.05",
            "size": "0.42 0.22 0.02",
            "euler": "0 -0.24 0",
            "rgba": "0.62 0.44 0.24 1",
            "friction": "0.9 0.05 0.01",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_bridge_deck",
            "type": "box",
            "pos": "1.80 0 0.10",
            "size": "1.00 0.18 0.05",
            "rgba": "0.70 0.50 0.26 1",
            "friction": "0.9 0.05 0.01",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_bridge_down_ramp",
            "type": "box",
            "pos": "3.20 0 0.05",
            "size": "0.42 0.22 0.02",
            "euler": "0 0.24 0",
            "rgba": "0.62 0.44 0.24 1",
            "friction": "0.9 0.05 0.01",
        },
    )


def _add_ramp(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """斜坡扩展地形模块（15° 上坡 + 顶部平台 + 15° 下坡）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_ramp", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_ramp_up",
            "type": "box",
            "pos": "0.75 0 0.13",
            "size": "0.78 0.50 0.03",
            "euler": "0 -0.2618 0",
            "rgba": "0.25 0.55 0.35 1",
            "friction": "0.9 0.05 0.01",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_ramp_top",
            "type": "box",
            "pos": "2.00 0 0.135",
            "size": "0.50 0.50 0.135",
            "rgba": "0.22 0.50 0.32 1",
            "friction": "0.9 0.05 0.01",
        },
    )
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_ramp_down",
            "type": "box",
            "pos": "3.25 0 0.13",
            "size": "0.78 0.50 0.03",
            "euler": "0 0.2618 0",
            "rgba": "0.25 0.55 0.35 1",
            "friction": "0.9 0.05 0.01",
        },
    )


def _add_stairs(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """楼梯扩展地形模块（4 级 8cm 台阶 + 顶部平台）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_stairs", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    step_h = 0.08
    step_d = 0.28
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
                "size": f"{step_d / 2.0:.3f} 0.50 {h / 2.0:.3f}",
                "rgba": "0.45 0.52 0.62 1",
                "friction": "0.9 0.05 0.01",
            },
        )
    top_h = step_h * 4
    ET.SubElement(
        grp,
        "geom",
        {
            "name": "ext_stair_landing",
            "type": "box",
            "pos": f"{0.4 + 4 * step_d + 0.35:.3f} 0 {top_h / 2.0:.3f}",
            "size": f"0.49 0.50 {top_h / 2.0:.3f}",
            "rgba": "0.38 0.45 0.55 1",
            "friction": "0.9 0.05 0.01",
        },
    )


def _add_stepping_stones(worldbody: ET.Element, origin: tuple[float, float, float]) -> None:
    """梅花桩扩展地形模块（起始平台 + 2x3 交错方桩阵 + 终点平台，对齐比赛规格）。"""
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
                "friction": "0.9 0.05 0.01",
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
    """跨栏扩展地形模块（3 道渐进高度横杆障碍：6cm / 9cm / 12cm）。"""
    ox, oy, oz = origin
    grp = ET.SubElement(worldbody, "body", {"name": "ext_hurdles", "pos": f"{ox:.3f} {oy:.3f} {oz:.3f}"})
    heights = [0.06, 0.09, 0.12]
    for idx, h in enumerate(heights):
        x = 0.8 + idx * 0.9
        ET.SubElement(
            grp,
            "geom",
            {
                "name": f"ext_hurdle_bar_{idx}",
                "type": "box",
                "pos": f"{x:.3f} 0 {h / 2.0:.3f}",
                "size": f"0.03 0.55 {h / 2.0:.3f}",
                "rgba": "0.85 0.35 0.18 1",
                "friction": "0.8 0.05 0.01",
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
    """供外部地形模块注册新障碍生成函数（无需修改核心代码）。"""
    TERRAIN_EXTENSION_REGISTRY[name] = builder_fn


@dataclass
class ComposedSceneResult:
    mj_model: mujoco.MjModel
    xml_string: str
    scene_name: str
    robot_base_body_name: str | None
    camera_name: str | None


class SceneComposer:
    """
    独立场地与机器人 MJCF 组合器。
    绝不修改 inputs/Robocon2027.xml 或原始机器人文件；所有合并均在内存 XML 树上完成。
    """

    def __init__(
        self,
        flat_scene_xml: str | Path = FLAT_SCENE_XML,
        robocon2027_xml: str | Path = ROBOCON2027_SCENE_XML,
    ) -> None:
        self.flat_scene_xml = Path(flat_scene_xml).resolve()
        self.robocon2027_xml = Path(robocon2027_xml).resolve()

    def _load_base_scene_tree(self, scene_name_or_path: str | Path) -> tuple[ET.Element, Path, str]:
        key = str(scene_name_or_path)
        if key == "flat":
            src = self.flat_scene_xml
            tree = ET.parse(src)
            return tree.getroot(), src.parent, "flat"
        if key == "robocon2027":
            src = self.robocon2027_xml
            tree = ET.parse(src)
            return tree.getroot(), src.parent, "robocon2027"
        if key in TERRAIN_EXTENSION_REGISTRY:
            # 单项扩展地形：以平地为基底，在机器人正前方 (x=+1.0m) 自动挂载该专项障碍
            src = self.flat_scene_xml
            root = ET.parse(src).getroot()
            wb = root.find("worldbody")
            assert wb is not None
            TERRAIN_EXTENSION_REGISTRY[key](wb, (1.0, 0.0, 0.0))
            return root, src.parent, key

        custom_path = Path(key).resolve()
        if not custom_path.exists():
            raise FileNotFoundError(
                f"未知场地 '{key}'（内置可选: {list_available_scenes()}，或传入有效场地 .xml 路径）"
            )
        return ET.parse(custom_path).getroot(), custom_path.parent, custom_path.stem

    @staticmethod
    def _resolve_asset_paths(root: ET.Element, base_dir: Path) -> None:
        compiler = root.find("compiler")
        meshdir = base_dir
        texdir = base_dir
        if compiler is not None:
            if "meshdir" in compiler.attrib:
                meshdir = (base_dir / compiler.attrib.pop("meshdir")).resolve()
            if "texturedir" in compiler.attrib:
                texdir = (base_dir / compiler.attrib.pop("texturedir")).resolve()

        asset = root.find("asset")
        if asset is None:
            return
        for elem in asset:
            if "file" in elem.attrib:
                raw_file = Path(elem.attrib["file"])
                if not raw_file.is_absolute():
                    parent = texdir if elem.tag == "texture" else meshdir
                    elem.attrib["file"] = str((parent / raw_file).resolve())

    @staticmethod
    def _find_floating_base_body(robot_root: ET.Element) -> ET.Element:
        wb = robot_root.find("worldbody")
        if wb is None:
            raise ValueError("机器人 MJCF 缺少 <worldbody>")
        for body in wb.findall("body"):
            for j in body.findall("joint"):
                if j.attrib.get("type") == "free":
                    return body
            if body.find("freejoint") is not None:
                return body
        raise ValueError("机器人 MJCF 的顶层 <body> 中未找到浮动基座关节 (<joint type='free'/> 或 <freejoint/>)")

    @staticmethod
    def _ensure_section(root: ET.Element, tag: str, before_worldbody: bool = False) -> ET.Element:
        sec = root.find(tag)
        if sec is not None:
            return sec
        sec = ET.Element(tag)
        if before_worldbody:
            wb_idx = list(root).index(root.find("worldbody")) if root.find("worldbody") is not None else len(root)
            root.insert(wb_idx, sec)
        else:
            root.append(sec)
        return sec

    def compose(
        self,
        scene: str | Path = "flat",
        *,
        robot_xml_path: str | Path | None = None,
        camera_cfg: CameraConfig | None = None,
        extra_obstacles: Sequence[tuple[str, tuple[float, float, float]]] | None = None,
        spawn_pos: Sequence[float] | None = None,
        spawn_quat_wxyz: Sequence[float] | None = None,
        sim_timestep: float | None = None,
        attach_scene_preview_camera_if_no_robot: bool = True,
    ) -> ComposedSceneResult:
        """
        动态组合场地、可选扩展障碍、可选机器人本体与前向深度相机，并编译为 MuJoCo MjModel。
        """
        scene_root, scene_dir, scene_label = self._load_base_scene_tree(scene)
        self._resolve_asset_paths(scene_root, scene_dir)

        scene_wb = scene_root.find("worldbody")
        if scene_wb is None:
            raise ValueError(f"场地 XML '{scene}' 缺少 <worldbody>")

        # 叠加用户额外指定的模块化扩展地形
        if extra_obstacles:
            for obs_name, obs_origin in extra_obstacles:
                if obs_name not in TERRAIN_EXTENSION_REGISTRY:
                    raise KeyError(f"未注册的地形扩展 '{obs_name}'，已注册: {list_terrain_extensions()}")
                TERRAIN_EXTENSION_REGISTRY[obs_name](scene_wb, obs_origin)

        # 统一设置物理仿真步长（若外部显式指定）
        if sim_timestep is not None:
            opt = self._ensure_section(scene_root, "option", before_worldbody=True)
            opt.attrib["timestep"] = f"{float(sim_timestep):.6f}"

        robot_base_name: str | None = None
        attached_cam_name: str | None = None

        if robot_xml_path is not None:
            r_path = Path(robot_xml_path).resolve()
            if not r_path.exists():
                raise FileNotFoundError(
                    f"机器人本体模型文件不存在: {r_path}\n"
                    "提示：控制组尚未提供 xz2 机器人 URDF/MJCF 文件时，请先向控制组索取 xz2.xml / xz2.urdf 及 meshes/，"
                    "绝不允许伪造机器人动力学参数。"
                )
            r_root = ET.parse(r_path).getroot()
            self._resolve_asset_paths(r_root, r_path.parent)

            # 1. 合并机器人 <default> 命名子类（若顶层无 class 属性则包裹为 robot_default 避免覆盖场地 default）
            r_default = r_root.find("default")
            if r_default is not None:
                s_default = self._ensure_section(scene_root, "default", before_worldbody=True)
                for child in list(r_default):
                    if child.tag == "default" and "class" in child.attrib:
                        s_default.append(copy.deepcopy(child))

            # 2. 合并机器人 <asset>（跳过同名纹理/材质冲突）
            r_asset = r_root.find("asset")
            if r_asset is not None:
                s_asset = self._ensure_section(scene_root, "asset", before_worldbody=True)
                existing_names = {(e.tag, e.attrib.get("name")) for e in s_asset if "name" in e.attrib}
                for elem in list(r_asset):
                    key = (elem.tag, elem.attrib.get("name"))
                    if elem.attrib.get("name") and key in existing_names:
                        continue
                    s_asset.append(copy.deepcopy(elem))

            # 3. 提取并挂载机器人浮动基座 body
            base_body = copy.deepcopy(self._find_floating_base_body(r_root))
            robot_base_name = base_body.attrib.get("name", "robot_base")
            base_body.attrib["name"] = robot_base_name
            if spawn_pos is not None:
                base_body.attrib["pos"] = f"{spawn_pos[0]:.5f} {spawn_pos[1]:.5f} {spawn_pos[2]:.5f}"
            if spawn_quat_wxyz is not None:
                base_body.attrib["quat"] = (
                    f"{spawn_quat_wxyz[0]:.6f} {spawn_quat_wxyz[1]:.6f} "
                    f"{spawn_quat_wxyz[2]:.6f} {spawn_quat_wxyz[3]:.6f}"
                )

            # 确保基座包含 imu site
            has_imu_site = any(s.attrib.get("name") == "imu" for s in base_body.findall("site"))
            if not has_imu_site:
                ET.SubElement(base_body, "site", {"name": "imu", "pos": "0 0 0", "size": "0.01"})

            # 挂载独立可配置前向深度相机至机身基座（若同名相机不存在）
            if camera_cfg is not None:
                existing_cam = [c for c in base_body.findall("camera") if c.attrib.get("name") == camera_cfg.name]
                for c in existing_cam:
                    base_body.remove(c)
                pos_s, xy_s = camera_cfg.extrinsics.to_mujoco_pos_xyaxes()
                ET.SubElement(
                    base_body,
                    "camera",
                    {
                        "name": camera_cfg.name,
                        "pos": pos_s,
                        "xyaxes": xy_s,
                        "fovy": f"{camera_cfg.fovy_deg:.4f}",
                    },
                )
                attached_cam_name = camera_cfg.name

            scene_wb.append(base_body)

            # 4. 合并 <actuator>, <sensor>, <contact>, <tendon>, <equality>
            for sec_tag in ("contact", "tendon", "equality", "actuator", "sensor"):
                r_sec = r_root.find(sec_tag)
                if r_sec is not None and len(r_sec) > 0:
                    s_sec = self._ensure_section(scene_root, sec_tag, before_worldbody=False)
                    for child in list(r_sec):
                        s_sec.append(copy.deepcopy(child))
        elif camera_cfg is not None and attach_scene_preview_camera_if_no_robot:
            # 纯场地+视觉模块独立测试模式：创建虚拟参考机身挂载点以测试前向深度相机与场地几何
            anchor_pos = spawn_pos if spawn_pos is not None else (0.0, 0.0, 0.35)
            anchor_quat = spawn_quat_wxyz if spawn_quat_wxyz is not None else (1.0, 0.0, 0.0, 0.0)
            anchor = ET.SubElement(
                scene_wb,
                "body",
                {
                    "name": "camera_rig_base",
                    "pos": f"{anchor_pos[0]:.5f} {anchor_pos[1]:.5f} {anchor_pos[2]:.5f}",
                    "quat": f"{anchor_quat[0]:.6f} {anchor_quat[1]:.6f} {anchor_quat[2]:.6f} {anchor_quat[3]:.6f}",
                },
            )
            pos_s, xy_s = camera_cfg.extrinsics.to_mujoco_pos_xyaxes()
            ET.SubElement(
                anchor,
                "camera",
                {
                    "name": camera_cfg.name,
                    "pos": pos_s,
                    "xyaxes": xy_s,
                    "fovy": f"{camera_cfg.fovy_deg:.4f}",
                },
            )
            attached_cam_name = camera_cfg.name

        # 确保离屏渲染缓冲区足以支持任意高分辨率深度相机配置
        visual_sec = self._ensure_section(scene_root, "visual", before_worldbody=True)
        global_el = visual_sec.find("global")
        if global_el is None:
            global_el = ET.SubElement(visual_sec, "global")
        req_w = max(1280, camera_cfg.width if camera_cfg else 640)
        req_h = max(960, camera_cfg.height if camera_cfg else 480)
        global_el.attrib["offwidth"] = str(max(int(global_el.attrib.get("offwidth", "640")), req_w))
        global_el.attrib["offheight"] = str(max(int(global_el.attrib.get("offheight", "480")), req_h))

        xml_str = ET.tostring(scene_root, encoding="unicode")
        mj_model = mujoco.MjModel.from_xml_string(xml_str)
        return ComposedSceneResult(
            mj_model=mj_model,
            xml_string=xml_str,
            scene_name=scene_label,
            robot_base_body_name=robot_base_name,
            camera_name=attached_cam_name,
        )
