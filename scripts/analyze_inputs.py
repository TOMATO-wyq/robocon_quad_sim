#!/usr/bin/env python3
"""
ROBOCON 四足机器人 MuJoCo Sim2Sim — 原始输入文件、控制组 Nazarite-mjlab 仓库与主机环境自动化分析脚本。
严格只读读取 inputs/、third_party/Nazarite-mjlab 与系统信息，输出可复现 JSON 证据至 reports/project_analysis.json。
"""
from __future__ import annotations

import ast
import hashlib
import json
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnx
from onnx import numpy_helper

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUTS_DIR = REPO_ROOT / "inputs"
NAZARITE_DIR = REPO_ROOT / "third_party" / "Nazarite-mjlab"
REPORTS_DIR = REPO_ROOT / "reports"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=False)
        return (res.stdout or res.stderr).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def analyze_environment() -> dict[str, Any]:
    os_release = {}
    if Path("/etc/os-release").exists():
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                os_release[k] = v.strip('"')

    sys_py_checks = {}
    for mod in ["mujoco", "onnx", "onnxruntime", "torch", "numpy"]:
        code = f"import {mod}; print(getattr({mod}, '__version__', 'installed'))"
        res = subprocess.run(
            ["/usr/bin/python3", "-c", code],
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin"},
            check=False,
        )
        sys_py_checks[mod] = res.stdout.strip() if res.returncode == 0 else "not_installed"

    return {
        "os_pretty_name": os_release.get("PRETTY_NAME", platform.platform()),
        "kernel": platform.uname()._asdict(),
        "gpu_nvidia_smi": run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        "nvcc_version": run_cmd(["nvcc", "--version"]),
        "memory_free_h": run_cmd(["free", "-h"]),
        "ros_humble_cli_exists": Path("/opt/ros/humble/bin/ros2").is_file(),
        "ros_humble_package": run_cmd(["dpkg-query", "-W", "ros-humble-ros2cli"]),
        "ros2_opt_dirs": sorted(p.name for p in Path("/opt/ros").iterdir()) if Path("/opt/ros").exists() else [],
        "miniconda_path": "/home/tomato/miniconda3",
        "miniconda_exists": Path("/home/tomato/miniconda3/bin/conda").exists(),
        "system_python_version": run_cmd(["/usr/bin/python3", "--version"]),
        "system_python_modules": sys_py_checks,
        "active_conda_python": sys.executable,
        "active_python_version": sys.version,
    }


def analyze_mjcf(xml_path: Path) -> dict[str, Any]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    tag_counts: dict[str, int] = {}
    for elem in root.iter():
        tag_counts[elem.tag] = tag_counts.get(elem.tag, 0) + 1

    wb = root.find("worldbody")
    wb_geoms = wb.findall(".//geom") if wb is not None else []
    prefix_counts: dict[str, int] = {}
    for g in wb_geoms:
        name = g.attrib.get("name", "<unnamed_tire_col>")
        prefix = name.split("_")[0] if not name.startswith("<") else name
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    return {
        "file": str(xml_path.relative_to(REPO_ROOT)),
        "size_bytes": xml_path.stat().st_size,
        "sha256": sha256_file(xml_path),
        "model_name": root.attrib.get("model"),
        "xml_tag_counts": tag_counts,
        "worldbody_geom_prefix_counts": prefix_counts,
        "contains_robot_body": len(root.findall(".//body")) > 0,
        "contains_joints": len(root.findall(".//joint")) > 0,
        "contains_actuators": len(root.findall(".//actuator/*")) > 0,
        "contains_sensors": len(root.findall(".//sensor/*")) > 0,
        "external_mesh_files": [
            m.attrib["file"] for m in root.findall(".//mesh") if "file" in m.attrib
        ],
        "inline_mesh_names": [
            m.attrib.get("name", "") for m in root.findall(".//mesh") if "vertex" in m.attrib
        ],
        "compiled_mujoco_stats": {
            "nbody": int(mj_model.nbody),
            "ngeom": int(mj_model.ngeom),
            "njnt": int(mj_model.njnt),
            "nq": int(mj_model.nq),
            "nv": int(mj_model.nv),
            "nu": int(mj_model.nu),
            "nsensor": int(mj_model.nsensor),
            "ncam": int(mj_model.ncam),
            "nmesh": int(mj_model.nmesh),
            "opt_timestep": float(mj_model.opt.timestep),
            "opt_integrator": int(mj_model.opt.integrator),
            "opt_gravity": [float(x) for x in mj_model.opt.gravity],
        },
    }


def extract_xz2_literals(path: Path) -> dict:
    """静态提取可直接求值的常量，避免安装训练栈或执行外部代码。"""
    result = {}
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        key, value = node.targets[0].id, node.value
        if key in ("DEFAULT_Q", "ACTION_OFFSET") and isinstance(value, ast.Call):
            value = value.args[0]
        if key == "XZ2_INIT_STATE":
            result[key] = {arg.arg: ast.literal_eval(arg.value) for arg in value.keywords}
        elif key.isupper():
            try:
                result[key] = ast.literal_eval(value)
            except ValueError:
                continue
    return result


def analyze_nazarite_repo() -> dict[str, Any]:
    if not NAZARITE_DIR.exists():
        return {"present": False}

    xz2_xml = NAZARITE_DIR / "Train" / "Nazarite" / "MJCF-Manager" / "Robots" / "XZ2" / "xmls" / "xz2.xml"
    repo_arena_xml = NAZARITE_DIR / "Train" / "Nazarite" / "sim2sim" / "assets" / "Robocon2027.xml"

    m_xz2 = mujoco.MjModel.from_xml_path(str(xz2_xml))
    joints_info = []
    for j in range(m_xz2.njnt):
        jname = mujoco.mj_id2name(m_xz2, mujoco.mjtObj.mjOBJ_JOINT, j)
        joints_info.append(
            {
                "id": j,
                "name": jname,
                "type": int(m_xz2.jnt_type[j]),
                "axis": [round(float(x), 6) for x in m_xz2.jnt_axis[j]],
                "range_rad": [round(float(x), 6) for x in m_xz2.jnt_range[j]],
            }
        )
    sensors_info = [
        {
            "name": mujoco.mj_id2name(m_xz2, mujoco.mjtObj.mjOBJ_SENSOR, s),
            "type": int(m_xz2.sensor_type[s]),
            "dim": int(m_xz2.sensor_dim[s]),
        }
        for s in range(m_xz2.nsensor)
    ]

    return {
        "present": True,
        "remote_url": run_cmd(["git", "remote", "get-url", "origin"], cwd=NAZARITE_DIR),
        "commit_sha": run_cmd(["git", "rev-parse", "HEAD"], cwd=NAZARITE_DIR),
        "git_status_clean": run_cmd(["git", "status", "--porcelain"], cwd=NAZARITE_DIR) == "",
        "has_submodules": (NAZARITE_DIR / ".gitmodules").exists(),
        "tracked_lfs_pointers": run_cmd(
            ["git", "grep", "-Il", "^version https://git-lfs.github.com/spec/v1$"], NAZARITE_DIR
        ).splitlines(),
        "tracked_weights": run_cmd(
            ["git", "ls-files", "*.onnx", "*.pt", "*.pth"], NAZARITE_DIR
        ).splitlines(),
        "gitlinks": [line for line in run_cmd(
            ["git", "ls-files", "--stage"], NAZARITE_DIR
        ).splitlines() if line.startswith("160000 ")],
        "robocon2027_xml_sha256_matches_inputs": (
            sha256_file(repo_arena_xml) == sha256_file(INPUTS_DIR / "Robocon2027.xml")
        ),
        "xz2_mjcf": {
            "path": str(xz2_xml.relative_to(REPO_ROOT)),
            "sha256": sha256_file(xz2_xml),
            "total_mass_kg": round(float(np.sum(m_xz2.body_mass)), 5),
            "nbody": int(m_xz2.nbody),
            "njnt": int(m_xz2.njnt),
            "nq": int(m_xz2.nq),
            "nv": int(m_xz2.nv),
            "nu": int(m_xz2.nu),
            "ncam": int(m_xz2.ncam),
            "nsensor": int(m_xz2.nsensor),
            "mesh_count": len(list((xz2_xml.parent / "meshes").glob("*.stl"))),
            "joints": joints_info,
            "sensors": sensors_info,
        },
        "source_literals": {
            path: extract_xz2_literals(NAZARITE_DIR / "Train/Nazarite" / path)
            for path in (
                "Nazarite-src/nazarite/HIM/xz2/env_cfg.py",
                "Nazarite-src/nazarite/config/robot_config/xz2_cfg.py",
                "sim2sim/xz2/him/main.py",
                "sim2sim/shared/him/config.py",
            )
        },
    }


def analyze_onnx(onnx_path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    meta = {p.key: p.value for p in model.metadata_props}
    inputs = []
    for inp in model.graph.input:
        dims = [d.dim_param if d.dim_param else int(d.dim_value) for d in inp.type.tensor_type.shape.dim]
        inputs.append({"name": inp.name, "elem_type": int(inp.type.tensor_type.elem_type), "shape": dims})
    outputs = []
    for out in model.graph.output:
        dims = [d.dim_param if d.dim_param else int(d.dim_value) for d in out.type.tensor_type.shape.dim]
        outputs.append({"name": out.name, "elem_type": int(out.type.tensor_type.elem_type), "shape": dims})

    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    init_summary = {
        k: {
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "min": float(v.min()),
            "max": float(v.max()),
            "l2_norm": float(np.linalg.norm(v)),
        }
        for k, v in inits.items()
    }

    mean = inits["obs_normalizer._mean"].reshape(6, 47)
    std = inits["onnx::Div_95"].reshape(6, 47)
    term_slices = {
        "base_ang_vel": (0, 3),
        "projected_gravity": (3, 6),
        "command": (6, 9),
        "phase": (9, 11),
        "joint_pos": (11, 23),
        "joint_vel": (23, 35),
        "actions": (35, 47),
    }
    frame0_stats = {
        name: {
            "slice": [s, e],
            "dim": e - s,
            "mean_frame0": [round(float(x), 6) for x in mean[0, s:e]],
            "divisor_frame0": [round(float(x), 6) for x in std[0, s:e]],
        }
        for name, (s, e) in term_slices.items()
    }

    info = {
        "file": str(onnx_path.relative_to(REPO_ROOT)),
        "size_bytes": onnx_path.stat().st_size,
        "sha256": sha256_file(onnx_path),
        "ir_version": int(model.ir_version),
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "opset_imports": [{"domain": o.domain, "version": int(o.version)} for o in model.opset_import],
        "inputs": inputs,
        "outputs": outputs,
        "num_nodes": len(model.graph.node),
        "node_op_types": [n.op_type for n in model.graph.node],
        "metadata_props": meta,
        "initializers": init_summary,
        "normalizer_frame0_stats": frame0_stats,
    }
    return info, inits


def compare_onnx_pair(p1: Path, i1: dict[str, np.ndarray], p2: Path, i2: dict[str, np.ndarray]) -> dict[str, Any]:
    b1 = p1.read_bytes()
    b2 = p2.read_bytes()
    diff_indices = [idx for idx in range(min(len(b1), len(b2))) if b1[idx] != b2[idx]]

    tensor_diffs = {}
    for k in i1:
        a, b = i1[k], i2[k]
        abs_diff = np.abs(a - b)
        cos_sim = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        tensor_diffs[k] = {
            "exact_equal": bool(np.array_equal(a, b)),
            "max_abs_diff": float(abs_diff.max()),
            "mean_abs_diff": float(abs_diff.mean()),
            "cosine_similarity": round(cos_sim, 6),
        }

    import onnxruntime as ort

    s1 = ort.InferenceSession(str(p1), providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(p2), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    sample_obs = rng.standard_normal((32, 282), dtype=np.float32) * 0.2
    out1 = s1.run(None, {"obs_history": sample_obs})[0]
    out2 = s2.run(None, {"obs_history": sample_obs})[0]
    act_diff = np.abs(out1 - out2)

    return {
        "same_nodes": onnx.load(str(p1)).graph.node == onnx.load(str(p2)).graph.node,
        "same_metadata": s1.get_modelmeta().custom_metadata_map == s2.get_modelmeta().custom_metadata_map,
        "same_byte_length": len(b1) == len(b2),
        "byte_length": len(b1),
        "first_diff_byte_0based": diff_indices[0] if diff_indices else None,
        "first_diff_byte_1based": (diff_indices[0] + 1) if diff_indices else None,
        "total_diff_bytes": len(diff_indices),
        "tensor_comparison": tensor_diffs,
        "random_batch32_output_diff": {
            "max_abs_action_diff": float(act_diff.max()),
            "mean_abs_action_diff": float(act_diff.mean()),
        },
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    policy_info, policy_inits = analyze_onnx(INPUTS_DIR / "policy.onnx")
    xz2_info, xz2_inits = analyze_onnx(INPUTS_DIR / "xz2_him.onnx")

    report = {
        "environment": analyze_environment(),
        "nazarite_mjlab_repo": analyze_nazarite_repo(),
        "robocon2027_mjcf": analyze_mjcf(INPUTS_DIR / "Robocon2027.xml"),
        "policy_onnx": policy_info,
        "xz2_him_onnx": xz2_info,
        "onnx_comparison": compare_onnx_pair(
            INPUTS_DIR / "policy.onnx",
            policy_inits,
            INPUTS_DIR / "xz2_him.onnx",
            xz2_inits,
        ),
    }

    out_path = REPORTS_DIR / "project_analysis.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Analysis report saved to {out_path}")


if __name__ == "__main__":
    main()
