#!/usr/bin/env python3
"""
阶段 2：独立 Conda 环境完整性与硬件加速验证脚本。
验证内容：
1. Python 运行路径隔离（确保位于 robocon_quad_sim Conda 环境，无 ROS2 PYTHONPATH 污染）
2. NVIDIA GPU 与 PyTorch CUDA (RTX 5060 Laptop Blackwell sm_120 实际张量核函数执行)
3. MuJoCo 物理步进与无头离屏渲染 (EGL / OSMesa RGB + 米制深度渲染几何精度核验)
4. ONNX & ONNXRuntime 加载 inputs/policy.onnx 与 inputs/xz2_him.onnx 实际前向推理延迟测试
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"


def verify_python_isolation() -> dict:
    ros_leaked = [p for p in sys.path if "/opt/ros" in p]
    return {
        "executable": sys.executable,
        "version": sys.version,
        "in_dedicated_conda_env": "envs/robocon_quad_sim" in sys.executable,
        "ros_pythonpath_leaked": ros_leaked,
        "isolated_ok": ("envs/robocon_quad_sim" in sys.executable) and (len(ros_leaked) == 0),
    }


def verify_pytorch_blackwell() -> dict:
    import torch

    cuda_ok = torch.cuda.is_available()
    info = {
        "torch_version": torch.__version__,
        "cuda_version_compiled": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": cuda_ok,
    }
    if not cuda_ok:
        raise RuntimeError("PyTorch CUDA 不可用！")

    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    arch_list = torch.cuda.get_arch_list()
    props = torch.cuda.get_device_properties(0)

    # 实际在 RTX 5060 (sm_120) 上运行矩阵乘与 ELU 激活函数，验证无 PTX/sm_120 报错
    a = torch.randn(512, 512, device="cuda", dtype=torch.float32)
    b = torch.randn(512, 512, device="cuda", dtype=torch.float32)
    c = torch.nn.functional.elu(a @ b)
    torch.cuda.synchronize()

    info.update(
        {
            "device_name": dev_name,
            "compute_capability": list(cap),
            "total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
            "compiled_arch_list": arch_list,
            "sm_120_supported": "sm_120" in arch_list or "compute_120" in arch_list,
            "gpu_kernel_test_passed": bool(torch.isfinite(c).all().item()),
        }
    )
    return info


def verify_mujoco_and_depth() -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import numpy as np

    # 构造带精确距离平面 (x = 1.500 m) 的校准场景，检验 RGB 与米制深度渲染
    test_xml = """
    <mujoco model="depth_verify">
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <camera name="front_cam" pos="0 0 0.5" xyaxes="0 -1 0 0 0 1" fovy="58"/>
        <geom name="target_wall" type="box" pos="1.55 0 0.5" size="0.05 1.0 1.0" rgba="0.2 0.6 0.9 1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(test_xml)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=64, width=120)
    renderer.update_scene(data, camera="front_cam")
    rgb = renderer.render()

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="front_cam")
    depth = renderer.render()
    renderer.disable_depth_rendering()
    renderer.close()

    # 墙体前表面位于 x = 1.55 - 0.05 = 1.500 m，光轴中心像素深度应精确等于 1.500 m
    center_depth = float(depth[32, 60])
    depth_err = abs(center_depth - 1.500)
    if depth_err > 1e-3:
        raise RuntimeError(f"MuJoCo 米制深度中心值异常: 期望 1.500m, 实测 {center_depth:.6f}m")

    # 同时验证加载原始场地 inputs/Robocon2027.xml
    arena_path = REPO_ROOT / "inputs" / "Robocon2027.xml"
    arena_model = mujoco.MjModel.from_xml_path(str(arena_path))
    arena_data = mujoco.MjData(arena_model)
    mujoco.mj_forward(arena_model, arena_data)

    return {
        "mujoco_version": mujoco.__version__,
        "gl_backend": os.environ.get("MUJOCO_GL"),
        "rgb_shape": list(rgb.shape),
        "rgb_dtype": str(rgb.dtype),
        "depth_shape": list(depth.shape),
        "depth_dtype": str(depth.dtype),
        "calibration_wall_expected_m": 1.500,
        "calibration_wall_measured_m": round(center_depth, 6),
        "calibration_abs_error_m": round(depth_err, 7),
        "robocon2027_xml_load_ok": True,
        "robocon2027_ngeom": int(arena_model.ngeom),
    }


def verify_onnxruntime() -> dict:
    import numpy as np
    import onnx
    import onnxruntime as ort

    results = {
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "models": {},
    }
    for fname in ["policy.onnx", "xz2_him.onnx"]:
        fpath = REPO_ROOT / "inputs" / fname
        sess = ort.InferenceSession(str(fpath), providers=["CPUExecutionProvider"])
        dummy = np.zeros((1, 282), dtype=np.float32)
        # 预热 + 1000 次单步推理计时（评估 50Hz=20ms 控制周期预算余量）
        for _ in range(20):
            sess.run(None, {"obs_history": dummy})
        t0 = time.perf_counter()
        iters = 1000
        out = None
        for _ in range(iters):
            out = sess.run(None, {"obs_history": dummy})[0]
        avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
        results["models"][fname] = {
            "input_shape": sess.get_inputs()[0].shape,
            "output_shape": list(out.shape),
            "finite_output": bool(np.isfinite(out).all()),
            "zero_obs_action_sample": [round(float(x), 4) for x in out[0, :6]],
            "avg_inference_latency_ms": round(avg_ms, 4),
        }
    return results


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "python_isolation": verify_python_isolation(),
        "pytorch_gpu": verify_pytorch_blackwell(),
        "mujoco_egl": verify_mujoco_and_depth(),
        "onnxruntime": verify_onnxruntime(),
    }
    if not (summary["python_isolation"]["isolated_ok"]
            and summary["pytorch_gpu"]["gpu_kernel_test_passed"]
            and summary["pytorch_gpu"]["sm_120_supported"]
            and all(m["finite_output"] for m in summary["onnxruntime"]["models"].values())):
        raise RuntimeError(f"环境验证失败: {summary}")
    out_file = REPORTS_DIR / "env_verification.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[OK] 环境验证全部通过，结果已保存至: {out_file}")


if __name__ == "__main__":
    main()
