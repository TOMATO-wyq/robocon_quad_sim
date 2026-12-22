#!/usr/bin/env bash
# ROBOCON 四足机器人 MuJoCo Sim2Sim 一键启动脚本
# 自动隔离系统 ROS 2 Humble 的 PYTHONPATH 干扰，固定调用独立 Conda 环境 robocon_quad_sim

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_PY="${QUAD_SIM_PYTHON:-$HOME/miniconda3/envs/robocon_quad_sim/bin/python}"

if [[ ! -x "${CONDA_PY}" ]]; then
    echo "[ERROR] 未找到独立 Conda 环境 Python: ${CONDA_PY}" >&2
    echo "请先按照 DEPLOY.md 创建环境：" >&2
    echo "  $HOME/miniconda3/bin/conda env create -f ${SCRIPT_DIR}/environment.yml" >&2
    exit 1
fi

# 关键隔离：清除 ~/.bashrc 中可能加载的 /opt/ros/humble PYTHONPATH，防止混合系统与 Conda 包
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

if [[ -z "${DISPLAY:-}" && " $* " != *" --headless "* && " $* " != *" --scene-only "* ]]; then
    echo "[INFO] 没有 DISPLAY，切换为无头仿真。" >&2
    set -- --headless "$@"
fi

# 若无图形显示环境变量或显式传入 --headless / --scene-only，默认启用 EGL GPU 离屏渲染
if [[ -z "${DISPLAY:-}" ]] || [[ " $* " == *" --headless "* ]] || [[ " $* " == *" --scene-only "* ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi

exec "${CONDA_PY}" "${SCRIPT_DIR}/scripts/run_sim2sim.py" "$@"
