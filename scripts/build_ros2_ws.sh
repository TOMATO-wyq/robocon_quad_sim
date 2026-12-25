#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="${REPO_ROOT}/ros2_ws"

# Ensure system Python and ROS 2 Humble environment are used cleanly without conda interference
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
set +u
source /opt/ros/humble/setup.bash
set -u

cd "${WS_DIR}"
colcon build --packages-select quad_nav_ros2 --cmake-args -DCMAKE_BUILD_TYPE=Release
echo "[OK] Built quad_nav_ros2 in ${WS_DIR}"
