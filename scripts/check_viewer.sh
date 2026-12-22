#!/usr/bin/env bash
# 仅在独立的 Xvfb 虚拟显示器内验证 Viewer 与 RGB-D 窗口。
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=glfw PYTHONUNBUFFERED=1
exec xvfb-run -a bash -euo pipefail -c '
    ./run_sim.sh --duration 5 --show-depth &
    sim_pid=$!
    viewer=$(timeout 12 xdotool search --sync --onlyvisible --name "MuJoCo" | head -1)
    timeout 8 xdotool search --sync --onlyvisible --name "QuadSim Front RGB-D"
    xdotool windowfocus --sync "$viewer"
    for key in w s a d q e w space r; do
        xdotool key "$key"
        sleep 0.18
    done
    wait "$sim_pid"
'
