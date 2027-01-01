#!/usr/bin/env python3
"""
ROBOCON 四足仿真本地 Web 调参工作台 MVP 一键启动脚本。

用法：
  python scripts/run_workbench.py
  python scripts/run_workbench.py --host 127.0.0.1 --port 8765 --preset bridge_e2w
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

# Set single-threaded BLAS/OMP/ORT and headless EGL before importing MuJoCo/ONNX
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ORT_INTRA_OP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.workbench.arena_map import TP_PRESET_MAP
from tools.workbench.server import WorkbenchServer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ROBOCON 四足仿真本地 Web 调参工作台 MVP")
    p.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    p.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    p.add_argument(
        "--preset",
        default="start_zone_1",
        choices=sorted(TP_PRESET_MAP.keys()),
        help="启动时的初始 TP 点位（默认 start_zone_1）",
    )
    p.add_argument("--paused", action="store_true", help="启动时先暂停仿真，等待手动点击播放")
    p.add_argument("--policy", type=str, default=None, help="可选覆盖 ONNX 策略文件路径（自动识别 HIMLoco V1 / SuperMimic-MoE v1）")
    p.add_argument("--max-vx", type=float, default=None, help="手动遥控前向速度上限 (m/s)")
    p.add_argument("--max-vy", type=float, default=None, help="手动遥控横移速度上限 (m/s)")
    p.add_argument("--max-yaw", type=float, default=None, help="手动遥控偏航角速度上限 (rad/s)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    policy_path = Path(args.policy).expanduser().resolve() if args.policy else None

    print("=" * 72, flush=True)
    print("[ROBOCON Workbench MVP] 正在初始化 MuJoCo 仿真、C++17 导航核心与多视角渲染...", flush=True)
    srv = WorkbenchServer(
        host=args.host,
        port=args.port,
        initial_preset=args.preset,
        start_paused=args.paused,
        policy_onnx=policy_path,
        max_vx=args.max_vx,
        max_vy=args.max_vy,
        max_yaw=args.max_yaw,
    )

    def _handle_signal(signum: int, _frame: object) -> None:
        print(f"\n[ROBOCON Workbench MVP] 收到信号 {signum}，正在安全停止仿真与服务...", flush=True)
        srv.httpd.shutdown()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    pinfo = srv.engine.get_policy_info()
    tlim = pinfo.get("teleop_limits", {})
    print(f"[ROBOCON Workbench MVP] 启动成功！请在浏览器打开: {srv.url}", flush=True)
    print(
        f"[ROBOCON Workbench MVP] 策略: {pinfo.get('name')} ({pinfo.get('display_type')}) | "
        f"solver={pinfo.get('solver')} ccd={pinfo.get('ccd_iterations')} | "
        f"遥控上限=({tlim.get('max_vx')}, {tlim.get('max_vy')}, {tlim.get('max_wz')})",
        flush=True,
    )
    print(f"[ROBOCON Workbench MVP] 初始点位: {args.preset} | 视频目录: {srv.engine.video_dir}", flush=True)
    print("[ROBOCON Workbench MVP] 按 Ctrl+C 安全退出（不残留后台端口进程）", flush=True)
    print("=" * 72, flush=True)

    try:
        srv.serve_forever()
    finally:
        srv.close()
        print("[ROBOCON Workbench MVP] 已安全退出。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
