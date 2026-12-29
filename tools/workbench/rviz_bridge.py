"""
可选 RViz2 联动管理器（默认关闭，不拖慢纯网页调参）。

检测本机 ROS 2 Humble 与图形 DISPLAY，提供一键拉起/关闭预配好的 tools/workbench/robocon_nav.rviz
以及可复制的完整终端启动命令。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RVIZ_CONFIG = Path(__file__).resolve().parent / "robocon_nav.rviz"
ROS2_HUMBLE_SETUP = Path("/opt/ros/humble/setup.bash")


class RvizBridge:
    def __init__(self, config_path: Path = DEFAULT_RVIZ_CONFIG) -> None:
        self.config_path = Path(config_path).resolve()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[Any] | None = None

    def _detect_rviz_bin(self) -> str | None:
        if Path("/opt/ros/humble/bin/rviz2").is_file():
            return "/opt/ros/humble/bin/rviz2"
        return shutil.which("rviz2")

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self._proc = None
            running = self._proc is not None
            pid = int(self._proc.pid) if self._proc is not None else None

        rviz_bin = self._detect_rviz_bin()
        ros_installed = rviz_bin is not None and ROS2_HUMBLE_SETUP.is_file()
        display = os.environ.get("DISPLAY", "")
        has_display = bool(display.strip())
        can_launch = bool(ros_installed and has_display and self.config_path.is_file())

        cmd_rviz = f"source /opt/ros/humble/setup.bash && rviz2 -d {self.config_path}"
        cmd_ros2_stack = (
            f"source /opt/ros/humble/setup.bash && "
            f"[ -f {REPO_ROOT}/ros2_ws/install/setup.bash ] && source {REPO_ROOT}/ros2_ws/install/setup.bash; "
            f"ros2 launch quad_nav_ros2 stage6_mission.launch.py"
        )

        return {
            "ros2_humble_detected": ros_installed,
            "rviz2_bin": rviz_bin,
            "display": display or None,
            "headless": not has_display,
            "can_launch": can_launch,
            "running": running,
            "pid": pid,
            "config_path": str(self.config_path),
            "copy_cmd_rviz": cmd_rviz,
            "copy_cmd_ros2_stack": cmd_ros2_stack,
            "note": (
                "检测到 ROS 2 Humble 与图形显示，可一键拉起预配 RViz2（默认关闭，不占用网页仿真资源）。"
                if can_launch
                else (
                    "检测到 ROS 2 Humble 但当前为无头环境 (DISPLAY 未设置)，可在有桌面终端复制下方命令手动启动。"
                    if ros_installed
                    else "未检测到 /opt/ros/humble/bin/rviz2；纯网页 2D 态势 + MJPEG 视角已可独立完成全部调参。"
                )
            ),
        }

    def launch(self) -> dict[str, Any]:
        st = self.status()
        if st["running"]:
            return {"ok": True, "already_running": True, **st}
        if not st["can_launch"]:
            return {
                "ok": False,
                "error": "当前环境不支持直接拉起 RViz2（缺少 ROS 2 Humble 或 DISPLAY），请复制终端命令启动。",
                **st,
            }
        cmd = ["bash", "-lc", f"source /opt/ros/humble/setup.bash && exec rviz2 -d '{self.config_path}'"]
        with self._lock:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        return {"ok": True, **self.status()}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return {"ok": True, **self.status()}
