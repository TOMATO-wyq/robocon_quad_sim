"""
运动控制接口模块（Python API + 键盘交互适配）。

需求规范：
- Python API: set_command(vx, vy, wz)，单位 (m/s, m/s, rad/s)，机体系 (+X 前、+Y 左、+Z 逆时针旋转)
- 键盘映射:
  - W / S : 前进 (+vx) / 后退 (-vx)
  - A / D : 左横移 (+vy) / 右横移 (-vy)
  - Q / E : 左旋转 (+wz) / 右旋转 (-wz)
  - Space : 立即停止 (vx=0, vy=0, wz=0)
  - R     : 触发环境与策略历史缓存重置
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class VelocityCommand:
    vx: float = 0.0  # m/s, +X forward
    vy: float = 0.0  # m/s, +Y left
    wz: float = 0.0  # rad/s, +Z CCW yaw

    def as_array(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.wz], dtype=np.float32)


class MotionController:
    """
    线程安全的运动控制指令管理器，对外暴露标准 set_command(vx, vy, wz) 接口。
    """

    def __init__(
        self,
        vx_range: tuple[float, float] = (-0.8, 1.2),
        vy_range: tuple[float, float] = (-0.6, 0.6),
        wz_range: tuple[float, float] = (-1.2, 1.2),
        deadband: float = 0.02,
    ) -> None:
        if vx_range[0] > vx_range[1] or vy_range[0] > vy_range[1] or wz_range[0] > wz_range[1]:
            raise ValueError("速度范围下界不能大于上界")
        self.vx_range = (float(vx_range[0]), float(vx_range[1]))
        self.vy_range = (float(vy_range[0]), float(vy_range[1]))
        self.wz_range = (float(wz_range[0]), float(wz_range[1]))
        self.deadband = float(max(0.0, deadband))

        self._lock = threading.Lock()
        self._cmd = VelocityCommand(0.0, 0.0, 0.0)
        self._was_clamped = False
        self._reset_requested = False

    def _sanitize_axis(self, val: float, bounds: tuple[float, float], name: str) -> tuple[float, bool]:
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"速度指令 {name} 必须为有限实数，收到: {val}")
        if abs(fval) < self.deadband:
            return 0.0, False
        clamped = min(max(fval, bounds[0]), bounds[1])
        return clamped, (abs(clamped - fval) > 1e-9)

    def set_command(self, vx: float, vy: float, wz: float) -> VelocityCommand:
        """
        设置机体系期望速度指令：
        - vx: 前后线速度 (m/s)，前正后负
        - vy: 左右横移线速度 (m/s)，左正右负
        - wz: 偏航角速度 (rad/s)，逆时针(左转)为正，顺时针(右转)为负
        返回经过死区过滤与安全范围限幅后的实际生效指令。
        """
        vx_c, c1 = self._sanitize_axis(vx, self.vx_range, "vx")
        vy_c, c2 = self._sanitize_axis(vy, self.vy_range, "vy")
        wz_c, c3 = self._sanitize_axis(wz, self.wz_range, "wz")
        with self._lock:
            self._cmd = VelocityCommand(vx_c, vy_c, wz_c)
            self._was_clamped = c1 or c2 or c3
            return self._cmd

    def nudge_command(self, dvx: float = 0.0, dvy: float = 0.0, dwz: float = 0.0) -> VelocityCommand:
        """在当前速度指令基础上增量调节（用于键盘单次按键调速）。"""
        with self._lock:
            cur = self._cmd
        return self.set_command(cur.vx + dvx, cur.vy + dvy, cur.wz + dwz)

    def stop(self) -> VelocityCommand:
        """立即清零所有运动指令 (Space 急停)。"""
        with self._lock:
            self._cmd = VelocityCommand(0.0, 0.0, 0.0)
            self._was_clamped = False
            return self._cmd

    def request_reset(self) -> None:
        """请求重置机器人状态与策略历史缓存 (R 键)，同时自动清零速度指令。"""
        with self._lock:
            self._cmd = VelocityCommand(0.0, 0.0, 0.0)
            self._was_clamped = False
            self._reset_requested = True

    def consume_reset_request(self) -> bool:
        """由仿真主循环原子读取并清除重置请求标志。"""
        with self._lock:
            flag = self._reset_requested
            self._reset_requested = False
            return flag

    def get_command(self) -> VelocityCommand:
        with self._lock:
            return self._cmd

    def get_command_array(self) -> np.ndarray:
        return self.get_command().as_array()

    @property
    def was_clamped(self) -> bool:
        with self._lock:
            return self._was_clamped


class KeyboardTeleop:
    """
    键盘遥控适配器，严格实现需求 5 键位映射：
      W / S : 前进 / 后退
      A / D : 左移 / 右移
      Q / E : 左转 / 右转
      Space : 停止 (速度归零)
      R     : 重置仿真与策略状态

    同时支持两种输入后端：
    1. MuJoCo Viewer `key_callback(keycode)`（无需 root / `/dev/input` 权限，开箱即用，按一次步进调速，Space 急停，R 重置）
    2. 可选 Linux `evdev` 全局按键按住即走模式（当用户具备 `/dev/input/event*` 读取权限且显式开启时）
    """

    # GLFW / ASCII 大写键码（MuJoCo viewer key_callback 传入大写 ASCII 码）
    KEY_W = ord("W")
    KEY_S = ord("S")
    KEY_A = ord("A")
    KEY_D = ord("D")
    KEY_Q = ord("Q")
    KEY_E = ord("E")
    KEY_SPACE = ord(" ")
    KEY_R = ord("R")

    def __init__(
        self,
        controller: MotionController,
        step_vx: float = 0.25,
        step_vy: float = 0.20,
        step_wz: float = 0.40,
        hold_vx: float = 0.60,
        hold_vy: float = 0.40,
        hold_wz: float = 0.80,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.controller = controller
        self.step_vx = float(step_vx)
        self.step_vy = float(step_vy)
        self.step_wz = float(step_wz)
        self.hold_vx = float(hold_vx)
        self.hold_vy = float(hold_vy)
        self.hold_wz = float(hold_wz)
        self.on_log = on_log
        self._pressed: set[str] = set()
        self._evdev_active = False

    def _emit(self, msg: str) -> None:
        if self.on_log is not None:
            self.on_log(msg)

    def handle_keycode(self, keycode: int) -> bool:
        """
        处理 MuJoCo Viewer 回调或字符按键事件。返回是否命中绑定键位。
        大小写字符均兼容。
        """
        if 97 <= keycode <= 122:  # 'a'..'z' -> 'A'..'Z'
            keycode -= 32

        if keycode == self.KEY_W:
            cmd = self.controller.nudge_command(dvx=+self.step_vx)
            self._emit(f"[KEY W] 前进调速 -> vx={cmd.vx:.2f}, vy={cmd.vy:.2f}, wz={cmd.wz:.2f}")
            return True
        if keycode == self.KEY_S:
            cmd = self.controller.nudge_command(dvx=-self.step_vx)
            self._emit(f"[KEY S] 后退调速 -> vx={cmd.vx:.2f}, vy={cmd.vy:.2f}, wz={cmd.wz:.2f}")
            return True
        if keycode == self.KEY_A:
            cmd = self.controller.nudge_command(dvy=+self.step_vy)
            self._emit(f"[KEY A] 左移调速 -> vx={cmd.vx:.2f}, vy={cmd.vy:.2f}, wz={cmd.wz:.2f}")
            return True
        if keycode == self.KEY_D:
            cmd = self.controller.nudge_command(dvy=-self.step_vy)
            self._emit(f"[KEY D] 右移调速 -> vx={cmd.vx:.2f}, vy={cmd.vy:.2f}, wz={cmd.wz:.2f}")
            return True
        if keycode == self.KEY_Q:
            cmd = self.controller.nudge_command(dwz=+self.step_wz)
            self._emit(f"[KEY Q] 左转调速 -> vx={cmd.vx:.2f}, vy={cmd.vy:.2f}, wz={cmd.wz:.2f}")
            return True
        if keycode == self.KEY_E:
            cmd = self.controller.nudge_command(dwz=-self.step_wz)
            self._emit(f"[KEY E] 右转调速 -> vx={cmd.vx:.2f}, vy={cmd.vy:.2f}, wz={cmd.wz:.2f}")
            return True
        if keycode == self.KEY_SPACE:
            self._pressed.clear()
            self.controller.stop()
            self._emit("[KEY Space] 急停 -> 指令清零 (0.00, 0.00, 0.00)")
            return True
        if keycode == self.KEY_R:
            self._pressed.clear()
            self.controller.request_reset()
            self._emit("[KEY R] 重置机器人位姿与策略历史缓存")
            return True
        return False

    def try_start_evdev_listener(self) -> bool:
        """可选启动 evdev 按住移动监听；若无权限则静默回退到 Viewer key_callback 模式。"""
        try:
            import evdev
        except ImportError:
            return False

        key_map = {
            evdev.ecodes.KEY_W: "w",
            evdev.ecodes.KEY_S: "s",
            evdev.ecodes.KEY_A: "a",
            evdev.ecodes.KEY_D: "d",
            evdev.ecodes.KEY_Q: "q",
            evdev.ecodes.KEY_E: "e",
            evdev.ecodes.KEY_SPACE: "space",
            evdev.ecodes.KEY_R: "r",
        }
        devices = []
        for path in evdev.list_devices():
            try:
                dev = evdev.InputDevice(path)
                caps = dev.capabilities()
                if evdev.ecodes.KEY_W in caps.get(evdev.ecodes.EV_KEY, []):
                    devices.append(dev)
            except Exception:
                continue
        if not devices:
            return False

        def _loop(device) -> None:
            try:
                for event in device.read_loop():
                    if event.type != evdev.ecodes.EV_KEY:
                        continue
                    name = key_map.get(event.code)
                    if not name:
                        continue
                    if name == "space" and event.value == 1:
                        self._pressed.clear()
                        self.controller.stop()
                    elif name == "r" and event.value == 1:
                        self._pressed.clear()
                        self.controller.request_reset()
                    else:
                        if event.value == 1:
                            self._pressed.add(name)
                        elif event.value == 0:
                            self._pressed.discard(name)
                        vx = (self.hold_vx if "w" in self._pressed else 0.0) - (
                            self.hold_vx if "s" in self._pressed else 0.0
                        )
                        vy = (self.hold_vy if "a" in self._pressed else 0.0) - (
                            self.hold_vy if "d" in self._pressed else 0.0
                        )
                        wz = (self.hold_wz if "q" in self._pressed else 0.0) - (
                            self.hold_wz if "e" in self._pressed else 0.0
                        )
                        self.controller.set_command(vx, vy, wz)
            except Exception:
                pass

        for d in devices:
            threading.Thread(target=_loop, args=(d,), daemon=True).start()
        self._evdev_active = True
        return True
