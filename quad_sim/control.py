"""
运动控制接口模块（Python API + 键盘交互适配）。

需求规范：
- Python API: set_command(vx, vy, wz)，单位 (m/s, m/s, rad/s)，机体系 (+X 前、+Y 左、+Z 逆时针旋转)
- 键盘映射:
  - W / S : 前进 (+vx) / 后退 (-vx)
  - A / D : 左横移 (+vy) / 右横移 (-vy)
  - Q / E : 左旋转 (+wz) / 右旋转 (-wz)
  - Space : 清零目标速度 (vx=0, vy=0, wz=0)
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
        vx_range: tuple[float, float] = (-1.0, 1.0),
        vy_range: tuple[float, float] = (-1.0, 1.0),
        wz_range: tuple[float, float] = (-1.0, 1.0),
        deadband: float = 0.0,
        *,
        max_vx: float | None = None,
        max_vy: float | None = None,
        max_yaw: float | None = None,
        max_wz: float | None = None,
    ) -> None:
        if max_vx is not None:
            lim = self._validate_positive_limit(max_vx, "max_vx")
            vx_range = (-lim, lim)
        if max_vy is not None:
            lim = self._validate_positive_limit(max_vy, "max_vy")
            vy_range = (-lim, lim)
        eff_yaw = max_yaw if max_yaw is not None else max_wz
        if eff_yaw is not None:
            lim = self._validate_positive_limit(eff_yaw, "max_yaw")
            wz_range = (-lim, lim)
        for low, high in (vx_range, vy_range, wz_range):
            if not (math.isfinite(low) and math.isfinite(high) and low <= 0.0 <= high):
                raise ValueError(f"速度范围必须为有限实数且包含零，收到: ({low}, {high})")
        self.vx_range = (float(vx_range[0]), float(vx_range[1]))
        self.vy_range = (float(vy_range[0]), float(vy_range[1]))
        self.wz_range = (float(wz_range[0]), float(wz_range[1]))
        self.deadband = float(max(0.0, deadband))

        self._lock = threading.RLock()
        self._cmd = VelocityCommand(0.0, 0.0, 0.0)
        self._was_clamped = False
        self._reset_requested = False

    @staticmethod
    def _validate_positive_limit(val: float, name: str) -> float:
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"速度上限 {name} 必须为正有限实数，收到: {val}")
        return fval

    def set_limits(
        self,
        *,
        max_vx: float | None = None,
        max_vy: float | None = None,
        max_yaw: float | None = None,
        max_wz: float | None = None,
    ) -> None:
        """线程安全地在线调整三轴对称速度上限，并立即对当前指令重新限幅。"""
        with self._lock:
            if max_vx is not None:
                lim = self._validate_positive_limit(max_vx, "max_vx")
                self.vx_range = (-lim, lim)
            if max_vy is not None:
                lim = self._validate_positive_limit(max_vy, "max_vy")
                self.vy_range = (-lim, lim)
            eff_yaw = max_yaw if max_yaw is not None else max_wz
            if eff_yaw is not None:
                lim = self._validate_positive_limit(eff_yaw, "max_yaw")
                self.wz_range = (-lim, lim)
            cur = self._cmd
            self.set_command(cur.vx, cur.vy, cur.wz)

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
        """立即清零所有运动指令 (Space 停止)。"""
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

    仅响应 MuJoCo Viewer 窗口回调。按一次步进调速，Space 清零，R 重置。
    """

    # GLFW / ASCII 大写键码。窗口层仅消费这些无修饰键。
    KEY_W = ord("W")
    KEY_S = ord("S")
    KEY_A = ord("A")
    KEY_D = ord("D")
    KEY_Q = ord("Q")
    KEY_E = ord("E")
    KEY_SPACE = ord(" ")
    KEY_R = ord("R")
    KEYS = frozenset((KEY_W, KEY_S, KEY_A, KEY_D, KEY_Q, KEY_E, KEY_SPACE, KEY_R))

    def __init__(
        self,
        controller: MotionController,
        step_vx: float = 0.25,
        step_vy: float = 0.20,
        step_wz: float = 0.35,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.controller = controller
        self.step_vx = float(step_vx)
        self.step_vy = float(step_vy)
        self.step_wz = float(step_wz)
        self.on_log = on_log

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
            self.controller.stop()
            self._emit("[KEY Space] 停止 -> 指令清零 (0.00, 0.00, 0.00)")
            return True
        if keycode == self.KEY_R:
            self.controller.request_reset()
            self._emit("[KEY R] 重置机器人位姿与策略历史缓存")
            return True
        return False
