"""在 MuJoCo 3.17 创建 Viewer 后、首次轮询事件前为该窗口分流按键。"""
from __future__ import annotations

import atexit
from contextlib import closing, contextmanager
import threading

import glfw
import mujoco
import mujoco.viewer as viewer

from .control import KeyboardTeleop


@contextmanager
def _repeat_detector(window):
    """只核对本 Viewer 的 X11 连发标记，不在这里发出遥控指令。"""
    if glfw.get_platform() != glfw.PLATFORM_X11:
        yield lambda code: False
        return

    from Xlib import X
    from Xlib.display import Display

    # 失焦时 GLFW 合成 RELEASE，切回来后第一次系统连发可能被标成 PRESS。
    # 独立 X11 连接仅订阅本窗口，传统连发是同键、同时间戳的释放/按下对。
    with closing(Display()) as conn:
        win = conn.create_resource_object("window", glfw.get_x11_window(window))
        mask = X.KeyPressMask | X.KeyReleaseMask | X.FocusChangeMask | X.KeymapStateMask
        win.change_attributes(event_mask=mask)
        conn.sync()
        bindings = {glfw.get_key_scancode(k) for k in KeyboardTeleop.KEYS}
        held = set()
        awaiting_map = False
        release = None

        def is_repeat(code):
            nonlocal awaiting_map, release
            conn.sync()
            while conn.pending_events():
                event = conn.next_event()
                # 单独的释放意味着用户确实松过键，下一次 PRESS 必须生效。
                if release and not (event.type == X.KeyPress and release == (event.detail, event.time)):
                    held.discard(release[0])
                release = None
                if event.type == X.FocusIn:
                    awaiting_map = True
                elif event.type == X.KeymapNotify and awaiting_map:
                    awaiting_map = False
                    # X11 的 31 字节快照从键码 8 开始，仅保留本窗口的遥控键。
                    mask = int.from_bytes(event.data, "little") << 8
                    held.clear()
                    held.update(k for k in bindings if k >= 0 and mask & (1 << k))
                elif event.type == X.KeyRelease:
                    release = (event.detail, event.time)
                elif event.type == X.KeyPress and event.detail == code:
                    was_held = code in held
                    held.discard(code)
                    return was_held
            return False

        yield is_repeat


@contextmanager
def _keyboard(sim, on_key):
    # 此处运行在 Viewer 的渲染线程。离屏相机使用另一个上下文。
    window = glfw.get_current_context()
    if not window:
        raise RuntimeError("Viewer 没有当前 GLFW 窗口")
    owned = set()
    modifiers = glfw.MOD_SHIFT | glfw.MOD_CONTROL | glfw.MOD_ALT | glfw.MOD_SUPER
    error = None

    @glfw._GLFWkeyfun
    def dispatch(win, key, scancode, action, mods):
        nonlocal error
        try:
            repeated = action != glfw.RELEASE and is_repeat(scancode)
            if key in owned:
                if action == glfw.RELEASE:
                    owned.remove(key)
                return  # 同一按键的重复、释放（含失焦合成的释放）都由本窗口消费
            if action == glfw.PRESS and key in KeyboardTeleop.KEYS and not mods & modifiers:
                owned.add(key)
                if not repeated:
                    on_key(key)
            else:
                original(win, key, scancode, action, mods)
        except BaseException as exc:
            # ctypes 回调中不能直接向外抛，结束渲染后交给主线程。
            error = exc
            sim.exit()

    # Python glfw.set_key_callback 只返回 Python 注册的旧回调，原生 Viewer 注册的是 C 函数。
    set_key = glfw._glfw.glfwSetKeyCallback
    with _repeat_detector(window) as is_repeat:
        original = set_key(window, dispatch)
        try:
            if not original:
                raise RuntimeError("未找到 MuJoCo 的原生 GLFW 键盘回调")
            yield
        finally:
            set_key(window, original)
    if error is not None:
        raise error


def launch_keyboard_viewer(model, data, handle_return, on_key):
    """沿用 viewer._launch_internal 的被动加载协议，在 render_loop 外限定键盘回调寿命。"""
    if not glfw.init():
        raise RuntimeError("GLFW 初始化失败")
    atexit.register(glfw.terminate)
    cam, opt, pert = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.MjvPerturb()
    scene = mujoco.MjvScene(model, viewer._Simulate.MAX_GEOM)
    # 不再同时注册 MuJoCo 的 key_callback，该通知不能消费事件，也不带修饰键。
    sim = viewer._Simulate(cam, opt, pert, scene, False, None)
    sim.ui0_enable = sim.ui1_enable = True
    load_error = None

    def load():
        nonlocal load_error
        try:
            if viewer._reload(sim, lambda: (model, data)) is None:
                raise RuntimeError(sim.load_error)
            handle_return.put_nowait(viewer.Handle(sim, cam, opt, pert, scene))
        except BaseException as exc:
            load_error = exc
            sim.exit()

    loader = threading.Thread(target=load, name="QuadSim Viewer loader")
    exit_sim = sim.exit
    atexit.register(exit_sim)
    try:
        with _keyboard(sim, on_key):
            loader.start()
            sim.render_loop()
    finally:
        atexit.unregister(exit_sim)
        if loader.is_alive():
            sim.exit()
            loader.join(timeout=3)
            if loader.is_alive():
                raise TimeoutError("MuJoCo Viewer 加载线程未退出")
        sim.destroy()
    if load_error is not None:
        raise load_error
