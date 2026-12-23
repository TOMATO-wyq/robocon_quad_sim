"""GLFW 路由边界。scripts/check_viewer_keys.py 另测真实窗口和场景。"""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import glfw
import pytest

from quad_sim.control import KeyboardTeleop
from quad_sim.viewer_keys import _keyboard


@pytest.fixture
def window(monkeypatch):
    state = SimpleNamespace(native=Mock(), sim=Mock(), on_key=Mock())
    state.callback = state.native
    monkeypatch.setattr(glfw, "get_current_context", lambda: True)

    def set_callback(win, fn):
        assert win is True
        old, state.callback = state.callback, fn
        return old

    monkeypatch.setattr(glfw._glfw, "glfwSetKeyCallback", set_callback)
    state.repeat = Mock(return_value=False)
    monkeypatch.setattr("quad_sim.viewer_keys._repeat_detector", lambda win: nullcontext(state.repeat))
    return state


@pytest.mark.parametrize("key", sorted(KeyboardTeleop.KEYS))
def test_press_repeat_release(window, key):
    with _keyboard(window.sim, window.on_key):
        for action, mods in [(glfw.PRESS, 0), (glfw.REPEAT, 0), (glfw.REPEAT, glfw.MOD_SHIFT),
                             (glfw.RELEASE, glfw.MOD_SHIFT), (glfw.PRESS, 0), (glfw.RELEASE, 0)]:
            window.callback(None, key, 91, action, mods)
    assert [call.args for call in window.on_key.call_args_list] == [(key,), (key,)]
    window.native.assert_not_called()
    assert window.callback is window.native


@pytest.mark.parametrize("mods", [glfw.MOD_CONTROL, glfw.MOD_ALT, glfw.MOD_SHIFT, glfw.MOD_SUPER])
def test_modified_and_other_shortcuts_are_native(window, mods):
    with _keyboard(window.sim, window.on_key):
        for key, mask in [(glfw.KEY_W, mods), (glfw.KEY_J, 0)]:
            for action in (glfw.PRESS, glfw.REPEAT, glfw.RELEASE):
                window.callback(None, key, 31, action, mask)
                assert window.native.call_args.args[1:] == (key, 31, action, mask)
    assert window.native.call_count == 6
    window.on_key.assert_not_called()


def test_ctypes_callback_error_is_propagated_after_restoration(window):
    window.on_key.side_effect = ValueError("test failure")
    with pytest.raises(ValueError, match="test failure"):
        with _keyboard(window.sim, window.on_key):
            window.callback(None, glfw.KEY_R, 0, glfw.PRESS, 0)
    window.sim.exit.assert_called_once()
    assert window.callback is window.native


@pytest.mark.parametrize("held", [True, False])
def test_focus_does_not_duplicate_or_block_next_press(window, held):
    window.repeat.side_effect = [False, held]
    with _keyboard(window.sim, window.on_key):
        window.callback(None, glfw.KEY_W, 25, glfw.PRESS, 0)
        window.callback(None, glfw.KEY_W, 25, glfw.RELEASE, 0)
        window.callback(None, glfw.KEY_W, 25, glfw.PRESS, 0)
        window.callback(None, glfw.KEY_W, 25, glfw.RELEASE, 0)
    assert window.on_key.call_count == (1 if held else 2)
    assert window.callback is window.native


@pytest.mark.parametrize("already_released", [False, True])
def test_x11_keymap_rearm(monkeypatch, already_released):
    from collections import deque
    from quad_sim.viewer_keys import _repeat_detector
    X = pytest.importorskip("Xlib.X")
    from Xlib import display

    conn = Mock()
    monkeypatch.setattr(display, "Display", lambda: conn)
    monkeypatch.setattr(glfw, "get_platform", lambda: glfw.PLATFORM_X11)
    monkeypatch.setattr(glfw, "get_x11_window", lambda w: 3, raising=False)
    monkeypatch.setattr(glfw, "get_key_scancode", lambda k: 25 if k == glfw.KEY_W else -1)
    rows = deque([SimpleNamespace(type=X.FocusIn),
                  SimpleNamespace(type=X.KeymapNotify, data=(1 << (25 - 8)).to_bytes(31, "little"))])
    if already_released:
        rows.append(SimpleNamespace(type=X.KeyRelease, detail=25, time=1))
    for timestamp in (2, 3):
        rows.append(SimpleNamespace(type=X.KeyRelease, detail=25, time=timestamp))
        rows.append(SimpleNamespace(type=X.KeyPress, detail=25, time=timestamp))
    conn.pending_events.side_effect = lambda: len(rows)
    conn.next_event.side_effect = rows.popleft
    with _repeat_detector(None) as repeated:
        assert repeated(25) == (not already_released)
        assert not repeated(25)
    conn.close.assert_called_once()
