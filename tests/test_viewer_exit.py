"""无 DISPLAY 的生命周期回归。真实窗口由 scripts/check_viewer_exit.py 另测。"""
from contextlib import nullcontext
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco.viewer
import pytest

from quad_sim.runner import _passive_viewer
from quad_sim.vision import ForwardDepthCamera

pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="mjpython 使用独立 UI 调度器")


@pytest.fixture
def launch(monkeypatch):
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mujoco.MjData(model)

    def start(render):
        def backend(m, d, *, run_physics_thread, handle_return, key_callback):
            assert m is model and d is data and not run_physics_thread
            render(handle_return)

        monkeypatch.setattr(mujoco.viewer, "_launch_internal", backend)
        return _passive_viewer(model, data, None)

    return start


@pytest.mark.parametrize("exception", [None, KeyboardInterrupt, ValueError])
def test_close_joins_only_owned_thread(launch, monkeypatch, exception):
    stop = threading.Event()
    joined = []
    original_join = threading.Thread.join

    def record_join(thread, timeout=None):
        joined.append((thread, timeout))
        original_join(thread, timeout)

    def render(out):
        out.put_nowait(SimpleNamespace(close=stop.set))
        assert stop.wait(2), "没有请求关闭 Viewer"

    monkeypatch.setattr(threading.Thread, "join", record_join)
    with pytest.raises(exception) if exception else nullcontext():
        with launch(render):
            if exception:
                raise exception("control")
    assert stop.is_set() and len(joined) == 1
    thread, timeout = joined[0]
    assert thread.name == "QuadSim Viewer" and not thread.is_alive()
    assert 0 < timeout <= 5


@pytest.mark.parametrize("stage", ["startup", "render", "close"])
def test_viewer_failures_reach_caller(launch, stage):
    def fail():
        raise RuntimeError(stage)

    def render(out):
        if stage != "startup":
            out.put_nowait(SimpleNamespace(close=fail if stage == "close" else lambda: None))
        if stage != "close":
            fail()

    with pytest.raises(RuntimeError, match=stage):
        with launch(render):
            pass


def test_join_timeout_is_reported(launch, monkeypatch):
    release = threading.Event()
    worker = []

    def render(out):
        worker.append(threading.current_thread())
        out.put_nowait(SimpleNamespace(close=lambda: None))
        release.wait(2)

    # 模拟渲染线程超出清理期限，无需实际等待五秒。
    join = threading.Thread.join
    monkeypatch.setattr(threading.Thread, "join", lambda self, timeout: None)
    try:
        with pytest.raises(TimeoutError, match="渲染线程"):
            with launch(render):
                pass
    finally:
        release.set()
        join(worker[0], timeout=2)
    assert not worker[0].is_alive()


def test_preview_failure_still_releases_renderer(monkeypatch):
    camera = ForwardDepthCamera.__new__(ForwardDepthCamera)
    camera._preview_windows = {"local"}
    camera._renderer = renderer = Mock()
    destroy = Mock(side_effect=RuntimeError("preview"))
    monkeypatch.setattr("quad_sim.vision.cv2.destroyWindow", destroy)
    with pytest.raises(RuntimeError, match="preview"):
        camera.close()
    camera.close()
    destroy.assert_called_once_with("local")
    renderer.close.assert_called_once()
