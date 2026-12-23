#!/usr/bin/env python3
"""在私有 Xvfb 中用真实按键测试两个 GUI 入口。请用项目 Conda Python 运行。"""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()


def observe(path):
    """通过启动器的 QUAD_SIM_PYTHON 选项记录同步后的状态，原样执行 CLI。"""
    import mujoco.viewer
    sys.path.insert(0, str(ROOT))
    from quad_sim.runner import MuJoCoSim2SimRunner

    sync = mujoco.viewer.Handle.sync
    step = MuJoCoSim2SimRunner.step_control
    sample = None

    def record_step(self):
        nonlocal sample
        sample = step(self)
        return sample

    def record_sync(self):
        sync(self)
        if Path(path + ".stop").exists():
            Path(path + ".done").touch()
            return
        if sample is None or not self.is_running():
            return
        with self.lock():
            cam = self.cam
            sim = self._sim()
            row = dict(
                step=sample.control_step, t=round(sample.sim_time_s, 5),
                cmd=[sample.cmd_vx, sample.cmd_vy, sample.cmd_wz],
                camera=[cam.type, cam.fixedcamid, cam.trackbodyid, cam.distance,
                        cam.azimuth, cam.elevation, cam.lookat[2]],
                run=sim.run, panels=[sim.ui0_enable, sim.ui1_enable],
                vis=[k[0] for k, v in zip(mujoco.mjVISSTRING, self.opt.flags) if v],
                rnd=[k[0] for k, v in zip(mujoco.mjRNDSTRING, self.user_scn.flags) if v],
                labels=[self.opt.label, self.opt.frame],
            )
        print(json.dumps(row), file=trace, flush=True)

    MuJoCoSim2SimRunner.step_control = record_step
    mujoco.viewer.Handle.sync = record_sync
    sys.argv = sys.argv[3:]
    with open(path, "x") as trace:
        runpy.run_path(sys.argv[0], run_name="__main__")


def wait_for(fn, app, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if app.poll() is not None:
            raise RuntimeError(f"CLI exited early: {app.returncode}")
        value = fn()
        if value:
            return value
        time.sleep(.025)
    raise TimeoutError(fn)


def check(mode, baseline, output):
    from Xlib import X, display, protocol
    from PIL import Image

    if "xvfb-run." not in os.environ.get("XAUTHORITY", "") or not os.environ["DISPLAY"].startswith(":"):
        raise RuntimeError("只允许在测试创建的私有 Xvfb 运行")
    conn = display.Display()
    root = conn.screen().root
    depth = mode.endswith("depth")
    probe = mode.startswith("probe")
    cli = ["../../../run_sim.sh", *(["--show-depth"] if depth else [])]
    log = output / (mode + ".log")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1", MUJOCO_GL="glfw")
    tmp = tempfile.TemporaryDirectory()
    trace = Path(tmp.name) / "frames"
    if probe:
        wrapper = Path(tmp.name) / "observe"
        command = shlex.join([sys.executable, "-B", str(SCRIPT), "--observe", str(trace)])
        wrapper.write_text('#!/bin/sh\nexec ' + command + ' "$@"\n')
        wrapper.chmod(0o700)
        env["QUAD_SIM_PYTHON"] = str(wrapper)
    with log.open("x") as out:
        app = subprocess.Popen(cli, cwd=output, env=env, stdout=out, stderr=subprocess.STDOUT)
    print(mode, cli, "pid", app.pid, "DISPLAY", os.environ["DISPLAY"], flush=True)
    print([line.strip() for line in subprocess.check_output(["xset", "q"], text=True).splitlines()
           if "auto repeat" in line], flush=True)

    def find(title):
        for win in root.query_tree().children:
            try:
                pid = win.get_full_property(conn.intern_atom("_NET_WM_PID"), X.AnyPropertyType)
                if (pid and pid.value[0] == app.pid and win.get_attributes().map_state == X.IsViewable
                        and title in (win.get_wm_name() or "")):
                    return win
            except Exception:
                continue  # 短命加载窗口可能已销毁

    def x(*args):
        subprocess.run(["xdotool", *args], check=True, timeout=3)

    def focus(win):
        win.set_input_focus(X.RevertToParent, X.CurrentTime)
        conn.sync()
        assert conn.get_input_focus().focus.id == win.id

    def keys():
        return re.findall(r"\[KEY (\w+)\]", log.read_text())

    def frames():
        return [json.loads(line) for line in trace.read_text().splitlines(keepends=True)
                if line.endswith("\n")] if trace.exists() else []

    def settle():
        start = len(frames())
        return wait_for(lambda: frames()[start + 3:], app)[-1]

    def snap(label):
        g = viewer.get_geometry()
        raw = viewer.get_image(0, 0, g.width, g.height, X.ZPixmap, 0xffffffff)
        img = Image.frombytes("RGB", (g.width, g.height), raw.data, "raw", "BGRX")
        img.crop((g.width//3, g.height//3, g.width*2//3, g.height*5//6)).save(
            output / f"{mode}-{label}.png")

    try:
        viewer = wait_for(lambda: find("MuJoCo"), app)
        if depth:
            other = wait_for(lambda: find("QuadSim Front RGB-D"), app)
            other.configure(x=900, y=0)
        else:
            other = root.create_window(0, 0, 64, 64, 0, X.CopyFromParent, X.InputOutput, X.CopyFromParent)
            other.map()
        assert other.id != viewer.id
        viewer.configure(stack_mode=X.Above)
        conn.sync()
        focus(viewer)
        print("Viewer", viewer.id, "preview" if depth else "other", other.id, flush=True)
        if not probe:
            wait_for(lambda: "[t=" in log.read_text(), app, 35)
            snap("initial")
            for key in "w s a d q e w space r".split():
                assert conn.get_input_focus().focus.id == viewer.id
                n = len(keys())
                x("key", key)
                wait_for(lambda: len(keys()) > n, app)
                if n == 0:
                    wait_for(lambda: log.read_text().count("[t=") >= 2, app, 35)
                    snap("w")
            time.sleep(.3)
            assert keys() == "W S A D Q E W Space R".split(), keys()
            print("unwrapped", keys(), flush=True)
        else:
            state = settle()
            print("initial", json.dumps(state), flush=True)
            target = [0., 0., 0.]
            for key in ("w s a d q e w space a r hold-w space hold-r other-w w space "
                        "focus-held-w w space focus-quick-w w space release-away-w w space "
                        "j j zoom shift+w ctrl+a alt+q super+e shift+space shift+r").split():
                old = state
                index = len(frames())
                count = len(keys())
                assert conn.get_input_focus().focus.id == viewer.id
                if key.startswith("hold-"):
                    x("keydown", key[-1])
                    time.sleep(1.5)
                    x("keyup", key[-1])
                elif key == "other-w":
                    focus(other)
                    x("key", "w")
                    settle()
                    assert conn.get_input_focus().focus.id == other.id
                    focus(viewer)
                elif key in ("focus-held-w", "focus-quick-w", "release-away-w"):
                    x("keydown", "w")
                    wait_for(lambda: len(keys()) > count, app)
                    focus(other)
                    if key == "release-away-w":
                        x("keyup", "w")
                    settle()
                    focus(viewer)
                    if key.startswith("focus-"):
                        time.sleep(1.2 if key == "focus-held-w" else .08)
                        x("keyup", "w")
                elif key == "zoom":
                    g = viewer.get_geometry()
                    x("mousemove", "--window", str(viewer.id), str(g.width//2), str(g.height//2), "click", "4")
                else:
                    x("key", key)
                state = settle()
                new = frames()[index:]
                events = keys()[count:]
                resets = sum(f["step"] == 1 for f in new)
                diff = {k: state[k] for k in state if state[k] != old[k] and k not in ("t", "step", "cmd")}
                for k in ("vis", "rnd"):
                    if k in diff:
                        diff[k] = sorted(set(old[k]) ^ set(state[k]))
                print(key, "events", events, "cmd", state["cmd"], "step", state["step"], "t", state["t"],
                      "resets", resets, "viewer_delta", diff, flush=True)
                if baseline:
                    continue
                plain = key.rsplit("-", 1)[-1] if key.startswith(("hold-", "focus-", "release-")) else key
                if plain in ("w", "s", "a", "d", "q", "e", "space", "r"):
                    assert events == ["Space" if plain == "space" else plain.upper()]
                    if plain in ("space", "r"):
                        target = [0., 0., 0.]
                    else:
                        i = "wsadqe".index(plain)
                        target[i//2] += (1 if i % 2 == 0 else -1) * (.25, .2, .35)[i//2]
                else:
                    assert not events
                assert state["cmd"] == target and resets == int(plain == "r")
                assert state["run"] == 1 and state["t"] == round(state["step"] * .02, 5)
                if key == "j":
                    assert diff == {"vis": ["Joint"]}
                elif key == "zoom":
                    assert state["camera"][3] != old["camera"][3]
                elif key == "ctrl+a":
                    assert "camera" in diff  # Viewer 原生对齐视图
                elif key == "super+e":
                    assert diff == {"vis": ["Equality"]}  # 当前版本不识别 Super 修饰
                elif "+" not in key:
                    assert not diff, diff
                    for f in new:
                        assert all(f[k] == old[k] for k in old if k not in ("t", "step", "cmd")), f
    finally:
        if app.poll() is None:
            if probe and trace.exists():
                # 先结束对原生对象的额外读取，再实际关窗。
                Path(str(trace) + ".stop").touch()
                wait_for(lambda: Path(str(trace) + ".done").exists(), app)
            if "viewer" in locals():
                viewer.send_event(protocol.event.ClientMessage(
                    window=viewer, client_type=conn.intern_atom("WM_PROTOCOLS"),
                    data=(32, [conn.intern_atom("WM_DELETE_WINDOW"), 0, 0, 0, 0])))
                conn.sync()
            else:
                app.terminate()
            try:
                app.wait(timeout=8)
            except subprocess.TimeoutExpired:
                app.kill()
                app.wait()
                raise
        print(mode, "rc", app.returncode, flush=True)
        conn.close()
        tmp.cleanup()
    assert app.returncode == 0 and "Traceback" not in log.read_text()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--observe"]:
        observe(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--baseline", action="store_true", help="修前取证，不断言副作用")
        parser.add_argument("--name", required=True, help="reports/keyboard_regression 下的新目录名")
        parser.add_argument("--mode", help=argparse.SUPPRESS)
        args = parser.parse_args()
        if not args.name or Path(args.name).name != args.name or args.name == "..":
            parser.error("请指定新目录名")
        dest = ROOT / "reports/keyboard_regression" / args.name
        if args.mode:
            check(args.mode, args.baseline, dest)
        else:
            dest.mkdir(parents=True)
            with (dest / "results.log").open("x") as result:
                for mode in ("cli-depth", "cli-default", "probe-depth", "probe-default"):
                    subprocess.run(["timeout", "120", "xvfb-run", "-a", sys.executable, "-B",
                                    str(SCRIPT), *sys.argv[1:], "--mode", mode],
                                   stdout=result, stderr=subprocess.STDOUT, check=True)
                    print(mode, "OK", flush=True)
