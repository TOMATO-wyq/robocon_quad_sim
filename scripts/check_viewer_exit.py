#!/usr/bin/env python3
"""Linux 私有 Xvfb 退出回归。每次均在独立进程、干净环境中启动真实 CLI。"""
import argparse
from contextlib import closing
import ctypes
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/viewer_regression"


def remaining(session):
    """回收 xvfb-run 退出时交由本测试进程收养的 Xvfb 子进程。"""
    deadline = time.monotonic() + 2
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if not pid:
            if time.monotonic() >= deadline:
                break
            time.sleep(.02)
    rows = subprocess.check_output(["ps", "-eo", "sid=,pid=,stat=,comm="], text=True)
    return [row.strip() for row in rows.splitlines() if int(row.split()[0]) == session]


def run(log, case, command, expected=0, markers=(), glx=None, expected_errors=()):
    env = dict(HOME=os.environ["HOME"], PATH="/usr/bin:/bin", LANG="C.UTF-8",
               MUJOCO_GL="glfw", PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")
    if glx:
        env["__GLX_VENDOR_LIBRARY_NAME"] = glx
    args = ["timeout", "18", "xvfb-run", "-a", *command]
    start = time.monotonic()
    print(f"START {case} GLX={glx or 'unset'} {args}", file=log, flush=True)
    with subprocess.Popen(args, env=env, cwd=OUT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, start_new_session=True) as proc:
        try:
            output = proc.communicate(timeout=23)[0]
            timeout = proc.returncode == 124
        except subprocess.TimeoutExpired:
            # 只在测试外层超时后清理本组进程，始终记为失败。
            os.killpg(proc.pid, signal.SIGKILL)
            output = proc.communicate(timeout=3)[0]
            timeout = True
    text = output.decode(errors="replace")
    print(text, file=log, end="")
    errors = [line for line in text.splitlines() if any(s in line for s in (
        "Fatal Python error", "Segmentation fault", "Exception ignored", "Exception in thread",
        "Traceback", "Error:", "KeyboardInterrupt", "Aborted", "GLFWError",
    ))]
    missing = [marker for marker in markers if marker not in text]
    leftover = remaining(proc.pid)
    ok = (not timeout and not leftover and not missing and proc.returncode == expected
          and errors == list(expected_errors))
    result = dict(case=case, session=proc.pid, rc=proc.returncode, timeout=timeout,
                  residual=leftover, errors=errors, missing=missing, ok=ok,
                  seconds=round(time.monotonic() - start, 3))
    line = "END " + json.dumps(result, ensure_ascii=False)
    print(line, file=log, flush=True)
    print(line, flush=True)
    return ok


def event_probe(event):
    """仅在本脚本创建的 Xvfb 子进程内触发事件，检查 CLI finally 后的资源。"""
    from Xlib import display, protocol
    sys.path.insert(0, str(ROOT))
    from scripts import run_sim2sim as cli

    old_step = cli.MuJoCoSim2SimRunner.step_control
    initial = set(threading.enumerate())
    instance = None

    def step(sim):
        nonlocal instance
        instance = sim
        sample = old_step(sim)
        if sample.control_step == 4:
            # 第 2 拍已经显示深度窗口，此处向同进程的 Viewer 发送真实 X11 关闭请求。
            def window(name):
                return int(subprocess.check_output(
                    ["xdotool", "search", "--onlyvisible", "--all", "--pid", str(os.getpid()),
                     "--name", name]
                ).splitlines()[0])

            wid = window("MuJoCo")
            print("Viewer", wid, "RGB-D", window("QuadSim Front RGB-D"), "event", event)
            if event == "close":
                with closing(display.Display()) as conn:
                    win = conn.create_resource_object("window", wid)
                    win.send_event(protocol.event.ClientMessage(
                        window=wid, client_type=conn.intern_atom("WM_PROTOCOLS"),
                        data=(32, [conn.intern_atom("WM_DELETE_WINDOW"), 0, 0, 0, 0])))
                    conn.sync()
            elif event == "sigint":
                os.kill(os.getpid(), signal.SIGINT)
            elif event == "error":
                raise RuntimeError("viewer regression injection")
        return sample

    cli.MuJoCoSim2SimRunner.step_control = step
    sys.argv = ["run_sim2sim.py", "--show-depth"]
    try:
        return cli.main()
    finally:
        alive = [t.name for t in set(threading.enumerate()) - initial]
        cam = instance.camera
        print("remaining_threads", alive, "preview_windows", len(cam._preview_windows),
              "renderer_released", cam._renderer is None)
        assert not alive and not cam._preview_windows and cam._renderer is None


def extras(log):
    py = Path.home() / "miniconda3/envs/robocon_quad_sim/bin/python"
    script = "../../scripts/check_viewer_exit.py"
    passed = True
    for event, rc, expected in (
        ("close", 0, ()),
        ("sigint", 130, ("Traceback (most recent call last):", "KeyboardInterrupt")),
        ("error", 1, ("Traceback (most recent call last):", "RuntimeError: viewer regression injection")),
    ):
        passed &= run(log, event, [str(py), "-I", "-B", script, "--event", event], rc,
                      [f"event {event}", "remaining_threads [] preview_windows 0 renderer_released True"],
                      expected_errors=expected)
    passed &= run(log, "nvidia-glx", ["../../run_sim.sh", "--duration", "5", "--show-depth"],
                  glx="nvidia")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=15, help="每种相机选项的定时退出次数")
    parser.add_argument("--log", default="replay.log")
    parser.add_argument("--extras", action="store_true", help="改测关窗、中断、异常和 NVIDIA GLX")
    parser.add_argument("--event", choices=("close", "sigint", "error"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.event:
        return event_probe(args.event)
    if args.rounds < 1 or Path(args.log).name != args.log:
        parser.error("次数须为正，日志须为文件名")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        raise RuntimeError("无法设置子进程回收")
    OUT.mkdir(exist_ok=True)
    passed = True
    with (OUT / args.log).open("x") as log:
        if args.extras:
            return 0 if extras(log) else 1
        for flag in ("--show-depth", "--no-camera"):
            for i in range(1, args.rounds + 1):
                passed &= run(log, f"{flag[2:]}-{i}", [
                    "../../run_sim.sh", "--scene", "robocon2027", "--duration", "2", flag,
                ])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
