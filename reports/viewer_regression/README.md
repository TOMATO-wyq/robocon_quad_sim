# Viewer 退出回归 · 2026-12-23

基线为 `9db8216676fb4adb96eb8b1d8665f8bf9b4f3064`。原独立验收仍在本机 reports/acceptance，未覆盖或纳入本次提交。执行前保存了该目录 40 个文件的 [SHA-256 清单](original.sha256)。项目根目录的 MUJOCO_LOG.TXT 和输入保持不变。测试在当前目录另写 MuJoCo 日志。

## 故障与修复边界

在本机 Python 3.10.22、MuJoCo 3.17.0 的 `mujoco/viewer.py`，Handle.__exit__ 调用 close，close 只发出退出请求（208–211、256–257 行）。launch_passive 在 Linux 启动守护线程但不返回线程句柄（574–587 行）。_launch_internal 注册 GLFW 退出清理，渲染循环后还需收回加载线程并销毁模拟器（494–498、524–528 行）。原 CLI 退出过快时，解释器可以在渲染循环结束之前进入 glfw.terminate。

本次修前 8 份段错误栈均同时指向 viewer.py:525 的 render_loop 与 glfw/__init__.py:836 的 terminate。禁用相机也会触发。与独立验收的等待线程对照相互印证，支持退出时序竞争，未使用原生调试器排除所有其他故障。

- 仅调整图形生命周期。在 Linux 直接调用该固定版本 launch_passive 使用的 _launch_internal，保持 run_physics_thread=False、mj_forward 和原始键盘回调。只持有、等待本次线程，避免全局线程枚举猜测。主循环同时检查线程存活与 Viewer 状态。启动等待最多 10 秒，关闭时发出退出请求并在剩余预算内 join，等待预算共 5 秒。超时和线程异常传播给调用者。没有在产品代码里用延时或强制终止代替线程回收。
- 主循环正常结束、关窗、异常和中断均经 finally 清理。CLI 外层 finally 继续负责相机，关闭该相机实际创建的 OpenCV 窗口，释放离屏 Renderer。即便窗口销毁报错也会尝试释放 Renderer。没有关闭无关窗口或等待无关线程。
- 依赖 MuJoCo 内部接口，升级须重新核验。等待超时只报告错误，不能保证挂死的原生驱动恢复或安全销毁。未覆盖物理桌面手动关窗、重复信号打断清理、macOS、其他版本和显卡驱动。原有 MJCF 空前缀编译警告仍保留。

## 实测日志

| 用例 | 结果 |
|---|---|
| [修前定时](before.log) | 10 次，深度窗口 3/5、关闭相机 5/5 返回 139，余下 2 次为 0。独立验收的另一次结果为 6/10。|
| [初版修复](after.log) | 15 + 15 次均为 0。随后增加后台异常时主循环的存活检查，另跑最终组。|
| [最终定时](final.log) | 两种模式各 15 次，30/30 返回 0。无超时、残留或异常。|
| [最终关窗、中断、异常和 GLX](final_events.log) | 两个窗口可见后向本进程发送 WM_DELETE_WINDOW，返回 0。另两次分别发真实 SIGINT 和注入 RuntimeError，依次返回 130、1，保留原始异常。三个路径在 CLI finally 后均无新增存活 Python 线程、相机窗口记录清零、Renderer 已释放。另设 NVIDIA GLX 运行 5 秒退出为 0。|
| [八键与双窗口](viewer.log) | 复制原验收 viewer.sh 至本目录运行，按键 W/S/A/D/Q/E/Space/R 均有回调，七秒定时退出 0。|
| [无头闭环](headless.log) | EGL，指定策略和原赛场，vx=0.4，10 秒含 500 个控制步、2000 个物理步。与既有 cli_reference.json 解析后相等。见[末帧](headless_rgbd_last.png)和[摘要](run_summary.json)。|
| [全量本地测试](pytest.log) | 29 通过，7 条已知编译提示。含新增的正常退出、中断、启动/渲染/控制/关闭异常、超时和窗口释放失败测试。|

[事件探针初次调试](events.log) 中的关窗测试因 python-xlib Display 不支持直接作为上下文管理器而返回 1，尚未发送关窗消息。改用 closing 并按进程 ID 查找窗口后[重测通过](events2.log)。最终事件组也单独重跑。故障注入组按预期返回非零，未合并到定时退出成功率。

## 复跑

从项目根目录执行。每轮主测试按原验收脚本启动 `timeout 18 xvfb-run -a ../../run_sim.sh --scene robocon2027 --duration 2`，附加 --show-depth 或 --no-camera。工作目录改为本目录以保护原证据。每轮新建 Linux 会话和私有 Xvfb，开启 faulthandler，禁止 core 文件。测试器回收 xvfb-run 遗留的子进程退出状态，最多等待 2 秒，再按会话 ID 检查残留进程。日志每个 END 行均包含退出码、超时、残留、异常列表、检查结果和耗时。测试器外层看门狗若触发会将该轮标记失败。

```bash
set -eu
id=$(date +%Y%m%d-%H%M%S)
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 scripts/check_viewer_exit.py --rounds 15 --log "repeat-$id.log"
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 scripts/check_viewer_exit.py --extras --log "extra-$id.log"
ROOT="$PWD"
PY="$HOME/miniconda3/envs/robocon_quad_sim/bin/python"
cd reports/viewer_regression
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=egl "$PY" -m pytest -p no:cacheprovider -q --tb=short "$ROOT/tests"
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 ../../run_sim.sh --headless --duration 10 --scene robocon2027 --vx .4 --output-dir "replay-$id"
```

修前组是在尚未更改生产代码时用 --rounds 5 记录的。该脚本以新文件方式打开日志，重跑需使用新名称。事件探针仅在测试子进程中包装 step_control 以准确选择第 4 个控制周期，测试不改策略或物理状态。Xvfb 的墙钟速度依 GLX 环境而异，不能由正常退出推断实时性。直行偏移和训练归档缺失是独立问题，见[原实测报告](../../TEST_REPORT.md)。
