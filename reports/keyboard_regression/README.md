# Viewer 键盘冲突复验 · 2026-12-23

在 Ubuntu 的独立 Xvfb 中，`./run_sim.sh` 与 `./run_sim.sh --show-depth` 均通过。用鼠标点一下 MuJoCo 三维窗口，无修饰键步进调速，松开保持。Space 停止，R 重置。深度预览不控制机器人，切走焦点不会清零原指令。

## 修前和修后

基线为 `2b2a03e7f5deacb7bead07e764d0889dccc474a2`。左图和右图均来自直接启动的真实窗口，在第一次 W 后截取画面中心。两次均实测 vx 指令从 0 增至 0.25 m/s。

| 修前 W 还打开了线框 | 修后 W 仅加速 |
|---|---|
| ![修前](original/cli-depth-w.png) | ![修后](fixed/cli-depth-w.png) |

另见[默认入口修前](original/cli-default-w.png)、[默认入口修后](fixed/cli-default-w.png)、[原始逐键状态](original/results.log)、[修后逐键状态](fixed/results.log)。两种入口的逐键副作用相同。

| 无修饰键 | 遥控动作 | 修前附带的 Viewer 效果 | 修后 |
|---|---|---|---|
| W | vx +0.25 m/s | Wireframe 线框切换 | 只调速 |
| S | vx −0.25 m/s | Shadow 阴影切换 | 只调速 |
| A | vy +0.20 m/s | Auto Connect 自动连接切换 | 只调速 |
| D | vy −0.20 m/s | Static Body 静态物体可见性切换 | 只调速 |
| Q | wz +0.35 rad/s | Camera 相机标记显隐 | 只调速 |
| E | wz −0.35 rad/s | Equality 等式约束标记显隐 | 只调速 |
| Space | 三分量归零 | 本版被动模式未观察到暂停 | 归零，run=1，时间继续增长 |
| R | 清零并重置机器人和历史 | Reflection 反射切换 | 回到控制步 1 一次，渲染不变 |

[本机绑定和源码位置](environment.log)列出 mjRNDSTRING、mjVISSTRING 与原生按键的对应关系。原调用把 `KeyboardTeleop.handle_keycode` 传给 Viewer 的 Python key_callback。它只能收到键码，返回 True 不能阻止同一按键进入内置处理。两种入口都触发，单次按键通常只有一行 KEY 日志。原验收仅数回调，未核对 Viewer 状态。OpenCV 预览聚焦时单按 W 没有运动事件。

## 处理方式及边界

- [按键路由](../../quad_sim/viewer_keys.py)在本次渲染线程构造被动 Viewer，首次轮询前取得当前 GLFW 窗口和原生键盘回调。无修饰的八键初次按下交给遥控，重复及释放由同一分支消费。没有再注册第二个 Python 按键通知。其他键和修饰组合透传，鼠标处理不变。未抢焦点、修改全局快捷键或回写显示状态。
- Xvfb 自动重复开启，延迟 660 ms，频率 25 Hz。一直聚焦时，原版长按 W 1.5 秒已只递增一次，但会改变线框。另复现按住 W 切走再切回，GLFW 失焦合成释放，恢复时把连发当成新按下，原版两次 W 导致 0.50 m/s。修后只产生一次 0.25，松开再按才到 0.50。长按 R 只复位一次。切回后很快松键、在别处松键、切回再按均通过。
- X11 上另开一条只订阅本窗口的连接，按焦点进入时的按键快照及同键同时间戳的释放/按下对识别延续按住的键。该连接不发出运动指令，不监听根窗口。早期尝试仅检查切回瞬间的快照，快速松开会漏掉下次输入，最终实现保留了真实释放事件。关闭时先恢复原回调和关闭连接，再销毁 Viewer，原运行器仍等待渲染线程并在外层关闭相机。
- Shift+W、Ctrl+A、Alt+Q、Super+E、Shift+Space、Shift+R 修前还会触发遥控，修后均无遥控事件及复位。Ctrl+A 仍对齐视角，Super+E 在该 Xvfb 中仍切换 Equality。J 连按两次切换关节显隐并恢复，鼠标滚轮改变相机距离。物理桌面可能会先截获某些组合键。
- 版本固定为 MuJoCo 3.17.0、Python glfw 2.11.1（本机 GLFW 3.4.0）、python-xlib 0.33。使用私有接口，升级须复测。只验证了 Linux X11/Xvfb。原生 Wayland 等非 X11 后端没有跨窗口连发识别，macOS 仍走原有 mjpython 路径，未验证这些平台及真实桌面。未连接硬件。直行漂移与训练归档缺失仍见[原报告](../../TEST_REPORT.md)。

## 复验范围

每组分四个独立 Xvfb。两次原样执行启动器，以 PID 和名称选取可见窗口，用 X11 设置并读取测试焦点，用 xdotool 发键，核对命令日志并截图。另两次使用启动器已有的 QUAD_SIM_PYTHON 选项加只读观测，仍执行真实 CLI、物理闭环和同样的外部输入。探针记录 step_control 返回的命令、步数、时间、Viewer 同步后的显示/渲染标志、标签、面板、运行状态和相机参数。排除正常跟随运动的 lookat 横纵坐标。自动断言每个无修饰键之后的同步样本无附带变化。测试通过 WM_DELETE_WINDOW 关窗。探针在测试关窗前先确认停止额外读数，避免访问已销毁的对象。原版证据来自临时导出的基线，使用相同输入和只读上游，修后另补了 focus-quick-w 分支。

- [定时退出](exit_30.log)在两种模式各跑 15 次，30/30 退出码 0，无超时、残留或异常。[其他退出路径](exit_events.log)关窗 0、SIGINT 130、控制异常 1，错误原样传播，三组均无遗留线程、预览或 Renderer。另一次指定 NVIDIA GLX 环境变量的定时退出为 0，未独立确认驱动选择。
- [本地全量测试](pytest_all.log)46 项通过，7 条原有 MJCF 空前缀提示。[无头闭环](headless.log)执行 10 秒、500 控制步、2000 物理步，[解析结果](run_summary.json)与原 cli_reference.json 相同，另有[RGB-D 末帧](headless_rgbd_last.png)。
- [工作开始时的清单](protected.sha256)与[结束时的校验](environment.log)显示，两次独立验收及上次回归共 158 个文件、3 个原始输入均未变。Git 忽略的项目根 MUJOCO_LOG.TXT 在 10:50:41 追加了一条 123 字节的空前缀警告，来源未确认，原 6642 字节完整。保留现场，未提交该文件。此次仿真和测试均在单独工作目录写日志。

## 可复跑命令

从项目根目录运行。需已有的 Xvfb、xdotool、xset 及 Conda 环境。测试不接入用户桌面。每次使用新的目录和日志名。

```bash
set -eu
id=$(date +%Y%m%d-%H%M%S)
ROOT="$PWD"
PY="$HOME/miniconda3/envs/robocon_quad_sim/bin/python"
clean=(env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8)
"${clean[@]}" "$PY" -B scripts/check_viewer_keys.py --name "keys-$id"
check='from scripts import check_viewer_exit as t; t.OUT=t.ROOT/"reports/keyboard_regression"; raise SystemExit(t.main())'
"${clean[@]}" /usr/bin/python3 -B -c "$check" --rounds 15 --log "timed-$id.log"
"${clean[@]}" /usr/bin/python3 -B -c "$check" --extras --log "events-$id.log"
cd reports/keyboard_regression
"${clean[@]}" MUJOCO_GL=egl PYTHONNOUSERSITE=1 "$PY" -B -m pytest -p no:cacheprovider -q --tb=short "$ROOT/tests"
"${clean[@]}" ../../run_sim.sh --headless --duration 10 --scene robocon2027 --vx .4 --output-dir "headless-$id"
```

需要重现旧版时，可在同一 Bash 中继续执行。--baseline 保留对照记录，跳过修后行为断言。

```bash
cd "$ROOT"
old=$(mktemp -d)
git archive 2b2a03e quad_sim scripts run_sim.sh configs | tar -C "$old" -x
cp scripts/check_viewer_keys.py "$old/scripts/"
ln -s "$ROOT/inputs" "$old/inputs"
ln -s "$ROOT/third_party" "$old/third_party"
(cd "$old" && "${clean[@]}" "$PY" -B scripts/check_viewer_keys.py --name original --baseline)
echo "$old/reports/keyboard_regression/original/results.log"
```
