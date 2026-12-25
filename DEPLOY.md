# XZ2 MuJoCo Sim2Sim 部署说明

本机路径为 `/home/tomato/code/robocon_quad_sim`。已存在可用的独立 Conda 环境和只读控制组仓库。以下命令均从本项目根目录执行。所有入口只运行本地仿真，未使用 ROS 节点、实机驱动或电机控制程序。

## 直接启动

```bash
./run_sim.sh                # 仅显示 MuJoCo 窗口
./run_sim.sh --show-depth   # 同时显示 RGB-D 预览
```

默认使用 `inputs/policy.onnx`，从启动区 1 中心 (0,0,0.306) m 朝向 +X 站立。**先点一下 MuJoCo 三维窗口**，不按修饰键，W/S 增减前向速度，A/D 增减横向速度，Q/E 增减左转角速度。每按一次走一个速度档，长按不连发，松开保持。Space 清零指令，仿真继续运行。R 清零并重置机器人及策略历史。关闭 Viewer 退出。

RGB-D 预览和终端不接收遥控，切换窗口不会清零已有指令。暂停操作前请先在三维窗口按 Space。Shift、Ctrl、Alt、Super 组合键交给原生界面，例如 Ctrl+A 仍会对齐视角。J 切换关节显示，滚轮可缩放视图。交互模式按墙钟节拍尝试 50 Hz，不保证实时性。无 DISPLAY 时脚本自动切换为无头模式。

```bash
# 平地，2 秒内从初始状态直接给前进指令
./run_sim.sh --scene flat --headless --duration 2 --vx 0.4
# 与原生 10 秒基准对照，跳过相机
./run_sim.sh --headless --duration 10 --vx 0.4 --no-camera
# 显式切换另一份 ONNX
./run_sim.sh --headless --duration 10 --vx 0.4 --onnx inputs/xz2_him.onnx
# 无机器人场地预览，可单独使用
./run_sim.sh --scene-only --scene stairs --cam-width 64 --cam-height 64
# 独立调整视觉与外参（默认已对齐 XZ2 实机 D435i：424×240、88.8°×58°、0.28m 盲区、STL 顶板前框上沿前12cm/上4cm/下倾20°）
./run_sim.sh --headless --scene flat --obstacles ramp,stairs --cam-mount-x 0.2800 --cam-mount-y 0.0 --cam-mount-z 0.1050 --cam-roll 0 --cam-pitch 20 --cam-yaw 0 --cam-fovy 58 --cam-min-depth 0.28
```

无头默认 6 个仿真秒，时长四舍五入至控制周期，至少 1 步。默认写入 `reports/latest_run/`，可用 `--output-dir` 分开各次结果。闭环生成 run_summary.json，有图像时保存最后一帧 headless_rgbd_last.png。纯场地模式保存 RGB-D 和机身系点云。用 `./run_sim.sh --help` 查看全部参数。

## 在新工作区重建

1. 保留 inputs 内三份文件。third_party 被 Git 忽略，**新克隆需另取机器人资产**。下面脚本只在目标目录不存在时获取并切到指定的上游提交，已有目录只校验版本。

```bash
REF=third_party/Nazarite-mjlab
REV=bbb06a39685ef08670da1c658ae3b29e795f38b7
if [ ! -d "$REF" ]; then
  git clone --no-checkout https://github.com/HAOZI2007/Nazarite-mjlab.git "$REF" &&
    git -C "$REF" checkout --detach "$REV"
fi
git -C "$REF" rev-parse HEAD
test "$(git -C "$REF" rev-parse HEAD)" = "$REV"
git -C "$REF" status --short
sha256sum inputs/*
```

2. 仅在还没有该环境时执行创建。environment.yml 和 requirements.txt 均固定直接依赖版本，二选一即可。本机复用了已建环境，实际版本、GPU 和导入状态见[验证输出](reports/env_verification.json)，未在另一台空白主机重建。

```bash
unset PYTHONPATH
export PYTHONNOUSERSITE=1
"$HOME/miniconda3/bin/conda" env create -f environment.yml
```

也可在独立的 Python 3.10.22 环境内执行 `python -m pip install -r requirements.txt`，并设置 `QUAD_SIM_PYTHON` 为该环境解释器的绝对路径。启动器默认调用 `$HOME/miniconda3/envs/robocon_quad_sim/bin/python`。verify_env.py 专门核验本机约定的环境名和 sm_120 支持。无需修改系统 Python、ROS 2、驱动或 CUDA。PyTorch 使用 cu128 wheel，应用策略推理采用 CPUExecutionProvider。EGL 负责离屏渲染。

## 复现验收

在同一 Bash 会话依次执行。复测会更新 reports 下同名证据，运行时间和推理耗时可能变化。

```bash
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
PY="$HOME/miniconda3/envs/robocon_quad_sim/bin/python"
TRAIN="$PWD/third_party/Nazarite-mjlab/Train/Nazarite"
"$PY" -m pip check
MUJOCO_GL=egl "$PY" scripts/analyze_inputs.py
MUJOCO_GL=egl "$PY" scripts/verify_env.py
set -o pipefail
for policy in policy xz2_him; do
  PYTHONPATH="$TRAIN" MUJOCO_GL=egl "$PY" -m sim2sim.xz2.him.main \
    --headless --scene inputs/Robocon2027.xml --policy "inputs/$policy.onnx" --duration 10 --vx 0.4
done 2>&1 | tee reports/native_sim2sim.log
./run_sim.sh --headless --duration 10 --vx 0.4 --no-camera | tee reports/cli_reference.json
MUJOCO_GL=egl "$PY" -m pytest -q --tb=short | tee reports/pytest.log
MUJOCO_GL=egl "$PY" scripts/run_self_test.py
git diff --exit-code -- inputs
git -C "$TRAIN" status --short
```

控制组原生部署入口可直接使用显式 ONNX，无需启动训练框架。自测脚本输出两份逐拍 CSV、机器可读报告、相机样本、截图、同步视频和控制曲线。平地 36 秒，比赛场地 18 秒。工况与判据详见 [TEST_REPORT.md](TEST_REPORT.md)。

可选窗口检查使用本机现有的 Xvfb、xdotool 和 GLFW。请同时检查程序退出码和八个绑定。下面的退出回归在独立 Linux 会话运行，逐次记录日志到 reports/viewer_regression，已有文件不会被覆盖。--extras 使用独立环境中的 python-xlib 发送关窗消息，并测试中断、异常和本机 NVIDIA GLX。

```bash
set -eo pipefail
run_id=$(date +%Y%m%d-%H%M%S)
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 "$HOME/miniconda3/envs/robocon_quad_sim/bin/python" -B scripts/check_viewer_keys.py --name "keys-$run_id"
scripts/check_viewer.sh 2>&1 | tee "reports/viewer-$run_id.log"
for key in W S A D Q E Space R; do grep -F "[KEY $key]" "reports/viewer-$run_id.log"; done
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 scripts/check_viewer_exit.py --rounds 15 --log "timed-$run_id.log"
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 scripts/check_viewer_exit.py --extras --log "events-$run_id.log"
```

Linux 交互入口使用 MuJoCo 3.17.0 的内部被动加载协议及 Python glfw 2.11.1 的原生回调指针，显式持有本次渲染线程。X11 下 python-xlib 0.33 用于识别跨焦点长按。窗口测试还使用 xset 和 Pillow。升级依赖后请复核 `viewer._Simulate`、`viewer._reload`、GLFW 回调及句柄关闭协议，并重跑[按键和退出回归](reports/keyboard_regression/README.md)。

启动等待上限 10 秒，退出请求和渲染线程回收共用 5 秒等待预算。等待超时或渲染异常会报错。该预算不能强制打断已阻塞的原生调用。单次 Ctrl+C 仍会传播 KeyboardInterrupt，终端通常显示退出码 130。

以下是单独的上游附加检查。当前快照缺训练日志，预期返回非零，详见[上游输出](reports/upstream_tests.log)。不要自行生成缺失的训练配置。

```bash
PYTHONPATH="$TRAIN" MUJOCO_GL=egl "$PY" -m pytest -p no:cacheprovider -q -rs --tb=short \
  "$TRAIN"/sim2sim/tests/{test_keyboard,test_xz2_him}.py 2>&1 | tee reports/upstream_tests.log
```

## 常见问题

- 缺少 xz2.xml 或 STL 时核对上游提交及 `Train/Nazarite/MJCF-Manager/Robots/XZ2/xmls/meshes`。不要替换成其他型号或反向关节模型。
- MuJoCo 3.17.0 提示空前缀可能影响模型另存。原生和本项目均为保留关节名而在内存中组合，不使用另存的合并 MJCF。该编译提示可出现在 MUJOCO_LOG.TXT，和数值发散警告分别记录。
- 使用图形桌面时若会话此前设置了 EGL，可运行 `MUJOCO_GL=glfw ./run_sim.sh --show-depth`。无图形桌面请使用 --headless。仅需物理控制时可加 --no-camera。
- 详细接口参见[运动控制](docs/CONTROL_API.md)和[相机](docs/CAMERA_API.md)。A 方案没有视觉定位或深度策略输入。
