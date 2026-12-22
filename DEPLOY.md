# 环境部署与一键运行指南 (`DEPLOY.md`)

本文档说明如何在不改动系统 Python、ROS 2 Humble、NVIDIA 驱动、系统 CUDA 及其他 Conda 环境的前提下，独立部署并运行 ROBOCON 四足机器人强化学习运动控制 MuJoCo Sim2Sim 系统（A 方案）。

---

## 1. 已验证主机硬件与系统基线

- **操作系统**：Ubuntu 22.04.5 LTS (`x86_64`, Kernel `7.3.10-zabbly+`)
- **CPU / 内存**：AMD Ryzen AI 9 HX 370（12C/24T），32 GB 内存（30 GiB 可用）
- **GPU / 驱动**：NVIDIA GeForce RTX 5060 Laptop GPU（8 GB，Blackwell 架构 `sm_120`，Compute Capability `12.0`），驱动 `595.112.07`，系统 `nvcc` `13.0.88`
- **ROS 2**：`/opt/ros/humble`（保持原样，不修改）
- **Miniconda**：`/home/tomato/miniconda3`（系统 `/usr/bin/python3` 保持干净，未安装 `mujoco`/`onnx`/`torch`）

---

## 2. 独立 Conda 环境安装步骤与排障说明

### 2.1 一键创建独立环境

```bash
cd /home/tomato/code/robocon_quad_sim

# 方式 A：通过 conda-forge 创建纯净 Python 3.10 环境并按 requirements.txt 安装（推荐，已实测）
/home/tomato/miniconda3/bin/conda create -n robocon_quad_sim -c conda-forge --override-channels python=3.10 -y
env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  /home/tomato/miniconda3/envs/robocon_quad_sim/bin/pip install -r requirements.txt

# 方式 B：使用 environment.yml 创建
/home/tomato/miniconda3/bin/conda env create -f environment.yml -c conda-forge --override-channels
```

### 2.2 实际部署中排查并解决的三个关键环境问题

1. **Anaconda 默认频道 ToS 非交互阻塞 (`CondaToSNonInteractiveError`)**：
   - 现象：直接运行 `conda create` 会因 `repo.anaconda.com/pkgs/main` 未交互签署商业条款报错退出。
   - 解决：显式指定开源频道 `-c conda-forge --override-channels`，无需修改用户全局 `~/.condarc`。
2. **ROS 2 Humble `PYTHONPATH` 跨环境污染**：
   - 现象：宿主机默认 shell 加载了 `/opt/ros/humble/setup.bash`，导致 `PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:...` 注入 Conda Python，引发系统 `numpy`/`setuptools` 与虚拟环境包混用。
   - 解决：所有安装与运行入口（包括 `./run_sim.sh`）均自动执行 `unset PYTHONPATH` 与 `export PYTHONNOUSERSITE=1`，实现 100% 路径隔离。
3. **RTX 5060 Laptop (Blackwell `sm_120`) PyTorch 架构支持**：
   - 现象：旧版 CUDA 11.8 / 12.1 / 12.4 预编译的 PyTorch 不含 `sm_120` 核函数，在 RTX 5060 上执行 GPU 张量运算会报错。
   - 解决：固定采用 `--extra-index-url https://download.pytorch.org/whl/cu128` 安装 `torch==2.7.1+cu128`（内含 `['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120', 'compute_120']`），实测 GPU 核函数与 EGL 离屏渲染全部正常。

### 2.3 运行环境完整性验证

```bash
chmod +x run_sim.sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  /home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/verify_env.py
```

该脚本会自动检验 Python 路径隔离、RTX 5060 `sm_120` CUDA 算子执行、MuJoCo `3.17.0` EGL 离屏 RGB/米制深度几何校准（1.500 m 标准靶面误差 `< 1 mm`）、`inputs/Robocon2027.xml` 加载及 `inputs/policy.onnx` / `inputs/xz2_him.onnx` 1000 次前向推理延迟，并将结果写入 [reports/env_verification.json](file:///home/tomato/code/robocon_quad_sim/reports/env_verification.json)。

---

## 3. 原训练框架与 MuJoCo Sim2Sim 的关系及迁移说明

根据对 `inputs/policy.onnx` 与 `inputs/xz2_him.onnx` 的解析（详见 [docs/PROJECT_ANALYSIS.md](file:///home/tomato/code/robocon_quad_sim/docs/PROJECT_ANALYSIS.md)）：
- **上游训练环境**：策略由 `PyTorch 2.11.0` 导出，采用 **HIMLoco（Hybrid Internal Model）** 算法与 `mjlab` / `IsaacLab` 风格管理器导出格式（携带完整 `metadata_props` 与图内 `obs_normalizer`）。训练阶段在大规模 GPU 并行仿真器中完成，**本仓库不进行任何重新训练**，直接加载控制组导出的 ONNX 策略做前向推理。
- **Sim2Sim 迁移对齐关键点**：
  1. **归一化对齐**：图内已编译 `Max/Min` 裁剪与 `obs_normalizer`（`(obs - mean) / std`），且 `observation_terms_scale = [1,1,1,1,1,1,1]`，因此 MuJoCo 侧必须直接输入**原始物理量纲**（`rad/s`、`m/s`、`rad`），严禁重复乘以旧版 `0.25` / `0.05` 外部缩放因子；
  2. **历史帧顺序对齐**：严格遵循 `frame_major_current_first`，最新帧置于 `obs_history[0, 0:47]`；
  3. **关节映射对齐**：通过 `mj_name2id` 按 ONNX `joint_names`（顺时针 `FL, FR, RR, RL`，小腿关节名为 `*_shank_joint`）动态绑定 `qpos`、`qvel` 与 `<motor>` 执行器索引，消除不同仿真器默认关节重排（如 IsaacGym 按字典序重排 `FL, FR, RL, RR`）带来的错位隐患；
  4. **执行器对齐**：在每个物理步（如 `500 Hz`）按 ONNX 内嵌的 $K_p = [32.5, 32.5, 35.5]$、$K_d = [1.9, 1.9, 1.8]$ 实时闭环计算关节 PD 力矩 $\tau = K_p(q_{\text{des}} - q) - K_d\dot{q}$ 驱动 MuJoCo 刚体动力学。

---

## 4. 一键启动与常用命令

### 4.1 接入控制组 `xz2` 机器人本体后的完整闭环运行

将控制组提供的 `xz2` MJCF 模型及 `meshes/` 放入 `assets/robots/xz2/xz2.xml`（或通过 `--robot` 指定路径）后：

```bash
# 1. 启动 ROBOCON 2027 比赛场地 + MuJoCo 3D 交互窗口 + 键盘遥控 (W/S/A/D/Q/E/Space/R)
./run_sim.sh --scene robocon2027 --show-depth

# 2. 在平地场景测试策略站立与指令跟踪
./run_sim.sh --scene flat

# 3. 叠加专项扩展地形（独木桥 / 斜坡 / 楼梯 / 梅花桩 / 跨栏）
./run_sim.sh --scene flat --obstacles ramp,stairs,stepping_stones

# 4. 切换对比另一份策略权重 xz2_him.onnx
./run_sim.sh --onnx inputs/xz2_him.onnx --scene flat

# 5. 无头模式（服务器 / CI / 自动化指标录制）
./run_sim.sh --headless --scene flat --vx 0.5 --duration 8.0
```

### 4.2 无需机器人本体的场地与独立前向深度相机测试模式

在等待控制组提供 `xz2.xml` 本体期间，可直接使用 `--scene-only` 验证比赛场地组合、各扩展障碍地形、可配置前向深度相机渲染及 3D 点云反投影：

```bash
# 在 ROBOCON 2027 赛场采集 RGB-D 伪彩图与机体系 3D 点云
./run_sim.sh --scene-only --scene robocon2027 --cam-width 320 --cam-height 240 --cam-pitch 25

# 自定义相机分辨率（如 C 方案 64x64）、安装高度与 FOV
./run_sim.sh --scene-only --scene stepping_stones --cam-width 64 --cam-height 64 --cam-mount-z 0.15 --cam-fovy 58
```

### 4.3 运行自动化单元测试与验收自测套件

```bash
# 运行模块契约单元测试
env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  /home/tomato/miniconda3/envs/robocon_quad_sim/bin/pytest -v

# 运行脚本化自测并输出日志、截图与指标到 reports/
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl \
  /home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/run_self_test.py
```
