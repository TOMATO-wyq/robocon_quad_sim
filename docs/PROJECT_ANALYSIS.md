# 项目分析与环境检测报告（A 方案：MuJoCo Sim2Sim 部署）

本文档严格依据本机实测输出、`inputs/` 原始文件（`Robocon2027.xml`、`policy.onnx`、`xz2_him.onnx`）解析结果，以及本机 `/home/tomato/code` 相关仓库只读排查证据编写。所有参数均从实际代码、模型元数据或 ONNX 计算图中提取确认；无法从现有文件中唯一确定的参数均明确标注为**未确认**，绝不凭经验臆造。

可复现分析脚本：`scripts/analyze_inputs.py`，运行后自动输出结构化数据至 `reports/project_analysis.json`。

---

## 1. 主机环境实际检测结果

| 检测项 | 实测值 | 核验命令 / 状态 |
|---|---|---|
| 操作系统 | `Ubuntu 22.04.5 LTS (Jammy Jellyfish)` | `cat /etc/os-release`，内核 `7.3.10-zabbly+ x86_64` |
| CPU | `AMD Ryzen AI 9 HX 370 w/ Radeon 890M`（12 核 24 线程） | `lscpu` |
| 物理内存 | `30 GiB` 可用物理内存（32 GB 标称内存扣除核显显存保留，空闲约 23 GiB，Swap 0 B） | `free -h` |
| 独立显卡 | `NVIDIA GeForce RTX 5060 Laptop GPU`（8151 MiB ≈ 8 GB 显存，Blackwell 架构 `sm_120`，Compute Capability `12.0`） | `nvidia-smi` |
| NVIDIA 驱动 | `595.112.07`（驱动最高支持 CUDA Runtime `13.2`） | `nvidia-smi` |
| CUDA Toolkit | `nvcc V13.0.88`（`/usr/local/cuda-13.0`） | `nvcc --version` |
| ROS 2 环境 | `ROS 2 Humble`（`/opt/ros/humble`） | 注意：默认 shell `PYTHONPATH` 含 `/opt/ros/humble/lib/python3.10/site-packages`，调用独立 Conda 环境时须使用 `env -u PYTHONPATH PYTHONNOUSERSITE=1` 隔离，避免系统包污染 |
| Miniconda | `/home/tomato/miniconda3`（原有环境：`base`、`yolo-dev`、`box_seg_annotation/env`，均未改动） | `conda info --envs` |
| 系统 Python | `/usr/bin/python3`（`Python 3.10.12`）：`mujoco`、`onnx`、`onnxruntime`、`torch` **均未安装**（仅含系统 `numpy`） | `/usr/bin/python3 -c "import ..."` 已验证 |

---

## 2. 原始输入文件与本机相关仓库核查

### 2.1 工作区 `inputs/`（控制组原始文件，只读未修改）

1. **`inputs/Robocon2027.xml`**（`159,136` 字节，SHA256 `...`，`<mujoco model="playground">`）：
   - **确认不含任何机器人模型**：编译后 `nbody=1`（仅 `worldbody`）、`njnt=0`、`nq=0`、`nv=0`、`nu=0`、`nsensor=0`、`ncam=0`。
   - **物理与求解器属性**：`<compiler angle="radian" coordinate="local"/>`，`<option gravity="0 0 -9.81" integrator="RK4"/>`（未显式写 `timestep`，MuJoCo 默认编译为 `0.002 s`）。
   - **几何体统计**：XML 共 `1085` 个 `<geom>` 标签（其中 `<default class="tire_col">` 内含 1 个默认模板，`<worldbody>` 内实际编译 `ngeom=1084` 个几何体）；含 3 个内联顶点网格（`tire_ring_05_mesh`、`tire_ring_06_mesh`、`ramp_10_mesh`），**无外部网格文件依赖、无缺失网格**。
   - **场地元素分布（1084 个 worldbody geom）**：
     - 基础场地：`ground`（1，棋盘格背景 `z=-0.001`）、`arena`（1，14 m × 6 m 黄色主赛场 `x∈[-7,7], y∈[-3,3]`，顶面 `z=0`）、`limit`（11，边界围挡）；
     - 启动区：`start_zone_1_*` 与 `start_zone_2_*`（共 26 个视觉标记 geom；启动区 1 中心 `(0, 0, 0)`，启动区 2 中心 `(-6.2, -2.0, 0.36)`）；
     - 复杂地形：`gravel_*`（532，砾石阵）、`wood_*`（345，木块/斜木桩阵）、`tire_ring_*`（8 个视觉轮胎网格 + 96 个 `class="tire_col"` 碰撞圆柱）、`L_reach_*`（42）、`pit_*`（7）、`stepping_stones_*`（6，梅花桩阵 + 两侧 `platform_02/03`）、`platform_*`（5）、`stairs_*`（2）、`ramp_*`（1）、`high_wall_00`（1）。

2. **`inputs/policy.onnx` 与 `inputs/xz2_him.onnx` 对比分析**：
   - **基础属性**：两文件大小完全一致（均为 `994,298` 字节），导出工具均为 `PyTorch 2.11.0`（ONNX IR v8，Opset 18）。
   - **字节级差异**：前 `4,658` 字节（0-based `0..4657`，定义计算图拓扑与算子节点）完全相同；**从第 4,659 字节（0-based index `4658`）起不同**，全文件共 `813,544` 字节不同；文件尾部的 **20 项 `metadata_props` 键值对 100% 完全相同**。
   - **权重与统计量差异**：两模型的 42 个算子节点结构、输入输出维度、裁剪边界（`onnx::Max_93` / `onnx::Min_94`）完全一致，但图内在线归一化统计量（`obs_normalizer._mean`、`onnx::Div_95`）以及 `estimator_encoder.{0,2,4}`、`mlp.{0,2,4,6}` 共 16 个浮点参数张量全部不同（各层余弦相似度 `0.9198 ~ 0.99999`，末层动作头 `mlp.6.weight` 余弦相似度 `0.9198`、最大绝对权重差 `0.0604`；在 32 组随机输入上动作输出最大绝对差约 `0.50`、平均绝对差约 `0.13`）。
   - **结论**：`policy.onnx` 与 `xz2_him.onnx` 是针对同一台四足机器人 **`xz2`（行者二代）**、采用同一 **HIMLoco（Hybrid Internal Model）** 架构训练出的**不同训练步数/微调检查点**；按主人要求，后续默认加载 `inputs/policy.onnx`，同时兼容切换 `inputs/xz2_him.onnx`。

### 2.2 本机相关目录与参考压缩包只读排查

| 路径 | 核查结果 | 与本任务关系 |
|---|---|---|
| `/home/tomato/code/2027_world_gazebo/gazebo_models/robocon_mujoco/` | 2026-09 旧版独立 Sim2Sim 示例（`dog_robocon.xml` + `model_3400.onnx` + `play_robocon.py` + `dog.yaml`） | **非 `xz2` 模型**：其关节名为 `*_calf_joint`（`xz2` 为 `*_shank_joint`），左右腿关节轴正负相反，PD 为 `Kp=40, Kd=1.0`，策略输入为 `276` 维（46×6，含 `height_cmd`、无 `phase`、图内无 `obs_normalizer`）。不能冒充 `xz2` 本体，但印证了团队沿用 HIMLoco + MuJoCo `FL, FR, RR, RL` 顺序及 `50 Hz`（`dt=0.005, decimation=4`）的技术体系 |
| `/home/tomato/code/gouzi_dev/` | 机器狗感知仓库（MID-360 FAST-LIO2、`lidar_depth` 64×64、`d435i_depth` 120×64 米制深度图 + PROOF 双帧预处理） | 不含四足本体 URDF/MJCF 或 RL 控制器，但提供了视觉组实机 D435i 深度参数规范（`near=0.1~0.2m`、`far=2.0~3.0m`、标称 FOV `87°×58°`、`64×64` / `120×64`） |
| `/home/tomato/code/gouzi_vision/` | ROS 2 障碍赛导航状态机与 `quadruped_step_mapper`（串口步长映射） | 上层导航/串口通信代码，不含 `xz2` URDF/MJCF 或关节级 RL 部署代码 |
| `/home/tomato/code/local_heightmap/` | ROS 2 局部高程图包（支持 ZED / D435i 点云转机体前方 1.5m×1.0m 高程图） | 明确了机体系约定（`+X` 前、`+Y` 左、`+Z` 上，世界系 `+Z` 逆重力向上），不含机器人 URDF |
| `/home/tomato/code/elevation_mapping_ws/` | 上游 `elevation_mapping_cupy` 参考源码 | 仅作算法参考，不含机器人本体模型 |
| `.../2026-12/proof-loco-main.zip` & `PROOF.pdf` | CoRL 2026 论文 *PROOF* 官方训练代码（IsaacLab 3.0 + LocoLab + Z_RL，机器人为 **Unitree Go2** `FL_calf_joint` + D435i 支架 URDF，10 帧历史 + CNN + GRU/RSSM + OOD 门控） | **不是控制组训练 `policy.onnx` 的仓库**（框架、机器人、关节名、历史帧数、网络结构均不同）；视觉组在 `gouzi_dev` 中参考其视觉分支为未来 C 方案做准备 |

---

## 3. RL 策略推理规范精确还原（基于 `policy.onnx` / `xz2_him.onnx`）

### 3.1 计算图结构（42 个算子节点）

```text
obs_history [B, 282]
  ├─► Max/Min 按维裁剪：每帧 [0:35] ∈ [-100, 100]，[35:47] ∈ [-10, 10]
  └─► obs_normalizer: (clipped - _mean[1,282]) / std[1,282]  ──► norm_obs [B, 282]
        ├──► Slice [0:47] 取当前最新帧 ─────────────────────────► curr_obs [B, 47]
        └──► estimator_encoder (282 → 128 → ELU → 64 → ELU → 19)
               ├──► Slice [0:3] 估计机身线速度 ─────────────────► v_hat [B, 3]
               └──► Slice [3:19] + ReduceL2 单位球面归一化 ─────► z_hat [B, 16]
                      │
                      ▼
             Concat([curr_obs(47), v_hat(3), z_hat(16)]) ──────► [B, 66]
               └──► Actor MLP (66 → 512 → ELU → 256 → ELU → 128 → ELU → 12)
                      └──► Clip(-10.0, 10.0) ──────────────────► actions [B, 12]
```

### 3.2 关键参数确认表

| 参数类别 | 参数名 | 数值 / 定义 | 确认状态与依据 |
|---|---|---|---|
| 输入张量 | `obs_history` | `float32 [batch, 282]`（`6` 帧 × `47` 维/帧） | **已确认**（ONNX Input & `him_history_size=6`, `him_frame_size=47`） |
| 历史帧顺序 | `him_export_history_order` | `frame_major_current_first`：`[obs(t), obs(t-1), ..., obs(t-5)]`，`obs_history[:, 0:47]` 为最新当前帧 | **已确认**（ONNX metadata + `Slice_2[0:47]` 算子双重验证） |
| 输出张量 | `actions` | `float32 [batch, 12]`，图内末尾已自带 `Clip(-10.0, 10.0)` | **已确认**（ONNX Output & `Clip_1`, `him_action_clip=10.0`） |
| 观测归一化 | 图内 `obs_normalizer` | 各观测项外部 `observation_terms_scale = [1,1,1,1,1,1,1]`（均用原始物理单位输入，由 ONNX 内部 `(x - mean) / std` 自动归一化） | **已确认**（ONNX metadata + `obs_normalizer._mean` / `Div_95` 物理量纲核验） |
| 关节顺序（12 DoF） | `joint_names` | `FL_hip_joint, FL_thigh_joint, FL_shank_joint,` `FR_hip_joint, FR_thigh_joint, FR_shank_joint,` `RR_hip_joint, RR_thigh_joint, RR_shank_joint,` `RL_hip_joint, RL_thigh_joint, RL_shank_joint`（顺时针 `FL→FR→RR→RL`） | **已确认**（ONNX metadata `joint_names`） |
| 默认关节角（rad） | `default_joint_pos` | `FL: [0.000, 0.978, -1.849]`，`FR: [0.000, 0.978, -1.837]`，`RR: [0.000, 0.978, -1.849]`，`RL: [0.000, 0.978, -1.841]` | **已确认**（ONNX metadata `default_joint_pos`） |
| PD 刚度 $K_p$ | `joint_stiffness` | 每腿 `[32.5, 32.5, 35.5]` N·m/rad（12 维：`32.5, 32.5, 35.5 × 4`） | **已确认**（ONNX metadata `joint_stiffness`） |
| PD 阻尼 $K_d$ | `joint_damping` | 每腿 `[1.9, 1.9, 1.8]` N·m·s/rad（12 维：`1.9, 1.9, 1.8 × 4`） | **已确认**（ONNX metadata `joint_damping`） |
| 动作缩放 | `action_scale` | 全部 12 关节均为 `0.250`；目标角 $q_{\text{des}} = q_{\text{default}} + 0.25 \cdot a$ | **已确认**（ONNX metadata `action_scale`） |
| 上一步动作定义 | `him_last_action` | `clipped_policy_action_before_joint_scale_and_offset`（裁剪至 `[-10, 10]` 后、乘 `0.25` 与加默认角之前的原始策略输出） | **已确认**（ONNX metadata `him_last_action`） |
| 仿真步长与分频 | `sim_dt` / `decimation` / 策略频率 | ONNX 未嵌入该字段 | **未确认**（需控制组训练配置确认；行业及本机前代 HIMLoco 常规值为 `50 Hz`，如 `0.002s × 10` 或 `0.005s × 4`） |
| 步态相位参数 | `phase`（单帧 `[9:11]`，2 维） | 归一化 `std ≈ [0.7015, 0.7009] ≈ 1/√2` 且 6 帧均值呈二维旋转正余弦特征，但具体步态周期 $T$（Hz）、初相及零速站立时是否冻结/置零未嵌入 ONNX | **未确认**（需控制组训练/部署代码确认） |
| 速度指令范围 | `command`（`twist`，单帧 `[6:9]`，3 维） | 物理单位 `[vx(m/s), vy(m/s), wz(rad/s)]`（训练分布均值 `[0.182, 0.001, 0.011]`，标准差 `[0.549, 0.468, 0.391]`），但精确采样上下界与死区未嵌入 ONNX | **未确认**（需控制组训练配置确认） |
| 机器人本体动力学 | `xz2` URDF/MJCF | 连杆几何、质量惯量、关节轴方向、关节位置限位、电机峰值力矩限幅 | **未确认 / 缺失文件**（本机未找到 `xz2` URDF/MJCF） |

### 3.3 单帧 47 维观测向量精确切片表

| 切片索引 | 字段名 (`observation_names`) | 维度 | 物理含义与坐标系 | 缩放 (`scale`) | 裁剪范围 (`clip`) | `policy.onnx` 第 0 帧归一化均值 / 标准差摘要 |
|---|---|---:|---|---:|---|---|
| `[0:3]` | `base_ang_vel` | 3 | 机体系角速度 $(\omega_x, \omega_y, \omega_z)$ (rad/s) | `1.0` | `[-100, 100]` | `mean ≈ [0.001, 0.000, -0.002]`, `std ≈ [0.703, 0.544, 0.455]` |
| `[3:6]` | `projected_gravity` | 3 | 重力单位向量在机体系投影 $R_{WB}^T [0,0,-1]^T$ | `1.0` | `[-100, 100]` | `mean ≈ [-0.011, -0.004, -0.991]`, `std ≈ [0.122, 0.097, 0.044]` |
| `[6:9]` | `command` (`twist`) | 3 | 机体系期望速度 $(v_x, v_y, \omega_z)$ (m/s, m/s, rad/s) | `1.0` | `[-100, 100]` | `mean ≈ [0.182, 0.001, 0.011]`, `std ≈ [0.549, 0.468, 0.391]` |
| `[9:11]` | `phase` | 2 | 步态周期相位二维向量（正余弦时钟） | `1.0` | `[-100, 100]` | `mean ≈ [0.007, 0.004]`, `std ≈ [0.702, 0.701]` |
| `[11:23]` | `joint_pos` | 12 | 相对默认关节角偏差 $q - q_{\text{default}}$ (rad)，按 `joint_names` 排序 | `1.0` | `[-100, 100]` | `mean ∈ [-0.191, +0.115]`, `std ∈ [0.172, 0.304]` |
| `[23:35]` | `joint_vel` | 12 | 关节角速度 $\dot{q}$ (rad/s)，按 `joint_names` 排序 | `1.0` | `[-100, 100]` | `mean ∈ [-0.013, +0.007]`, `std ∈ [1.987, 4.084]` |
| `[35:47]` | `actions` | 12 | 上一控制步裁剪至 `[-10, 10]` 后的原始策略动作，按 `joint_names` 排序 | `1.0` | `[-10, 10]` | `mean ∈ [-0.796, +0.345]`, `std ∈ [0.836, 1.673]` |

---

## 4. 缺失文件与待控制组提供清单

为确保 `inputs/policy.onnx`（`xz2` 策略）在 MuJoCo 中实现物理严格一致的闭环 Sim2Sim 部署，绝不伪造机器人动力学参数，需向控制组索取以下文件（或直接提供训练/部署 GitHub 仓库）：

1. **`xz2` 机器人本体模型文件（核心必需）**：
   - MuJoCo MJCF（如 `xz2.xml`）或 URDF（如 `xz2.urdf`）及配套 `meshes/` 目录下的全部 `.STL` / `.dae` / `.obj` 网格文件。
   - **用途**：确定包含 `FL_shank_joint` 等 12 个关节的精确连杆长度、质量与惯性张量、各关节旋转轴正方向、关节位置限位、足端碰撞体半径/摩擦系数及电机力矩上限（`ctrlrange` / `actuatorfrcrange`）。
2. **训练环境或 Sim2Sim 部署配置文件（关键运行时参数）**：
   - 训练任务配置（如 `mjlab` / `IsaacLab` 的 `env_cfg.py`、`agent_cfg.py` 或导出目录的 `params/env.yaml`）或既有 `play_mujoco.py` 脚本。
   - **用途**：
     1. 确认物理仿真步长 `sim.dt` 与控制分频 `decimation`（策略控制频率 Hz）；
     2. 确认 2 维 `phase` 观测（索引 `[9:11]`）的步态频率/周期 $T$、`[sin, cos]` 顺序及零速站立时的相位行为；
     3. 确认 `twist` 速度指令 $(v_x, v_y, \omega_z)$ 的有效训练区间与零速死区阈值。
