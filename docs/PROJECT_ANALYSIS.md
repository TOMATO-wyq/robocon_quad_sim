# XZ2 HIM 任务、模型和参数来源

使用控制组提供的 [Nazarite-mjlab](https://github.com/HAOZI2007/Nazarite-mjlab/tree/bbb06a39685ef08670da1c658ae3b29e795f38b7) 版本 `bbb06a39685ef08670da1c658ae3b29e795f38b7`。在独立环境运行 `python scripts/analyze_inputs.py` 会重新生成[主机、仓库、编译模型、ONNX 数值对比](../reports/project_analysis.json)。其中 source_literals 由 Python AST 静态提取，训练文件无需导入。下文控制组路径默认相对 `Train/Nazarite/`。

## 环境和仓库

- 本机 Ubuntu 22.04.5、内核 7.3.10-zabbly+、系统可见总内存 30 GiB（未读取内存条标称容量）、RTX 5060 Laptop，nvidia-smi 报告 8151 MiB、计算能力 12.0、驱动 595.112.07，nvcc 13.0.88。ROS 2 Humble 的 CLI 和 deb 包均存在。Miniconda 在 `/home/tomato/miniconda3`。系统 Python 3.10.12 隔离检查无法导入 mujoco、onnx、onnxruntime、torch。
- `mjlab/pyproject.toml` 为 mjlab 1.6.0，依赖 MuJoCo 与 mujoco-warp 均 ~=3.11.0、warp-lang >=1.14、torch >=2.7 和本地 RSL-RL。训练端采用 MuJoCo-Warp 批量环境和 Isaac Lab 风格 API。外层 pyproject 指定 cu128、onnxruntime >=1.19、evdev >=1.9.2、pynput >=1.8.2。独立 Sim2Sim 用原生 MuJoCo 3.17.0、CPU ONNX Runtime，未在此环境安装全套训练依赖。
- `Nazarite-src/nazarite/tasks/xz2/__init__.py` 注册 XZ2 HIM 任务，`HIM/xz2/rl_cfg.py` 配置 HIM 和 PPO，`env_cfg.py` 定义平地、金字塔楼梯、随机网格、梯形坡、高墙、窄楼梯和窄坡。训练可加入噪声、0–2 控制步观测延迟和 0–3 物理步执行器延迟，部分地形由 course.py 生成受限指令。原生 `sim2sim/xz2/him/main.py` 及本部署直接接收速度，均不注入上述训练扰动。训练与独立部署并非同一环境。
- 根目录 `Sim2Real/deployment` 是 C++17 50 Hz 部署，依赖串口、IMU、手柄等，`Real2Sim` 用于系统辨识。本次只读查看目录与文档，未编译、启动或连接实机。当前 Git 快照未发现 gitlink、.gitmodules、LFS 指针或跟踪的 .pt/.pth/.onnx。默认 `logs/rsl_rl/xz2_him_complex/2026-12-17_18-51-21/model_86000.pt` 缺失，使用显式 ONNX 路径不依赖它。

## 原始文件和模型判断

`inputs/Robocon2027.xml` 与 `sim2sim/assets/Robocon2027.xml` SHA-256 相同。XML 共 1085 个 geom 标签，其中一个为默认模板。实际编译 1084 个 geom（含 gravel 532、wood 345），只有 world，nq、nu 都为零，无机器人。原场地声明 RK4，组合时按 XZ2IO 覆盖求解器选项。

`MJCF-Manager/Robots/XZ2/xmls/xz2.xml` 配套 19 个 STL，编译含 world 共 20 个 body，质量 16.701 kg，浮动基座 joint_0 和 12 个铰链，nq=19、nv=18。髋沿局部 +X，大腿和小腿沿局部 +Y，沿用原轴和限位，不取反。单位 rad，左髋约 [-0.5236,1.0472]，右髋 [-1.0472,0.5236]，前大腿 [-1.5708,1.5708]，后大腿 [-1.5708,2.6180]，小腿 [-2.7227,-0.6894]。模型自带 imu_ang_vel、imu_acc、imu_quat、frame_pos 和 imu_lin_vel，无相机。机身上的 mid360 几何模型不等同于激光数据流。

两份 ONNX 各 994298 字节，PyTorch 2.11.0 导出，IR 8、opset 18，20 项元数据与节点列表相同。从第 4659 字节起共 813544 字节不同。18 个初始化张量中仅两项裁剪边界相同，归一化均值和除数、编码器和 MLP 的权重及偏置均不同。固定种子 42 的 32 组随机输入动作平均绝对差 0.80184，最大 7.44285。该探针只说明输出不同。两份模型都通过原生入口实际推理，见[原生运行日志](../reports/native_sim2sim.log)。

**未确认两份权重的训练批次、轮次及先后关系。** 两者均写 run_path=local。实机目录 models/README.md 中同名 xz2_him.onnx 的 SHA-256 以 c8d942 开头，本次两份分别以 6e5560、018062 开头，均不匹配。任务选择依据为观测、关节、默认角、PD、动作尺度和原生部署测试。若需精确溯源，请控制组提供每份哈希对应的训练提交、run 配置和导出记录或 checkpoint。

## 推理和控制

| 参数项 | 本次部署值 | 代码与模型证据来源 |
|---|---|---|
| **RL 任务与算法** | `Nazarite-HIM-Complex-Terrain-XZ2`（HIMLoco：历史编码器估计线速度 $\hat{v}\in\mathbb{R}^3$ + 球面归一化隐变量 $\hat{z}\in S^{15}$ + Actor MLP） | `Nazarite-src/nazarite/HIM/xz2/env_cfg.py` & ONNX 计算图 |
| **仿真步长 `sim.dt`** | **`0.005 s`**（物理频率 **200 Hz**，`IMPLICITFAST` 积分器，`PYRAMIDAL` 摩擦锥，`iterations=10, ls_iterations=20`） | `env_cfg.py:89` (`XZ2_HIM_PHYSICS_DT=0.005`) & `sim2sim/xz2/him/main.py:67,97-101` |
| **控制分频 `decimation`** | **`4`** → 策略控制周期 **`0.020 s`（50 Hz）** | `env_cfg.py:90` (`XZ2_HIM_DECIMATION=4`) & `sim2sim/xz2/him/main.py:68-69` |
| **输入 / 输出维度** | 输入 `obs_history`: `float32 [batch, 282]`（`6` 帧 × `47` 维）；输出 `actions`: `float32 [batch, 12]`（图内末尾 `Clip(-10, 10)`） | ONNX 图输入输出 & `metadata_props` |
| **历史帧排列与首帧初始化** | `frame_major_current_first`：`[obs(t), obs(t-1), ..., obs(t-5)]`；**Reset 后首步用第 1 帧复制填满全部 6 帧历史** | ONNX `him_export_history_order` & `sim2sim/shared/him/observation.py:48-52` |
| **单帧 47 维观测顺序** | `[0:3]` `base_ang_vel` (`imu_ang_vel`, rad/s)<br>`[3:6]` `projected_gravity` ($R_{WB}^T[0,0,-1]^T$)<br>`[6:9]` `command` (`[vx, vy, wz]`，m/s, m/s, rad/s)<br>`[9:11]` `phase` (`[sin(2πφ), cos(2πφ)]`)<br>`[11:23]` `joint_pos` ($q - q_{\text{default}}$, rad)<br>`[23:35]` `joint_vel` ($\dot{q}$, rad/s)<br>`[35:47]` `actions`（上一控制步裁剪至 `[-10,10]` 的策略输出） | ONNX `observation_names` & `sim2sim/shared/him/observation.py` & `sim2sim/shared/observation.py` |
| **观测缩放与归一化** | 外部 `observation_terms_scale` 全为 `1.0`；裁剪（前 35 维 `±100`，后 12 维动作 `±10`）与固定归一化 `(x - obs_normalizer._mean) / onnx::Div_95` **已内置于 ONNX 图前 4 个节点** | ONNX Nodes `0..3` & `sim2sim/shared/him/policy.py:45-48,96` |
| **步态相位 `phase` 规则** | 周期 **`T = 0.6 s`**；每控制步推进 `φ = (φ + 0.02 / 0.6) % 1.0`；**当 `\|\|[vx, vy, wz]\|\|_2 < 0.1`（静止站立）时输出 `[0.0, 0.0]`**，否则输出 `[sin(2πφ), cos(2πφ)]` | `env_cfg.py:79,87` & `common/mdp/observations.py:12-26` & `sim2sim/shared/him/observation.py:36-42,55-56` |
| **速度指令 `twist` 范围** | **`vx ∈ [-1.0, 1.0] m/s`**，**`vy ∈ [-1.0, 1.0] m/s`**，**`wz ∈ [-1.0, 1.0] rad/s`** | `env_cfg.py:573-578` & `sim2sim/xz2/him/main.py:159-161,263` |
| **关节顺序（12 DoF）** | `FL → FR → RR → RL`，每腿 `hip → thigh → shank`：<br>`FL_hip_joint, FL_thigh_joint, FL_shank_joint, FR_hip_joint, FR_thigh_joint, FR_shank_joint, RR_hip_joint, RR_thigh_joint, RR_shank_joint, RL_hip_joint, RL_thigh_joint, RL_shank_joint` | ONNX `joint_names` & `xz2.xml` & `sim2sim/xz2/him/main.py:27-31` |
| **初始出生位姿与默认关节角 `DEFAULT_Q`** | 出生位置 `(0.0, 0.0, 0.306) m`，朝向 `+X` (`quat=[1,0,0,0]`)；<br>`DEFAULT_Q`（用于 reset `qpos` 与计算观测 `q - DEFAULT_Q`）：<br>`FL: [0.0, 0.97798, -1.84901]`，`FR: [0.0, 0.97798, -1.83671]`，<br>`RR: [0.0, 0.97798, -1.84941]`，`RL: [0.0, 0.97798, -1.84096]` | `xz2_cfg.py:128-149` & ONNX `default_joint_pos`（四舍五入至 3 位小数完全一致） |
| **动作缩放与静态负载预补偿偏置 `ACTION_OFFSET`** | `action_scale = 0.25`（全 12 关节）；<br>伺服目标 **`target_q = ACTION_OFFSET + 0.25 * action`**（含静态重力承重 PD 补偿）：<br>`FL: [-0.087352, 0.983335, -1.660784]`，`FR: [0.079653, 0.980668, -1.664093]`，<br>`RR: [0.078949, 0.984251, -1.673540]`，`RL: [-0.085212, 0.981507, -1.655811]` | `env_cfg.py:129-162,524-533` & `sim2sim/xz2/him/main.py:49-66,266` |
| **PD 增益、输出惯量与扭矩限幅** | MuJoCo 内置隐式位置伺服（`BuiltinPositionActuator`）：<br>- 髋 / 大腿：$K_p = 32.5\text{ N}\cdot\text{m/rad}$，$K_d = 1.9\text{ N}\cdot\text{m}\cdot\text{s/rad}$<br>- 小腿：$K_p = 35.5\text{ N}\cdot\text{m/rad}$，$K_d = 1.8\text{ N}\cdot\text{m}\cdot\text{s/rad}$<br>- 单关节扭矩上限：`±31.7 N·m`；输出轴等效惯量 `armature = 0.025392063 kg·m²` | ONNX `joint_stiffness` / `joint_damping` & `xz2_cfg.py:17-18,59-95` & `sim2sim/xz2/him/main.py:82-95` |


ONNX 中的除数已经固定，PT 分支中 `std + 1e-2` 仅作实现参考。编码器由 282→128→64→19，前三维与 L2 归一化的后 16 维拼接当前帧，MLP 为 66→512→256→128→12。训练目录 HIM/xz2/README.md 简写 Kp 为 32/35，实际配置、ONNX 和原生 XZ2IO 均为 32.5/35.5。原始 XML 自带的低增益伺服由内存中的执行器替换。

## 本机排查

在仓库根目录可用以下只读命令复查候选模型。相邻感知工程未检出匹配的 XZ2 定义。2027_world_gazebo 的 dog_robocon.xml 使用 calf 关节，右腿部分轴向反向，model_3400.onnx 输入为 276。微信目录 proof-loco-main.zip 的 README 和资产显示 IsaacLab 3.0 和 Unitree Go2，未用于本次部署。

```bash
rg -l 'FL_shank_joint|xz2_him' ../{gouzi_dev,gouzi_vision,local_heightmap,2027_world_gazebo,elevation_mapping_ws}
rg --files ../{gouzi_dev,gouzi_vision,local_heightmap,2027_world_gazebo,elevation_mapping_ws} -g '*.urdf' -g '*.onnx'
python -c 'import onnx; print(onnx.load("../2027_world_gazebo/gazebo_models/robocon_mujoco/model_3400.onnx").graph.input[0])'
unzip -Z1 ~/文档/xwechat_files/*/msg/file/2026-12/proof-loco-main.zip | grep -Ei 'go2|xz2|d435'
```
