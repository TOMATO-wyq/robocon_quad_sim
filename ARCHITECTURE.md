# 系统架构设计文档 (`ARCHITECTURE.md`)

本文档说明 ROBOCON 四足机器人强化学习运动控制 MuJoCo Sim2Sim 部署系统（A 方案）的模块划分、控制闭环数据流、视觉与真值解耦隔离设计，以及当前问题与后续演进建议。

---

## 1. 总体分层架构

系统遵循**“只读保护上游资产、控制与视觉严格解耦、真值仅限评估隔离、机器人与场地独立组合”**四大原则：

```mermaid
flowchart TD
    subgraph ReadonlyInputs["只读原始输入 (inputs/)"]
        ONNX["policy.onnx / xz2_him.onnx\n(内嵌 20 项 metadata + obs_normalizer)"]
        ARENA["Robocon2027.xml\n(1084 个赛场几何体，无机器人)"]
    end

    subgraph SceneLayer["独立场地与本体组合层 (quad_sim.scene_manager)"]
        FLAT["assets/scenes/flat_ground.xml"]
        EXT["扩展地形注册表\n独木桥 / 斜坡 / 楼梯 / 梅花桩 / 跨栏"]
        ROBOT["assets/robots/xz2/xz2.xml\n(独立机器人本体模型)"]
        COMP["SceneComposer\n(内存无损合并 MJCF + 动态挂载前向相机)"]
    end

    subgraph ControlLoop["RL 运动控制闭环 (A 方案，50 Hz 策略 + 500 Hz PD)"]
        CTRL["MotionController & KeyboardTeleop\nset_command(vx, vy, wz) | W/S/A/D/Q/E/Space/R"]
        IMU["ImuReader\n(角速度 ω_B + 重力投影 g_B，同步时间戳)"]
        POL["HIMLocoPolicy\n(6×47 帧主序缓存 -> ONNX 推理 -> 期望关节角)"]
        PD["关节名对齐 PD 力矩控制器\nτ = Kp(q_des - q) - Kd·dq"]
        MJ["MuJoCo 物理引擎 (mj_step)"]
    end

    subgraph VisionEval["独立解耦视觉与离线评估层 (quad_sim.vision)"]
        CAM["ForwardDepthCamera\n(RGB + 米制深度 + 内外参 + 3D 点云 + 64×64 C方案预留)"]
        GT["GroundTruthEvaluator\n(FOR_EVALUATION_ONLY=True，显式构造门禁隔离)"]
    end

    ARENA --> COMP
    FLAT --> COMP
    EXT --> COMP
    ROBOT --> COMP
    COMP --> MJ

    ONNX --> POL
    CTRL -->|"twist (vx, vy, wz)"| POL
    MJ -->|"关节 q, dq"| POL
    MJ --> IMU -->|"ω_B, g_B"| POL
    POL -->|"q_target [12]"| PD -->|"关节力矩 ctrl"| MJ

    MJ -->|"时间同步采样"| CAM
    MJ -.->|"仅限自测报告统计"| GT
```

---

## 2. 核心模块职责说明

| 模块文件 | 核心类 / 函数 | 设计职责与边界 |
|---|---|---|
| [quad_sim/policy.py](file:///home/tomato/code/robocon_quad_sim/quad_sim/policy.py) | `OnnxPolicyMetadata`, `FrameMajorHistoryBuffer`, `GaitPhaseClock`, `HIMLocoPolicy` | 直接从 ONNX `metadata_props` 解析关节名、$K_p/K_d$、默认关节角、动作缩放与历史切片；维护 `6×47` 帧主序缓冲并执行 CPU 低延迟（`< 0.05 ms`）推理 |
| [quad_sim/control.py](file:///home/tomato/code/robocon_quad_sim/quad_sim/control.py) | `MotionController`, `KeyboardTeleop` | 提供线程安全 `set_command(vx, vy, wz)` 接口（含死区过滤、有限值校验与范围限幅），并适配 `W/S/A/D/Q/E/Space/R` 键盘控制 |
| [quad_sim/vision.py](file:///home/tomato/code/robocon_quad_sim/quad_sim/vision.py) | `ForwardDepthCamera`, `ImuReader`, `GroundTruthEvaluator` | 独立离屏渲染 RGB 与米制深度、计算精确内外参、支持在线调参、伪彩可视化与相机系/机体系 3D 点云转换；通过构造门禁隔离真值评估器 |
| [quad_sim/scene_manager.py](file:///home/tomato/code/robocon_quad_sim/quad_sim/scene_manager.py) | `SceneComposer`, `TERRAIN_EXTENSION_REGISTRY` | 将只读场地与机器人 MJCF 在内存中无损组合，重写相对网格路径，并提供 5 类专项越障地形扩展位 |
| [quad_sim/runner.py](file:///home/tomato/code/robocon_quad_sim/quad_sim/runner.py) | `MuJoCoSim2SimRunner` | 串联策略分频推理、高频 PD 力矩闭环、`mj_step` 物理推进、数值发散检测以及时间同步相机采样 |

---

## 3. 安全红线与物理一致性保障

1. **纯物理引擎驱动，禁止改位姿伪造行走**：
   - 在 `MuJoCoSim2SimRunner.step_physics()` 全链路中，仅向 `mj_data.ctrl` 写入 12 路关节 PD 力矩并调用 `mujoco.mj_step()`；`qpos` 仅在 `reset()` 初始化出生姿态时赋值。
2. **严禁连接真实机器人或发送硬件指令**：
   - 代码库零导入任何串口（`serial`）、CAN 总线（`can`）、电机驱动或厂商实机 SDK（已纳入 `tests/test_quad_sim.py::test_zero_real_robot_hardware_imports` AST 静态扫描测试强制守护）。
3. **Ground Truth 严格隔离**：
   - `HIMLocoPolicy` 仅接收机载 IMU 角速度、重力方向投影、关节编码器角度/角速度与控制指令，完全不接触世界坐标或世界线速度；`GroundTruthEvaluator` 要求显式传入 `purpose="evaluation_only"`，否则直接拒绝构造。

---

## 4. 当前已知问题与后续演进建议

### 4.1 当前问题（阻塞项与待确认参数）

1. **缺失 `xz2`（行者二代）机器人本体 MJCF/URDF 及网格文件**：
   - `inputs/` 中仅给出了场地 `Robocon2027.xml` 与策略 `policy.onnx` / `xz2_him.onnx`。策略元数据要求 12 个驱动关节名为 `FL/FR/RR/RL_{hip,thigh,shank}_joint` 且默认站立角为 `[0.000, 0.978, -1.849/-1.837/-1.841]`。
   - 本机已有仓库中的旧版 `dog_robocon.xml`（`*_calf_joint`、左右腿轴向相反、`Kp=40`）与 `proof-loco-main.zip`（标准 Unitree Go2）均非 `xz2` 本体。遵循“绝不伪造参数”原则，待控制组提供 `xz2` 本体文件后放入 `assets/robots/xz2/` 即可立即运行完整机器人闭环测试。
2. **ONNX 未嵌入的三项训练运行时超参数待核实**：
   - 物理步长 `timestep` 与 `control_decimation`（当前默认配置为 `0.002 s × 10 = 50 Hz`）；
   - 单帧观测 `[9:11]` 的 2 维 `phase` 时钟周期 `period_s` 及静止时是否冻结/置零；
   - `twist` 指令 `(vx, vy, wz)` 训练采样精确上下限。

### 4.2 后续演进建议（从 A 方案平滑升级至 B / C 方案）

1. **对接本机视觉组 ROS 2 高程图 / 深度流水线（B 方案）**：
   - 可在独立桥接脚本中把 `ForwardDepthCamera.capture()` 输出的 `depth_m`、`intrinsics.K` 与 `ImuReader` 输出封装为 ROS 2 `sensor_msgs/Image`、`CameraInfo` 和 `Imu` 话题，直接无缝接入本机已有的 `/home/tomato/code/gouzi_dev/d435i_depth` 或 `/home/tomato/code/local_heightmap` 进行仿真感知联调。
2. **平滑升级端到端视觉策略（C 方案）**：
   - `ForwardDepthCamera` 已内置 `frame.depth_64x64_c_scheme`（`64×64` 米制深度重采样出口）与在线 `reconfigure()` 接口；后续控制组导出带视觉编码器的 C 方案 ONNX 模型后，仅需新增一个 `VisionPolicyAdapter` 将 `frame.depth_64x64_c_scheme` 送入视觉分支，无需改动底层物理运行器、场地管理器与控制接口。
