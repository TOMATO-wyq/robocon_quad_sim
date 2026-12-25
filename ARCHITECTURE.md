# XZ2 Sim2Sim 架构

## 数据流

```text
Python set_command / Viewer 键盘
            ↓
  MotionController ─────→ 机体系 twist
                             ↓
IMU 角速度、投影重力、关节反馈、相位、上一动作
                             ↓
                  6 × 47 历史观测
                             ↓
               ONNX Runtime CPU 推理
                             ↓
           12 维动作 × 0.25 + 伺服偏置
                             ↓
        MuJoCo 内置位置伺服 → 4 次 mj_step
                             ↓
             更新主状态，供下一次控制
                             └─→ 独立 MjData 副本 → mj_forward
                                     ├─ IMU / RGB-D / 点云
                                     └─ 真值评估 / 记录 / 可视化
```

## 代码和边界

| 位置 | 责任 |
|---|---|
| inputs/ | 只读比赛场地与两份 ONNX，默认 policy.onnx |
| third_party/Nazarite-mjlab/ | 固定上游版本。运行时读取 XZ2 的 XML 和 STL，只有对照测试导入原生 Python 仿真模块 |
| configs/ | 独立维护 XZ2 部署参数和 D435i 深度相机参数（STL 顶板前框上沿 `(0.1600, 0, 0.0650) m` 叠加前 12cm/上 4cm/下倾 20° 得 `base_link` 下 `(0.2800, 0, 0.1050) m`，`424×240`、`88.8°×58°`、`0.28m` 盲区） |
| assets/scenes/flat_ground.xml | 独立平地 |
| quad_sim/scene_manager.py | 用 MjSpec 在内存组合地形、机器人、执行器和相机 |
| quad_sim/control.py | 线程安全的速度指令、键盘步进和复位请求 |
| quad_sim/viewer_keys.py | 在被动渲染线程中分流当前 GLFW 窗口的事件，遥控只接收无修饰的初次按下，原生回调处理其余快捷键 |
| quad_sim/policy.py | 检查 XZ2 HIM 元数据及输入输出类型，构建相位与历史，执行推理 |
| quad_sim/runner.py | reset、按名字绑定关节和执行器、控制周期、遥测、Viewer |
| quad_sim/vision.py | 针孔相机、深度反投影、IMU、只供评估的真值读取器 |
| scripts/、tests/、reports/ | 启动、配置与环境分析、对照试验和证据 |

## 闭环时序

训练端 mjlab 使用 MuJoCo-Warp。部署参照 `Train/Nazarite/sim2sim/xz2/him/main.py`，使用原生 MuJoCo 和导出策略。对照对象是该提交的 XZ2IO、HIMObservationBuilder 和 HIMPolicy。没有复现训练期间的并行环境、随机化、课程、观测或执行器随机延迟，也不运行训练用 critic。

1. 组合时保留本体的质量、惯性、碰撞及关节轴向、物理限位，按原生 XZ2IO 在内存替换 MJCF 默认伺服。顺序为 FL、FR、RR、RL，各腿 hip、thigh、shank。按名字分别解析 qpos、qvel 和 actuator 地址。原生位置执行器使用固定增益与仿射偏置，等效力矩为 `clip(Kp*(q_target-q)-Kd*dq, -31.7, 31.7)` N·m。按原模型交给物理求解器处理关节限位。
2. 仅初始化或重置时设置出生位置、姿态、关节角和初始 ctrl。清空 6 帧历史及上一动作。每个控制步先采样指令、imu_ang_vel、机体系重力投影、关节位置和速度，形成 47 维 float32 帧。相对角先用 MuJoCo 双精度关节角减 DEFAULT_Q 再转 float32。首帧复制六次，之后最新帧在前。静止时相位输出为零，内部时钟仍按 0.6 秒周期推进。
3. ONNX 内部裁剪、归一化并输出动作。下一帧历史保存缩放前的裁剪动作。目标角使用含静态预补偿的 ACTION_OFFSET，与观测使用的 DEFAULT_Q 分开。每 20 ms 推理一次，目标保持 4 个 5 ms 物理步。每个物理步检查有限性和 MuJoCo 警告。正常行走只写 ctrl，状态由 mj_step 推进。
4. MuJoCo 的 mj_step 在积分前计算传感器值。为复现原生行为，策略使用该缓存的陀螺仪和当前基座四元数投影出的重力方向。只将重力投影提供给网络，不传世界位置、完整姿态或真实线速度。对外遥测在积分后的独立副本上调用 mj_forward，保持 IMU、相机和评估状态同拍，避免改写主仿真的传感器缓存或求解器状态。
5. 评估器独立读取位姿及机体系速度，用于日志、测试指标、跟随视图。显式 purpose 检查和可关闭开关表明使用边界，Python 对象本身不提供权限隔离。命令和策略不依赖评估值。启用图像时渲染和物理在同一线程顺序执行，渲染成本可能降低墙钟速度，仿真时间步不变。

[完整参数、数值和依据](docs/PROJECT_ANALYSIS.md) · [控制接口](docs/CONTROL_API.md) · [相机接口](docs/CAMERA_API.md)

## 场地管理

`--scene` 支持 flat、robocon2027、独木桥 narrow_bridge、斜坡 ramp、楼梯 stairs、梅花桩 stepping_stones、跨栏 hurdles 或自定义场地 XML。建议使用静态场地，提供 z=0 的无障碍出生区，避免与机器人命名冲突。地形扩展示例的几何尺寸用于接口测试，未标定为完整比赛设施。

```python
from quad_sim import MuJoCoSim2SimRunner

sim = MuJoCoSim2SimRunner(
    onnx_path="inputs/policy.onnx", scene="flat",
    extra_obstacles=[("stairs", (1.5, 0., 0.)), ("ramp", (1.5, 2., 0.))],
    enable_camera=False,
)
try:
    sim.step_control()
finally:
    sim.close()
```

新增地形时可用 `quad_sim.scene_manager.register_terrain_extension(name, builder_fn)` 注册函数。builder_fn 接收 ElementTree 的 worldbody 和 (x,y,z) 原点，在其下添加静态 body/geom，弧度制。每个扩展以独立前缀 attach，可以重复实例化。场地文件直接从原路径解析以保留资源相对路径。机器人作为单独的 MjSpec 挂接，运行器 reset 时设置初始位姿。--scene-only 只添加固定相机架，预览与真实闭环证据分开。
