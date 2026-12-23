# 运动控制接口

```python
from quad_sim import MuJoCoSim2SimRunner

sim = MuJoCoSim2SimRunner(onnx_path="inputs/policy.onnx", scene="flat",
                           enable_camera=False, enable_gt_evaluation=False)
try:
    applied = sim.set_command(0.4, 0.0, 0.0)
    for _ in range(150):
        sample = sim.step_control()  # 每次推进 20 ms 仿真时间
    sim.set_command(0, 0, 0)
    for _ in range(100):
        sim.step_control()          # 让策略通过物理闭环减速
    sim.reset()
finally:
    sim.close()
```

`sim.set_command(vx, vy, wz)` 转发给线程安全的 `sim.controller.set_command`，返回应用限幅后的 VelocityCommand。下一个控制周期采样并保持到下一次更新。仿真线程负责 step_control、reset 和 close。其他线程可以发送指令或调用 controller.request_reset。脚本循环默认按计算速度运行。

| 分量 | 单位与正方向 | 原生逐轴限幅 | 默认键盘步长 |
|---|---|---|---|
| vx | m/s，向前 | [-1,1] | W 增、S 减 0.25 |
| vy | m/s，向左 | [-1,1] | A 增、D 减 0.20 |
| wz | rad/s，绕机身 +Z 左转 | [-1,1] | Q 增、E 减 0.35 |

- 聚焦 MuJoCo 三维窗口。上述无修饰键每次按下增减一档，长按不连发，松开保持。Space 调用 stop，目标归零，仿真继续，实际速度取决于闭环响应。R 请求重置并清零目标，下一次 step_control 从重置后的第 1 步返回。直接调用 sim.reset() 则立即回到时间零、默认关节角和初始伺服值，同时清空相位、历史和上一动作。
- Linux 上这八个键由遥控独占。Shift、Ctrl、Alt、Super 组合键及其他键保留原生处理，Ctrl+A 仍能对齐视角。切到 RGB-D 预览或其他窗口时保留之前的速度，需停止时请在三维窗口按 Space。原先发生冲突的线框、阴影等仍可通过 Viewer 的界面选项调整。[逐键实测](../reports/keyboard_regression/README.md)
- 支持各轴同时给值，不做向量归一化。NaN 和无穷值会抛 ValueError。controller.was_clamped 可检查最近一次限幅。默认无额外死区。可在 configs/sim2sim_xz2.yaml 缩小范围或增加 deadband、调整 keyboard_step。这些键盘步长是本应用的交互设置。
- 原生策略的相位门限作用于三分量的二范数，低于 0.1 时相位观测为零，指令仍传入。指令范围不保证每个速度都能跟踪。输入、动作和关节映射见[参数来源](PROJECT_ANALYSIS.md)。
- sim.step_control() 返回 ControlStepTelemetry，含控制步、物理步、仿真秒数、已采样指令、关节角/角速度、伺服目标、最后物理子步的执行器力矩、同步 IMU、可选图像和仅供评估的 gt_eval。传感器和真值的使用范围见[相机接口](CAMERA_API.md)。
