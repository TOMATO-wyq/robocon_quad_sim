# ROBOCON 四足机器人强化学习运动控制 MuJoCo Sim2Sim 部署（A 方案）

独立开发的 ROBOCON 2027 四足机器人强化学习策略 MuJoCo 物理仿真部署系统，实现**机器人本体与场地模型独立组合、HIMLoco ONNX 策略精确契约对齐、标准速度控制与键盘交互接口、以及与 RL 控制完全解耦的可配置前向深度相机模块**。

> **只读约束**：`inputs/` 目录保存控制组原始文件（`Robocon2027.xml`、`policy.onnx`、`xz2_him.onnx`），全程严格只读，零修改。

---

## 核心文档导航

- **部署与一键启动指南**：[DEPLOY.md](file:///home/tomato/code/robocon_quad_sim/DEPLOY.md)
- **系统架构与演进设计**：[ARCHITECTURE.md](file:///home/tomato/code/robocon_quad_sim/ARCHITECTURE.md)
- **实测验收报告（已验证 / 未验证清单）**：[TEST_REPORT.md](file:///home/tomato/code/robocon_quad_sim/TEST_REPORT.md)
- **主机检测、场地与双 ONNX 深度对比分析**：[docs/PROJECT_ANALYSIS.md](file:///home/tomato/code/robocon_quad_sim/docs/PROJECT_ANALYSIS.md)
- **运动控制 API 与键盘映射说明**：[docs/CONTROL_API.md](file:///home/tomato/code/robocon_quad_sim/docs/CONTROL_API.md)
- **独立前向深度相机、IMU 与真值隔离接口说明**：[docs/CAMERA_API.md](file:///home/tomato/code/robocon_quad_sim/docs/CAMERA_API.md)

---

## 快速使用

```bash
# 1. 环境与 GPU (RTX 5060 sm_120) / MuJoCo / ONNX 验证
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl \
  /home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/verify_env.py

# 2. 比赛场地 + 前向深度相机预览（无需机器人本体即可运行）
./run_sim.sh --scene-only --scene robocon2027

# 3. 放入控制组提供的 assets/robots/xz2/xz2.xml 后一键启动完整物理闭环与键盘遥控
./run_sim.sh --scene robocon2027 --show-depth
```
