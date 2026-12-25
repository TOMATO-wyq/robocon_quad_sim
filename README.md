# ROBOCON XZ2 四足机器人 · MuJoCo Sim2Sim

A 方案用 `inputs/policy.onnx` 在 XZ2 的 MuJoCo 本体模型上执行 50 Hz 闭环速度控制。RGB-D 由独立仿真相机采集，默认外参（相对 `visual_base_link.stl` 顶板前框上沿前 12 cm、上 4 cm、下倾 20° → `base_link` 下 `(0.2800, 0, 0.1050) m`）、16:9 视场（`424×240`，`88.8°×58°`）与 `0.28 m` 近距盲区已按 XZ2 实机 D435i 对齐。无实机连接，无重新训练。

本机已准备独立 Conda 环境和控制组仓库。新工作区先按 [DEPLOY.md](DEPLOY.md) 获取固定版本的机器人模型。

```bash
./run_sim.sh --scene robocon2027 --show-depth
./run_sim.sh --scene flat --headless --duration 6 --vx 0.4
```

聚焦 MuJoCo 窗口后，W/S、A/D、Q/E 分别增减前向、横向和转向指令。松开保持，Space 清零，R 重置。

[实测结果和限制](TEST_REPORT.md) · [仿真录像](reports/videos/robocon2027_rgbd_preview.mp4) · [架构](ARCHITECTURE.md) · [参数来源](docs/PROJECT_ANALYSIS.md) · [控制 API](docs/CONTROL_API.md) · [相机 API](docs/CAMERA_API.md)

![实测赛场行走及同步 RGB-D](reports/screenshots/xz2_forward.png)
