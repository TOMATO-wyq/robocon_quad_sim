# ROBOCON XZ2 四足机器人 · MuJoCo Sim2Sim 全自动障碍赛仿真 (`robocon_quad_sim`)

ROBOCON 2027 机器狗 Sim2Sim 全自动障碍赛流程：基于 C++17 核心导航栈（`quad_nav_core`）+ ROS 2 Humble 节点 + MuJoCo 闭环仿真，使用固定底层步态策略 `inputs/policy.onnx` 在 XZ2 本体模型上执行 50 Hz 速度闭环控制。RGB-D 由独立仿真相机采集，外参（相对 `visual_base_link.stl` 顶板前框上沿前 12 cm、上 4 cm、下倾 20° → `base_link` 下 `(0.2800, 0, 0.1050) m`）、16:9 视场（`424×240`，`88.8°×58°`）与 `0.28 m` 近距盲区均按 XZ2 实机 D435i 对齐。全程无实机连接、无 AprilTag、无重训练、不篡改物理参数。

## 核心能力（版本 V1）

- **阶段 1–7 全链路闭环（独立终验通过）**：
  - 阶段 1–3：白名单传感隔离、50 Hz IMU+12 关节本体里程计（`leg_odom_node`）、零支撑安全刹停与可配置高速短腾空去抖（默认 `brief_flight_max_ticks=0`）、路径跟踪（`path_tracker_node`）。
  - 阶段 4–5：无 Tag 几何独木桥检测与抗抖锁存（`bridge_detector_node`）、过桥盲区安全守卫与提速巡航（桥面均速 `>0.60 m/s`，全程均速 `>0.50 m/s`）。
  - 阶段 6：全赛道多障碍几何识别与技能状态机（窄桥 / L 形 6 桩平滑绕桩 / 20° 斜坡 / 台阶 / 坑道 / 能力门槛安全停稳）、支持宽弧 `legacy_wide`（默认）与紧绕 `tight_tangent` 绕桩切换。
  - 阶段 7：跨关自主搜索、防人群/动态干扰门控、无 Tag 停稳几何重定位（`map->odom`）与静态禁入盒配置化自主绕行（`mission_manager_node`）。
- **全赛道 9 段，6 越障 + 3 绕行**。下楼梯、L 形绕桩、翻高墙、过独木桥、穿越砖木 L 坑、登 20° 斜坡。轮胎阵、限高框和梅花桩走平滑绕行路线。
- **D435i 非线性物理深度噪声模型**：内置 `ideal`（默认）、`d435i_nominal`、`d435i_harsh` 三档（左目盲区、遮挡阴影、连通空洞、深度二次方差、飞点、俯仰/尺度偏置）。
- **本地 Web 仿真调参工作台**：多视角实时渲染、2D 赛场态势地图与静态禁入盒/平滑绕行曲线可视化、视觉感知 Debug 叠加层（与控制器共享同一降质深度帧）、实时调参、绕桩曲线模式与 D435i 噪声切换。

## 快速上手

新工作区请先按 [DEPLOY.md](DEPLOY.md) 准备独立 Conda 环境与机器人模型资产。

### 1. 一键启动 Web 仿真调参工作台

```bash
python scripts/run_workbench.py --host 127.0.0.1 --port 8765
# 启动后在浏览器打开 http://127.0.0.1:8765/
```

### 2. 运行 9 段平滑全赛道闭环演示

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_full_loop_demo.py --out-dir /tmp/full_loop_demo --start -1 --count 1
```

命令行和工作台「全赛道」共用 `configs/course_full_loop_temp.yaml`。默认档为 `safe`，竞速档用 `--profile race_60s`。两档都从东侧进入砖木坑，向西走第一臂，左转 90° 后向南出坑。终点锁存零速，命令行默认再验证 10 秒，`sim_time_s` 只计到 DONE。录像可加 `--video <输出路径.mp4>`，包含实时深度检测、地图估计、跟随视角与九段计时。

### 3. 基础手动仿真预览

```bash
./run_sim.sh --scene robocon2027 --show-depth
./run_sim.sh --scene flat --headless --duration 6 --vx 0.4
```

聚焦 MuJoCo 窗口后，`W/S`、`A/D`、`Q/E` 分别增减前向、横向和转向指令；松开保持，`Space` 清零，`R` 重置。

## 文档与实测报告

[实测结果和限制](TEST_REPORT.md) · [仿真录像](reports/videos/robocon2027_rgbd_preview.mp4) · [架构](ARCHITECTURE.md) · [参数来源](docs/PROJECT_ANALYSIS.md) · [控制 API](docs/CONTROL_API.md) · [相机 API](docs/CAMERA_API.md) · [许可证](LICENSE)

![实测赛场行走及同步 RGB-D](reports/screenshots/xz2_forward.png)
