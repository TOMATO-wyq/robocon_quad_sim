# 阶段 1：C++17 核心库 + 仿真白名单适配 + ROS 2 Humble 节点使用指南

## 架构总览

阶段 1 采用 **“单一 C++17 核心源码 + 双薄适配层”** 架构：

1. **纯 C++17 核心库 (`cpp/quad_nav_core/`)**：
   - 零 ROS 2 / Python 依赖，提供传感器有限性与时间戳单调校验（`SensorStreamValidator`）、深度反投影、外参 `T_BC` 变换、仅消 `roll/pitch`（`yaw=0`）重力对齐旋转 `R_Bg_B`、可选 ROI 裁剪、自体掩码与 1 cm 体素下采样。
   - 同时编译静态库 `libquad_nav_core.a`、稳定 C ABI 共享库 `libquad_nav_core_c.so` 及原生 `ctest` 测试套件。
2. **仿真白名单适配层 (`quad_nav/`)**：
   - `SimSensorAdapter` 封装 `MuJoCoSim2SimRunner`，仅输出深拷贝只读白名单 `SensorPacket`（`t_sim`, 消偏航 `imu`, 规范序 12 关节 `q/dq`, 可选 `depth_frame(t, depth_m, valid_mask, K, T_BC)`）。
   - 绝不暴露 `sim`、`gt_eval`、未裁剪深度、世界自由度、接触真值或随机种子；离线评估真值严格隔离在 `quad_nav/eval/truth_logger.py`。
3. **ROS 2 Humble C++ 包 (`ros2_ws/src/quad_nav_ros2/`)**：
   - 通过 `CMakeLists.txt` 直接 `add_subdirectory` 复用 `cpp/quad_nav_core/`，零算法代码复制。
   - `depth_pointcloud_node` 订阅 `/camera/depth/image_rect_raw`（兼容小端/大端 `32FC1` 与 `16UC1`）、`/camera/depth/camera_info`、`/imu/data`，发布 `/quad_nav/points_base_link`、`/quad_nav/points_base_gravity` 与静态 `TF`（`base_link -> camera_color_optical_frame`）。
   - **安全校验契约**：严格校验深度与 IMU 时间戳（拒绝负秒、零时间戳、重复与倒退帧，绝不崩溃）；拒绝 `orientation_covariance[0] < 0`（如 `-1.0` 无姿态估计）或非有限协方差 IMU；超过 `max_imu_age_sec`（默认 `0.20 s`）或无有效 IMU 时**禁止复用陈旧姿态**，仅发布不依赖 IMU 的 `/quad_nav/points_base_link` 并输出 WARN 跳过 `/quad_nav/points_base_gravity` 及重力 TF。

## 一键构建与演示命令

### 1. 构建 C++17 核心库并运行原生 C++ 测试
```bash
./scripts/build_cpp_core.sh
```

### 2. 运行阶段 1 一键验收基准与效果图生成（`robocon_quad_sim` conda 环境）
> 注：本机同时装有 ROS 2 Humble（系统 Python 3.10.12）与 conda `robocon_quad_sim`（Python 3.10.22），执行 conda 测试或脚本时通过 `PYTHONPATH=""` 屏蔽 ROS 2 的 `site-packages` 以避免 `pytest` 插件冲突。
```bash
PYTHONPATH="" /home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/run_stage1_demo.py
```
产出文件：
- 直观验收总览图：`reports/stage1_preview/stage1_overview.png`
- 实测指标 JSON：`reports/stage1_preview/stage1_metrics.json`
- ROS 2 回放传感包：`reports/stage1_preview/stage1_ros2_sample.npz`

### 3. 运行全量回归测试（原 56 项 + 阶段 1 新增测试）
```bash
PYTHONPATH="" /home/tomato/miniconda3/envs/robocon_quad_sim/bin/pytest -v
```

### 4. 编译 ROS 2 Humble 包、自环回验收与 RViz2 实时查看
```bash
# 编译 quad_nav_ros2
./scripts/build_ros2_ws.sh

# 运行 ROS 2 节点自环回验收
bash -c 'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && python3 scripts/verify_ros2_stage1.py'

# 在桌面环境下启动节点 + RViz2 查看 Robocon2027 实时点云（分两个终端运行）：
# 终端 1：
source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash
ros2 launch quad_nav_ros2 stage1_pointcloud.launch.py launch_rviz:=true

# 终端 2：
source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash
ros2 run quad_nav_ros2 sim_to_ros2_bridge.py --npz reports/stage1_preview/stage1_ros2_sample.npz --rate 25 --loop
```
