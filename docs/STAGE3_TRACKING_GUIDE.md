# 阶段 3：纯 C++17 路径生成、50 Hz 全向解耦路径跟踪控制器与 ROS 2 Humble 节点指南

本阶段在 `cpp/quad_nav_core/` 单一源码库中实现了通用几何路径生成器（直线、五次多项式 S 曲线、向心 Catmull-Rom 样条）与 50 Hz 全向解耦路径跟踪控制器，通过稳定 C ABI（引入于 v4，当前统一核心库已演进至 **C ABI v8**）暴露给 Python 锁步适配层 `quad_nav`，并由 ROS 2 Humble C++ 节点 `quad_nav_ros2/path_tracker_node` 直接链接复用。

---

## 1. 白名单与真值隔离红线

- **严格白名单输入**：`PathTracker::track(LegOdomState, Path2D, dt)` 仅消费阶段 2 `LegOdomState`（`t`, `p_O`, `v_O`, `yaw_O`, `omega_z`, `confidence`, `health` 与倾角安全监护）与 `O` 系参考路径 `Path2D`，绝不访问任何 `sim` 对象、世界真值位姿/速度、MuJoCo 接触或 `gt_eval`。
- **离线起点对齐评测**：`quad_nav/eval/tracking_metrics.py` 仅在离线评测阶段读取独立 `TruthLogger`，严格按每次运行的**起点相对位姿对齐**投影到 `O` 系评分（严禁全程 Umeyama / 最小二乘轨迹拟合掩盖里程计漂移）。

---

## 2. C++17 核心算法设计

### 2.1 路径生成器（`cpp/quad_nav_core/include/quad_nav_core/path_generator.hpp`）
- **通用 `Path2D`**：包含 `(x, y, s, tangent_yaw, heading_yaw, curvature)` 与 `total_length`、`max_abs_curvature`。
- **直线段**：支持起终点或起点+方向+长度生成。
- **五次多项式平滑 S 曲线**：
  - `u = clip(x_local / S, 0, 1)`，`y(u) = y0 + Δy * (10 u^3 - 15 u^4 + 6 u^5)`；
  - 起终点一阶导与二阶导严格为 `0`（起终点切向与曲率连续）；
  - 默认车身朝向保持赛道正前方 `frame_yaw_rad`（避免窄视场前向 D435i 相机因甩车头丢失目标）；
  - 解析校验峰值横向速度约束：`v_y_peak = 1.875 * |Δy| * vx / S <= max_lateral_vel_m_s`。
- **向心 Catmull-Rom 样条（`alpha = 0.5`）**：支持任意多路点光滑插值，供后续绕杆/多关连接复用。

### 2.2 50 Hz 全向解耦路径跟踪控制器（`cpp/quad_nav_core/include/quad_nav_core/path_tracker.hpp`）
- **单调向前投影**：在前进窗口内投影至最近弧长 `s_proj`（严格单调不回退），取短前瞻速度/航向参考 `v*, ψ*, ψ_dot*`，并在弯道按曲率与横向速度能力自动限速、临近终点平滑减速。
- **全向解耦速度律**：
  - `v_cmd_B = Rz(-ψ) * [v* + Kp * (p* - p) + Kd * (v* - v) + I_p]`
  - `wz = ψ_dot* + k_psi * wrap(ψ* - ψ) - k_d_psi * (ω_z - ψ_dot*) + I_psi`
- **针对 `policy.onnx` 标定特性的工程保护（`configs/nav_tracker.yaml`）**：
  - 针对 `||cmd||_2 < 0.10` 站立相位死区设置 `min_active_cmd_norm = 0.115`，临近终点平稳到位后立刻输出精确 `(0, 0, 0)` 并置 `reached = true`；
  - 保守速度限幅、加速度斜率限幅（rate limiter）与小限幅抗饱和积分（饱和、低置信度、超时、大倾角或换段时立刻清零）；
  - 安全急停：输入含 `NaN/Inf`、`dt <= 0`、里程计超时（`> 0.15 s`）、低置信度 / 失支撑健康退化或机身大倾角时立刻输出 `(0, 0, 0)`。

---

## 3. C ABI 版本演进（v4 → 当前 C ABI v8）

- 阶段 3 引入路径与跟踪器 C ABI（v4），当前统一单源码核心库 `QUAD_NAV_CORE_ABI_VERSION` 已演进至 **`8U` (`C ABI v8`)**，所有输入/输出结构体（含 `qnc_path_point_2d_t` 数组）均严格校验 `struct_size == sizeof(*ptr)`；
- 新增 `quad_nav_path_point_2d_size()`、`quad_nav_quintic_scurve_config_size()`、`quad_nav_path_tracker_config_size()`、`quad_nav_tracker_output_size()` 与全部结构体 `struct_size` 运行时严格校验。

---

## 4. 编译、ROS 2 节点与验收命令

### 4.1 编译纯 C++17 核心库与原生 `ctest`
```bash
bash scripts/build_cpp_core.sh
```

### 4.2 编译 ROS 2 Humble 节点包
```bash
bash scripts/build_ros2_ws.sh
```

### 4.3 运行 ROS 2 Humble 阶段 3 跟踪节点自环回、故障拦截与超时急停验收

`/quad_nav/odom` 和 `/quad_nav/odom_status`（`geometry_msgs/Vector3Stamped`）必须具有相同的非零时间戳和 `odom` 坐标系。状态向量给出健康枚举、置信度和 0–4 的整数支撑腿数。任一路发生有效故障时立即输出零速，故障戳及之前的配对不能恢复运动。新鲜度从首个消息实际到达时计算，默认超时 150 ms，单边更新也无法续期。两路重新形成新鲜健康配对后才允许跟踪。相关乱序和超时测试见 `scripts/verify_ros2_timing.py`。

```bash
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
python3 scripts/verify_ros2_stage3.py
```

### 4.4 启动阶段 3 跟踪闭环节点 + RViz2
```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch quad_nav_ros2 stage3_tracking.launch.py launch_rviz:=true
```

### 4.5 运行阶段 3 一键硬验收基准与预览图生成
```bash
/home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/run_stage3_demo.py
```
产出：
- `reports/stage3_preview/stage3_tracking_overview.png`
- `reports/stage3_preview/stage3_metrics.json`
