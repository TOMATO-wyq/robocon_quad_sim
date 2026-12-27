# 阶段 2：纯 C++17 + Eigen 短距本体里程计与 ROS 2 Humble 节点指南

本阶段在 `cpp/quad_nav_core/` 单一源码库中实现了 XZ2 四足机器人 12 关节正运动学、解析雅可比、无足力传感器支撑腿估计与 15-DoF 误差状态卡尔曼滤波（ES-EKF），同时暴露给 Python 锁步仿真绑定 `quad_nav` 与 ROS 2 Humble C++ 节点 `quad_nav_ros2/leg_odom_node`。

---

## 1. 红线与白名单隔离设计

- **严格白名单输入 `ProprioPacket`**：仅允许同拍 `sim_time_s`、机体系陀螺仪 `gyro_body[3]`、机体系比力加速度 `acc_body[3]`、规范序 12 关节 `q[12]` 与 `dq[12]`（顺序 `FL/FR/RR/RL × hip/thigh/shank`）。
- **零真值依赖**：里程计严禁读取任何 `sim` 对象、世界位置/速度、世界绝对航向 `yaw`、MuJoCo 接触真值（`ncon/contact/efc_force`）、控制指令 `cmd` 或 `gt_eval`。
- **离线评测隔离**：`quad_nav/eval/odom_metrics.py` 仅在离线评测阶段读取独立 `TruthLogger`，严格按**每个滑窗起点相对位姿对齐**评分（严禁全程 Umeyama / 最小二乘轨迹拟合）。

---

## 2. C++17 + Eigen 核心算法架构

### 2.1 运动学模块（`cpp/quad_nav_core/include/quad_nav_core/kinematics.hpp`）
- 精确提取 `third_party/Nazarite-mjlab/.../Robots/XZ2/xmls/xz2.xml` 中 `FL / FR / RR / RL` 四条腿非对称 CAD 链偏置、精确旋转轴与 `24 mm` 球形足端半径；
- 提供：
  - `compute_foot_position_body(leg, q_leg)`：足心位置 `r_B[3]`（与 MuJoCo `mj_kinematics` 偏差 `< 1e-6 m`）；
  - `compute_foot_jacobian_body(leg, q_leg)`：解析 `3×3` 线速度雅可比 `J_v`（与 `mj_jacSite` 及数值差分偏差 `< 1e-6`，实测数值差分误差约 `6.55e-10`）；
  - `compute_base_velocity_from_leg(...)`：`v_B = -(J_v * dq + omega_B × r_B)`；
  - `compute_base_velocity_from_rolling_foot(...)`：计入 `24 mm` 球形足端无滑滚动项 `(omega_B + J_w * dq) × (-R_foot * u_hat)`，消除球足滚动带来的系统性测速尺度偏差。

### 2.2 15-DoF ES-EKF 与无足力支撑腿估计（`cpp/quad_nav_core/include/quad_nav_core/leg_odom.hpp`）
- **坐标系 `odom` (`O`)**：启动瞬间位于原点 `(0, 0, 0)`，初始航向 `yaw = 0`，`+Z` 反重力；初始 `roll/pitch` 仅由初始加速度计比力定姿。
- **中点梯形惯性传播**：去偏陀螺仪传播四元数 `q_OB`，去偏比力转入 `O` 系叠加重力预测 `v_O`、`p_O` 并传播 `15×15` 协方差 `P`。
- **白名单支撑腿权重 `stance_prob[4]`**：融合足端相对最低支撑面高度、足端竖直速度、多腿推算机身速度一致性及惯性预测创新残差，配合非对称滞回平滑与瞬时离地门控，抑制摆腿、落地冲击与单腿打滑。
- **Joseph 形式稳健观测更新**：
  - 支撑腿速度融合（按 `stance_prob` 与 Huber/马氏距离残差自适应放大 `R`，且绝不经由腿滑污染偏航角）；
  - 连续支撑腿竖直锚点观测（仅约束 `p_O.z / v_O.z`，不假设全局平地，可自然通过斜坡与台阶）；
  - 低动态加速度计重力方向更新（严格投影剔除航向分量，仅修正 `roll/pitch`）；
  - 静立零速更新（ZUPT）与严格静止段在线陀螺偏置估计 `b_g`；
  - 悬空/失支撑保护（失重或无可靠支撑腿时停止腿速强拉、显著放大协方差、快速拉低 `confidence` 并标记 `kAirborne / kDegraded`）。

---

## 3. C ABI 与 ROS 2 话题契约

- `QUAD_NAV_CORE_ABI_VERSION` 当前统一核心库版本已演进至 **`C ABI v8` (`8U`)**（严格校验全部输入/输出结构体 `struct_size == sizeof(*ptr)`，含 `qnc_projection_stats_t` 与 `qnc_path_point_2d_t`）；
- `leg_odom_node` 严格执行 IMU 与 JointState 单次配对消费（每条样本最多融合一次）及数组等长校验，并同步发布同戳 `/quad_nav/odom_status`（`geometry_msgs/Vector3Stamped`：`vector.x = health`、`vector.y = confidence`、`vector.z = active_stance_legs`）供下游 `path_tracker_node`、`bridge_detector_node`、`bridge_fsm_node` 消费；
- 全系统 TF 树严格保持单父结构：`odom -> base_link -> base_gravity` 与 `odom -> base_link -> camera_color_optical_frame`。

---

## 4. 编译与验收命令

### 4.1 编译纯 C++17 核心库与原生 `ctest`
```bash
bash scripts/build_cpp_core.sh
```

### 4.2 编译 ROS 2 Humble 节点包
```bash
bash scripts/build_ros2_ws.sh
```

### 4.3 运行 ROS 2 Humble 阶段 2 自环回与故障回归验证
```bash
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
python3 scripts/verify_ros2_stage2.py
```

### 4.4 启动 ROS 2 节点 + RViz2 实时查看 `/quad_nav/odom`、`TF` 与 `/quad_nav/odom_path`
```bash
# 终端 1：启动 C++ 里程计节点与 RViz2
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch quad_nav_ros2 stage2_odom.launch.py launch_rviz:=true

# 终端 2：回放仿真导出的白名单 IMU + JointState 传感包
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run quad_nav_ros2 sim_to_ros2_bridge.py \
  --npz reports/stage2_preview/stage2_ros2_sample.npz --rate 50 --loop
```

### 4.5 运行阶段 2 一键硬验收与可视化总览生成

`leg_odom_node` 先校验数据，再更新两路时间戳。默认允许的最大采集时间差为 5 ms，每个有效关节包和 IMU 包只能使用一次。启用深度和 RGB 回放时，桥接器将等待全部启用的话题完成订阅匹配，超过 `--wait-sub-timeout` 后会告警并开始回放。

阶段 2–6 的 demo 均可用 `--out-dir` 指定独立目录。开始运行时，当前目录内的指标会先写为 `incomplete`，结束时再写入本次结果。调试用的 `--skip-ros2` 会保留跳过标志。请为历史验收记录另选目录。

```bash
/home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/run_stage2_demo.py
```
产出：
- `reports/stage2_preview/stage2_odom_overview.png`（4 类运动轨迹对比 + 0.41 m / 0.90 m 滑窗误差带红线门槛 + 静立 30 s 漂移 + 四腿触地权重/估速曲线 + 实测指标卡）
- `reports/stage2_preview/stage2_metrics.json`
- `reports/stage2_preview/stage2_ros2_sample.npz`（可供 ROS 2 / RViz2 直接回放）
