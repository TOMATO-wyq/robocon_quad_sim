# ROBOCON 四足视觉导航 · 阶段 5 单关自主闭环 FSM 与近距盲区接力指南

## 1. 架构概览（纯 C++17 单源码双薄适配）
阶段 5 在 `cpp/quad_nav_core/` 新增纯 C++17 + Eigen 单关独木桥有限状态机 `BridgeSkillFSM`（`bridge_fsm.hpp/cpp`）及桥上远边/出口视觉观测器 `observe_bridge_deck_ahead`（阶段 5 引入于 v6，当前统一核心库已演进至 **C ABI v8** / `QUAD_NAV_CORE_ABI_VERSION = 8U`，全部输入/输出结构体均做 `struct_size == sizeof(*ptr)` 严格校验），同时被 Python 锁步封装（`quad_nav/fsm.py`、`quad_nav/skills/bridge.py`）与 ROS 2 Humble 节点 `quad_nav_ros2/bridge_fsm_node` 直接复用：

1. **完整状态机**：`SEARCH → LOCK → ALIGN → CROSS → VERIFY → NEXT`，异常安全分支 `HOLD` / `REACQUIRE`。
2. **入口前动态净空放行门控**（进入 `CROSS` 前强制校验）：
   - 基于阶段 2 `FK(q)` 实时计算四足外侧包络半宽 `b_foot_sweep`；
   - 严格校核：`|横偏| + 横向误差上界 + D_blind · sin(航向误差上界) + 跟踪余量 < W_measured / 2 - b_foot_sweep` 与纵向制动距离；
   - 净空不足、里程计低置信度/协方差超限或**预期外早丢失视觉**（尚未进入预设近距盲区窗口即连续丢帧/全 `NaN` 遮挡）时，**严禁盲冲，立即刹停进入 `HOLD`**。
3. **盲区接力与边界冻结 (`CROSS`)**：
   - 入口进入近距盲区后冻结 `P2_odom`，在桥上保留远边横向/航向微调与远端出口 `P4_odom` 多帧更新能力；
   - 出口进入盲区或视觉被强制遮挡后冻结 `P4_odom`，纯靠已锁 `odom` 几何与阶段 2 `LegOdom` 传播，并全程监控盲走距离、超时与协方差上限。
4. **后足清线判定 (`VERIFY`)**：
   - 严禁依赖固定秒数！实时调用阶段 2 `FK(q)` 计算四足（`FL/FR/RR/RL`）在 `odom` 与 `H` 系下的球足后沿，全部四足（尤其是后足 `RL/RR`）均越过 `P4 + 安全裕量` 且机身姿态速度稳定后才切入 `NEXT`。

## 2. 编译与验收命令

```bash
# 1. 编译纯 C++17 核心库 (Release) 并运行原生 ctest
bash scripts/build_cpp_core.sh

# 2. 编译 ROS 2 Humble 节点工作空间
bash scripts/build_ros2_ws.sh

# 3. 阶段 5 ROS 2 节点自环回验收（全状态机闭环 + 异常丢帧安全刹停 HOLD）
bash -c 'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && python3 scripts/verify_ros2_stage5.py'

# 4. 启动阶段 5 ROS 2 全栈 + RViz2 可视化
ros2 launch quad_nav_ros2 stage5_bridge_fsm.launch.py launch_rviz:=true

# 5. 运行阶段 5 四层递进硬验收基准、效果图与实景短片生成
MUJOCO_GL=egl python scripts/run_stage5_demo.py
```

## 3. ROS 2 话题接口 (`bridge_fsm_node`)
- **订阅**：
  - `/quad_nav/odom` (`nav_msgs/Odometry`，纯整数纳秒时间戳与有限性/协方差校验)
  - `/quad_nav/odom_status` (`geometry_msgs/Vector3Stamped`，必须与里程计同戳，悬空立即刹停)
  - `/quad_nav/bridge_track` (`geometry_msgs/PoseStamped`，锁定桥入口位姿)
  - `/quad_nav/bridge_status`（`std_msgs/String`，可选。发送时 JSON 需包含采集时间 `sim_time_s` 和布尔值 `vision_valid`，可附桥宽、已知桥长等）
  - `/camera/depth/camera_info` 和 `/camera/depth/image_rect_raw`（双节点联调时用于桥面观察和出口投票。单帧候选出口不会改写当前路径）
  - `/joint_states` (`sensor_msgs/JointState`，乱序关节名规范映射，实时驱动 `FK(q)`)
  - `/imu/data` (`sensor_msgs/Imu`，去偏航倾角校验)
- **发布 (50 Hz)**：
  - `/quad_nav/fsm_cmd_vel` (`geometry_msgs/TwistStamped`)
  - `/quad_nav/fsm_state` (`std_msgs/String`，JSON 状态、放行净空、盲区距离、后足清线等诊断)
  - `/quad_nav/fsm_markers` (`visualization_msgs/MarkerArray`：状态 HUD、冻结入口/出口边、计划 S 弯与过桥路径、四足 FK 包络与净空安全带)
