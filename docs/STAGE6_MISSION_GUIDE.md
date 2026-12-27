# 阶段 6：全赛道多障碍任务管理器 (`mission_manager_node`) 使用与验收指南

## 架构概述
`quad_nav_ros2/mission_manager_node` 直接复用纯 C++17 核心库 `cpp/quad_nav_core`（单一源码），在 ROS 2 Humble 中集成：
- 全赛道 10 类障碍几何检测与防混淆校验器（独木桥、6 根 L 形桩、斜坡/台阶互斥竞争拟合、L 坑围壁与去趋势粗糙区、以及高墙/限高框/高台断口/梅花桩/轮胎阵 5 类物理能力门控检测器）；
- 可配置赛前顺序表（`course_stages` 参数或 `configs/course.yaml`），逐关激活单关技能 FSM，清线后立即释放上一关局部坐标并用视觉重新对准下一关；
- 单父 TF 树严格保持：`odom -> base_link`（由 `leg_odom_node` 发布）`-> base_gravity`（由 `depth_pointcloud_node` 发布）。

## 话题接口
- **订阅**：
  - `/camera/depth/image_rect_raw`（`sensor_msgs/Image`，支持 `32FC1` / `16UC1` 及大小端字节序转换）
  - `/camera/depth/camera_info`（`sensor_msgs/CameraInfo`，严格校验全 9 项针孔内参）
  - `/imu/data`（`sensor_msgs/Imu`，剥离偏航角仅留重力倾角）
  - `/quad_nav/odom`（`nav_msgs/Odometry`，严格校验非空 `frame_id` / `child_frame_id`）与同戳 `/quad_nav/odom_status`（`geometry_msgs/Vector3Stamped`，悬空/低置信度立即输出零速急停）
  - `/joint_states`（`sensor_msgs/JointState`，乱序关节名自动映射规范 12 关节，拒收重复关节名与非有限速度）
  - `/quad_nav/action_feedback`（`std_msgs/String`，接收外部专项动作控制器的完成/失败/腾空豁免 `suppress_airborne_estop` 反馈）
- **发布**：
  - `/quad_nav/mission_cmd_vel`（`geometry_msgs/TwistStamped`，50 Hz）
  - `/quad_nav/mission_state`（`std_msgs/String`，JSON 格式任务状态、关卡序号、障碍类型、动作门控与归因）
  - `/quad_nav/action_request`（`std_msgs/String`，在 `PRE_STAGE_ALIGN` 触发线停靠就绪后发布含几何参数、出口位姿与落脚点目标的专项动作请求）
  - `/quad_nav/mission_markers`（`visualization_msgs/MarkerArray`，含关卡 HUD、绕桩/过桥轨迹与锁点锚标）

## 编译与一键验证

ROS 2 Humble 节点依赖 `ament_index_cpp`、`libyaml-cpp-dev` 和 `nlohmann-json3-dev`。下列命令仅用于本机仿真。每个仿真终端都要设置相同的专用域，与其他任务隔离。

```bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=173
./scripts/build_ros2_ws.sh
source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash
python3 scripts/verify_ros2_stage6.py
python3 scripts/verify_ros2_timing.py
```

默认节点读取安装到包共享目录的 `configs/course.yaml`。通过 launch 参数 `course_yaml` 可选择其他赛前配置。节点参数 `course_stages` 指定非空列表时使用显式顺序。默认顺序为楼梯上平台、平台断口、20° 下坡、L 坑、独木桥、L 形桩。

动作反馈仅在当前关的 `trigger_ready` 为真时生效。使用动作请求里的零起始整数 `stage_index` 回传关卡编号，`active`、`completed`、`failed`、`suppress_airborne_estop` 均为 JSON 布尔值。含多个能力门控关的路线必须回传编号。只有当前起跳动作执行中可申请悬空豁免，行走速度仍为零。回环脚本使用模拟反馈验证接口，不能据此计为实际通关。

## 启动完整 3 节点栈与 RViz2
```bash
ros2 launch quad_nav_ros2 stage6_mission.launch.py launch_rviz:=true
```

## 仿真基准与新策略复测

绕桩默认沿每段桩列保持机身朝向，在桩间横移，在转角预转向。控制器按传感器和估计桩位生成路径。独立评分器在单关、含桩的随机三关和四关演示结束后才用记录的执行器目标与初态回放全部 200 Hz 物理步。回放使用独立的 MuJoCo 数据副本，要求末态时间、位置及速度与原仿真一致。任何一根桩出现接触都会使本次通关失败。`pole_replay` 字段保留总步数、接触步数和桩名，接触步数按物理步去重。单关另核对 A、C、B 必达圆及出口。

用独立的输出目录保留各次结果。切换模型时两个命令都可接收 `--policy`。完整跑批记录随机种子、策略文件 SHA-256 及逐次结果。随机三关从五类可行走地形中抽取，包含直坑和上坡或下坡。四关视频是独立演示。两者都不能代表实际六关路线通关。

高墙、平台断口、轮胎矩阵、限高框架和梅花桩分别验证识别、对准停车和动作请求。当前轮胎矩阵、限高框架和梅花桩允许暂未通过。报告中 `optional_crossings` 列出这三项，`benchmark_passed` 说明测评门槛结果，`real_course_completed` 单独记录默认路线，`all_gates_passed` 还要求完成必过关。无专项执行器时，触发线前的能力停车记录为 `gait_capability_gap`。L 坑用实际单关成绩，超时、跌倒、离线出口与状态机判定不符分别计数。

命令退出码 0 仅说明本次请求的测评项通过。减小样本量或跳过 ROS 时，`benchmark_passed` 始终为假。没有外部专项动作执行器时，能力停车测试按预期结束，`real_course_completed` 和 `all_gates_passed` 仍为假。直坑顺序串跑同时要求跟踪器到达规划终点和后足越线，避免松软地面滑移时提前报完成。

```bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=173 MUJOCO_GL=egl
OUT=$(mktemp -d)
python scripts/inspect_robocon_obstacles.py --all --policy inputs/policy.onnx --out-dir "$OUT/tp"
python scripts/run_stage6_demo.py --policy inputs/policy.onnx --out-dir "$OUT/benchmark"
```
