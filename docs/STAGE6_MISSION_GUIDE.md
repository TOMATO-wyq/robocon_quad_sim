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
```bash
./scripts/build_ros2_ws.sh
source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash
python3 scripts/verify_ros2_stage6.py
```

## 启动完整 3 节点栈与 RViz2
```bash
ros2 launch quad_nav_ros2 stage6_mission.launch.py launch_rviz:=true
```

## 全赛道仿真硬验收与新策略一键复测
```bash
MUJOCO_GL=egl python scripts/inspect_robocon_obstacles.py --all --policy inputs/policy.onnx
MUJOCO_GL=egl python scripts/run_stage6_demo.py --policy inputs/policy.onnx
```
