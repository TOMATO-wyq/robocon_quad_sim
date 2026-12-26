# ROBOCON 四足视觉导航 6 阶段实施路线与 TodoList

> **架构原则**：采用 **“纯 C++17 核心算法库 (`cpp/quad_nav_core`) + 双薄适配层（锁步仿真白名单绑定 `quad_nav` + ROS 2 Humble C++ 节点 `ros2_ws/src/quad_nav_ros2`）”** 架构。所有点云、里程计、几何检测与实时跟踪核心算法集中在同一份 C++17 源码中，仿真高频评测与实机 ROS 2 / RViz2 部署共享零拷贝同一实现。
>
> **安全与真值红线**：
> 1. 仿真阶段严禁连接真实机器人或发送硬件控制指令。
> 2. 所有导航算法与白名单传感器适配器严禁访问 `sim` 对象、`gt_eval`、基座世界自由度、世界相机位姿、接触碰撞真值、场地 XML 坐标或随机种子；离线评估真值仅由独立 `quad_nav/eval/` 模块采集。
> 3. 严禁破坏既有 `inputs/policy.onnx` 闭环逐字节等价性与原 `pytest` 回归测试，严禁改动 `inputs/`、`third_party/Nazarite-mjlab`、`reports/flat.csv`、`reports/robocon2027.csv`。

---

## 阶段 1：C++17 核心库 + ROS 2 C++ 骨架 + 仿真白名单传感适配 + 外参反投影与可视化验收
- [x] **C++17 核心库 (`cpp/quad_nav_core/`)**：传感器数据结构、有限性与时间戳单调校验、空帧不复用、高性能 D435i 深度反投影（`P_C -> P_B -> P_Bg` 仅消 `roll/pitch` 保留 `yaw=0`）、ROI 裁剪、自体掩码、1 cm 体素下采样、稳定 C ABI 及 `ctest` 原生测试
- [x] **仿真白名单适配层 (`quad_nav/`)**：只读/深拷贝 `SensorPacket`（`t_sim`, 消偏航 `imu`, 规范序 12 关节 `q/dq`, 可选 `depth_frame(t, depth_m, valid_mask, K, T_BC)`），零真值泄露；独立离线 `quad_nav/eval/truth_logger.py`
- [x] **ROS 2 Humble C++ 节点骨架 (`ros2_ws/src/quad_nav_ros2/`)**：直接链接 `cpp/quad_nav_core`，实现 `depth_pointcloud_node`（订阅深度图、`CameraInfo`、`Imu`，发布 `base_link` / `base_gravity` `PointCloud2` 及静态 `TF`）、RViz2 配置与仿真桥接工具，通过 `colcon build` 与自环回验收
- [x] **硬验收门槛**：
  - 18 秒（900 控制拍 / 450 深度帧）时间戳严格单调、IMU/关节同拍、50 Hz / 25 Hz 空帧不复用、12 关节顺序与符号全对
  - 平地与垂直墙反投影几何误差 `≤ 5 mm`（平地落地约 `z ≈ -0.303 m`）
  - `3 cm / 6 cm / 27 cm` 近障（后接 `1 m` 墙）`0` 假点泄漏，`30 cm` 靶有效且测距准确
  - 真值日志移除或随机打乱后，白名单流与命令序列逐字节不变
  - C++ vs 纯 NumPy/Python 450 帧性能基准实测与逐点数值等价 `< 1e-5 m`
  - 原有 `pytest` 56 项 + 新增阶段 1 测试全通过，并输出直观可视化验收图 `reports/stage1_preview/stage1_overview.png`
- [x] **独立验收**：交由 Codex 独立复验全部阶段 1 硬门槛（已于 `fc1a2fd` 通过终验）

---

## 阶段 2：C++ 短距本体里程计（IMU + 12 关节正运动学融合）
- [x] 在 `cpp/quad_nav_core/` 新增 XZ2 12 关节正运动学与足端速度雅可比模块（`kinematics.hpp/cpp`，仅使用 `q[12]`, `dq[12]` 与 `xz2.xml` 固定机械尺寸，逐腿交叉核对 MuJoCo 与数值差分误差 `< 1e-6`）
- [x] 实现基于 IMU 角速度/加速度与无足力支撑腿估计（零接触真值）的纯 C++17 + Eigen 15-DoF ES-EKF 短距本体里程计（`leg_odom.hpp/cpp`），含球足滚动接触修正、ZUPT 静立漂移抑制与悬空失支撑降置信度保护，C ABI 升级至 v3 + `struct_size` 校验
- [x] ROS 2 Humble C++ 节点 `quad_nav_ros2/leg_odom_node` 直接链接 `cpp/quad_nav_core`，按关节名乱序映射 `/joint_states` + `/imu/data`，发布 `/quad_nav/odom`、`odom -> base_link` 动态 `TF` 与 `/quad_nav/odom_path`（配套 `stage2_odom.rviz`、`STAGE2_ODOM_GUIDE.md` 与 `verify_ros2_stage2.py` 连续 5 次全过）
- [x] **硬验收门槛**：平地静立 30 s 漂移 `0.364 cm <= 2 cm`；4 类闭环运动（`fwd/lat/turn/diag`，每类 447–549 滑窗）`0.41 m` 平移 P95 `1.06–1.65 cm <= 2 cm` / 航向 P95 `0.032°–0.079° <= 1.5°`，`0.90 m` 平移 P95 `1.93–3.44 cm <= 4 cm` / 航向 P95 `0.039°–0.138° <= 2.0°`；悬空失支撑置信度与协方差保护、动态闭环真值隔离逐字节等价、C++17 单步 `~46 us`、UBSan `ctest` 与 71/71 `pytest` 全过，输出总览图 `reports/stage2_preview/stage2_odom_overview.png`
- [ ] **独立验收**：交由 Codex（GPT-6.3-Astra）独立复验全部阶段 2 硬门槛（当前：实现与自检完成，待 Codex 额度重置后独立验收）

---

## 阶段 3：C++ 路径生成与 50 Hz 全向速度跟踪控制器
- [x] 在 `cpp/quad_nav_core/` 实现通用 `Path2D`、直线段、五次多项式平滑 S 曲线（起终点 1/2 阶导严格为 0 + 解析校验峰值横速约束）与向心 Catmull-Rom 样条路径生成器（`path_generator.hpp/cpp`），以及 50 Hz 全向解耦路径跟踪控制器（`path_tracker.hpp/cpp`，仅消费阶段 2 白名单 `LegOdomState`，含单调前向投影、弯道/终点平滑降速、速度/斜率限幅、小限幅抗饱和积分与 `configs/nav_tracker.yaml` 标定补偿），C ABI 升级至 v4 + 全部结构体 `struct_size` 严格校验
- [x] 集成安全保护监护（低置信度 / 失支撑健康退化 / odom 超时 / 机身大俯仰横滚角 / `NaN` / `dt <= 0` 立即输出精确零速）
- [x] ROS 2 Humble C++ 节点 `quad_nav_ros2/path_tracker_node` 直接链接 `cpp/quad_nav_core`，订阅 `/quad_nav/odom` 与 `/quad_nav/path`（严格整数纳秒时间戳与有限性校验），50 Hz 发布 `/quad_nav/cmd_vel`（`geometry_msgs/TwistStamped`，含超时零速急停保护），配套 `stage3_tracking.rviz`、`STAGE3_TRACKING_GUIDE.md` 与 `verify_ros2_stage3.py` 连续 5/5 全过
- [x] **硬验收门槛**：真实闭环（阶段 2 `LegOdom` + 阶段 3 `PathTracker` 驱动 `policy.onnx`，离线真值按起点对齐打分，全部样本纳入统计）完成 2.0 m 直线 × 30 次与 ±0.20 m 五次多项式 S 弯 × 30 次（横向 P95 `<= 3 cm`、航向 P95 `<= 3.0°`、终点 P95 `<= 5 cm`、30/30 零跌倒），真值隔离逐字节等价、安全保护与 UBSan `ctest`/全量 `pytest`/ROS 2 全过，输出总览图 `reports/stage3_preview/stage3_tracking_overview.png`
- [ ] **独立验收**：交由 Codex 独立复验全部阶段 3 硬门槛（当前：实现与自检完成，待 Codex 额度重置后独立验收）

---

## 阶段 4：C++ 统一几何校验框架与独木桥（Narrow Bridge）检测
- [x] 在 `cpp/quad_nav_core/` 实现 6 步统一几何校验框架（`geometry_verifier.hpp/cpp`：重复帧门控、复用阶段 1 反投影并保留有效射线语义、足下支承先验 + 重力约束 RANSAC 多层支承面分割与负高差保留、物理 ROI 裁剪），C ABI 升级至 v5 并带全部结构体 `struct_size` 严格校验
- [x] 实现独木桥几何检测与防混淆正证据校验（`bridge_detector.hpp/cpp` + `configs/bridge_detector.yaml`：顶面平面质量门控、两轮纵切片左右平行边与入口横边拟合、“来路→入口→内部连续支承” 180° 消歧、`bridge_vs_platform` 双侧低地面/射线穿透正证据校验与严格出口可见性控制）及 `odom` 下多帧逐字段时序锁点库（`obstacle_track.hpp/cpp`：`T_OB(t_capture)` 插值、6 帧至少 4 帧一致锁点、小增益最短弧融合、输出 `H` 系锚点 `P1–P4`，未见出口绝不虚构 `L/P3/P4`）
- [x] ROS 2 Humble C++ 节点 `quad_nav_ros2/bridge_detector_node` 直接链接 `cpp/quad_nav_core`，订阅深度图/`CameraInfo`/`/imu/data`/`/quad_nav/odom`，发布 `/quad_nav/bridge_markers`、`MarkerArray`、`/quad_nav/bridge_track` 与 `/quad_nav/bridge_status`（配套 `stage4_bridge_detect.launch.py`、`stage4_bridge_detect.rviz`、`docs/STAGE4_DETECTION_GUIDE.md` 与 `verify_ros2_stage4.py` 连续 5/5 全过）
- [x] **硬验收门槛**：正例 100 段独立随机靠近（`Robocon2027.xml` `platform_04` + 随机位姿桥，0.9~2.5 m）锁定 `100/100 >= 95/100`，锁定瞬间入口纵向 P95 `<= 4 cm`、横向 P95 `<= 2 cm`、轴向 P95 `<= 2.0°`；挡住远端/未见出口 `length_known == False` 零虚构；4 组负例（平地/视锥裁窄、0.80 m 方平台、L 坑碎石/木块、全 NaN/近距遮挡）`0/100` 误锁；真值隔离逐字节等价、450 帧 C++ 单帧均值 `< 5 ms`、Release + UBSan `ctest`/全量 `pytest`/ROS 2 全过，输出含上帝视角与第一人称叠图的总览图 `reports/stage4_preview/stage4_bridge_overview.png`
- [ ] **独立验收**：交由 Codex 独立复验全部阶段 4 硬门槛（当前：实现与自检完成，待 Codex 额度重置后独立验收）

---

## 阶段 5：单关全闭环通关与 0.28 m 近距盲区接力
- [x] 在 `cpp/quad_nav_core/` 实现纯 C++17 + Eigen 单关独木桥有限状态机 `BridgeSkillFSM`（`bridge_fsm.hpp/cpp`，状态 `SEARCH → LOCK → ALIGN → CROSS → VERIFY → NEXT` 与异常安全分支 `HOLD/REACQUIRE`，含基于阶段 2 `FK(q)` 四足包络的入口前动态净空放行门控、可见期平滑重投影、盲区入口/出口边线冻结与协方差/距离/超时监控、桥上远边横向微调与远端出口 `P4` 多帧更新、以及严禁依赖固定秒数的四足 `FK(q)` 后足清线判定），C ABI 升级至 v6 并做全结构体 `struct_size` 严格校验，同时被 Python 锁步封装（`quad_nav/fsm.py`、`quad_nav/skills/bridge.py`）直接复用
- [x] 新增 ROS 2 Humble C++ 节点 `quad_nav_ros2/bridge_fsm_node`（直接链接 `cpp/quad_nav_core` 单源码，订阅 `/quad_nav/odom`、`/quad_nav/bridge_track`、`/joint_states`、`/imu/data` 与可选 `/quad_nav/bridge_status`，50 Hz 发布 `/quad_nav/fsm_cmd_vel`、`/quad_nav/fsm_state`、`/quad_nav/fsm_markers`，配套 `stage5_bridge_fsm.launch.py`、`stage5_bridge_fsm.rviz`、`docs/STAGE5_BRIDGE_FSM_GUIDE.md` 与 `verify_ros2_stage5.py` 连续 5/5 全过且零残留进程）
- [x] **硬验收门槛**：四层递进全白名单实测全部达标——递进 1 平地低矮几何边盲区接力 `10/10`（纵向 P95 `2.02 cm` / 横向 P95 `1.74 cm` / 航向 P95 `0.68°`）；递进 2 宽低桥 `5/5` + 真尺寸 `0.40×0.10×3.00 m` 独木桥固定对中直过 `20/20`（零跌落，纵向 P95 `3.49 cm` / 横向 P95 `1.99 cm`）；递进 3 100 次随机全闭环过真桥（25 次 `Robocon2027.xml platform_04` + 75 次随机位姿，末段强制全 NaN 视觉遮挡至后足越线）完整通过 **`100/100 >= 95/100`**、零跌落、零误切关、后足清线真值误差纵向 P95 **`4.63 cm <= 5 cm`**（Max `7.64 cm`）、横向 P95 **`2.84 cm <= 3 cm`**（Max `6.46 cm`）、航向 P95 **`1.30° <= 3.0°`**（Max `2.37°`）；递进 4 异常丢帧/全 NaN 遮挡安全阻止 **`20/20`** 全部触发 `HOLD` 刹停零无依据入桥；真值隔离逐字节一致、1500 拍 C++ FSM 单步均值 **`27.98 us`**（P99 `78.91 us`）、Release+UBSan `ctest`/83/83 `pytest`/ROS 2 阶段 1–5 全过，产出总览图 `reports/stage5_preview/stage5_bridge_overview.png` 与上帝视角+第一人称拼屏过桥实景短片 `reports/stage5_preview/stage5_bridge_crossing.mp4`
- [ ] **独立验收**：交由 Codex 独立复验全部阶段 5 硬门槛（当前：实现与自检完成，待 Codex 额度重置后独立验收）

---

## 阶段 6：逐关拓展与 Robocon2027 全赛道压测
- [ ] 逐关扩展几何检测与策略调度：斜坡 (`ramp`)、楼梯 (`stairs`)、梅花桩 (`stepping_stones`)、跨栏 (`hurdles`)
- [ ] 构建任务级状态机与失败恢复机制，完成 `Robocon2027` 全赛道长程多工况压测与离线真值指标报告
- [ ] **硬验收门槛**：各单关与全赛道组合场景通过率、通关耗时、实时算力裕度及 ROS 2 全栈回放验收全部达标
