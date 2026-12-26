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
- [x] **硬验收门槛**：平地静立 30 s 漂移 `0.617 cm <= 2 cm`；4 类闭环运动（`fwd/lat/turn/diag`，每类 447–549 滑窗）`0.41 m` 平移 P95 `0.97–1.82 cm <= 2 cm` / 航向 P95 `0.032°–0.079° <= 1.5°`，`0.90 m` 平移 P95 `1.59–3.76 cm <= 4 cm` / 航向 P95 `0.039°–0.139° <= 2.0°`；悬空失支撑置信度与协方差保护、动态闭环真值隔离逐字节等价、C++17 单步 `~40.8 us`、UBSan `ctest` 与全量 `pytest` 全过，输出总览图 `reports/stage2_preview/stage2_odom_overview.png`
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
- [x] **硬验收门槛**：四层递进全白名单实测全部达标——递进 1 平地低矮几何边盲区接力 `10/10`（纵向 P95 `2.48 cm` / 横向 P95 `1.70 cm` / 航向 P95 `0.78°`）；递进 2 宽低桥 `5/5` + 真尺寸 `0.40×0.10×3.00 m` 独木桥固定对中直过 `20/20`（零跌落，纵向 P95 `3.62 cm` / 横向 P95 `3.67 cm`）；递进 3 100 次随机全闭环过真桥（25 次 `Robocon2027.xml platform_04` + 75 次随机位姿，末段强制全 NaN 视觉遮挡至后足越线）完整通过 **`100/100 >= 95/100`**、零跌落、零误切关、后足清线真值误差纵向 P95 **`4.16 cm <= 5 cm`**（Max `5.32 cm`）、横向 P95 **`2.61 cm <= 3 cm`**（Max `3.21 cm`）、航向 P95 **`1.28° <= 3.0°`**（Max `2.65°`）；递进 4 异常丢帧/全 NaN 遮挡安全阻止 **`20/20`** 全部触发 `HOLD` 刹停零无依据入桥；真值隔离逐字节一致、1500 拍 C++ FSM 单步均值 **`25.43 us`**（P99 `28.30 us`）、Release+UBSan `ctest`/84/84 `pytest`/ROS 2 阶段 1–5 全过，产出总览图 `reports/stage5_preview/stage5_bridge_overview.png` 与上帝视角+第一人称拼屏过桥实景短片 `reports/stage5_preview/stage5_bridge_crossing.mp4`
- [ ] **独立验收**：交由 Codex 独立复验全部阶段 5 硬门槛（当前：实现与自检完成，待 Codex 额度重置后独立验收）

---

## 阶段 6：逐关拓展与 Robocon2027 全赛道压测
- [x] **纯 C++17 全赛道多障碍几何校验与单关技能核心 (`cpp/quad_nav_core/`)**：C ABI 升级至 v8（全部输入/输出结构体严格校验 `struct_size == sizeof(*ptr)`、9 项标准针孔 `K` 校验、`NaN` 绝不当断口/胎孔、全字段配置透传零静默丢参）；实现帧级共享 25 Hz 反投影+多层支承面分割；落地核心可通行单关检测器与 FSM——**6 根 L 形桩绕行**（`pole_slalom_detector/fsm`，远桩固定半径 2-DoF Huber 圆心拟合、上游负证据闭环动态槽位、A/C/B 必达圆防裁剪、阻尼前导偏航+拐角预偏航）、**斜坡与台阶联合互斥检测与技能**（`ramp_stairs_detector/fsm`，严格留出误差低 `≥30%` 互斥、下斜坡 `h=0` 交线求入口与动态底层地面剔除）、**L 坑围壁与碎石/木块粗糙区检测与技能**（`rough_pit_detector/fsm`，`P90-P10` 去趋势粗糙度与过坑视觉中心线微调）；落地其余 5 类超速度策略包络障碍（**高墙 `high_wall`**、**限高框 `limit_frame`**、**高台断口 `platform_gap`**、**梅花桩 `stepping_stones`**、**轮胎阵 `tire_array`**）的完整几何检测器（`obstacle_detectors_ext`）+ `PRE_STAGE_ALIGN` 触发线精准停靠 + 诚实物理/能力门控 `CAPABILITY_HOLD` / 双向 `ActionRequest` (`ACTION_JUMP` / `ACTION_CROUCH` / `ACTION_FOOTHOLD`) & `ActionFeedback`（含 `suppress_airborne_estop`）；顶层 `MissionManager`（`mission_fsm` + `configs/course.yaml` + `configs/obstacles_robocon2027.yaml`）实现任意赛前顺序串跑、`T_OB(t_capture)` 历史插值、已通关空间墓碑+前景走廊门控、三段式防坠崖 `TRANSITION_SEARCH` 与 REP-105 连续 `odom` 相对协方差清零
- [x] **ROS 2 Humble 顶层节点 (`ros2_ws/src/quad_nav_ros2/mission_manager_node`)**：直接链接 `cpp/quad_nav_core` 单源码，严格校验非空 `frame_id` / `child_frame_id`、同戳 `/quad_nav/odom_status` 悬空急停、乱序/去重/有限性 `/joint_states` 与 9 项 `K` 校验；发布 `/quad_nav/mission_cmd_vel`、`/quad_nav/mission_state`、`/quad_nav/mission_markers`、`/quad_nav/action_request` 并订阅 `/quad_nav/action_feedback`，配套 `stage6_mission.launch.py`、`stage6_mission.rviz`、`docs/STAGE6_MISSION_GUIDE.md` 与 `verify_ros2_stage6.py` 连续 5/5 全过且零残留进程
- [x] **硬验收门槛（纯白名单零真值、全样本不剔除）**：
  - 全场地 10 类障碍 TP 巡检（含主人确认的 `platform_09 → 20° 下斜坡 ramp_10` 真实方向）`10/10 PASS` + 4 组经典交叉混淆负例（方台 vs 桥、台阶 vs 斜坡、侧面窄洞/实墙 vs 限高框、全 NaN vs 断口/轮胎 vs 梅花桩）`4/4` 零误锁 -> `reports/stage6_preview/stage6_all_obstacles_tp.png`
  - 核心可通行障碍单关 100 次随机位姿实测（零真值）：独木桥 **`100/100 (100.0%, falls=0)`**、6 根 L 形桩绕行含 A/C/B 必达圆 **`100/100 (100.0%, falls=0)`**、20° 下斜坡 `ramp_10` **`100/100 (100.0%, falls=0)`**、12 cm 台阶 `stairs` **`95/100 (95.0%, falls=0, odom_drift=5)`**、实景三道 `0.15 m` 垂直围壁 L 坑 **`25/100 (25.0%, falls=0, gait_fail=2, timeout=73)`**（诚实记录底层 `policy.onnx` 越 15 cm 垂直斜隔板上限，留好 `--policy <onnx>` 一键复测入口）；高墙/限高框/高台断口/梅花桩/轮胎阵全部单列 `gait_capability_gap` 诚实门控
  - 100 个未调参随机顺序 3 关组合全赛道串跑：全程无干预完赛 **`96/100 (96.0% >= 90%)`**、零跌倒、零错序、零漏关（归因：`odom_drift=1, tracker_sat=3`）
  - 7 层外包扰动压测（`PerturbedSensorAdapter` + `MjModel` 摩擦 `μ=0.45/1.05`，每层 20 次共 140 次）：`baseline / 80ms 延迟 / 深度空洞 / IMU偏置+指令滞后 / μ=0.45 / μ=1.05` 全部 **`20/20 (100%)`**，`3 帧突发丢帧` **`17/20 (85%, 3 次安全 HOLD, 0 跌倒)`**
  - 真值隔离逐字节等价；C++17 共享预处理+`MissionManager` 单步均值 **`1.312 ms`**（P95 `5.262 ms`, max `5.734 ms`）；Release + UBSan `ctest` / 全量 `89/89` `pytest` / ROS 2 阶段 1–6 全过；产出总览图 `reports/stage6_preview/stage6_mission_overview.png`、全赛道 4 关连续实景短片 `reports/stage6_preview/stage6_course_run.mp4`（8.65 MB）与 `reports/stage6_preview/stage6_metrics.json`
- [ ] **独立验收**：交由 Codex 独立复验全部阶段 6 硬门槛（当前：实现与自检完成，待 Codex 独立验收）
