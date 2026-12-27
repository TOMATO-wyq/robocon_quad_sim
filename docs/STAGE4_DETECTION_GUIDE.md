# ROBOCON 四足视觉导航 · 阶段 4 独木桥几何检测与多帧锁点指南

## 1. 架构概览（纯 C++17 单源码双薄适配）
阶段 4 在 `cpp/quad_nav_core/` 落地 6 步统一几何校验框架、首关“独木桥”检测与 `odom` 下多帧锁点库（阶段 4 引入于 v5，当前统一核心库已演进至 **C ABI v8** / `QUAD_NAV_CORE_ABI_VERSION = 8U`，所有输入/输出结构体强制 `struct_size == sizeof(*ptr)` 严格校验）：

1. **Step 1（重复帧门控）**：重复或非递增深度时间戳绝不计票，仅按当前 `odom` 输出预测投影。
2. **Step 2（反投影 + 去自体 + 重力对齐）**：复用阶段 1 D435i `0.28–3.50 m` 深度反投影与 `R_bg_b = Ry(pitch) * Rx(roll)`，严格保留有效射线信息，**绝不将 `NaN` 补成远点或假跌落**。
3. **Step 3（支承面分割）**：结合足下支承先验与重力约束 RANSAC（法向偏重力 `≤ 6°`）提取多层水平面，保留负高差证据，不把最大面无条件当绝对零。
4. **Step 4（物理 ROI 裁剪）**：默认 `x ∈ [0.45, 3.35] m`、`|y| ≤ 0.95 m`、`h ∈ [-0.20, 0.22] m`（通过 `configs/bridge_detector.yaml` 可调）。
5. **Step 5（几何拟合 + 防混淆正证据）**：
   - 顶面平面质量门控（`RMS ≤ 8 mm`、法向倾角 `≤ 5°`、足迹平面内点占比 `≥ 85%`），彻底滤除 L 坑粗糙碎石与木块；
   - 两轮纵切片拟合左右平行边（共视 `≥ 0.50 m`、平行差 `≤ 5°`、截宽波动 `≤ 0.04 m`、默认宽 `0.35–0.45 m`、高 `0.07–0.13 m`）与入口横边（结合前立面精化入口纵向精度）；
   - 通过 **“来路低地面 → 入口台阶 → 内部连续支承”** 消除 `180°` 朝向翻转；
   - **核心防混淆正证据 (`bridge_vs_platform`)**：左右桥边外侧必须独立具备**实测低地面点**或**有效射线穿过桥顶延长面后打到低处**（`NaN` 与视锥外均判 `UNKNOWN`，绝不误当跌落），拒绝 `0.80 m` 方平台与被视锥裁窄的半个平台；
   - **严格出口可见性**：出口被量程/视锥/遮挡截断时保持 `length_known=false`（`length_m=NaN/None`），绝不拿最远点云虚构长度或 `P3/P4`。
6. **Step 6（`odom` 多帧锁点 `ObstacleTrackBank`）**：按采集时间戳插值 `T_OB(t_capture)` 变换至 `odom`，1-to-1 关联，最近 `6` 帧至少 `4` 帧一致（位置创新 `≤ 0.05 m`、角差 `≤ 5°`、协方差校验通过）才锁点，小增益平滑融合（角度走最短弧），输出 `H` 系锚点 `P1=(-a,0)`, `P2=(0,0)`, `P3=(L/2,0)`, `P4=(L,0)`。

## 2. 编译与验收命令

```bash
# 1. 编译纯 C++17 核心库 (Release) 并运行原生 ctest
bash scripts/build_cpp_core.sh

# 2. 编译 ROS 2 Humble 节点工作空间
bash scripts/build_ros2_ws.sh

# 3. 阶段 4 ROS 2 节点自环回验收（正例锁点 + 负例零误锁 + 异常消息拦截）
bash -c 'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE; export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && python3 scripts/verify_ros2_stage4.py'

# 4. 启动阶段 4 ROS 2 + RViz2 可视化
ros2 launch quad_nav_ros2 stage4_bridge_detect.launch.py launch_rviz:=true

# 5. 运行阶段 4 完整 100 正例 + 100 负例硬门槛基准与效果图生成
MUJOCO_GL=egl python scripts/run_stage4_demo.py
```

## 3. ROS 2 话题接口 (`bridge_detector_node`)
- **订阅**：
  - `/camera/depth/image_rect_raw` (`sensor_msgs/Image`, 支持 `32FC1` / `16UC1` 与大小端)
  - `/camera/depth/camera_info` (`sensor_msgs/CameraInfo`)
  - `/imu/data` (`sensor_msgs/Imu`)
  - `/quad_nav/odom` (`nav_msgs/Odometry`)
  - `/quad_nav/odom_status` (`geometry_msgs/Vector3Stamped`，与里程计同戳同坐标系，x 为健康枚举、y 为置信度、z 为 0–4 整数支撑腿数。故障会清空旧跟踪历史，首个恢复配对之前的深度帧不得参与插值或投票。)
- **发布**：
  - `/quad_nav/bridge_markers` (`visualization_msgs/MarkerArray`：拟合外框、左右双边线、入口横边、中心轴箭头、`P1–P4` 锚点及锁点状态文字)
  - `/quad_nav/bridge_track` (`geometry_msgs/PoseStamped`：仅锁定后发布 `odom` 下入口中心与桥轴向)
  - `/quad_nav/bridge_status` (`std_msgs/String`：每帧结构化 JSON 诊断状态)
