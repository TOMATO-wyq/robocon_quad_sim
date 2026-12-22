# 独立视觉与传感器接口说明 (`quad_sim.vision`)

本模块与 RL 运动控制回路**完全解耦**（A 方案策略仅读取本体感知，绝不将深度图送入 `policy.onnx`），为上层视觉感知、局部高程图、越障规划以及未来 C 方案（`64×64` 深度图端到端策略）提供标准化仿真传感器接口。源码位于 [quad_sim/vision.py](file:///home/tomato/code/robocon_quad_sim/quad_sim/vision.py)，默认配置位于 [configs/camera_d435i.yaml](file:///home/tomato/code/robocon_quad_sim/configs/camera_d435i.yaml)。

---

## 1. 坐标系约定与内外参定义

1. **机器人机体系（Body Frame `B`）**：原点位于机器人浮动基座中心，`+X` 朝前、`+Y` 朝左、`+Z` 朝上。
2. **相机光学系（Camera Optical Frame `O`）**：严格遵循 OpenCV / ROS `camera_depth_optical_frame` 标准，`+X` 朝图像右侧（列 `u` 递增）、`+Y` 朝图像下方（行 `v` 递增）、`+Z` 沿镜头光轴朝前。
3. **相对机身外参 `CameraExtrinsics`**：
   - `mount_pos_body_m = (x, y, z)`：镜头光心在机体系下的安装位置（单位 `m`），其中 `z`（`extrinsics.mount_height_m`）即为相对机身参考点的**安装高度**；
   - `roll_deg`, `pitch_down_deg`, `yaw_deg`：相对水平前视方向的安装姿态角（`pitch_down_deg > 0` 表示镜头向下俯视地面）；
   - `T_body_optical`（`4×4 float64`）：满足 $p_{\text{body}} = T_{\text{body}\leftarrow\text{optical}} \, p_{\text{optical}}$。
4. **针孔相机内参 `CameraIntrinsics`**：
   - 由图像宽高 `(width, height)` 与垂直视场角 `fovy_deg` 精确导出正方形像素焦距 $f_x = f_y = \frac{H/2}{\tan(\text{fovy}/2)}$，主点 $(c_x, c_y) = (\frac{W-1}{2}, \frac{H-1}{2})$，以及 $3\times 3$ 矩阵 `intrinsics.K`。

---

## 2. 前向深度相机 API 使用示例

```python
from quad_sim.vision import CameraConfig, ForwardDepthCamera

# 1. 从 YAML 加载配置（或直接构造 CameraConfig）
cam_cfg = CameraConfig.from_yaml("configs/camera_d435i.yaml")
camera = ForwardDepthCamera(mj_model, cam_cfg)

# 2. 与物理引擎当前时刻同步采集 RGB + 米制深度
frame = camera.capture(mj_data, step_index=step)
rgb = frame.rgb              # uint8 [H, W, 3], RGB
depth_m = frame.depth_m      # float32 [H, W], 单位: 米 (m)，超量程像素严格为 NaN
K = frame.intrinsics.K       # float64 [3, 3] 内参矩阵
T_bo = frame.T_body_optical  # float64 [4, 4] 相对机身外参
t_sim = frame.sim_time_s     # float, 与 mj_data.time 完全一致的仿真时间戳

# 3. 深度伪彩色可视化与实时窗口显示
depth_color = camera.colorize_depth(frame)      # uint8 [H, W, 3]
rgbd_panel = camera.make_rgbd_panel(frame)      # uint8 [H, 2*W, 3] 左RGB+右深度
# camera.show_realtime_window(frame)            # 桌面环境下实时弹窗预览

# 4. 米制深度图反投影为 3D 点云（支持 "optical" 相机系或 "body" 机体系）
pcd_optical = camera.depth_to_pointcloud(frame, target_frame="optical")             # float32 [N, 3]
pcd_body_rgb = camera.depth_to_pointcloud(frame, target_frame="body", with_rgb=True)# float32 [N, 6]

# 5. 运行时在线重配置分辨率、安装高度、俯仰角与 FOV（无需重新编译 XML）
camera.reconfigure(width=64, height=64, fovy_deg=58.0, mount_height_m=0.12, pitch_down_deg=30.0)
```

> **面向 C 方案的扩展预留**：当 `c_scheme_enabled=True` 时，`frame.depth_64x64_c_scheme` 会同步产出 `float32 [64, 64]` 的紧凑截断米制深度图；在当前 A 方案中该字段仅供感知调试与下游接口预对齐，**不会输入运动控制策略网络**。

---

## 3. 机载 IMU 与时间戳同步接口

`ImuReader` 从机器人基座 `imu` 站点同步读取：
- `imu.sim_time_s`：物理引擎精确仿真时间 `mj_data.time`（与同一步 `CameraFrame.sim_time_s` 零误差同步）；
- `imu.ang_vel_body_rad_s`：机体系三轴角速度 $(\omega_x, \omega_y, \omega_z)$ (`rad/s`)；
- `imu.lin_acc_body_m_s2`：机体系三轴比力加速度 (`m/s²`)；
- `imu.quat_wxyz` 与 `imu.projected_gravity_body`：姿态四元数及机体系重力单位投影向量。

---

## 4. Ground Truth 位姿读取与严格隔离规范

> **安全与架构红线**：`GroundTruthEvaluator` 获取的世界系三维坐标 `pos_world_m`、欧拉角 `rpy_rad` 及真实机身线速度 `lin_vel_body_m_s` **仅允许用于离线验收报告与速度跟踪误差评估**，严禁接入视觉定位（SLAM/里程计）、状态估计或 RL 策略观测/控制指令生成！

代码层实施了三重强隔离措施：
1. **构造门禁**：实例化 `GroundTruthEvaluator(mj_model, base_name, purpose="evaluation_only")` 必须显式传入关键字参数 `purpose="evaluation_only"`，传入任何其他用途字符串直接抛出 `PermissionError`；
2. **数据标记**：返回的 `GroundTruthEvalSnapshot` 带有只读常量 `FOR_EVALUATION_ONLY = True`；
3. **单向依赖**：`quad_sim/policy.py` 与 `quad_sim/control.py` 不持有 `GroundTruthEvaluator` 的任何引用或参数入口。
