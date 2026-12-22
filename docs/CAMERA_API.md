# 前向 RGB-D、IMU 与评估接口

`configs/camera_d435i.yaml` 配置虚拟针孔相机。默认 320×240、垂直视场 58°、量程 0.10–3.50 m、25 Hz，相对 base_link 的光心位置 (0.24, 0, 0.06) m，下俯 22°。这些是应用选值，未模拟 D435i 的标定、双目噪声、延迟或畸变。XYZ 分别向前、向左、向上。安装高度相对机身原点，非离地高度。

```python
from quad_sim import CameraConfig, MuJoCoSim2SimRunner

cfg = CameraConfig.from_yaml("configs/camera_d435i.yaml")
sim = MuJoCoSim2SimRunner(onnx_path="inputs/policy.onnx", camera_cfg=cfg,
                           enable_gt_evaluation=False)
try:
    sim.set_command(0.4, 0, 0)
    for i in range(100):
        if i == 50:
            sim.camera.reconfigure(width=160, height=120, mount_height_m=0.09,
                                   pitch_down_deg=30, fovy_deg=65)
        t = sim.step_control()
        imu = t.imu
        frame = t.camera_frame
        if frame is None:
            continue
        assert frame.sim_time_s == imu.sim_time_s
        rgb, depth = frame.rgb, frame.depth_m
        K, T = frame.intrinsics.K, frame.T_body_optical
        points = sim.camera.depth_to_pointcloud(frame, target_frame="body",
                                                 stride=2, with_rgb=True)
        panel = sim.camera.make_rgbd_panel(frame)
        # 有图形桌面时可调用 sim.camera.show_realtime_window(frame)
finally:
    sim.close()
```

## 数据约定

- 每次 step_control 推进 4 个物理子步。sim_time_s 是仿真秒，step_index 对应 physics_step，重置后重新计数。相机在控制边界按累计目标帧数采样，默认第 2、4、6…步出图。非整除频率存在一个控制周期以内的采样量化，最高 50 Hz。capture_camera_override=True/False 只强制本次采集或跳过，不改变时钟。
- RGB 为 uint8 [H,W,3]。depth_raw_m 是 MuJoCo 光轴深度，depth_m 为 float32 [H,W]，超范围或无效像素置 NaN，由 valid_mask 标识。depth_64x64_c_scheme 默认将原始深度截断到 0.10–2.00 m 再面积重采样，仅预览。A 方案网络不读取任何图像。
- fx=fy=H/(2 tan(fovy/2))，cx=(W-1)/2，cy=(H-1)/2。光学系 X 向右、Y 向下、Z 向前。点坐标为 ((u-cx)Z/fx, (v-cy)Z/fy, Z)。T_body_optical 将该齐次点转换至机身系。安装旋转使用 Rz(yaw) Ry(pitch_down) Rx(roll) 再乘固定光学轴变换。点云只保留有效像素，target_frame 可为 optical 或 body，返回 float32 [N,3]，开启颜色后为 [N,6]，后三列 RGB 在 [0,1]。
- IMU 每控制步读取 imu_ang_vel、imu_acc、imu_quat。ang_vel_body_rad_s 为三轴角速度，lin_acc_body_m_s2 为比力，quat_wxyz 为姿态，projected_gravity_body 为重力单位向量的机体系投影。直接调用相机时须保证传入数据已在采样状态做过 mj_forward，运行器为此维护独立副本。
- 如需评估，可启用 enable_gt_evaluation（默认开启）。t.gt_eval 包含 pos_world_m、quat_world_wxyz、rpy_rad、lin_vel_world_m_s、lin_vel_body_m_s 和 ang_vel_body_rad_s。直接构造 GroundTruthEvaluator 须给 purpose="evaluation_only"。**仅评估和展示可用，不得接入视觉定位、状态估计、策略或指令生成。** 关闭后 t.gt_eval 为 None。
