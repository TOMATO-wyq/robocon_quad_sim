# 实测验收报告 (`TEST_REPORT.md`)

本文档记录在目标主机上使用独立 Conda 环境 `robocon_quad_sim` 实际执行环境检测、单元测试及无头自动化自测（`MUJOCO_GL=egl`）的真实结果。

所有数据均可由以下命令完整复现：
```bash
cd /home/tomato/code/robocon_quad_sim
env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/analyze_inputs.py
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/verify_env.py
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/tomato/miniconda3/envs/robocon_quad_sim/bin/pytest -v
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/tomato/miniconda3/envs/robocon_quad_sim/bin/python scripts/run_self_test.py
```

---

## 1. 已验证 / 未验证总览清单（严格区分，零伪造）

| 验收大项 | 具体检查子项 | 状态 | 实测指标 / 证据文件 |
|---|---|---|---|
| **1. 环境与硬件加速** | Python 独立环境与 ROS 2 `PYTHONPATH` 零泄漏 | **已验证** | `isolated_ok=true` ([reports/env_verification.json](file:///home/tomato/code/robocon_quad_sim/reports/env_verification.json)) |
| **1. 环境与硬件加速** | RTX 5060 Laptop (`sm_120`) PyTorch CUDA 算子执行 | **已验证** | `torch 2.7.1+cu128`, `sm_120_supported=true`, ELU/MatMul 核函数通过 |
| **1. 环境与硬件加速** | MuJoCo `3.17.0` EGL 离屏渲染与米制深度绝对精度 | **已验证** | `1.500 m` 标定靶面实测 `1.500 m`，中心绝对误差 `0.0 m` |
| **2. ONNX 策略与推理** | `inputs/policy.onnx` 与 `inputs/xz2_him.onnx` 加载与元数据解析 | **已验证** | 自动提取 20 项 `metadata_props`、12 关节名、$K_p/K_d$、默认关节角 |
| **2. ONNX 策略与推理** | `6×47=282` 帧主序 (`frame_major_current_first`) 1000 步连续推理稳定性 | **已验证** | 全部输出有限（无 `NaN/Inf`），单步平均延迟 `0.019 ~ 0.062 ms`（远小于 50Hz 的 20 ms 预算） |
| **3. 运动控制接口** | `set_command(vx, vy, wz)` 死区过滤、范围钳位、非法值拦截 | **已验证** | `pytest` `test_motion_controller_and_keyboard_teleop` 通过 |
| **3. 运动控制接口** | 键盘 `W/S`、`A/D`、`Q/E`、`Space` 停止、`R` 重置状态机 | **已验证** | 单元测试 + 1000 步连续指令切换测试通过 |
| **4. 独立视觉与传感器** | 前向相机 RGB、米制深度、内参 `K`、相对机身外参 `T_body_optical` | **已验证** | 在线重配置（`320×240` → `64×64`、高度、俯仰角、FOV）测试通过 |
| **4. 独立视觉与传感器** | 米制深度反投影机体系 3D 点云几何精度 | **已验证** | 关闭离屏 MSAA 后，4 m 视场平地点云最大高度误差仅 **`0.000023 m` (0.023 mm)**；梅花桩 `10 cm` 桩顶与地面高差在机体系点云中精确还原 (`-0.42 m` vs `-0.32 m`) |
| **4. 独立视觉与传感器** | C 方案预留 `64×64` 深度图输出 & Ground Truth 评估门禁隔离 | **已验证** | 非 `evaluation_only` 调用触发 `PermissionError` 拦截已验证 |
| **5. 场地独立管理** | 只读无损组合 `inputs/Robocon2027.xml`（1084 个赛场几何体） | **已验证** | 前后 SHA256 哈希 100% 一致，多区域巡检截图与视频已生成 |
| **5. 场地独立管理** | 平地场景 + 5 类扩展地形（独木桥/斜坡/楼梯/梅花桩/跨栏）加载 | **已验证** | 全部编译通过并生成对应 RGB-D 截图 |
| **6. 安全红线检查** | 核心包零实机串口 / CAN / 电机 SDK 依赖 | **已验证** | AST 静态扫描测试 `test_zero_real_robot_hardware_imports` 通过 |
| **7. 机器人闭环物理运动** | `xz2` 本体加载、平地稳定站立、机身高度与姿态角统计 | **未验证（待提供本体）** | 缺少控制组 `xz2`（含 `FL_shank_joint` 等 12 关节）的 URDF/MJCF 及网格文件；严禁伪造本体参数 |
| **7. 机器人闭环物理运动** | `xz2` 物理引擎闭环速度跟踪误差、急停与重置动态响应、行走时同步视觉采集 | **未验证（待提供本体）** | `MuJoCoSim2SimRunner` 与自测分支已完整实现就绪，放入 `assets/robots/xz2/xz2.xml` 后重跑 `scripts/run_self_test.py` 即可自动产出实测指标与行走视频 |

---

## 2. 实测产出证据索引 (`reports/`)

1. **结构化报告与日志**：
   - 原始文件与主机检测证据：[reports/project_analysis.json](file:///home/tomato/code/robocon_quad_sim/reports/project_analysis.json)
   - GPU / PyTorch (`sm_120`) / MuJoCo / ONNXRuntime 验证结果：[reports/env_verification.json](file:///home/tomato/code/robocon_quad_sim/reports/env_verification.json)
   - 自动化自测指标报告：[reports/self_test_report.json](file:///home/tomato/code/robocon_quad_sim/reports/self_test_report.json)
   - 自测运行日志：[reports/self_test.log](file:///home/tomato/code/robocon_quad_sim/reports/self_test.log)
2. **比赛场地与前向深度相机截图（左 RGB + 右米制深度伪彩）**：
   - 启动区 1 视角：[robocon2027_start_zone_1_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/robocon2027_start_zone_1_rgbd.png)
   - 梅花桩阵视角：[robocon2027_stepping_stones_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/robocon2027_stepping_stones_rgbd.png)
   - 梅花桩机体系 3D 点云与俯视高程投影图：[robocon2027_stepping_stones_pointcloud.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/robocon2027_stepping_stones_pointcloud.png)
   - 轮胎阵视角：[robocon2027_tire_rings_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/robocon2027_tire_rings_rgbd.png)
   - 砾石与斜木桩区视角：[robocon2027_wood_and_gravel_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/robocon2027_wood_and_gravel_rgbd.png)
   - C 方案预留 `64×64` 深度图预览：[c_scheme_reserved_64x64_depth.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/c_scheme_reserved_64x64_depth.png)
3. **5 类模块化预留扩展地形 RGB-D 截图**：
   - 独木桥：[terrain_ext_narrow_bridge_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/terrain_ext_narrow_bridge_rgbd.png)
   - 斜坡：[terrain_ext_ramp_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/terrain_ext_ramp_rgbd.png)
   - 楼梯：[terrain_ext_stairs_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/terrain_ext_stairs_rgbd.png)
   - 梅花桩：[terrain_ext_stepping_stones_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/terrain_ext_stepping_stones_rgbd.png)
   - 跨栏：[terrain_ext_hurdles_rgbd.png](file:///home/tomato/code/robocon_quad_sim/reports/screenshots/terrain_ext_hurdles_rgbd.png)
4. **连续帧 RGB-D 同步巡检视频**：
   - [robocon2027_rgbd_preview.mp4](file:///home/tomato/code/robocon_quad_sim/reports/videos/robocon2027_rgbd_preview.mp4)（60 帧 @ 30 FPS）
