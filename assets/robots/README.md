# 机器人本体模型挂载目录 (`assets/robots/`)

本目录用于独立存放四足机器人本体模型（MJCF `.xml` 或转换后的 MJCF + `meshes/`），与场地模型（`assets/scenes/` 及只读的 `inputs/Robocon2027.xml`）严格解耦管理。

## `xz2`（行者二代）机器人模型接入要求

控制组提供的 `inputs/policy.onnx` 与 `inputs/xz2_him.onnx` 元数据已确认以下必须匹配的关节与本体命名契约：

- 浮动基座根连杆（含 `<joint type="free"/>`）：默认自动识别唯一的浮动基座 `body`（如 `base` / `trunk` / `base_link`）。
- 12 个驱动关节名（必须按以下名称存在于机器人 MJCF 中，部署器会按名称自动建立索引映射，不强依赖 XML 书写顺序）：
  1. `FL_hip_joint`, `FL_thigh_joint`, `FL_shank_joint`
  2. `FR_hip_joint`, `FR_thigh_joint`, `FR_shank_joint`
  3. `RR_hip_joint`, `RR_thigh_joint`, `RR_shank_joint`
  4. `RL_hip_joint`, `RL_thigh_joint`, `RL_shank_joint`
- 拿到控制组提供的 `xz2` MJCF/URDF 后，将其放入 `assets/robots/xz2/xz2.xml`（网格置于 `assets/robots/xz2/meshes/`），即可直接通过：
  ```bash
  ./run_sim.sh --robot assets/robots/xz2/xz2.xml --scene robocon2027
  ```
  启动完整物理闭环仿真。
