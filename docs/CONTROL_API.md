# 运动控制接口说明 (`quad_sim.control`)

本模块实现与强化学习策略 `command`（`twist`）观测严格对齐的速度控制接口及键盘交互控制，位于 [quad_sim/control.py](file:///home/tomato/code/robocon_quad_sim/quad_sim/control.py)。

---

## 1. 坐标系与物理量定义

所有速度指令均定义在**机器人机体系（Body Frame，右手系）**下，直接对应 `inputs/policy.onnx` 单帧观测索引 `[6:9]`（`observation_names` 中的 `command`，`command_names = twist`，外部缩放系数 `1.0`）：

| 参数 | 物理含义 | 单位 | 正方向约定 |
|---|---|---|---|
| `vx` | 前后线速度 | `m/s` | `+vx` 向前（机体系 `+X`），`-vx` 向后 |
| `vy` | 左右横移线速度 | `m/s` | `+vy` 向左（机体系 `+Y`），`-vy` 向右 |
| `wz` | 偏航角速度 | `rad/s` | `+wz` 逆时针左转（绕机体系 `+Z`），`-wz` 顺时针右转 |

---

## 2. Python API 调用方式

```python
from quad_sim.control import MotionController

controller = MotionController(
    vx_range=(-0.8, 1.2),   # 前后速度限幅 [m/s]
    vy_range=(-0.6, 0.6),   # 横移速度限幅 [m/s]
    wz_range=(-1.2, 1.2),   # 旋转角速度限幅 [rad/s]
    deadband=0.02,          # 零速死区阈值
)

# 1. 发送复合运动指令：以 0.6 m/s 前进，同时以 0.3 rad/s 左转
effective_cmd = controller.set_command(vx=0.6, vy=0.0, wz=0.3)

# 2. 立即急停（三轴归零）
controller.stop()

# 3. 请求重置机器人位姿与策略历史缓存（将在下一个物理步起始处原子执行）
controller.request_reset()
```

### 指令约束与安全保护机制

1. **有限实数校验**：若传入 `NaN` 或 `Inf`，`set_command()` 立即抛出 `ValueError`，防止非法指令污染策略历史缓存。
2. **零速死区过滤**：绝对值小于 `deadband`（默认 `0.02`）的分量自动归零，避免摇杆/数值微小漂移引起原地踏步偏航。
3. **训练分布安全限幅**：
   - **重要说明（已确认 vs 未确认）**：`inputs/policy.onnx` 的 `metadata_props` 确认了指令类型为 `twist` 且输入单位为原始 `(m/s, m/s, rad/s)`（图内 `obs_normalizer` 统计到的训练均值为 `[0.182, 0.001, 0.011]`，标准差为 `[0.549, 0.468, 0.391]`），但未嵌入训练时的精确采样上下界。
   - 当前在 [configs/sim2sim_xz2.yaml](file:///home/tomato/code/robocon_quad_sim/configs/sim2sim_xz2.yaml) 中依据训练分布的约 $\mu \pm 2\sigma$ 区间配置保守安全范围：`vx ∈ [-0.8, 1.2] m/s`、`vy ∈ [-0.6, 0.6] m/s`、`wz ∈ [-1.2, 1.2] rad/s`；超出部分自动钳位并通过 `controller.was_clamped` 标记。待控制组提供训练环境配置后可一键更新该区间。

---

## 3. 键盘交互控制键位映射

在可视化模式（`./run_sim.sh`）下，`KeyboardTeleop` 默认通过 MuJoCo 原生窗口回调接收按键（无需 `root` 或 `/dev/input` 权限）；若当前用户具备 `/dev/input/event*` 读取权限，还会自动启用按住即走模式：

| 按键 | 功能 | 行为说明 |
|---|---|---|
| `W` / `S` | 前进 / 后退 | 调节 `vx`（`+` 前进 / `-` 后退） |
| `A` / `D` | 左移 / 右移 | 调节 `vy`（`+` 左横移 / `-` 右横移） |
| `Q` / `E` | 左转 / 右转 | 调节 `wz`（`+` 逆时针左转 / `-` 顺时针右转） |
| `Space`（空格） | **立即停止** | 立即将 `(vx, vy, wz)` 清零为 `(0.0, 0.0, 0.0)` |
| `R` | **重置** | 清零速度指令，并将机器人位姿、关节角速度及 6 帧策略观测历史缓存完整恢复到初始站立状态 |
