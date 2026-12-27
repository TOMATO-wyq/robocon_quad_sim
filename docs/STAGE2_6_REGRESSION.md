# 阶段 2–6 仿真回归记录

2026-12-27，最终执行版 `ac9d343`，基线为本地 `main` 的 `ad7db9b`。这是修复者的复测记录，独立终验待另行执行。**阶段 2–5 本轮达标。阶段 6 仍未完成实际全程。** 证据目录为 [reports/stage2_6_regression](../reports/stage2_6_regression/)，保留各阶段 JSON、反例和重复运行输出。

## 六步计划与保护范围

1. 先只读核对 HEAD、工作区、[任务清单](NAV_ROADMAP_TODO.md)、五份阶段指南和原报告，区分原作者自测与独立验收。接手时阶段 2 有条件通过，3 和 4 有可复现故障，5 和 6 尚无独立终验。
2. 先让阶段 2 报告、首拍、时钟及双流配对可信，使下游能使用正确的输入。
3. 优先排除阶段 3 故障后误起步，再做 60 次跟踪闭环。
4. 隔离阶段 4 的故障前后票据与插值，验证 100 个正例及 100 个负例。
5. 把相同时序测试延伸到阶段 5，复核旧版八项，跑随机过桥和异常刹停。
6. 检查阶段 6 的识别、对准、通行、切关、任务管理、扰动和失败归因，执行全量构建与回归。原 TODO 的独立验收框保持原状。

只使用本机 MuJoCo 与独立域、仅回环的 ROS 2 Humble。运行时输入遵循传感器白名单，真值只由评估端记录并评分。核心采用 C++17 和 Eigen。未接实机，未改策略、场景、物理参数文件或验收阈值。摩擦扰动沿用基准已有的独立仿真模型注入。未新增失败重启或不可见下一关衔接的实现与试验。

保留 `README.md` 和 `quad_nav/mission.py` 的已有修改、辅助驾驶四个文件、模型和全部既有报告。原始 408 份文件的 SHA-256 逐项核对一致。新结果写入单独目录，无推送或 PR。

## 阶段 2　里程计和回放

- 用基线复现普通及 `--skip-ros2` 模式在序列化时缺失 `math`，旧 JSON 仍显示成功。已修导入，阶段 2–6 在计算前写入未完成状态，支持 `--out-dir`。注入初始化失败的测试验证旧成功标志被清除。普通模式完整通过。跳过 ROS 的非 ROS 项通过，`all_passed=false`。
- 正常 1.00 s 后插入 1.50 s 超长关节或负协方差 IMU，再送 1.02–1.50 s 的 25 对。旧版对照 25/25，两个异常组均 0/25。先验证再推进时钟和操作队列后，两组均恢复 25/25，终值位置、姿态、速度及协方差与对照一致。5 ms 可配，5 ms + 1 ns 拒绝，补新配对可恢复。
- RGB 订阅晚 650 ms，基线本次收到 25/50 帧，交接记录为 26/50。回放等齐所有启用话题后，IMU、深度、内参和 RGB 均从第 0 拍开始，50/50 帧时间戳逐项一致。保留原等待超时和告警，未承诺无限期等待。
- 静立 30 秒共 1500 拍，最大漂移 **0.6174 cm**，门槛 2 cm。下表是滑窗数量和三维位移、航向 P95，单位为 cm 和度。悬空退化和 100 步真值隔离通过。

|运动|0.41 m 窗数|位移 P95|航向 P95|0.90 m 窗数|位移 P95|航向 P95|
|---|---:|---:|---:|---:|---:|---:|
|直行|549|0.9713|0.0426|501|1.5878|0.0519|
|侧移|524|1.8235|0.0320|447|3.7588|0.0386|
|转向|545|1.2251|0.0493|490|2.0468|0.0795|
|斜行|544|1.3103|0.0791|490|2.2971|0.1393|
|上限| |2|1.5| |4|2|

## 阶段 3　故障停车和跟踪

`odom_pair.hpp` 统一处理阶段 3–6 的里程计和状态。时间戳精确到纳秒，两路逐流单调。错误状态或数据淘汰故障时刻及更早的未配对项。首个分量到达时就开始用稳态时钟计时，后补另一半或重发相同戳都不能刷新。两路相对已配对时刻偏差超过 45 ms 也会刹停。

基线复现 7 个误起步序列，包括 `status(1.02) → AIRBORNE(1.04) → 停车 → odom(1.02)`、`odom(2.02) → NaN/Inf → 停车 → 旧健康状态`、两个方向的 50 Hz 单边流跨 320 ms 后迟补第一拍，以及两个方向的孤帧静置 210 ms 后补包。复测都保持零速，新的健康配对能恢复。

|轨迹|到达|跌倒|横向 P95 cm|航向 P95 °|终点 P95 cm|
|---|---:|---:|---:|---:|---:|
|2 m 直线|30/30|0|2.4085|0.9351|3.6775|
|±0.20 m S 弯，各 15 次|30/30|0|1.9708|0.8797|3.1949|
|上限| |0|3|3|5|

## 阶段 4　检测与锁点

- 50 Hz 里程计，1.00、1.04、1.08 s 各投一票，1.12 s 注入 NaN 置信度、NaN 位置或支撑腿数 −1、5、1.5。基线 5 种输入在恢复 1.14 s 后补发 1.12 s 深度均误锁。现已清空故障前票据，按首次恢复时刻约束插值，精确命中时取同戳记录。1.12 和 1.13 s 补帧均无票无锁，恢复后接受 0 到 4 的整数腿数，重新采满四票才锁定。指南已列 `/quad_nav/odom_status`。
- 稀疏切片只在边缘有重复采样时裁点，消除低分辨率接近过程的桥宽跳变。正例 **100/100** 锁定，入口纵向、横向和航向 P95 为 **0.5674 cm、0.1439 cm、0.2327°**，门槛分别为 4 cm、2 cm、2°，最低 95/100。四组负例误锁 **0/100**。遮挡远端时长度保持未知。
- 最终独立运行 450 帧均值 **2.444 ms**，P95 为 2.566 ms，满足均值低于 5 ms。并行重载时曾测得 6.041 ms 未达标，先前单独测得 2.460 ms。保留重载数据，不能由本次单独成绩推断并行负载下也能满足预算。

## 阶段 5　独木桥

逐项复核双节点 SEARCH、CROSS 的 `deck_obs` 与盲区、AIRBORNE 即停、`get_active_path()`、帧名和重复关节或时间戳、ALIGN 超时、非有限值及含失败样本的 P95。原版下游两个节点都能因迟到的状态包使用旧里程计。现按首包时间校验，新鲜健康戳才推进正常控制。短暂 DEGRADED 即停，真正恢复后可继续。单个错误远端观测不会缩短活动路径。双节点测试的深度渲染改为向量运算，60/60 帧逐字节一致。

|递进测试|结果|补充核对|
|---|---:|---|
|平地低边、宽低桥|10/10、5/5|全样本|
|真尺寸固定对中|20/20|桥宽 0.40 m，长 3.00 m|
|随机真桥、末段强制盲行|100/100|零跌倒、零误切关，最低 95/100|
|异常丢帧与遮挡|20/20 HOLD|零次无依据入桥|

随机组后足清线误差 P95 为纵向 **4.106 cm**、横向 **2.764 cm**、航向 **1.241°**，上限为 5 cm、3 cm、3°。1500 拍 C++ FSM 均值 27.17 μs，P99 为 31.16 μs。ROS 双节点实测 3 m 入桥、过桥、后足清线到 NEXT，另测过早丢失视觉时 HOLD。

## 阶段 6　识别、停车与实际通行

`configs/course.yaml` 是 Humble 任务节点的默认顺序来源。楼梯上平台后要先跨平台断口，才到 20° 下坡，之后是 L 坑、独木桥和 L 形绕桩。保留显式 `course_stages` 参数。切关清理上一关的检测、配对与动作状态。对准依赖最近五帧中的三张空间一致票，负例也占窗口，同一里程计戳不能重复计为停稳。

基线允许在 PRE_STAGE_ALIGN 提前提交成功，随后越过尚未就绪的动作请求。现只在当前关动作请求已就绪时接受反馈，校验关卡编号及布尔类型，腾空豁免只适用于相应跳跃动作。ROS 回环用模拟反馈检查接口和三节点单父 TF 树。回环中的 MISSION_COMPLETE 只证明动作协议能推进。

### 识别和能力停车

10 类正例都识别正确。4 组混淆负例均拒绝误锁，覆盖方台与桥、楼梯与斜坡、侧洞或实墙与限高框、全 NaN 与断口及轮胎与梅花桩。以下五类在实景 MuJoCo 中从搜索进入 PRE_STAGE_ALIGN，再进入 CAPABILITY_HOLD。均已对准、请求就绪、输出零速、无跌倒，归因为 `gait_capability_gap`。

|障碍|到停车拍数|动作请求|实际通行|
|---|---:|---|---|
|高墙|168|ACTION_JUMP|必过，未通过|
|平台断口|55|ACTION_JUMP|必过，未通过|
|限高框架|131|ACTION_CROUCH|可选，未通过|
|梅花桩|144|ACTION_FOOTHOLD|可选，未通过|
|轮胎矩阵|177|ACTION_FOOTHOLD|可选，未通过|

从默认路线的楼梯出发，305 拍后只完成 1 关，在断口前停车。没有外部专项动作执行器，未完成跨断口及其后连续下坡。下坡单关从 platform_09 朝 ramp_10 单独测试。可选项只免除当下的实际通行要求，仍保留感知、对准、停车和换模型验证。

### 单关与离线评分

`3796e78` 在单关完成或切关时，以独立记录的机身中心坐标核对出口线和通道宽度，检查进入、锁定、清线时间及关序。阶段 5 的后足误差标准独立保留。原有随机种子受进程内置哈希影响，已改用确定的编号和种子。历史记录的 L 坑 25/100、随机三关 96/100 不能与新样本直接配对。

进一步回放发现，第 5 和第 56 号绕桩样本虽经过 A、C、B 必达圆并到达出口，足端或小腿仍与桩接触。`b66c31b` 在单关、含桩的随机三关和四关演示中，使用初始状态副本和逐拍执行器目标，离线重放 200 Hz 下的每个物理步。回放末态时间、位置、速度必须与原仿真完全一致。按物理步去重统计接触，任何接触均判该次失败，同时单列零碰桩门槛。控制端不读取这些接触信息。

路径修正让机身沿桩列前进，转角保留预转向，在相邻桩之间再横移。绕桩的侧移前馈上限从 0.24 调至 0.28 m/s，侧向指令上限仍为 0.30 m/s。未更换 ONNX 或改动仿真物理。中间版 `b66c31b` 的单关绕桩为 98/100，第 60、69 号分别碰到短边第一根桩和转角桩。记录完单关后中止该版后续批次。`ac9d343` 在短边中间增加垂直于桩列的横移段，保留上述两个反例和第 5 号作为固定回归。

|单关|通过|跌倒|失败归因|
|---|---:|---:|---|
|独木桥|100/100|0|无|
|L 形绕桩|99/100|0|碰桩 1|
|20° 下坡|100/100|0|无|
|12 cm 楼梯|96/100|0|超时 3、里程计低置信 1|
|实景 L 坑|16/100|0|超时 77、出口不符 7|

独木桥、绕桩、下坡和楼梯每项要求至少 95/100 且零跌倒。绕桩 A、C、B 三个圆的最坏最近距离分别为 0.253、0.019、0.125 m，逐次限制为 0.35 m。100 次单关、63 条含桩三关路线和 1 次四关演示共回放 **1,416,848 个物理步**，其中 **96 步**接触桩。单关与三关中的接触样本编号分别为 `[95]` 和 `[11, 22, 47, 75, 92]`。

按原种子重放全部 6 个碰桩失败样本，整条记录与原始 JSON 一致。单关第 95 号的左后小腿在第 7017–7022 个物理步碰到末桩 `L_pile_posY2`，累计 30 ms。三关第 11、22、47、75、92 号也均为左后小腿，接触分别为 38、1、26、6、19 步。每步 5 ms，累计值不代表连续接触时长。整体成绩保留这 6 次失败。后续在隔离目录用相同核心配置试验延后向 B 点回中的路径，这 6 次和单关第 5、60、69 号共 9 次均无接触。该方案未纳入本版成绩。

这里的零碰桩是队内额外检查。三圆最近距离、实际出口与碰撞单独核算。此版没有完整核验赛事表 2 的平面投影跨桩和 S 形要求，不能仅据到点或无碰擦宣布赛规全部通过。

**实景 L 坑未达成稳定通关。** 23 次状态机宣布完成，离线终点核对仅 16 次在出口线外且处于通道内，另有 77 次超时。回放 7 个位置不符的样本，按首过 y=0.45 m 处线性插值，允许横坐标范围为 [−6.70, −5.70] m。第 50、65 号过线时尚在范围内，结束时已偏出。第 66、70、72、84、98 号过线时已在范围外。7 次都按失败统计。保留实测超时和出口不符，缺乏证据将它们全归为步态能力缺口。基准中的全样本评分与零跌倒只验证数据完整和跌倒情况。

### 随机三关及扰动

100 条随机三关从五类地形中无放回抽取，包含直坑和随前序高度选择的上坡或下坡。它们不能代替实景 L 坑或默认六关路线。按离线出口坐标和状态日志复核，本轮 **90/100**，跌倒 0，错序 0，漏关 0。要求至少 90/100 且三项均为零。有 5 次碰桩、2 次楼梯里程计低置信停车、3 次独木桥净空不足停车。后两项是原始 `hold_reason`，在核心中分别映射为 `odom_drift` 和 `tracker_sat` 分类，不能据此确认实际漂移量、跟踪器饱和或 IMU 失效。

调试时首次逐关核对发现 4 次上坡提前完成。上坡现要求后足越线与落地倾角同时满足，楼梯登顶后减速。另一次在第 83 号的直坑中，机身离出口还有 3.60 cm 就报完成。跟踪器走到直坑原规划终点后再核对后足，修复当时该样本越线 9.20 cm。后续绕桩路径改变会影响串跑起点，本版第 83 号越线 21.27 cm。各关实际值见 `random_course_permutations.trial_log`。桥面与出口也按曝光戳补偿到当前坐标。

|独木桥与坡道扰动|通关|安全停车|跌倒|
|---|---:|---:|---:|
|基线|20/20|0|0|
|80 ms 视觉延迟|20/20|0|0|
|连续丢 3 帧|17/20|3|0|
|深度空洞和边缘膨胀|20/20|0|0|
|IMU 偏置和一拍指令滞后|20/20|0|0|
|低摩擦 0.45|20/20|0|0|
|高摩擦 1.05|20/20|0|0|

七层共 137 次通关、3 次安全停车。逐层要求通关与安全停车之和为 20，并且零跌倒。真值隔离比较 230 步，输出逐字节相同。C++ 共享预处理加任务管理均值 1.310 ms，P95 为 5.293 ms，最大值 5.710 ms。四关视频单独演示独木桥、楼梯、下坡和绕桩，记录完成标志 `true`，没有平台断口。

**阶段 6 结论**　未通过队内零碰桩检查 `zero_slalom_contacts`。`benchmark_passed=false`，`real_course_completed=false`，`all_gates_passed=false`。基准命令退出码为 1。小样本及跳过 ROS 的命令仅验证执行与报告，不授予完整通过。

## 构建与交叉检查

- Release CTest 和开启 UBSan 且遇错终止的 CTest 各通过 1/1。Humble 编译 1 个包成功。阶段 1–6 的 ROS 2 节点回环及故障时序脚本各 5/5，通过信息见 [回归日志](../reports/stage2_6_regression/regression.log)。阶段 1–5 对应 `3796e78`，后两次代码提交集中在阶段 6，任务管理和时序在 `ac9d343` 再测。
- 共享工作区完整 pytest 通过 110 项。将 `git archive` 导出的 250 个文件逐一与 `ac9d343` 的对象核对，外接同一份本地 `third_party` 仿真资源。干净目录内 Release CTest、Humble 构建、时序测试及 pytest 的 99 项全部通过。差额为未纳入提交的 11 个原有辅助驾驶用例。两次 pytest 都有 MuJoCo 的空前缀模型保存提示，本轮未保存拼接模型。
- Orca 中断时两个阶段 6 任务都只留下 `incomplete` 标记，已排除这两次中断。阶段 2–5 原始 JSON 与本轮最终阶段 6 的 [逐次记录](../reports/stage2_6_regression/stage6_metrics.json) 一并存档。阶段 6 只将每条试验折为一行，反序列化后与原始 JSON 逐字段校验一致。
- 建议独立验收在新域、新目录先按固定种子重放，再换独立种子。对故障前后的补帧次序、5 ms 边界、单侧超时、低分辨率与并行负载分别测试。逐条核对过桥后足、绕桩触碰、实际出口和切关顺序。后续具备专项执行器时，应实测高墙、楼梯至断口和断口至下坡的连续通过，并复核 L 坑。当前未验证新步态模型，也未将模拟完成反馈计入通行。

## 如何复验

在项目根目录运行。先准备本地 MuJoCo 资源、Humble 和项目 Python 环境。下列命令使用临时目录和仅限本机回环的 ROS 域。串行复验时选一个空闲域即可，本次并行运行的程序使用各自独立的域。默认策略为 `inputs/policy.onnx`，SHA-256 为 `6e5560628a4d5bb48144b9d52b3304f18aac08e9323304bda75165969d00c6cb`。

```bash
D=$(mktemp -d)
PY="$HOME/miniconda3/envs/robocon_quad_sim/bin/python"
C=cpp/quad_nav_core
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=173 ROS_LOG_DIR="$D/ros_log"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH CONDA_PYTHON_EXE
bash scripts/build_cpp_core.sh
cmake -S "$C" -B "$D/ubsan" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG -fsanitize=undefined -fno-sanitize-recover=all" \
  -DQUAD_NAV_CORE_BUILD_TESTS=ON -DQUAD_NAV_CORE_BUILD_C_API=ON
cmake --build "$D/ubsan" --parallel 2
UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir "$D/ubsan" --output-on-failure
MAKEFLAGS=-j3 bash scripts/build_ros2_ws.sh
(
  source /opt/ros/humble/setup.bash
  source ros2_ws/install/setup.bash
  export ROSLIBPATH="$PYTHONPATH"
  unset PYTHONPATH
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -c 'import scripts,os,sys,pytest
sys.path.extend(os.environ["ROSLIBPATH"].split(":"))
sys.exit(pytest.main(["-q","-rs"]))'
)
(
  source /opt/ros/humble/setup.bash
  source ros2_ws/install/setup.bash
  for name in stage1 stage2 stage3 stage4 stage5 stage6 timing
  do
    for run in 1 2 3 4 5
    do
      python3 "scripts/verify_ros2_${name}.py" >"$D/${name}-$run.log" 2>&1 || exit 1
    done
  done
)
"$PY" scripts/run_stage2_demo.py --out-dir "$D/end2"
"$PY" scripts/run_stage2_demo.py --skip-ros2 --out-dir "$D/endskip2"
"$PY" scripts/run_stage3_demo.py --out-dir "$D/end3"
"$PY" scripts/run_stage4_demo.py --out-dir "$D/end4"
"$PY" scripts/run_stage5_demo.py --seed 202705 --out-dir "$D/final5"
"$PY" scripts/run_stage6_demo.py --workers 6 --seed 202706 --policy inputs/policy.onnx --out-dir "$D/finish6"
```

本机 Conda 环境直接加载全部 Humble pytest 插件会遇到 `lark` 缺失，Gazebo 的同名 `scripts` 包也会覆盖项目模块。上面的 pytest 命令先引入本项目 `scripts`，再追加 ROS 依赖目录，关闭第三方自动插件加载。ROS 2 节点测试用系统 `python3`，不共用 Conda 解释器。

用相同模型的逐字节副本核验替换路径、子进程和小样本报告。调用前把环境默认策略指向不存在的路径，检查命令行选择优先。更换为将来实际模型时，应重新按完整样本运行。

```bash
cp inputs/policy.onnx "$D/retest_model.onnx"
(
  export QUAD_NAV_POLICY_ONNX="$D/should_not_be_loaded.onnx"
  "$PY" scripts/inspect_robocon_obstacles.py --all --policy "$D/retest_model.onnx" --out-dir "$D/alternate_tp"
  "$PY" scripts/run_stage6_demo.py --policy "$D/retest_model.onnx" --skip-ros2 --workers 2 \
    --single-trials 1 --course-trials 1 --pert-trials 1 --out-dir "$D/final_alt"
)
```

若只需复现碰桩，以下命令使用仓库中归档的种子和失败编号重放，逐字段核对整条记录。编号从 0 开始。请用上文相同的 Python 环境和策略。

```bash
"$PY" - <<'PY'
import json
from pathlib import Path
from scripts.run_stage6_demo import _run_single_stage_chunk, _run_random_course_worker

data = json.loads(Path("reports/stage2_6_regression/stage6_metrics.json").read_text())
seed = data["seed"]
groups = [
    (data["single_stage_stress"]["l_piles_slalom"],
     lambda ids: _run_single_stage_chunk(("l_piles_slalom", ids, seed))),
    (data["random_course_permutations"],
     lambda ids: _run_random_course_worker((ids, seed + 50000))),
]
for group, replay in groups:
    hits = [r for r in group["trial_log"] if (r.get("pole_replay") or {}).get("contact_steps")]
    if hits:
        actual = replay([r["trial"] for r in hits])
        assert json.loads(json.dumps(actual)) == hits
        print([(r["trial"], r["pole_replay"]) for r in hits])
PY
```

本次数据目录为 `/tmp/quad-codex-26.iWRWodG0`。归档中 JSON 的路径保留运行时原值。图、视频和输入回放在临时目录，可按上述命令重建，未提交二进制。
