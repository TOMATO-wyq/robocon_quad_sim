# Stage 7 Self-Test Report — Tag-Free Autonomous Cross-Stage Transfer, Directed Search & Recovery

## 1. Architecture & Owner Policy Compliance

- **No Frame-to-Frame VO**: Continuous 50 Hz IMU + 12-joint leg odometry (`odom -> base_link` published by `leg_odom_node`) drives all in-motion tracking. Absolute tag-free relocalization runs in stopped/low-speed observation windows using D435i depth point clouds against fixed rigid obstacle geometry only, publishing `map -> odom` separately via `mission_manager_node` (REP-105 single-parent TF tree).
- **No Outer-Wall Dependency + 4 Anti-Crowd / Referee Rejection Gates** (`cpp/quad_nav_core/src/relay.cpp`, `cpp/quad_nav_core/src/relay_geometry.cpp`, `cpp/quad_nav_core/src/pole_slalom_detector.cpp`):
  1. **Height & Top-Cap Gate**: Rejects uncapped or >0.75 m tall vertical trunks/legs (`pole_slalom_detector` top-cap check).
  2. **Rigid Multi-Feature Geometry Gate**: Rejects isolated single posts and wrong-pitch/wrong-axis constellations.
  3. **Odom-Frame Multi-Frame Static-before-Vote + Zero-Grey-Zone Dynamic Retraction + Live Two-Arm, Synced Track/View FOV Eviction & Unmoved-Approach Pre-Translation / Single-Fault Guard**: 1-to-1 continuous-odom `PoleTrack` matching maintains an initial stationary anchor (`anchor_xy`) and requires `>= 7` frames / `>= 0.235 s` with both pairwise spread and anchor drift `<= 0.036 m` to earn (and continuously maintain) static confirmation; any track exceeding `>= 0.038 m` at `>= 0.18 m/s` or `>= 0.045 m` from its anchor latches dynamic immediately, increments `dynamic_rejected_`, retracts all residual points from `views_`, and resets `matches_`/`stable_lock_`. Non-dynamic `pole_tracks_` expire globally after `<= 0.16 s` (`0.45 s` for dynamic tags) and are evicted synchronously with `views_` whenever absent inside reliable D435i FOV (`0.70–3.10 m`) for `> 0.09 s`. Every match vote requires live current-frame confirmed-static support on **both** the long arm (`P0–P3`) and short arm (`P4–P5`); `Transit -> Observe` clears `pole_tracks_`, `views_`, and votes; and `Phase::Approach` holds stationary briefly (`0.24 s`) and keeps `observe_poles()` active until planar translation begins, aborting back via `recover("approach_target_lost_or_dynamic")` (restoring `pre_lock_map_`) if any locked short-arm post latches dynamic or disappears inside interior reliable FOV (`half_fov - 0.14 rad`). Furthermore, any single-tick `DEGRADED`/`AIRBORNE` observation-clearing event during unmoved `Phase::Approach` (`!approach_moved_`) immediately rolls back the unverified lock (`map_ = pre_lock_map_`, `applied_ = false`) to `Phase::Observe` (`rollback_unmoved_approach`) preserving the original search deadline, and a hard invariant guard in `Phase::Approach` forbids issuing any planar translation when `!approach_moved_ && (!applied_ || approach_short_odom_.empty())`.
  4. **Prior-Layout Spatial Gate**: Rejects unexpected objects appearing in open floor outside prior obstacle footprints (`prior_rejected`, `dynamic_rejected`).
  - All 4 gates operate strictly as localization/target-matching rejection filters and **never** trigger improvised dynamic detours.
- **Strict Obstacle Avoidance & Configurable Static-Box Bypass**:
  - Single-stage traversal (`narrow_bridge`, `l_piles_slalom`, `ramp`, `stairs`, `rough_pit`) disables general obstacle avoidance completely and hands full control to the dedicated skill FSM.
  - Cross-stage flat-ground transfer and `course.yaml` configurable `mode: bypass` (`fallback: bypass`, `reason: gait_capability_gap`, `exclusion_box`) plan 2D detours strictly around explicitly declared static exclusion boxes for non-active stages (current target entrance whitelisted); bypassed stages are recorded as `BYPASSED` and never counted toward `completed_stages`.
  - Active fixed-relay stages (`narrow_bridge`, `l_piles_slalom` / `pole_slalom`) cannot be marked `mode: bypass` or `fallback: bypass`, and **no** exclusion box (regardless of `obstacle_type` name) may intrude into the active bridge approach/deck/exit corridor or the active L-slalom mandatory weave corridor (`staging -> Circle A -> long arm P0–P3 flanks -> Circle C -> short arm P3–P5 flanks -> Circle B`); such conflicting configurations are rejected at parse/construction time in C++ (`Route::parse` + `Manager::Manager`), Python (`load_course_bypass_plan`), and ROS 2 (`mission_manager_node`, which logs `RCLCPP_FATAL` and exits cleanly with `rc=1`).
  - `CppMissionManager.from_course_yaml(..., apply_bypass=True)` is explicitly documented as the sequential obstacle manager (omitting `BYPASSED` stages from active execution and recording their metadata/exclusion boxes separately without a global 2D flat-ground detour planner; global 2D detour planning lives in `Relay.from_course_yaml()` / `plan_static_bypass_route()`).
  - Unexpected close-range flat-ground blockage triggers controlled braking to standstill and bounded wait (`blocked_wait_timeout` safe `HOLD`), never an improvised swerve.
- **Strict Decoupling of Camera Liveness vs. Bridge/Map Geometry Evidence**:
  - During active skills (`Phase::Bridge` / `Phase::Weave`), transient `kDegraded` (`active_stance_legs >= 1`) frames with valid depth refresh Relay camera liveness (`fresh_`) only—both in C++ (`relay.cpp`, `mission_fsm.cpp`) and ROS 2 (`odom_pair.hpp::valid_capture_for_relay`, `mission_manager_node.cpp`)—eliminating false `HOLD(camera_stale)` while strictly forbidding any update to `bridge_proposal`, `exit_votes_`, `p2_odom`, `p4_odom`, `Floor`, or `observe_poles`.
  - Furthermore, in `mission_fsm.cpp`, locked bridge states (`cur_bridge_state != kSearch && != kReacquire`) pass `bridge_has_depth = false` whenever `!odom_pose_healthy`, preventing `BridgeSkillFSM` from misinterpreting withheld degraded geometry as visual occlusion and prematurely latching `blind_mode_active_` / `exit_frozen_`.
  - Hard faults (`kAirborne`, `kFault`, zero stance, stream gaps) immediately invalidate captures and latch `HOLD(lost_support)` after sustained support loss.
- **Single Velocity Outlet**: `mission_manager_node` owns the sole `/quad_nav/mission_cmd_vel` output across `BRIDGE -> OBSERVE/SEARCH -> RELOCATE -> ALIGN -> SLALOM` handoff with zero publisher conflicts.
- **Truth Isolation & No Artificial Markers**: Zero AprilTags or artificial beacons; bit-exact parity confirmed with `TruthLogger` on vs. off; `tests/test_stage7_relay.py` AST guard forbids any truth-field references in `quad_nav/relay.py`.

## 2. Current Commit Verification (Unmoved-Approach Single-Fault Rollback Fix over `4f75229`)

All measurements in this section were freshly executed on the current working tree (fixing the single Codex `4f75229` Item 1 blocker: single-tick `DEGRADED`/`AIRBORNE`/IMU fault clearing `approach_short_odom_` while leaving unmoved `Phase::Approach` active, plus syncing two stale comments in `relay.cpp`):

### 2.1 Build, Unit & ROS 2 Regression Matrix

| Check | Result | Notes |
|---|---|---|
| Release C++ build & CTest (`test_quad_nav_core`) | **1/1 PASS** (1.69 s, 0 warnings) | Includes new C++ F1v-C unmoved-`Approach` single-tick `DEGRADED`/`AIRBORNE` rollback & genuine-L re-lock tests |
| UBSan Debug build & CTest (`-fsanitize=undefined -fno-sanitize-recover=all`) | **1/1 PASS** (150.53 s, 0 warnings, 0 UB) | Zero undefined behavior across all C++ tests including new F1v-C state-machine tests |
| ROS 2 Humble build (`quad_nav_ros2`) | **PASS** | Sequential `-j1` Release build |
| Single-core `taskset -c 0` ROS 2 regressions (`stage2..7`, `timing`, `discontinuity`) | **8/8 PASS** | `ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=76`, zero regressions across Stages 2–7 |
| Isolated `pytest -q` (Stages 1–7) | **118/118 PASS** (108.65 s) | Includes 15/15 `tests/test_stage7_relay.py` (new permanent `test_stage7_f1v_unmoved_approach_single_fault_rollback`) |

### 2.2 Codex `4f75229` Item 1 Repro & Full Adversarial Summary

| Scenario | Verified Result on Current Commit |
|---|---|
| `edge.py blink` (6 gaps: `120..320 ms`, 310 ticks) | **6/6 PASS**: `lock=None`, `move=None`, `maxdist=0.0 m`, `end=OBSERVE` |
| `edge.py turn` (`gone/run 10/17/21`, `jitter`, `jitter_drop`) | **8/8 PASS**: all 6 decoys `rollback=True`, `move=None`, `maxdist=0.0 m`; `jitter`/`jitter_drop` translate (`1.56 m`) with `dynamic=0` |
| `edge.py pause` (`pause_gone_{DEGRADED,AIRBORNE}`, `pause_run_{DEGRADED,AIRBORNE}`, `pause_jitter`) | **5/5 PASS**: all 4 decoys roll back on tick 33 with **`move=None`, `maxdist=0.0 m`, `end=OBSERVE`, `done=None`**; `pause_jitter` cleanly rolls back, re-locks, and translates (`move=152`, `maxdist=1.3588 m`, `dynamic=0`) |
| Real MuJoCo `physical_edge.py` (`gone_healthy`, `run_healthy`, `gone_deg`, `run_deg`, `gone_air`) | **5/5 PASS**: `gone_deg`/`run_deg`/`gone_air` immediately roll back to `OBSERVE(approach_evidence_cleared)` at `32.32 s`, **`trans=None`, `dist=0.0097 m`, `HOLD(search_budget)` (`completed=1`), `contacts=0`, `fall=0`** (previously `1.651 m`, false `DONE`) |
| Real MuJoCo `physical_imu.py` (`gone_imu`, `run_imu`, raw 0-accel IMU at `32.32 s`) | **2/2 PASS**: both roll back to `OBSERVE(approach_evidence_cleared)` at `32.32 s`, **`trans=None`, `dist=0.0097 m`, `HOLD(search_budget)` (`completed=1`), `contacts=0`, `fall=0`** (previously `1.653 m`, false `DONE`) |
| Real MuJoCo Full-L Positive Control (`Robocon2027.xml`, `202807 t0` + `32.32 s` `DEGRADED` / 0-accel IMU) | **2/2 PASS**: both roll back cleanly at `32.32 s` (`saw_rollback=True`), re-lock genuine static L-poles, and finish **`DONE` (`completed=2`), `contacts=0`, `falls=0`** (`tail_z=0.3032/0.3030 m`, `tail_tilt=2.48/2.54 deg`) |
| Prior Items 2, 3, 4 (unchanged code paths; confirmed by `4f75229` Codex audit + 118/118 pytest + 8/8 ROS 2) | **F2v PASS** (corridor conflicts rejected at construction, ROS 2 `rc=1` + `RCLCPP_FATAL`); **F3 PASS** (ROS 2 `CROSS` `DEGRADED` liveness + genuine fault latches); **F4v**: zero premature `exit_frozen_` and `0.000 mm` degraded-bias sensitivity across all windows (`oneframe` 7/7 `0.000 mm` vs healthy; `exit` window `-0.433 mm` vs all-healthy strictly due to omitted healthy final frames, `0.000 mm` vs matched-window no-bias baseline) |

### 2.3 Closed-Loop MuJoCo Holdout on Current Commit (3 s Post-Terminal Audit)

| Batch | Samples | Valid Handoff | Sequence Completed | `disk_clear` (of all 20) | Falls (incl. 3 s tail) | Pole Contact Steps | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `search` `seed=202807` `t0..t19` (holdout) | 20 | **20/20** (100%) | **20/20** (100%) | **19/20** | **0** | **0** | Matches `4f75229` bit-for-bit on normal holdout (`20/20` `DONE`, `0` falls, `0` pole contacts; only `t7` `proj=False`) |
| `physical_edge.py` + `physical_imu.py` adversarial | 7 | 0/7 (expected) | 0/7 (expected) | — | **0** | **0** | All 7 end safely in `HOLD(search_budget)` (`completed=1`), `trans=None`, `0` contacts, `0` falls |
| Full-L single-fault recovery (`FULL_L_DEG`, `FULL_L_IMU`) | 2 | **2/2** | **2/2** | — | **0** | **0** | Both roll back at `32.32 s`, re-lock genuine L, and finish `DONE` (`completed=2`, `0` contacts, `0` falls) |

## 3. Historical Formal Benchmark Reference (`dafd63c`, Pre-F1–F4 Baseline)

> Note: The table below records the earlier formal `N=100` `seed=202707` run on historical commit `dafd63c` for reference only and is **not** mixed with Section 2's current-commit numbers.

| Mode (`dafd63c`) | Trials | Handoff Passed | Sequence Completed | Falls | Unsafe | 200 Hz Contact-Free | Post-Center Mesh Hits | Visual-Mesh `projection_clear` | A/C/B 150 mm (of completed) | Elapsed Mean (Range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `search` | 100 | 96/100 | 93/100 | 0 | 0 | 98/100 | 0 | 87/100 | 93/93 | 73.11 s (71.88–76.98 s) |
| `visual` (no directed search) | 20 | 13/20 | 13/20 | 0 | 0 | 20/20 | 0 | 18/20 | 13/13 | 72.30 s (70.84–73.84 s) |
| `baseline` (no Stage 7 transfer) | 20 | 0/20 | 0/20 | 0 | 19 | 20/20 | 0 | 20/20 | 0/0 | — |

- Historical `dafd63c` (`seed=202707`, `N=100`) localization reduction: position error median `55.57 cm -> 17.06 cm` (-69.3%), P95 `108.37 cm -> 31.70 cm` (-70.7%); yaw P95 `5.09 deg -> 4.84 deg`.

## 4. Known Limitations & Gait Capability Gaps
- Current `policy.onnx` supports flat/slope/stair walking only; `high_wall`, `platform_gap`, `limit_frame`, `stepping_stones`, and `tire_array` remain `gait_capability_gap` (aligned stop / configurable `mode: bypass`, never counted as traversed).
- Fixed dual-stage `Relay` (`narrow_bridge -> l_piles_slalom`) rejects configurations that mark either active stage as `bypass`; bypassing those stages requires a course route without them as active relay steps.
- Archived H.264 top-down + first-person demonstration videos are stored in `/home/tomato/robocon_sim_videos/stage7_autonomous/`.
