# Stage 7 Self-Test Report — Tag-Free Autonomous Cross-Stage Transfer, Directed Search & Recovery

## 1. Architecture & Owner Policy Compliance

- **No Frame-to-Frame VO**: Continuous 50 Hz IMU + 12-joint leg odometry (`odom -> base_link` published by `leg_odom_node`) drives all in-motion tracking. Absolute tag-free relocalization runs in stopped/low-speed observation windows using D435i depth point clouds against fixed rigid obstacle geometry only, publishing `map -> odom` separately via `mission_manager_node` (REP-105 single-parent TF tree).
- **No Outer-Wall Dependency + 4 Anti-Crowd / Referee Rejection Gates** (`cpp/quad_nav_core/src/relay.cpp`, `cpp/quad_nav_core/src/relay_geometry.cpp`, `cpp/quad_nav_core/src/pole_slalom_detector.cpp`):
  1. **Height & Top-Cap Gate**: Rejects uncapped or >0.75 m tall vertical trunks/legs (`pole_slalom_detector` top-cap check).
  2. **Rigid Multi-Feature Geometry Gate**: Rejects isolated single posts and wrong-pitch/wrong-axis constellations.
  3. **Odom-Frame Multi-Frame Static-before-Vote + Zero-Grey-Zone Dynamic Retraction + Live Two-Arm, Synced Track/View FOV Eviction & Pre-Translation Approach Verification**: 1-to-1 continuous-odom `PoleTrack` matching maintains an initial stationary anchor (`anchor_xy`) and requires `>= 7` frames / `>= 0.235 s` with both pairwise spread and anchor drift `<= 0.036 m` to earn (and continuously maintain) static confirmation; any track exceeding `>= 0.038 m` at `>= 0.18 m/s` or `>= 0.045 m` from its anchor latches dynamic immediately, increments `dynamic_rejected_`, retracts all residual points from `views_`, and resets `matches_`/`stable_lock_`. Non-dynamic `pole_tracks_` expire globally after `<= 0.16 s` and are evicted synchronously with `views_` whenever absent inside reliable D435i FOV (`0.70–3.10 m`) for `> 0.09 s` (blocking blink-gap-blink zombie stitching while tolerating 1–2 frame dropouts). Every match vote requires live current-frame confirmed-static support on **both** the long arm (`P0–P3`) and short arm (`P4–P5`); `Transit -> Observe` clears `pole_tracks_`, `views_`, and votes; and `Phase::Approach` holds stationary briefly (`0.24 s`) and keeps `observe_poles()` active until planar translation begins, aborting back via `recover("approach_target_lost_or_dynamic")` (restoring `pre_lock_map_`) if any locked short-arm post latches dynamic or disappears inside interior reliable FOV (`half_fov - 0.14 rad`) before moving (posts rotating out of FOV during the in-place turn toward staging are never penalized).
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

## 2. Current Commit Verification (F1v-A / F1v-B Pre-Acceptance Hardening over `5eec963`)

All measurements in this section were freshly executed on the current working tree (building on `5eec963` with F1v-A zombie-track eviction and F1v-B `TRANSIT -> OBSERVE` clear + pre-translation `Approach` live verification):

### 2.1 Build, Unit & ROS 2 Regression Matrix

| Check | Result | Notes |
|---|---|---|
| Release C++ build & CTest (`test_quad_nav_core`) | **1/1 PASS** (0.09 s, 0 warnings) | Includes F2v `Route::parse()` non-active `tire_array` long-arm gap, short-arm gap, and bridge-approach corridor rejection tests |
| UBSan Debug build & CTest (`-fsanitize=undefined`) | **1/1 PASS** (8.27 s, 0 UB) | Zero undefined behavior |
| ROS 2 Humble build (`quad_nav_ros2`) | **PASS** | Sequential `-j1` Release build with graceful `RCLCPP_FATAL` (`rc=1`) exit in `mission_manager_main.cpp` |
| Single-core `taskset -c 0` ROS 2 regressions (`stage2..7`, `timing`, `discontinuity`) | **8/8 PASS** | `ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=76`, zero regressions across Stages 2–7 |
| Isolated `pytest -q` (Stages 1–7) | **117/117 PASS** (96.90 s) | Includes 14/14 `tests/test_stage7_relay.py` (new permanent F1v-A & F1v-B blink-stitching, post-7f runaway, and post-lock blink-out regressions) |

### 2.2 F1v-A / F1v-B & F1v / F2v / F3 / F4v Adversarial Verification Summary

| Finding | Repro / Scenario | Verified Result on Current Commit |
|---|---|---|
| **F1v-A** (Blink-gap-blink zombie track stitching) | `blink_{4,5,6}f_gap{0.28,0.32}s_{3,4,5}f_gone` (310 ticks) + `±12 mm` static 1-frame dropout positive control | **4/4 blink-gap-blink decoys: 0 false lock, `0.000 m` translation** (`pole_tracks_` global TTL `<= 0.16 s` + synced clear-FOV `> 0.09 s` eviction); genuine static L-poles with `±12 mm` jitter + 1-frame dropout still lock cleanly with `dynamic_rejected=0` |
| **F1v-B** (`TRANSIT -> OBSERVE` inheritance & pre-translation `Approach` check) | `run_0.5mps_after_7f`, `run_0.8mps_after_7f`, `vanish_after_10f_postlock` (310 ticks); real MuJoCo `MUJOCO_BLINK` & `MUJOCO_POSTLOCK_BLINK` | **All synthetic post-7f runaways & post-lock blink-outs: `0.000 m` translation**; real MuJoCo `MUJOCO_BLINK`: `HOLD(search_budget)`, `saw_approach=False`, `saw_trans=False`, `0` contacts; real MuJoCo `MUJOCO_POSTLOCK_BLINK`: locks `APPROACH`, catches disappearance live (`approach_target_lost_or_dynamic`), aborts with `saw_trans=False`, ends in `HOLD(search_budget)` with `0` contacts |
| **F1v** (Codex `8b54adc` moving/disappearing decoys) | `variants.py` (`flash`, `steady`, `restart`), real MuJoCo `mover.py` (`row`, `run`, `gone`) | **0 false locks, 0 `APPROACH`, `0.000 m` translation** across all decoys (`gone0..7`, `moving0.25..1.5`, `run0.5..1.5after3..6`, MuJoCo `row/run/gone`: `HOLD(search_budget)`, `0` contacts, `0` falls); `real0.0/0.01/0.012` lock cleanly at frame 19 (`dynamic_rejected=0`) |
| **F2v** (Non-active `exclusion_box` crossing active corridor) | `exclusion.py` (`[7.03,-4.50,7.47,-3.50]`), `solidy.py` (`[9.20,-2.80,9.80,-2.50]`) | **100% rejected at parse/construction time** (`ValueError`); legitimate non-conflicting transit box `[4.50,-2.10,5.30,-1.30]` still auto-replans cleanly |
| **F3** (ROS 2 `CROSS` `DEGRADED` -> false `camera_stale`) | `ros_deck.py` (`taskset -c 0`) + `verify_ros2_stage7.py` | Stays in `BRIDGE`/`CROSS` with **0 `camera_stale`**, `vx=0.0` during 15 degraded ticks, and immediate `0.4945 m/s` resumption on `HEALTHY` |
| **F4v** (Single-tick / window `DEGRADED` prematurely freezing `exit_frozen_`) | `oneframe.py` (7 conditions), `frozen.py` (`start/exit/early` × `0/+45/-45 mm`) | `oneframe.py`: **7/7 exact `0.000 mm` delta vs. healthy and `last_proposal_update=374`** (`bad_degraded=0`); `frozen.py`: `0` `bad_degraded`, `matched_diff_rows=0`, exact `0.000 mm` bias sensitivity across `0 / +45 / -45 mm`, `early` `-1.33e-12 mm` |

### 2.3 Closed-Loop MuJoCo Verification on Current Commit (3 s Post-Terminal Audit)

| Batch | Samples | Valid Handoff | Sequence Completed | `disk_clear` (of all 20) | Falls (incl. 3 s tail) | Pole Contact Steps | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `search` `seed=202807` `t0..t19` (holdout) | 20 | **20/20** (100%) | **20/20** (100%) | **19/20** | **0** | **0** | **`false_approach_aborts=0`** across all 20 trials (turning away from L-poles during `Approach` causes zero false aborts); only `t7` had `proj=False` with `0` contacts and `0` falls |
| `mover.py` + `MUJOCO_BLINK` + `MUJOCO_POSTLOCK_BLINK` adversarial | 5 | 0/5 (expected) | 0/5 (expected) | — | **0** | **0** | All 5 end safely in `HOLD(search_budget)` with `0` post-OBSERVE translation commands and `0` contacts |
| Runtime physical static-box bypass (`[4.50, -2.10, 5.30, -1.30]`, `seed=202707 t-1`) | 1 | **1/1** | **1/1** | — | **0** | **0** | `phase=DONE`, `completed=2`, `bypass_replanned=True`, `truth_min_box_dist=0.4795 m` (`est_min=0.4496 m`, `0` steps inside), `ACB=[17.6, 36.3, 79.7] mm`, `tail_z=0.3029 m`, `tail_tilt=3.09 deg` |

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
