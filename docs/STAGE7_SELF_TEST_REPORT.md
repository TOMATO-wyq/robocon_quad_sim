# Stage 7 Self-Test Report — Tag-Free Autonomous Cross-Stage Transfer, Directed Search & Recovery

## 1. Architecture & Owner Policy Compliance

- **No Frame-to-Frame VO**: Continuous 50 Hz IMU + 12-joint leg odometry (`odom -> base_link` published by `leg_odom_node`) drives all in-motion tracking. Absolute tag-free relocalization runs in stopped/low-speed observation windows using D435i depth point clouds against fixed rigid obstacle geometry only, publishing `map -> odom` separately via `mission_manager_node` (REP-105 single-parent TF tree).
- **No Outer-Wall Dependency + 4 Anti-Crowd / Referee Rejection Gates** (`cpp/quad_nav_core/src/relay.cpp`, `cpp/quad_nav_core/src/relay_geometry.cpp`, `cpp/quad_nav_core/src/pole_slalom_detector.cpp`):
  1. **Height & Top-Cap Gate**: Rejects uncapped or >0.75 m tall vertical trunks/legs (`pole_slalom_detector` top-cap check).
  2. **Rigid Multi-Feature Geometry Gate**: Rejects isolated single posts and wrong-pitch/wrong-axis constellations.
  3. **Odom-Frame Multi-Frame Static-before-Vote + Zero-Grey-Zone Dynamic Retraction + Live Two-Arm & FOV-Missing Verification**: 1-to-1 continuous-odom `PoleTrack` matching maintains an initial stationary anchor (`anchor_xy`) and requires `>= 7` frames / `>= 0.235 s` with both pairwise spread and anchor drift `<= 0.036 m` to earn (and continuously maintain) static confirmation; any track exceeding `>= 0.038 m` at `>= 0.18 m/s` or `>= 0.045 m` from its anchor latches dynamic immediately, increments `dynamic_rejected_`, retracts all residual points from `views_`, and resets `matches_`/`stable_lock_`. Historical points in `views_` whose expected positions lie inside reliable D435i FOV (`0.70–3.10 m`) without live observation are evicted immediately; every match vote requires live current-frame confirmed-static support on **both** the long arm (`P0–P3`) and short arm (`P4–P5`), and `Transit -> Observe` clears stale transit votes so `Observe` must earn fresh stationary votes.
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

## 2. Current Commit Verification (F1v / F2v / F4v Residual-Variant Fixes over `d6a46fe`)

All measurements in this section were freshly executed on the current working tree (post-`8b54adc` / `d6a46fe` fixes for all 3 residual Codex adversarial variants):

### 2.1 Build, Unit & ROS 2 Regression Matrix

| Check | Result | Notes |
|---|---|---|
| Release C++ build & CTest (`test_quad_nav_core`) | **1/1 PASS** (0.10 s, 0 warnings) | Includes F2v `Route::parse()` non-active `tire_array` long-arm gap, short-arm gap, and bridge-approach corridor rejection tests |
| UBSan Debug build & CTest (`-fsanitize=undefined`) | **1/1 PASS** (8.56 s, 0 UB) | Zero undefined behavior |
| ROS 2 Humble build (`quad_nav_ros2`) | **PASS** | Sequential `-j1` Release build with graceful `RCLCPP_FATAL` (`rc=1`) exit in `mission_manager_main.cpp` |
| Single-core `taskset -c 0` ROS 2 regressions (`stage2..7`, `timing`, `discontinuity`) | **8/8 PASS** | `ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=76`, zero regressions across Stages 2–7 |
| Isolated `pytest -q` (Stages 1–7) | **116/116 PASS** (82.32 s) | Includes 13/13 `tests/test_stage7_relay.py` (new permanent F1v, F2v, F4v regressions) |

### 2.2 F1v / F2v / F4v & F3 Adversarial Verification Summary

| Finding | Repro / Scenario | Verified Result on Current Commit |
|---|---|---|
| **F1v** (Disappearing / `0.25 m/s` steady / stop-then-run fake corner) | `variants.py` (`flash`, `steady`, `restart`), `probe.py` (`corner`, `dynamic`), `optics.py`, `false_motion.py`, real MuJoCo `mover.py` (`row`, `run`, `gone`) | **0 false locks, 0 `APPROACH`, 0.000 m translation** across ALL decoys (`gone0..7`, `moving0.25..1.5`, `run0.5..1.5after3..6`, `false 0.5/0.8/1.5`, `row/run/gone` in MuJoCo: all end cleanly in `HOLD(search_budget)` with `0` contacts and `0` falls); genuine L-poles with `0 / ±10 / ±12 mm` jitter lock cleanly into `APPROACH` at frame 19 (`variants.py`) / frame 8 (`probe.py`, `optics.py`) with **`dynamic_rejected=0`** |
| **F2v** (Non-active `exclusion_box` crossing active corridor) | `conflict.py`, `exclusion.py` (`[7.03,-4.50,7.47,-3.50]`), `solidy.py` (`[9.20,-2.80,9.80,-2.50]`), `active.py` (`deck`, `arm`, `fallback`, `full`), ROS 2 `ros_conflict.py` (12 cases) | **100% rejected at parse/construction time** (`ValueError` in Python, `std::invalid_argument` in C++, `rc=1` + `RCLCPP_FATAL` with zero `SIGABRT` in ROS 2 `mission_manager_node` across all 12 active-name and active-corridor YAMLs); legitimate non-conflicting transit box `[4.50,-2.10,5.30,-1.30]` still auto-replans cleanly |
| **F3** (ROS 2 `CROSS` `DEGRADED` -> false `camera_stale`) | `ros_deck.py`, `ros_bridge.py`, `ros_negative.py` (`one_leg`, `no_depth`, `flat`), `ros_probe.py` (`taskset -c 0`) | `ros_deck` & `ros_bridge` stay in `BRIDGE`/`CROSS` with **0 `camera_stale`** and immediate `0.4945 m/s` resumption on `HEALTHY`; `one_leg` stays `BRIDGE`/`CROSS`; `no_depth` latches `HOLD(camera_stale)`; `flat` latches `HOLD(odom_degraded_timeout)`; `ros_probe` passes `max_err_ns=0` (`60/60` TF stamps) and `AIRBORNE` latches `HOLD(lost_support)` |
| **F4v** (Single-tick / window `DEGRADED` prematurely freezing `exit_frozen_`) | `oneframe.py` (7 conditions), `frozen.py` (`start/exit/early` × `0/+45/-45 mm`), `degraded.py`, `shortbias.py`, `biased.py` | `oneframe.py`: **ALL 7 conditions (`healthy`, `healthy_skip`, `degraded`, `degraded_skip`, `degraded_xy`, `degraded_odd`, `degraded_one`) achieve exact `0.000 mm` delta vs. healthy and `last_proposal_update=374`** (`bad_degraded=0`); `frozen.py`: `0` `bad_degraded`, `matched_diff_rows=0`, exact `0.000 mm` bias sensitivity across `0 / +45 / -45 mm`, and `early` matches healthy to `-1.33e-12 mm` (zero premature `exit_frozen_`) |

### 2.3 Closed-Loop MuJoCo Verification on Current Commit (3 s Post-Terminal Audit)

| Batch | Samples | Valid Handoff | Sequence Completed | `disk_clear` (of all 20) | Falls (incl. 3 s tail) | Pole Contact Steps | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `search` `seed=202807` `t0..t19` (holdout) | 20 | **19/20** (95%) | **18/20** (90%) | **18/20** | **0** | **0** | `t9`: `HOLD(entry_not_reacquired)` (`0` contacts, `0` falls); `t14`: `HOLD(slalom_skill_hold)` (`transfer=True`, `0` contacts, `0` falls); `t3, t19`: `DONE` with `seq=True`, `0` contacts, `0` falls |
| `mover.py` physical MuJoCo adversarial (`row`, `run`, `gone`) | 3 | 0/3 (expected) | 0/3 (expected) | — | **0** | **0** | All 3 end in `HOLD(search_budget)` with `0.000 m` translation, `first_lock=None`, `tail_z=0.3035 m`, `tail_tilt=1.56 deg` |
| Runtime physical static-box bypass (`[4.50, -2.10, 5.30, -1.30]`, `seed=202707 t-1`) | 1 | **1/1** | **1/1** | **1/1** | **0** | **0** | `phase=DONE`, `completed=2`, `bypass_replanned=True`, `truth_min_box_dist=0.4795 m` (`est_min=0.4496 m`, `0` steps inside), `ACB=[26.5, 40.1, 96.8] mm`, `tail_z=0.3028 m`, `tail_tilt=2.41 deg` |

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
