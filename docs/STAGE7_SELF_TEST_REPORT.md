# Stage 7 Self-Test Report — Tag-Free Autonomous Cross-Stage Transfer, Directed Search & Recovery

## 1. Architecture & Owner Policy Compliance

- **No Frame-to-Frame VO**: Continuous 50 Hz IMU + 12-joint leg odometry (`odom -> base_link` published by `leg_odom_node`) drives all in-motion tracking. Absolute tag-free relocalization runs in stopped/low-speed observation windows using D435i depth point clouds against fixed rigid obstacle geometry only, publishing `map -> odom` separately via `mission_manager_node` (REP-105 single-parent TF tree).
- **No Outer-Wall Dependency + 4 Anti-Crowd / Referee Rejection Gates** (`cpp/quad_nav_core/src/relay.cpp`, `cpp/quad_nav_core/src/relay_geometry.cpp`, `cpp/quad_nav_core/src/pole_slalom_detector.cpp`):
  1. **Height & Top-Cap Gate**: Rejects uncapped or >0.75 m tall vertical trunks/legs (`pole_slalom_detector` top-cap check).
  2. **Rigid Multi-Feature Geometry Gate**: Rejects isolated single posts and wrong-pitch/wrong-axis constellations.
  3. **Odom-Frame Multi-Frame Static-before-Vote + Dynamic Point Stripping & Retraction**: 1-to-1 continuous-odom `PoleTrack` matching requires multi-frame stationary dwell (`>= 6` frames / `>= 0.195 s`, max spread `<= 0.060 m`) before any pole candidate enters `views_`, `match_corner()`, or `front_votes_`; tracks exceeding `0.065 m` at `> 0.25 m/s` latch dynamic, increment `dynamic_rejected_`, and retract any residual points from `views_`.
  4. **Prior-Layout Spatial Gate**: Rejects unexpected objects appearing in open floor outside prior obstacle footprints (`prior_rejected`, `dynamic_rejected`).
  - All 4 gates operate strictly as localization/target-matching rejection filters and **never** trigger improvised dynamic detours.
- **Strict Obstacle Avoidance & Configurable Static-Box Bypass**:
  - Single-stage traversal (`narrow_bridge`, `l_piles_slalom`, `ramp`, `stairs`, `rough_pit`) disables general obstacle avoidance completely and hands full control to the dedicated skill FSM.
  - Cross-stage flat-ground transfer and `course.yaml` configurable `mode: bypass` (`fallback: bypass`, `reason: gait_capability_gap`, `exclusion_box`) plan 2D detours strictly around explicitly declared static exclusion boxes for non-active stages (current target entrance whitelisted); bypassed stages are recorded as `BYPASSED` and never counted toward `completed_stages`.
  - Active fixed-relay stages (`narrow_bridge`, `l_piles_slalom` / `pole_slalom`) cannot be marked `mode: bypass` or `fallback: bypass`, and no exclusion box may overlap the active bridge deck or active slalom poles; such conflicting configurations are rejected at parse/construction time in Python (`load_course_bypass_plan`), ROS 2 (`merge_course_bypass_into_relay_json`), and C++ (`Route::parse` + `Manager::Manager`).
  - `CppMissionManager.from_course_yaml(..., apply_bypass=True)` is explicitly documented as the sequential obstacle manager (omitting `BYPASSED` stages from active execution and recording their metadata/exclusion boxes separately without a global 2D flat-ground detour planner; global 2D detour planning lives in `Relay.from_course_yaml()` / `plan_static_bypass_route()`).
  - Unexpected close-range flat-ground blockage triggers controlled braking to standstill and bounded wait (`blocked_wait_timeout` safe `HOLD`), never an improvised swerve.
- **Strict Decoupling of Camera Liveness vs. Map Relocalization Evidence**:
  - During active skills (`Phase::Bridge` / `Phase::Weave`), transient `kDegraded` (`active_stance_legs >= 1`) frames with valid depth refresh camera liveness (`fresh_`) only—both in C++ (`relay.cpp`, `mission_fsm.cpp`) and ROS 2 (`odom_pair.hpp::valid_capture_for_relay`, `mission_manager_node.cpp`)—eliminating false `HOLD(camera_stale)` while strictly forbidding any update to `bridge_proposal`, `exit_votes_`, `p2_odom`, `p4_odom`, `Floor`, or `observe_poles`.
  - Hard faults (`kAirborne`, `kFault`, zero stance, stream gaps) immediately invalidate captures and latch `HOLD(lost_support)` after sustained support loss.
- **Single Velocity Outlet**: `mission_manager_node` owns the sole `/quad_nav/mission_cmd_vel` output across `BRIDGE -> OBSERVE/SEARCH -> RELOCATE -> ALIGN -> SLALOM` handoff with zero publisher conflicts.
- **Truth Isolation & No Artificial Markers**: Zero AprilTags or artificial beacons; bit-exact parity confirmed with `TruthLogger` on vs. off; `tests/test_stage7_relay.py` AST guard forbids any truth-field references in `quad_nav/relay.py`.

## 2. Current Commit Verification (F1–F4 Blocking Fixes over `98ca2ef`)

All measurements in this section were freshly executed on the current working tree (post-`98ca2ef` F1–F4 fixes):

### 2.1 Build, Unit & ROS 2 Regression Matrix

| Check | Result | Notes |
|---|---|---|
| Release C++ build & CTest (`test_quad_nav_core`) | **1/1 PASS** (0.10 s, 0 warnings) | Includes new F2 `Route::parse()` active-stage bypass & deck/pole overlap rejection tests |
| UBSan Debug build & CTest (`-fsanitize=undefined`) | **1/1 PASS** (8.25 s, 0 UB) | Zero undefined behavior |
| ROS 2 Humble build (`quad_nav_ros2`) | **PASS** (34.8 s) | Sequential `-j1` build |
| Single-core `taskset -c 0` ROS 2 regressions (`stage2..7`, `timing`, `discontinuity`) | **8/8 PASS** | `verify_ros2_stage7.py` includes Unix `1.79e9 s` epoch, genuine `AIRBORNE` latch, and new F3 bridge `CROSS` `DEGRADED` (`15` ticks, `max_degraded_depth_age_s=0.04`, `end_phase=BRIDGE`, `resumed_positive_vx=true`) |
| Isolated `pytest -q` (Stages 1–7) | **115/115 PASS** (72.96 s) | Includes 12/12 `tests/test_stage7_relay.py` (new permanent F1, F2, F4 regressions) |

### 2.2 F1–F4 Adversarial Verification Summary

| Finding | Repro / Scenario | Verified Result on Current Commit |
|---|---|---|
| **F1** (Dynamic / single-frame fake corner) | `probe.py corner` (`false` 0.5/0.8/1.5 m/s, `flash`), `false_motion.py`, `optics.py` (flight D435i optics), `probe.py dynamic` | **0 false locks, 0.000 m translation** across all moving fake corners (`0.5/0.8/1.5 m/s`) and `flash`; `real` L-poles lock cleanly into `APPROACH` at frame 7 with `dynamic_rejected=0`; `fixed 0.0` & `fixed ±0.01 m` have `0` false dynamic rejections; `walk 0.5/0.8/1.5 m/s` stripped cleanly (`15/10/10` on flight optics, `19/8/16` on helper optics) |
| **F2** (Active stage `BYPASSED` conflict) | `probe.py cfg`, `active.py` (`deck`, `arm`, `fallback`, `full`), C++ `Route::parse()` tests | **4/4 `active.py` configs + C++ direct active-stage JSONs rejected at construction** with `ValueError` / `std::invalid_argument`; non-active bypass (`platform_gap`, `rough_pit`, `tire_array`) still auto-replans and reports `BYPASSED` separately |
| **F3** (ROS 2 `CROSS` `DEGRADED` -> false `camera_stale`) | `ros_deck.py`, `ros_bridge.py`, `ros_probe.py` (`taskset -c 0`) | `ros_deck` & `ros_bridge` stay in `BRIDGE`/`CROSS` with **0 `camera_stale`**, `vx=0.0` during 15 degraded ticks, fresh depth every 40 ms, and immediate `0.4945 m/s` resumption on `HEALTHY`; `ros_probe` passes `max_err_ns=0` (`60/60` TF stamps), `AIRBORNE` latches `HOLD(lost_support)` |
| **F4** (C++ `kDegraded` bridge frames polluting `map -> odom`) | `degraded.py`, `shortbias.py` (`2.90<x<3.03`, ±45 mm), `biased.py` (`1.50<x<4.02`, +45 mm) | **0 degraded exit votes**, `max age = 0.020 s` (0 `camera_stale`); `shortbias` has **bit-exact `0.000 mm`** sensitivity to `+45 mm` / `-45 mm` degraded bias (`-0.79192359` identical across `0 / +45 / -45 mm`, `-0.43 mm` healthy-frame row quantization vs. `-44.92 mm` previously); `biased` never commits corrupted `map -> odom` (`[-0.80, 0.0, 0.0]`) |

### 2.3 Closed-Loop MuJoCo Spot-Checks on Current Commit

| Batch | Samples | Valid Handoff | Sequence Completed | `disk_clear` (of completed) | Falls | Pole Contact Steps | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `search` `seed=202807` `t0..t19` (holdout) | 20 | **19/20** (95%) | **18/20** (90%) | 17/18 | **0** | **0** | `t9`: `HOLD(entry_not_reacquired)` (`entry_votes=31`, `dynamic_rejected=0`, blocked on behind-body unseen floor tile during yaw trim); `t16`: `HOLD(slalom_skill_hold)`; `t19`: `DONE` PASS |
| `search` `seed=202707` boundary (`t69, t82, t86`) | 3 | **3/3** | **3/3** | **3/3** | **0** | **0** | All 3 previously failing/boundary seeds pass strictly (`DONE`, `disk_clear=True`) |
| Runtime static-box bypass (`[4.50, -2.10, 5.30, -1.30]`) | 1 | **1/1** | **1/1** | **1/1** | **0** | **0** | `bypass_replanned=True`, `min_box_dist=0.4795 m`, `completed_stages=2`, `bypassed=['platform_gap', 'rough_pit', 'tire_array']`, `76.48 s` |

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
