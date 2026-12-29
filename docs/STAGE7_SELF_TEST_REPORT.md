# Stage 7 Self-Test Report — Tag-Free Autonomous Cross-Stage Transfer, Directed Search & Recovery

## 1. Architecture & Owner Policy Compliance

- **No Frame-to-Frame VO**: Continuous 50 Hz IMU + 12-joint leg odometry (`odom -> base_link` published by `leg_odom_node`) drives all in-motion tracking. Absolute tag-free relocalization runs in stopped/low-speed observation windows using D435i depth point clouds against fixed rigid obstacle geometry only, publishing `map -> odom` separately via `mission_manager_node` (REP-105 single-parent TF tree).
- **No Outer-Wall Dependency + 4 Anti-Crowd / Referee Rejection Gates** (`cpp/quad_nav_core/src/relay.cpp`, `cpp/quad_nav_core/src/relay_geometry.cpp`, `cpp/quad_nav_core/src/pole_slalom_detector.cpp`):
  1. **Height & Top-Cap Gate**: Rejects uncapped or >0.75 m tall vertical trunks/legs (`pole_slalom_detector` top-cap check).
  2. **Rigid Multi-Feature Geometry Gate**: Rejects isolated single posts and wrong-pitch/wrong-axis constellations.
  3. **Odom-Compensated Frame-to-Frame Dynamic Point Stripping**: Strips moving points between consecutive depth frames before localization matching.
  4. **Prior-Layout Spatial Gate**: Rejects unexpected objects appearing in open floor outside prior obstacle footprints (`prior_rejected`, `dynamic_rejected`).
  - All 4 gates operate strictly as localization/target-matching rejection filters and **never** trigger improvised dynamic detours.
- **Strict Obstacle Avoidance & Configurable Static-Box Bypass**:
  - Single-stage traversal (`narrow_bridge`, `l_piles_slalom`, `ramp`, `stairs`, `rough_pit`) disables general obstacle avoidance completely and hands full control to the dedicated skill FSM.
  - Cross-stage flat-ground transfer and `course.yaml` configurable `mode: bypass` (`fallback: bypass`, `reason: gait_capability_gap`, `exclusion_box`) plan 2D detours strictly around explicitly declared static exclusion boxes (current target entrance whitelisted); bypassed stages are recorded as `BYPASSED` and never counted toward completed crossings.
  - Unexpected close-range flat-ground blockage triggers controlled braking to standstill and bounded wait (`blocked_wait_timeout` safe `HOLD`), never an improvised swerve.
- **Single Velocity Outlet**: `mission_manager_node` owns the sole `/quad_nav/mission_cmd_vel` output across `BRIDGE -> OBSERVE/SEARCH -> RELOCATE -> ALIGN -> SLALOM` handoff with zero publisher conflicts.
- **Truth Isolation & No Artificial Markers**: Zero AprilTags or artificial beacons; bit-exact parity confirmed with shuffled `TruthLogger` records; `tests/test_stage7_relay.py` AST guard forbids any truth-field references in `quad_nav/relay.py`.

## 2. Integrated Regression & Unit Verification (Stages 1–7)

Verified on the integrated codebase (`25089d2` Stage 6 baseline + Stage 7):

| Check | Result | Notes |
|---|---|---|
| Release C++ CTest (`test_quad_nav_core`) | **1/1 PASS** (0.09 s) | All Stage 1–7 C++ core & relay tests |
| UBSan Debug CTest (`-fsanitize=undefined -fno-sanitize-recover=all`) | **1/1 PASS** | Zero undefined behavior |
| ROS 2 `colcon build` + single-core `verify_ros2_stage{2,3,4,5,6,7}.py` + `timing` + `discontinuity` | **8/8 PASS** | Includes `map -> odom -> base_link` TF, single `/quad_nav/mission_cmd_vel`, airborne immediate zero & `lost_support` HOLD |
| Isolated `pytest -q` (Stages 1–7) | **110/110 PASS** (56.32 s) | Includes 7/7 `tests/test_stage7_relay.py` tests |

### 7.2 / 7.4 / 7.5 Diagnostic & Counterexample Coverage (`tests/test_stage7_relay.py`)
- **Configurable Bypass Plan (`configs/course.yaml`)**: `platform_gap` and `rough_pit` marked `mode: bypass` (`reason: gait_capability_gap`) with explicit static `exclusion_box`; `BYPASSED` stages excluded from completed count.
- **Anti-Crowd Interference (7.4)**: Static/moving human-like tall cylinder interference inside `OBSERVE` rejected by Gate 1/3/4 with zero detour triggered.
- **7.4 Visibility & Distractor Groups**: Direct-visible, out-of-FOV initial bearing (directed search), out-of-range, occluded, and collinear lookalike fake posts verified.
- **Unexpected Flat-Ground Blockage**: Controlled standstill wait and clean resume when cleared; bounded 5.0 s wait transitions cleanly to `HOLD` (`blocked_wait_timeout`) without swerving.
- **7.2 Counterexamples**: Reversed bridge orientation, wrong-post shift, map offset, and delayed stale post-fault depth frames all safely rejected/frozen without corrupting `map -> odom`.
- **7.5 Recovery & Progress Preservation**: Post-bridge recovery preserves `completed_stages == 1` (never re-crosses already cleared narrow bridge) and halts safely with explicit reason after bounded retries.
- **Truth Isolation**: Bit-exact identical trajectories under shuffled `TruthLogger` records.

## 3. Formal Closed-Loop MuJoCo Benchmark (`seed=202707`, Bridge -> Autonomous Transfer -> L-Slalom)

| Mode | Trials | Handoff Passed | Sequence Completed | Falls | Unsafe | 200 Hz Contact-Free | Post-Center Mesh Hits | Visual-Mesh `projection_clear` | A/C/B 150 mm (of completed) | Elapsed Mean (Range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`search` (Stage 7 full)** | 100 | **96/100** (gate >=95%) | **93/100** (gate >=90%) | **0** | **0** | 98/100 | **0** | **87/100** | **93/93** | 73.11 s (71.88–76.98 s) |
| `visual` (no directed search) | 20 | 13/20 | 13/20 | 0 | 0 | 20/20 | 0 | 18/20 | 13/13 | 72.30 s (70.84–73.84 s) |
| `baseline` (no Stage 7 transfer) | 20 | 0/20 | 0/20 | 0 | 19 | 20/20 | 0 | 20/20 | 0/0 | — |

### 7.2 Localization Error Reduction (`search`, N=100, `seed=202707`)
- **Position error (raw odom -> tag-free geometric `map -> odom`)**:
  - Median: `55.57 cm -> 17.06 cm` (**-69.3%**)
  - P95: `108.37 cm -> 31.70 cm` (**-70.7%**)
- **Yaw error P95**: `5.09 deg -> 4.84 deg`

### Non-Completed Breakdown (`search`, 7/100)
- `camera_stale`: 3 trials (`t69, t83, t86`) — safe `HOLD` under randomized camera burst-drop perturbations (0 falls, 0 unsafe).
- `entry_not_reacquired`: 1 trial (`t82`) — safe `HOLD` after exhausting 2 bounded recovery attempts (0 falls, 0 unsafe).
- `slalom_skill_hold`: 1 trial (`t67`) — safe `HOLD` inside slalom skill (0 falls, 0 unsafe).
- Single-step 5 ms pole graze: 2 trials (`t58` 1 step on `L_pile_posY1`, `t75` 1 step on `L_pile_negX1`) — honestly excluded from `sequence_completed` (0 falls, 0 unsafe, 0 post-center hits).

## 4. Known Limitations & Gait Capability Gaps
- Current `policy.onnx` supports flat/slope/stair walking only; `high_wall`, `platform_gap`, `limit_frame`, `stepping_stones`, and `tire_array` remain `gait_capability_gap` (aligned stop / configurable `mode: bypass`, never counted as traversed).
- Archived H.264 top-down + first-person demonstration videos (nominal PASS, `seed=202707` trial 0 PASS, unexpected flat-ground blockage HOLD, and `baseline` control FAIL) are stored in `/home/tomato/robocon_sim_videos/stage7_autonomous/`.
