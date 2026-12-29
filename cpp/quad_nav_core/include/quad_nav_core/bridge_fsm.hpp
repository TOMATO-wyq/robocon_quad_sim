#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/obstacle_track.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/path_tracker.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

enum class BridgeFsmState : int32_t {
    kSearch = 0,
    kLock = 1,
    kAlign = 2,
    kCross = 3,
    kVerify = 4,
    kNext = 5,
    kHold = 6,
    kReacquire = 7,
};

enum class BridgeHoldReason : int32_t {
    kNone = 0,
    kClearanceMarginInsufficient = 1,
    kOdomLowConfidence = 2,
    kOdomTimeout = 3,
    kOdomCovExceeded = 4,
    kUnexpectedEarlyVisionLoss = 5,
    kBlindDistLimitExceeded = 6,
    kBlindTimeLimitExceeded = 7,
    kTiltExceeded = 8,
    kInvalidInput = 9,
    kSupportLengthInsufficient = 10,
};

const char* fsm_state_to_string(BridgeFsmState state) noexcept;
const char* hold_reason_to_string(BridgeHoldReason reason) noexcept;

struct BridgeFsmConfig {
    // SEARCH parameters (cautious short forward advance while feeding Stage 4 verify)
    double search_speed_m_s = 0.24;
    double search_step_m = 0.85;
    double search_max_dist_m = 2.50;

    // H-frame planning template & crossing speeds
    double approach_offset_a_m = 0.85;          // P1 = (-a, 0) in [0.85, 0.90]
    double pre_entry_gate_dist_m = 0.42;        // evaluate clearance gate before P2
    double min_pre_entry_standoff_m = 0.22;     // minimum standoff before P2 if fine-aligning
    double align_lat_tol_m = 0.015;             // target lateral error before release
    double align_yaw_tol_rad = 0.030;           // ~1.7 deg target heading error before release
    double align_speed_m_s = 0.34;
    double max_align_time_s = 8.0;              // timeout in ALIGN before HOLD (prevents stuck-at-standoff loop)
    double cross_speed_m_s = 0.43;              // calibrated for clean 0.10m step-up & straight crossing
    double verify_speed_m_s = 0.24;             // soft controlled step-down speed at exit ledge
    double exit_clear_target_extra_m = 0.36;    // path target past P4 so robot smoothly decelerates at rear-foot clear
    double path_ds_m = 0.02;
    double default_bridge_length_m = 3.00;      // temporary crossing horizon until far exit P4 is seen
    double default_bridge_width_m = 0.40;

    // Pre-entry dynamic clearance release gate:
    // |lat_err| + lat_err_bound + D_blind * sin(yaw_err_bound) + tracking_margin < W_measured/2 - b_foot_sweep
    double foot_radius_m = kXz2FootRadiusM;     // 0.024 m sphere foot radius
    double foot_contact_pad_m = 0.004;          // effective lateral contact half-width
    double foot_swing_margin_m = 0.002;         // lateral swing envelope safety margin
    double tracking_margin_m = 0.004;           // controller lateral tracking margin
    double cov_sigma_mult = 1.0;                // multiplier on relative odom+lock std upper bound
    double lock_lat_std_m = 0.004;              // Stage 4 P95 lock lateral uncertainty
    double lock_yaw_std_rad = 0.006;            // Stage 4 P95 lock yaw uncertainty
    double min_clearance_margin_m = 0.0;        // require available - required > min_clearance_margin_m
    double default_blind_dist_m = 0.45;         // near-blind-zone distance at bridge entrance
    double max_brake_decel_m_s2 = 1.20;
    double brake_lead_time_s = 0.12;
    double min_support_runway_m = 0.20;

    // Visible-period smooth reprojection & blind-zone boundary freeze
    double reproject_pos_thresh_m = 0.015;
    double reproject_yaw_thresh_deg = 1.2;
    double entrance_freeze_dist_m = 0.72;       // freeze P2 when entrance approaches near blind zone
    double exit_freeze_dist_m = 0.82;           // freeze P4 when exit approaches near blind zone
    double far_edge_alpha_lat = 0.28;           // smooth far-edge lateral correction gain in CROSS
    double far_edge_alpha_yaw = 0.20;           // smooth far-edge yaw correction gain in CROSS
    double far_edge_max_lat_innov_m = 0.08;
    double far_edge_max_yaw_innov_deg = 5.0;
    double exit_alpha_lon = 0.65;
    double exit_max_lon_innov_m = 0.20;
    int32_t min_exit_obs_votes = 2;

    // Unexpected early vision loss protection (before planned near-blind-zone window!)
    double blind_window_start_m = 0.78;
    int32_t max_early_vision_loss_frames = 3;
    double early_vision_timeout_s = 0.25;
    bool allow_reacquire = false;
    int32_t max_reacquire_attempts = 2;

    // Blind-zone propagation safety limits (CROSS / VERIFY)
    double max_blind_dist_m = 1.85;
    double max_blind_time_s = 7.0;
    double max_blind_pos_std_m = 0.22;
    double max_blind_yaw_std_rad = 0.16;
    double min_odom_confidence_align = 0.25;
    double min_odom_confidence_cross = 0.03;    // tolerate brief 1-2 tick step-up/down dips
    int32_t max_low_conf_cross_ticks = 14;      // sustained low confidence in CROSS -> HOLD
    double odom_timeout_s = 0.15;
    double max_tilt_stop_rad = 0.55;            // ~31.5 deg emergency safety stop

    // VERIFY rear-foot clearance (strictly FK(q), NEVER fixed timer!)
    double rear_foot_clear_margin_m = 0.04;     // all 4 feet (minus foot_radius) >= P4 + margin
    double verify_max_tilt_rad = 0.16;          // ~9 deg settled attitude check
    double verify_max_speed_m_s = 0.18;
    double verify_max_wz_rad_s = 0.28;
    int32_t verify_settle_ticks = 4;            // attitude stability settle after all 4 feet cleared

    // Optional high-speed fly-through & delayed VERIFY transition (explicitly configurable):
    // - align_flythrough_ext_m: tangent straight extension appended beyond the pre-entry gate
    //   (-pre_entry_gate_dist_m) during ALIGN so PathTracker does not brake to a crawl before
    //   evaluating the clearance gate. Default 0.0 preserves legacy stop-at-gate behavior;
    //   configs/bridge_fsm.yaml enables 0.60 m for seamless full-speed gate entry while keeping
    //   all clearance-gate and min_pre_entry_standoff safety checks active.
    // - verify_enter_before_exit_m: distance before bridge exit P4 where CROSS switches to VERIFY.
    //   Default 0.34 m preserves legacy unit-test contract; configs/bridge_fsm.yaml sets 0.08 m
    //   to avoid decelerating 34 cm early on the bridge deck.
    double align_flythrough_ext_m = 0.0;
    double verify_enter_before_exit_m = 0.34;

    // Embedded Stage 3 omnidirectional path tracker configuration
    PathTrackerConfig tracker{};
};

// Whitelisted on-deck far-edge & exit-edge observation in gravity-aligned body frame B_g.
struct BridgeDeckAheadObs {
    double sim_time_s = 0.0;
    bool valid_frame = false;                   // false when depth is all-NaN / occluded
    double valid_depth_ratio = 0.0;
    bool deck_visible = false;
    double lateral_center_bg_m = 0.0;           // deck centerline y in B_g at x = 0 projected
    double deck_yaw_bg_rad = 0.0;               // deck axis yaw in B_g
    double measured_width_m = 0.0;
    double deck_x_min_bg_m = 0.0;
    double deck_x_max_bg_m = 0.0;
    bool exit_edge_visible = false;             // true ONLY when far drop-off is strictly observed
    std::array<double, 3> exit_pos_bg = {0.0, 0.0, 0.0};
    double confidence = 0.0;
};

struct BridgeFsmOutput {
    BridgeFsmState state = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason = BridgeHoldReason::kNone;

    double vx_cmd = 0.0;
    double vy_cmd = 0.0;
    double wz_cmd = 0.0;

    bool entrance_frozen = false;
    bool exit_locked = false;
    bool exit_frozen = false;
    bool blind_mode_active = false;
    bool clearance_gate_passed = false;
    bool all_feet_cleared_exit = false;
    bool skill_completed = false;

    int32_t plan_version = 0;
    int32_t exit_obs_votes = 0;
    int32_t early_vision_loss_count = 0;

    double bridge_width_m = 0.0;
    double bridge_length_m = 0.0;
    double bridge_axis_yaw_odom = 0.0;
    std::array<double, 3> p1_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> p2_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> p4_odom = {0.0, 0.0, 0.0};

    double robot_x_in_h_m = 0.0;
    double robot_y_in_h_m = 0.0;
    double robot_yaw_in_h_rad = 0.0;

    double measured_foot_half_width_m = 0.0;
    double clearance_required_m = 0.0;
    double clearance_available_m = 0.0;
    double clearance_margin_m = 0.0;
    double brake_dist_m = 0.0;

    double blind_dist_m = 0.0;
    double blind_time_s = 0.0;
    double odom_pos_std_m = 0.0;
    double odom_yaw_std_rad = 0.0;

    double rear_foot_min_s_past_exit_m = 0.0;
    std::array<std::array<double, 3>, kNumLegs> foot_pos_odom = {{
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
    }};
    std::array<double, kNumLegs> foot_s_in_h = {0.0, 0.0, 0.0, 0.0};
    std::array<double, kNumLegs> foot_t_in_h = {0.0, 0.0, 0.0, 0.0};

    TrackerOutput tracker_out{};
};

Status validate_bridge_fsm_config(const BridgeFsmConfig& cfg) noexcept;

// Pure C++17 on-deck far-edge & exit-edge visual observer (strictly whitelisted DepthFrameView + tilt IMU).
// Used during CROSS while walking on top of the bridge to refine lateral centerline / axis yaw and
// detect/lock the far exit edge P4 before final blind-zone handover.
Status observe_bridge_deck_ahead(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    double expected_width_m,
    double expected_height_m,
    double expected_yaw_bg_rad,
    double expected_lat_bg_m,
    BridgeDeckAheadObs& out) noexcept;

// Pure C++17 single-stage autonomous Narrow Bridge Skill FSM with dynamic clearance release gate,
// blind-zone boundary freeze & covariance propagation, and FK(q) 4-foot rear clearance verification.
// STRICT WHITELIST CONTRACT: consumes ONLY Stage 2 LegOdomState, canonical q[12], Stage 4 BridgeTrackState,
// and optional whitelisted BridgeDeckAheadObs. ZERO ground truth access.
class BridgeSkillFSM {
public:
    BridgeSkillFSM() noexcept;
    explicit BridgeSkillFSM(const BridgeFsmConfig& cfg) noexcept;

    Status configure(const BridgeFsmConfig& cfg) noexcept;
    void reset() noexcept;
    // Invalidate a broken odometry segment without restarting completed stages.
    void interrupt_observations() noexcept;

    const BridgeFsmConfig& config() const noexcept { return cfg_; }
    BridgeFsmState state() const noexcept { return state_; }
    const Path2D& active_path() const noexcept { return active_path_; }
    bool has_active_path() const noexcept { return has_active_path_; }

    // Advance FSM by one 50 Hz control step.
    Status step(
        double sim_time_s,
        const LegOdomState& odom_state,
        double odom_age_s,
        const std::array<double, kNumJoints>& q_joints,
        const BridgeTrackState* track_opt,
        bool has_new_vision_frame,
        bool vision_frame_valid,
        const BridgeDeckAheadObs* deck_obs_opt,
        BridgeFsmOutput& out) noexcept;

private:
    void enter_hold(BridgeHoldReason reason, BridgeFsmOutput& out) noexcept;
    bool compute_four_feet_fk(
        const LegOdomState& odom,
        const std::array<double, kNumJoints>& q_joints,
        BridgeFsmOutput& out) const noexcept;
    void update_h_frame_anchors() noexcept;
    void project_robot_into_h(
        double rx,
        double ry,
        double ryaw,
        double& x_h,
        double& y_h,
        double& yaw_h) const noexcept;
    bool build_search_path(double rx, double ry, double ryaw) noexcept;
    bool build_align_path(double rx, double ry, double ryaw, bool preserve_progress) noexcept;
    bool build_cross_path(double rx, double ry, double start_s_h, bool preserve_integrators = false) noexcept;
    void evaluate_clearance_gate(
        const LegOdomState& odom,
        double x_h,
        double y_h,
        double yaw_h,
        double foot_half_w,
        BridgeFsmOutput& out) const noexcept;
    void configure_tracker_for_speed(double cruise_speed, double min_conf) noexcept;
    void populate_common_output(
        const LegOdomState& odom,
        double x_h,
        double y_h,
        double yaw_h,
        BridgeFsmOutput& out) const noexcept;

    BridgeFsmConfig cfg_{};
    PathTracker tracker_{};

    BridgeFsmState state_ = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason_ = BridgeHoldReason::kNone;

    bool has_last_time_ = false;
    double last_time_s_ = 0.0;

    // Search origin tracking
    bool has_search_origin_ = false;
    double search_origin_x_ = 0.0;
    double search_origin_y_ = 0.0;
    double search_origin_yaw_ = 0.0;

    // Locked / frozen H-frame bridge geometry in odom frame O
    bool has_locked_bridge_ = false;
    std::array<double, 3> p1_odom_ = {0.0, 0.0, 0.0};
    std::array<double, 3> p2_odom_ = {0.0, 0.0, 0.0};
    std::array<double, 3> p4_odom_ = {0.0, 0.0, 0.0};
    double bridge_axis_yaw_odom_ = 0.0;
    double bridge_width_m_ = 0.40;
    double bridge_height_m_ = 0.10;
    double bridge_length_m_ = 3.00;
    bool entrance_frozen_ = false;
    bool exit_locked_ = false;
    bool exit_frozen_ = false;
    int32_t exit_obs_votes_ = 0;
    double pending_exit_length_m_ = 0.0;

    // Active path & version
    bool has_active_path_ = false;
    Path2D active_path_{};
    int32_t plan_version_ = 0;

    // Vision freshness & early-loss tracking
    bool has_last_valid_vis_time_ = false;
    double last_valid_vis_time_s_ = 0.0;
    double odom_var_xy_at_vis_ = 0.0;
    double odom_var_yaw_at_vis_ = 0.0;
    int32_t early_vision_loss_count_ = 0;
    int32_t reacquire_attempts_ = 0;

    // Blind-zone propagation tracking
    bool has_align_start_time_ = false;
    double align_start_time_s_ = 0.0;
    bool blind_mode_active_ = false;
    double blind_start_time_s_ = 0.0;
    double blind_accum_dist_m_ = 0.0;
    bool has_prev_odom_xy_ = false;
    double prev_odom_x_ = 0.0;
    double prev_odom_y_ = 0.0;
    int32_t low_conf_align_ticks_ = 0;
    int32_t low_conf_cross_ticks_ = 0;
    int32_t near_collapsed_cross_ticks_ = 0;

    // VERIFY settle counter (ONLY counts attitude stability AFTER all 4 feet cleared P4 + margin!)
    int32_t verify_settled_ticks_ = 0;

    // Last clearance diagnostics
    bool last_clearance_passed_ = false;
};

}  // namespace quad_nav_core
