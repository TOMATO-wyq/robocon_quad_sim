#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/path_tracker.hpp"
#include "quad_nav_core/pole_slalom_detector.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

enum class PoleSlalomCurveMode : int32_t {
    kLegacyWide = 0,
    kTightTangent = 1,
};

struct PoleSlalomFsmConfig {
    double search_speed_m_s = 0.28;
    double search_step_m = 1.10;
    double search_max_dist_m = 3.00;

    double slalom_cruise_speed_m_s = 0.50;
    double slalom_lateral_offset_m = 0.550;
    double pole_pitch_m = 0.90;
    double required_circle_offset_m = 0.45;
    double required_circle_hit_tol_m = 0.26;
    int32_t long_arm_pole_count = 4;
    int32_t short_arm_pole_count = 3;
    // +1: short arm turns +90 deg (left) from long arm (Robocon2027 default when entering from A)
    // -1: short arm turns -90 deg (right); auto-overridden whenever actual corner + short arm poles are observed
    int32_t default_l_turn_sign = 1;
    // +1: weave left of first pole first (smoothly routes through outside corner C)
    int32_t first_weave_sign = 1;
    // Support both long-arm entry (A->C->B, default) and short-arm entry (B->C->A)
    bool entry_from_short_arm = false;
    // Smooth tangent-following heading schedule + corner pre-yaw:
    // carving the nose into each S-arc keeps upcoming poles inside D435i's +-44.4 deg half-FOV,
    // replaces slow sideways crabbing with fast forward arcs, and swings rear legs outward past each pole.
    double heading_tangent_gain = 0.65;
    double heading_max_dev_deg = 36.0;
    double corner_pre_yaw_dist_m = 0.65;
    double corner_pre_yaw_deg = 32.0;

    double pole_assoc_dist_m = 0.26;
    double pole_ema_alpha = 0.25;
    int32_t min_pole_votes = 2;
    int32_t min_confirmed_poles_to_start = 2;
    double replan_pole_shift_thresh_m = 0.035;
    double path_ds_m = 0.025;

    // Safety limits
    double min_odom_confidence = 0.15;
    double odom_timeout_s = 0.15;
    double max_tilt_stop_rad = 0.55;
    double verify_max_tilt_rad = 0.18;
    double verify_max_speed_m_s = 0.22;
    int32_t verify_settle_ticks = 4;

    // The slalom moves sideways between posts. Keep the existing 0.30 m/s
    // lateral command limit and leave 0.02 m/s for tracking correction.
    PathTrackerConfig tracker = [] {
        PathTrackerConfig cfg{};
        cfg.max_vy_ff_m_s = 0.28;
        return cfg;
    }();

    // Switchable curve generator mode:
    // - kLegacyWide (0, default): strictly preserves the 25089d2 wide Catmull-Rom S-arc baseline.
    // - kTightTangent (1): Codex + Neon consensus internal-bitangent + circular-arc + Gaussian
    //   smoothed tangent-following curve with coupled speed envelope and 3D transition guards.
    PoleSlalomCurveMode curve_mode = PoleSlalomCurveMode::kLegacyWide;

    // Consensus tight-tangent geometry & smoothing parameters (active only when curve_mode == kTightTangent)
    double tight_pole_radius_m = 0.36;         // ordinary pole arc radius r_pole (m)
    double tight_corner_radius_m = 0.39;       // corner pole P3 arc radius r_corner (m)
    double tight_xy_smooth_sigma_m = 0.08;     // coordinate arc-length Gaussian sigma_xy (m)
    double tight_yaw_smooth_sigma_m = 0.10;    // unwrapped tangent Gaussian sigma_yaw (m)
    double tight_heading_gain = 1.0;           // tangent-following heading gain
    double tight_heading_max_dev_deg = 60.0;   // protective heading clamp relative to smooth arm axis (deg)
    double tight_yaw_lookahead_m = 0.0;        // extra arc-length yaw lookahead on top of PathTracker L_d (m)

    // Independent reference velocity & acceleration envelope for kTightTangent
    // (bypasses legacy std::max lower-bound floor so feedback headroom is preserved)
    double tight_cruise_speed_m_s = 0.50;
    double tight_max_vx_fwd_m_s = 0.56;
    double tight_max_vy_ff_m_s = 0.12;
    double tight_max_vy_m_s = 0.30;
    double tight_max_wz_ff_rad_s = 0.78;
    double tight_max_wz_rad_s = 0.85;
    double tight_max_lat_accel_m_s2 = 0.40;
    double tight_max_ax_m_s2 = 1.50;
    double tight_decel_m_s2 = 0.90;
    double tight_max_awz_plan_rad_s2 = 2.10;
    double tight_max_awz_rad_s2 = 2.40;

    // 3D transition guards for kTightTangent (Codex cross-review items 1-4):
    // 1) Pre-turn before Circle A over 0.6-0.8 m and gate launch within entry_align_tol_deg
    double tight_entry_preturn_dist_m = 0.70;
    double tight_entry_align_tol_deg = 5.0;
    // 4) After tangent entry into Circle B, continue along exit tangent until dist(pos, P5) >= clear_p5_dist_m
    //    before smoothly rotating back to short_arm_yaw_odom (prevents RL_shank sweeping P5)
    double tight_exit_clear_p5_dist_m = 0.62;
    bool tight_exit_realign_enabled = true;
    // Optional race-mode monotone Bezier entry & eccentric in-circle pass (default 0/false = exact V2):
    double tight_circle_a_ecc_m = 0.0;         // eccentric shift inside R=150mm Circle A toward P0 weave side [0, 0.115]
    double tight_circle_b_ecc_m = 0.0;         // eccentric shift inside R=150mm Circle B toward P5 exit side [0, 0.115]
    bool tight_monotone_entry = false;         // merge monotone cubic Bezier approach into Circle A -> P0 tangent (zero reverse hook)
    double tight_exit_speed_m_s = 0.0;         // fly-through exit speed past Circle B when realign disabled [0, 0.80]
};

struct PoleSlalomFsmOutput {
    BridgeFsmState state = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason = BridgeHoldReason::kNone;

    double vx_cmd = 0.0;
    double vy_cmd = 0.0;
    double wz_cmd = 0.0;

    int32_t confirmed_pole_count = 0;
    bool corner_observed = false;
    bool circle_a_reached = false;
    bool circle_c_reached = false;
    bool circle_b_reached = false;
    bool skill_completed = false;
    int32_t plan_version = 0;

    std::array<double, 2> circle_a_odom = {0.0, 0.0};
    std::array<double, 2> circle_c_odom = {0.0, 0.0};
    std::array<double, 2> circle_b_odom = {0.0, 0.0};

    std::array<std::array<double, 2>, 6> estimated_poles_odom = {{
        {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
        {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
    }};
    TrackerOutput tracker_out{};

    // Whitelisted internal FSM telemetry (zero ground truth)
    int32_t next_pole = 0;
    bool approaching_a = false;
    bool turn_sign_confirmed = false;
    double turn_sign_confirmed_time_s = -1.0;
    int32_t turn_sign_confirmed_next_pole = -1;
    double last_short_arm_obs_time_s = -1.0;
    double last_short_arm_obs_dist_to_b_m = -1.0;
    double entry_a_heading_err_deg = 0.0;
};

Status validate_pole_slalom_fsm_config(const PoleSlalomFsmConfig& cfg) noexcept;

class PoleSlalomSkillFSM {
public:
    PoleSlalomSkillFSM() noexcept;
    explicit PoleSlalomSkillFSM(const PoleSlalomFsmConfig& cfg) noexcept;

    Status configure(const PoleSlalomFsmConfig& cfg) noexcept;
    void reset() noexcept;

    const PoleSlalomFsmConfig& config() const noexcept { return cfg_; }
    BridgeFsmState state() const noexcept { return state_; }
    const Path2D& active_path() const noexcept { return active_path_; }
    bool has_active_path() const noexcept { return has_active_path_; }

    Status step(
        double sim_time_s,
        const LegOdomState& odom_state,
        double odom_age_s,
        const std::array<double, kNumJoints>& q_joints,
        const PoleSlalomDetectionResult* det_opt,
        PoleSlalomFsmOutput& out) noexcept;

private:
    struct TrackedPole {
        double x = 0.0;
        double y = 0.0;
        double plan_x = 0.0;
        double plan_y = 0.0;
        int32_t votes = 0;
        double last_seen_s = 0.0;
    };

    void enter_hold(BridgeHoldReason reason, PoleSlalomFsmOutput& out) noexcept;
    bool update_pole_map(
        double sim_time_s,
        const LegOdomState& odom,
        const PoleSlalomDetectionResult& det) noexcept;
    bool reconstruct_l_array_and_circles(const LegOdomState& odom) noexcept;
    bool build_entry_to_a_path(const LegOdomState& odom) noexcept;
    bool build_tight_entry_to_a_path(const LegOdomState& odom) noexcept;
    bool build_slalom_spline_path(const LegOdomState& odom, bool preserve_progress) noexcept;
    bool build_legacy_slalom_spline_path(const LegOdomState& odom, bool preserve_progress) noexcept;
    bool build_tight_slalom_path(const LegOdomState& odom, bool preserve_progress) noexcept;
    bool compute_tight_entry_heading_at_a(double& out_psi_at_a) const noexcept;
    bool build_search_path(double rx, double ry, double ryaw) noexcept;
    bool track_passages(double x, double y) noexcept;
    void populate_output(PoleSlalomFsmOutput& out) const noexcept;

    PoleSlalomFsmConfig cfg_{};
    PathTracker tracker_{};
    BridgeFsmState state_ = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason_ = BridgeHoldReason::kNone;

    bool has_last_time_ = false;
    double last_time_s_ = 0.0;

    bool has_search_origin_ = false;
    double search_origin_x_ = 0.0;
    double search_origin_y_ = 0.0;

    std::vector<TrackedPole> pole_map_;
    bool l_locked_ = false;
    bool upstream_clear_seen_ = false;
    bool corner_observed_ = false;
    int32_t active_turn_sign_ = 1;
    std::array<std::array<double, 2>, 6> est_poles_odom_{};
    std::array<double, 2> circle_a_odom_ = {0.0, 0.0};
    std::array<double, 2> circle_c_odom_ = {0.0, 0.0};
    std::array<double, 2> circle_b_odom_ = {0.0, 0.0};
    double long_arm_yaw_odom_ = 0.0;
    double short_arm_yaw_odom_ = 0.0;

    int32_t next_pole_ = 0;
    bool have_previous_ = false;
    std::array<double, 2> previous_xy_ = {0.0, 0.0};
    bool approaching_a_ = false;
    bool circle_a_reached_ = false;
    bool circle_c_reached_ = false;
    bool circle_b_reached_ = false;

    bool has_active_path_ = false;
    Path2D active_path_{};
    int32_t plan_version_ = 0;
    int32_t verify_settled_ticks_ = 0;

    // Tight-tangent 3D transition state & telemetry
    bool turn_sign_locked_ = false;
    bool turn_sign_confirmed_ = false;
    bool turn_sign_conflict_ = false;
    double turn_sign_confirmed_time_s_ = -1.0;
    int32_t turn_sign_confirmed_next_pole_ = -1;
    double last_short_arm_obs_time_s_ = -1.0;
    double last_short_arm_obs_dist_to_b_m_ = -1.0;
    double entry_preturn_start_dist_m_ = 0.70;
    double entry_start_yaw_ = 0.0;
    bool tight_entry_aligning_at_a_ = false;
    double entry_a_heading_err_deg_ = 0.0;
    bool has_monotone_entry_start_ = false;
    std::array<double, 2> monotone_entry_start_odom_ = {0.0, 0.0};
};

}  // namespace quad_nav_core
