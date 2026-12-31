#pragma once

#include <array>
#include <cstdint>

#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/path_tracker.hpp"
#include "quad_nav_core/rough_pit_detector.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

struct RoughPitFsmConfig {
    double search_speed_m_s = 0.26;
    double search_step_m = 0.90;
    double search_max_dist_m = 2.60;

    int32_t min_lock_votes = 3;
    double lock_pos_tol_m = 0.20;
    double lock_yaw_tol_deg = 12.0;

    double align_speed_m_s = 0.34;
    double cross_speed_m_s = 0.40;
    double arm1_length_m = 1.50;
    double arm2_length_m = 0.0;  // 0.0 = straight pit segment; >0 = L-shaped pit with turn
    double l_turn_deg = 0.0;     // e.g. +90.0 or -90.0 for Robocon2027 L-pit
    double exit_clear_extra_m = 0.55;
    double rear_foot_clear_margin_m = 0.04;
    double path_ds_m = 0.025;

    double min_odom_confidence = 0.04;
    int32_t max_low_conf_ticks = 20;
    double odom_timeout_s = 0.15;
    double max_tilt_stop_rad = 0.65;
    double verify_max_tilt_rad = 0.22;
    double verify_max_speed_m_s = 0.24;
    int32_t verify_settle_ticks = 4;

    PathTrackerConfig tracker{};
};

struct RoughPitFsmOutput {
    BridgeFsmState state = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason = BridgeHoldReason::kNone;

    double vx_cmd = 0.0;
    double vy_cmd = 0.0;
    double wz_cmd = 0.0;

    int32_t lock_votes = 0;
    double roughness_p90_p10_m = 0.0;
    bool all_feet_cleared_exit = false;
    bool skill_completed = false;
    double rear_foot_min_s_past_exit_m = 0.0;
    std::array<double, 3> entrance_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> exit_odom = {0.0, 0.0, 0.0};
    double axis_yaw_odom = 0.0;
    double exit_yaw_odom = 0.0;
    TrackerOutput tracker_out{};
};

Status validate_rough_pit_fsm_config(const RoughPitFsmConfig& cfg) noexcept;

class RoughPitSkillFSM {
public:
    RoughPitSkillFSM() noexcept;
    explicit RoughPitSkillFSM(const RoughPitFsmConfig& cfg) noexcept;

    Status configure(const RoughPitFsmConfig& cfg) noexcept;
    void reset() noexcept;

    const RoughPitFsmConfig& config() const noexcept { return cfg_; }
    BridgeFsmState state() const noexcept { return state_; }
    const Path2D& active_path() const noexcept { return active_path_; }
    bool has_active_path() const noexcept { return has_active_path_; }

    Status step(
        double sim_time_s,
        const LegOdomState& odom_state,
        double odom_age_s,
        const std::array<double, kNumJoints>& q_joints,
        const RoughPitDetectionResult* det_opt,
        RoughPitFsmOutput& out) noexcept;

private:
    void enter_hold(BridgeHoldReason reason, RoughPitFsmOutput& out) noexcept;
    double compute_rear_foot_past_exit(
        const LegOdomState& odom,
        const std::array<double, kNumJoints>& q_joints) const noexcept;
    bool build_pit_traversal_path(double rx, double ry, bool in_place = false) noexcept;
    bool build_search_path(double rx, double ry, double ryaw) noexcept;
    void populate_output(RoughPitFsmOutput& out) const noexcept;

    RoughPitFsmConfig cfg_{};
    PathTracker tracker_{};
    BridgeFsmState state_ = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason_ = BridgeHoldReason::kNone;

    bool has_last_time_ = false;
    double last_time_s_ = 0.0;
    bool has_search_origin_ = false;
    double search_origin_x_ = 0.0;
    double search_origin_y_ = 0.0;

    int32_t lock_votes_ = 0;
    double locked_roughness_m_ = 0.0;
    std::array<double, 3> entrance_odom_ = {0.0, 0.0, 0.0};
    std::array<double, 2> corner_odom_ = {0.0, 0.0};
    bool has_corner_odom_ = false;
    std::array<double, 3> exit_odom_ = {0.0, 0.0, 0.0};
    double axis_yaw_odom_ = 0.0;
    double exit_yaw_odom_ = 0.0;

    bool has_active_path_ = false;
    Path2D active_path_{};
    int32_t low_conf_ticks_ = 0;
    int32_t verify_settled_ticks_ = 0;
    int32_t edge_votes_ = 0;
    double edge_stamp_ = -1.0;
    double candidate_edge_ = 0.0;
    double measured_edge_ = 0.0;
    bool confirmed_edge_ = false;
    double last_rear_foot_past_exit_ = -10.0;

    // Live visual anchoring & dual-arm centering state
    bool corner_anchored_ = false;
    int32_t corner_anchor_votes_ = 0;
    double corner_anchor_cand_ = 0.0;
    double corner_anchor_stamp_ = -1.0;
    bool entered_arm2_ = false;
    double last_corridor_stamp_s_ = -1.0;

    // Generic pre-entry zero-progress assist (if a rear foot hooks a curb before pit entry)
    double pre_entry_best_ent_x_ = 1e9;
    double pre_entry_progress_time_s_ = -1.0;
    int32_t pre_entry_unstick_dir_ = 1;
    double pre_entry_unstick_until_s_ = -1.0;
};

}  // namespace quad_nav_core
