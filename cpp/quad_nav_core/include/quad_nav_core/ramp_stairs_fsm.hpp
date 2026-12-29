#pragma once

#include <array>
#include <cstdint>

#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/path_tracker.hpp"
#include "quad_nav_core/ramp_stairs_detector.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

struct RampStairsFsmConfig {
    ObstacleType target_type = ObstacleType::kRamp;  // kRamp or kStairs
    bool expect_descending = false;

    double search_speed_m_s = 0.26;
    double search_step_m = 0.90;
    double search_max_dist_m = 2.60;

    int32_t min_lock_votes = 3;
    double lock_pos_tol_m = 0.14;
    double lock_yaw_tol_deg = 10.0;

    double approach_offset_m = 0.55;
    double align_lat_tol_m = 0.06;
    double align_yaw_tol_rad = 0.09;
    double align_speed_m_s = 0.34;

    double cross_speed_ascend_m_s = 0.48;
    double cross_speed_descend_m_s = 0.34;
    double nominal_length_m = 1.00;
    double exit_clear_extra_m = 0.52;
    double rear_foot_clear_margin_m = 0.04;
    double path_ds_m = 0.025;

    // Safety limits (generous tilt tolerance on 20 deg = 0.35 rad ramps!)
    double min_odom_confidence = 0.04;
    int32_t max_low_conf_ticks = 18;
    double odom_timeout_s = 0.15;
    double max_tilt_stop_rad = 0.68;
    double verify_max_tilt_rad = 0.22;
    double verify_max_speed_m_s = 0.24;
    int32_t verify_settle_ticks = 4;

    PathTrackerConfig tracker{};
};

struct RampStairsFsmOutput {
    BridgeFsmState state = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason = BridgeHoldReason::kNone;
    ObstacleType locked_type = ObstacleType::kUnknown;

    double vx_cmd = 0.0;
    double vy_cmd = 0.0;
    double wz_cmd = 0.0;

    int32_t lock_votes = 0;
    bool all_feet_cleared_exit = false;
    bool skill_completed = false;
    double slope_deg = 0.0;
    double robot_x_in_h_m = 0.0;
    double robot_y_in_h_m = 0.0;
    double rear_foot_min_s_past_exit_m = 0.0;
    std::array<double, 3> entrance_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> exit_odom = {0.0, 0.0, 0.0};
    double axis_yaw_odom = 0.0;
    TrackerOutput tracker_out{};
};

Status validate_ramp_stairs_fsm_config(const RampStairsFsmConfig& cfg) noexcept;

class RampStairsSkillFSM {
public:
    RampStairsSkillFSM() noexcept;
    explicit RampStairsSkillFSM(const RampStairsFsmConfig& cfg) noexcept;

    Status configure(const RampStairsFsmConfig& cfg) noexcept;
    void reset() noexcept;

    const RampStairsFsmConfig& config() const noexcept { return cfg_; }
    BridgeFsmState state() const noexcept { return state_; }
    const Path2D& active_path() const noexcept { return active_path_; }
    bool has_active_path() const noexcept { return has_active_path_; }

    Status step(
        double sim_time_s,
        const LegOdomState& odom_state,
        double odom_age_s,
        const std::array<double, kNumJoints>& q_joints,
        const RampStairsDetectionResult* det_opt,
        RampStairsFsmOutput& out) noexcept;

private:
    void enter_hold(BridgeHoldReason reason, RampStairsFsmOutput& out) noexcept;
    void project_into_h(double rx, double ry, double& x_h, double& y_h) const noexcept;
    double compute_rear_foot_past_exit(
        const LegOdomState& odom,
        const std::array<double, kNumJoints>& q_joints) const noexcept;
    bool build_straight_segment(double x0, double y0, double x1, double y1, double heading, double speed) noexcept;
    void populate_output(const LegOdomState& odom, RampStairsFsmOutput& out) const noexcept;

    RampStairsFsmConfig cfg_{};
    PathTracker tracker_{};
    BridgeFsmState state_ = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason_ = BridgeHoldReason::kNone;

    bool has_last_time_ = false;
    double last_time_s_ = 0.0;
    bool has_search_origin_ = false;
    double search_origin_x_ = 0.0;
    double search_origin_y_ = 0.0;

    int32_t lock_votes_ = 0;
    ObstacleType locked_type_ = ObstacleType::kUnknown;
    bool locked_descending_ = false;
    double locked_slope_deg_ = 0.0;
    std::array<double, 3> entrance_odom_ = {0.0, 0.0, 0.0};
    std::array<double, 3> exit_odom_ = {0.0, 0.0, 0.0};
    double axis_yaw_odom_ = 0.0;
    double obstacle_length_m_ = 1.00;

    bool has_active_path_ = false;
    Path2D active_path_{};
    int32_t low_conf_ticks_ = 0;
    int32_t align_ticks_ = 0;
    int32_t verify_settled_ticks_ = 0;
    int32_t climb_incline_ticks_ = 0;
    int32_t verify_low_speed_ticks_ = 0;
    int32_t straddle_creep_ticks_ = 0;
    int32_t straddle_bursts_ = 0;
    bool crest_leveled_ = false;
    double crest_level_s_ = 0.0;
    double last_rear_foot_past_exit_ = -10.0;
};

}  // namespace quad_nav_core
