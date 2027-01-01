#include "quad_nav_core/mission_fsm.hpp"

#include <algorithm>
#include <cmath>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;

double wrap_angle(double a) noexcept {
    while (a > kPi) a -= 2.0 * kPi;
    while (a <= -kPi) a += 2.0 * kPi;
    return a;
}

double quat_to_yaw(const std::array<double, 4>& q) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

double quat_to_tilt(const std::array<double, 4>& q) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n < 1e-9) return kPi;
    const double gz = 1.0 - 2.0 * ((x / n) * (x / n) + (y / n) * (y / n));
    return std::acos(std::clamp(gz, -1.0, 1.0));
}

bool is_capability_gated_obstacle(ObstacleType t) noexcept {
    return t == ObstacleType::kHighWall ||
           t == ObstacleType::kLimitFrame ||
           t == ObstacleType::kPlatformGap ||
           t == ObstacleType::kSteppingStones ||
           t == ObstacleType::kTireArray;
}

double standoff_for_ext_obstacle(ObstacleType t) noexcept {
    switch (t) {
        case ObstacleType::kLimitFrame: return 0.55;
        case ObstacleType::kHighWall: return 0.48;
        case ObstacleType::kPlatformGap: return 0.28;
        case ObstacleType::kSteppingStones: return 0.45;
        case ObstacleType::kTireArray: return 0.45;
        default: return 0.45;
    }
}

double compute_depth_valid_ratio(const DepthFrameView& frame) noexcept {
    if (frame.depth_m == nullptr || frame.intrinsics.width <= 0 || frame.intrinsics.height <= 0) {
        return 0.0;
    }
    const int32_t W = frame.intrinsics.width;
    const int32_t H = frame.intrinsics.height;
    int32_t tot = 0;
    int32_t ok = 0;
    for (int32_t v = 0; v < H; v += 4) {
        for (int32_t u = 0; u < W; u += 4) {
            const std::size_t idx = static_cast<std::size_t>(v) * static_cast<std::size_t>(W) +
                                    static_cast<std::size_t>(u);
            ++tot;
            const float d = frame.depth_m[idx];
            const bool m = (frame.valid_mask == nullptr) || (frame.valid_mask[idx] != 0U);
            if (m && std::isfinite(d) && d >= 0.28f && d <= 3.50f) {
                ++ok;
            }
        }
    }
    return (tot > 0) ? (static_cast<double>(ok) / static_cast<double>(tot)) : 0.0;
}

MissionFailureAttribution map_hold_reason_to_attr(BridgeHoldReason r) noexcept {
    switch (r) {
        case BridgeHoldReason::kUnexpectedEarlyVisionLoss:
        case BridgeHoldReason::kSupportLengthInsufficient:
            return MissionFailureAttribution::kVisionFail;
        case BridgeHoldReason::kOdomLowConfidence:
        case BridgeHoldReason::kOdomTimeout:
        case BridgeHoldReason::kOdomCovExceeded:
        case BridgeHoldReason::kBlindDistLimitExceeded:
        case BridgeHoldReason::kBlindTimeLimitExceeded:
            return MissionFailureAttribution::kOdomDrift;
        case BridgeHoldReason::kTiltExceeded:
            return MissionFailureAttribution::kGaitFail;
        case BridgeHoldReason::kClearanceMarginInsufficient:
            return MissionFailureAttribution::kTrackerSat;
        default:
            return MissionFailureAttribution::kVisionFail;
    }
}

}  // namespace

const char* mission_state_to_string(MissionState state) noexcept {
    switch (state) {
        case MissionState::kIdle: return "IDLE";
        case MissionState::kRunningStage: return "RUNNING_STAGE";
        case MissionState::kStageTransition: return "STAGE_TRANSITION";
        case MissionState::kMissionComplete: return "MISSION_COMPLETE";
        case MissionState::kCapabilityHold: return "CAPABILITY_HOLD";
        case MissionState::kSafetyHold: return "SAFETY_HOLD";
        case MissionState::kFailed: return "FAILED";
        case MissionState::kPreStageAlign: return "PRE_STAGE_ALIGN";
        case MissionState::kTransitionSearch: return "TRANSITION_SEARCH";
        default: return "UNKNOWN";
    }
}

const char* mission_failure_attribution_to_string(MissionFailureAttribution attr) noexcept {
    switch (attr) {
        case MissionFailureAttribution::kNone: return "none";
        case MissionFailureAttribution::kVisionFail: return "vision_fail";
        case MissionFailureAttribution::kOdomDrift: return "odom_drift";
        case MissionFailureAttribution::kTrackerSat: return "tracker_sat";
        case MissionFailureAttribution::kCapabilityGate: return "gait_capability_gap";
        case MissionFailureAttribution::kGaitFail: return "gait_fail";
        case MissionFailureAttribution::kTimeout: return "timeout";
        default: return "unknown";
    }
}

Status validate_mission_course_config(const MissionCourseConfig& cfg) noexcept {
    if (cfg.num_stages < 1 || cfg.num_stages > static_cast<int32_t>(kMaxMissionStages)) {
        return Status::kInvalidArgument;
    }
    if (!std::isfinite(cfg.min_odom_confidence) || !std::isfinite(cfg.odom_timeout_s) ||
        !std::isfinite(cfg.max_tilt_stop_rad) || !std::isfinite(cfg.transition_turn_speed_rad_s)) {
        return Status::kNonFiniteValue;
    }
    if (cfg.min_odom_confidence < 0.0 || cfg.min_odom_confidence > 1.0 ||
        cfg.odom_timeout_s <= 0.0 || cfg.max_tilt_stop_rad <= 0.1 || cfg.transition_turn_speed_rad_s <= 0.05) {
        return Status::kInvalidArgument;
    }
    for (int32_t i = 0; i < cfg.num_stages; ++i) {
        const auto& s = cfg.stages[static_cast<std::size_t>(i)];
        if (s.obstacle_type == ObstacleType::kUnknown) {
            return Status::kInvalidArgument;
        }
        if (!std::isfinite(s.nominal_length_m) || !std::isfinite(s.nominal_width_m) ||
            !std::isfinite(s.arm2_length_m) || !std::isfinite(s.l_turn_deg) ||
            !std::isfinite(s.timeout_s) || !std::isfinite(s.post_stage_turn_deg) ||
            !std::isfinite(s.transition_hint.transit_fwd_m) ||
            !std::isfinite(s.transition_hint.transit_lat_m) ||
            !std::isfinite(s.transition_hint.transit_turn_deg) ||
            !std::isfinite(s.transition_hint.search_yaw_half_deg) ||
            !std::isfinite(s.transition_hint.expect_lock_dist_min_m) ||
            !std::isfinite(s.transition_hint.expect_lock_dist_max_m) ||
            !std::isfinite(s.transition_hint.max_safe_advance_m) ||
            s.timeout_s <= 1.0 || s.transition_hint.max_safe_advance_m < 0.0 ||
            s.transition_hint.search_yaw_half_deg < 0.0 || s.transition_hint.search_yaw_half_deg > 90.0) {
            return Status::kInvalidArgument;
        }
    }
    Status st = validate_bridge_detector_config(cfg.bridge_detector);
    if (st != Status::kOk) return st;
    st = validate_obstacle_track_config(cfg.bridge_track);
    if (st != Status::kOk) return st;
    st = validate_bridge_fsm_config(cfg.bridge_fsm);
    if (st != Status::kOk) return st;
    st = validate_pole_slalom_detector_config(cfg.pole_detector);
    if (st != Status::kOk) return st;
    st = validate_pole_slalom_fsm_config(cfg.pole_fsm);
    if (st != Status::kOk) return st;
    st = validate_ramp_stairs_detector_config(cfg.ramp_stairs_detector);
    if (st != Status::kOk) return st;
    st = validate_ramp_stairs_fsm_config(cfg.ramp_fsm);
    if (st != Status::kOk) return st;
    st = validate_ramp_stairs_fsm_config(cfg.stairs_fsm);
    if (st != Status::kOk) return st;
    st = validate_rough_pit_detector_config(cfg.rough_pit_detector);
    if (st != Status::kOk) return st;
    st = validate_rough_pit_fsm_config(cfg.rough_pit_fsm);
    if (st != Status::kOk) return st;
    st = validate_ext_obstacle_detector_config(cfg.ext_detector);
    return st;
}

MissionManager::MissionManager() noexcept {
    cfg_.num_stages = 1;
    cfg_.stages[0] = MissionStageSpec{};
    cfg_.ramp_fsm.target_type = ObstacleType::kRamp;
    cfg_.stairs_fsm.target_type = ObstacleType::kStairs;
    configure(cfg_);
}

MissionManager::MissionManager(const MissionCourseConfig& cfg) noexcept {
    configure(cfg);
}

Status MissionManager::configure(const MissionCourseConfig& cfg) noexcept {
    const Status st = validate_mission_course_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    bridge_det_.configure(cfg_.bridge_detector);
    bridge_track_.configure(cfg_.bridge_track);
    bridge_fsm_.configure(cfg_.bridge_fsm);
    pole_det_.configure(cfg_.pole_detector);
    pole_fsm_.configure(cfg_.pole_fsm);
    ramp_stairs_det_.configure(cfg_.ramp_stairs_detector);
    rough_pit_det_.configure(cfg_.rough_pit_detector);
    rough_pit_fsm_.configure(cfg_.rough_pit_fsm);
    ext_det_.configure(cfg_.ext_detector);
    PathTrackerConfig ecfg = cfg_.bridge_fsm.tracker;
    ecfg.cruise_speed_m_s = 0.28;
    ecfg.min_confidence = cfg_.min_odom_confidence;
    ext_align_tracker_.configure(ecfg);
    reset();
    return Status::kOk;
}

void MissionManager::set_action_feedback(const ActionFeedback& fb) noexcept {
    // An external controller may explicitly own airborne motion (ABI v8).
    // Only a ready request can consume a terminal result. Failure wins a conflict.
    if ((fb.completed || fb.failed) &&
        (mission_state_ != MissionState::kCapabilityHold || !action_request_.trigger_ready)) return;
    action_feedback_ = fb;
    if (fb.failed) action_feedback_.completed = false;
    action_feedback_.suppress_airborne_estop =
        executing_jump(mission_state_, stage_index_, action_request_, fb);
}

void MissionManager::interrupt_observations() noexcept {
    has_shared_grid_ = false;
    bridge_det_.reset();
    bridge_track_.reset();
    bridge_fsm_.interrupt_observations();
    pole_det_.reset();
    ramp_stairs_det_.reset();
    rough_pit_det_.reset();
    ext_det_.reset();
    ext_vote_window_.clear();
    if (mission_state_ != MissionState::kRunningStage &&
        mission_state_ != MissionState::kPreStageAlign) return;
    pole_fsm_.reset();
    ramp_stairs_fsm_.reset();
    rough_pit_fsm_.reset();
    ext_align_tracker_.reset();
    has_ext_align_path_ = false;
    if (active_target_locked_ || mission_state_ == MissionState::kPreStageAlign) {
        active_target_locked_ = false;
        active_anchor_odom_ = {};
        MissionOutput stopped{};
        enter_safety_hold(BridgeHoldReason::kOdomTimeout, MissionFailureAttribution::kOdomDrift, stopped);
    }
}

void MissionManager::reset() noexcept {
    mission_state_ = MissionState::kIdle;
    active_skill_state_ = BridgeFsmState::kSearch;
    hold_reason_ = BridgeHoldReason::kNone;
    action_gate_ = ActionGateLabel::kPassableWalk;
    failure_attr_ = MissionFailureAttribution::kNone;
    stage_index_ = 0;
    completed_stages_ = 0;
    for (std::size_t i = 0; i < kMaxMissionStages; ++i) {
        stage_logs_[i] = MissionStageLog{};
        stage_logs_[i].stage_index = static_cast<int32_t>(i);
        if (static_cast<int32_t>(i) < cfg_.num_stages) {
            stage_logs_[i].obstacle_type = cfg_.stages[i].obstacle_type;
        }
    }
    tombstones_.clear();
    has_prev_exit_anchor_ = false;
    prev_exit_odom_ = {0.0, 0.0};
    prev_exit_axis_yaw_odom_ = 0.0;
    has_shared_grid_ = false;
    last_shared_depth_time_s_ = -1.0;

    bridge_det_.reset();
    bridge_track_.reset();
    bridge_fsm_.reset();
    bridge_evidence_ = {};
    pole_det_.reset();
    pole_fsm_.reset();
    last_pole_fsm_out_ = PoleSlalomFsmOutput{};
    ramp_stairs_det_.reset();
    ramp_stairs_fsm_.reset();
    rough_pit_det_.reset();
    rough_pit_fsm_.reset();
    ext_det_.reset();
    ext_vote_window_.clear();
    ext_align_tracker_.reset();
    has_ext_align_path_ = false;
    ext_align_settle_ticks_ = 0;
    last_settle_stamp_s_ = -1.0;
    action_request_ = ActionRequest{};
    action_feedback_ = ActionFeedback{};

    has_cov_snapshot_ = false;
    odom_var_xy_at_lock_ = 0.0;
    odom_var_yaw_at_lock_ = 0.0;
    active_target_locked_ = false;
    active_anchor_odom_ = {0.0, 0.0, 0.0};
    active_axis_yaw_odom_ = 0.0;
    tracker_sat_ticks_ = 0;
    airborne_ticks_ = 0;
    transition_settle_ticks_ = 0;
    search_scan_phase_ = 0;
    cliff_guard_active_ = false;
}

const Path2D& MissionManager::active_path() const noexcept {
    if (mission_state_ == MissionState::kPreStageAlign && has_ext_align_path_) {
        return ext_align_path_;
    }
    if (stage_index_ >= cfg_.num_stages) {
        return empty_path_;
    }
    switch (cfg_.stages[static_cast<std::size_t>(stage_index_)].obstacle_type) {
        case ObstacleType::kNarrowBridge: return bridge_fsm_.active_path();
        case ObstacleType::kPoleSlalom: return pole_fsm_.active_path();
        case ObstacleType::kRamp:
        case ObstacleType::kStairs: return ramp_stairs_fsm_.active_path();
        case ObstacleType::kRoughPit: return rough_pit_fsm_.active_path();
        default: return empty_path_;
    }
}

bool MissionManager::has_active_path() const noexcept {
    if (mission_state_ == MissionState::kPreStageAlign) {
        return has_ext_align_path_;
    }
    if (stage_index_ >= cfg_.num_stages) {
        return false;
    }
    switch (cfg_.stages[static_cast<std::size_t>(stage_index_)].obstacle_type) {
        case ObstacleType::kNarrowBridge: return bridge_fsm_.has_active_path();
        case ObstacleType::kPoleSlalom: return pole_fsm_.has_active_path();
        case ObstacleType::kRamp:
        case ObstacleType::kStairs: return ramp_stairs_fsm_.has_active_path();
        case ObstacleType::kRoughPit: return rough_pit_fsm_.has_active_path();
        default: return false;
    }
}

const MissionStageLog& MissionManager::stage_log(int32_t index) const noexcept {
    const int32_t clamped = std::clamp(index, 0, static_cast<int32_t>(kMaxMissionStages) - 1);
    return stage_logs_[static_cast<std::size_t>(clamped)];
}

void MissionManager::record_stage_tombstone(const LegOdomState& odom) noexcept {
    CompletedStageTombstone tb{};
    tb.valid = true;
    tb.entrance_odom = {active_anchor_odom_[0], active_anchor_odom_[1]};
    tb.axis_yaw_odom = active_axis_yaw_odom_;
    tb.length_m = std::max(0.60, active_stage_length_m_);
    tb.inflated_half_width_m = 0.5 * (std::max(0.40, active_stage_width_m_) + 0.30);
    tb.exit_odom = {
        tb.entrance_odom[0] + tb.length_m * std::cos(tb.axis_yaw_odom),
        tb.entrance_odom[1] + tb.length_m * std::sin(tb.axis_yaw_odom),
    };
    tombstones_.push_back(tb);
    while (tombstones_.size() > kMaxTombstones) {
        tombstones_.pop_front();
    }
    has_prev_exit_anchor_ = true;
    prev_exit_odom_ = {odom.pos_odom[0], odom.pos_odom[1]};
    prev_exit_axis_yaw_odom_ = active_target_locked_
        ? active_axis_yaw_odom_
        : quat_to_yaw(odom.quat_odom_body_wxyz);
}

bool MissionManager::is_in_tombstone_or_behind_exit(double ox, double oy) const noexcept {
    for (const auto& tb : tombstones_) {
        if (!tb.valid) continue;
        const double ca = std::cos(tb.axis_yaw_odom);
        const double sa = std::sin(tb.axis_yaw_odom);
        const double dx = ox - tb.entrance_odom[0];
        const double dy = oy - tb.entrance_odom[1];
        const double s = ca * dx + sa * dy;
        const double t = -sa * dx + ca * dy;
        if (s >= -0.15 && s <= tb.length_m + 0.15 && std::abs(t) <= tb.inflated_half_width_m) {
            return true;
        }
    }
    if (has_prev_exit_anchor_) {
        const double ca = std::cos(prev_exit_axis_yaw_odom_);
        const double sa = std::sin(prev_exit_axis_yaw_odom_);
        const double s_rel = ca * (ox - prev_exit_odom_[0]) + sa * (oy - prev_exit_odom_[1]);
        if (s_rel < -0.15) {
            return true;
        }
    }
    return false;
}

bool MissionManager::has_foreground_corridor_hazard(
    const ProjectedRayGrid& grid, double dist_m, double lat_y_m) const noexcept {
    if (dist_m <= 1.80 || grid.width <= 0 || grid.height <= 0) {
        return false;
    }
    const double x_hi = dist_m - 0.35;
    int32_t hazard_elev = 0;
    int32_t hazard_cliff = 0;
    const std::size_t n_pix = static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    for (std::size_t i = 0; i < n_pix; i += 4) {
        if (grid.valid[i] == 0U) continue;
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        if (x < 0.45 || x > x_hi || std::abs(y - lat_y_m) > 0.32) continue;
        const double h = static_cast<double>(grid.h_rel[i]);
        if (h > 0.085) ++hazard_elev;
        if (h < -0.08) ++hazard_cliff;
    }
    return (hazard_elev >= 25 || hazard_cliff >= 25);
}

bool MissionManager::is_cliff_safe_ahead(const ProjectedRayGrid& grid) const noexcept {
    if (grid.width <= 0 || grid.height <= 0) {
        return false;
    }
    int32_t gnd_pts = 0;
    int32_t cliff_pts = 0;
    const std::size_t n_pix = static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    for (std::size_t i = 0; i < n_pix; i += 2) {
        if (grid.valid[i] == 0U) continue;
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        if (x < 0.42 || x > 0.90 || std::abs(y) > 0.32) continue;
        const double h = static_cast<double>(grid.h_rel[i]);
        if (std::abs(h) <= 0.045) ++gnd_pts;
        if (h < -0.06) ++cliff_pts;
    }
    return (gnd_pts >= 35 && cliff_pts < 6);
}

void MissionManager::snapshot_odom_cov_at_lock(const LegOdomState& odom) noexcept {
    has_cov_snapshot_ = true;
    odom_var_xy_at_lock_ = std::max(0.0, odom.pose_cov_6x6[0] + odom.pose_cov_6x6[7]);
    odom_var_yaw_at_lock_ = std::max(0.0, odom.pose_cov_6x6[35]);
}

LegOdomState MissionManager::make_relative_cov_odom(const LegOdomState& odom) const noexcept {
    if (!has_cov_snapshot_) {
        return odom;
    }
    LegOdomState rel = odom;
    const double cur_xy = std::max(0.0, odom.pose_cov_6x6[0] + odom.pose_cov_6x6[7]);
    const double cur_yaw = std::max(0.0, odom.pose_cov_6x6[35]);
    // Bias-dominated EKF std grows linearly (~sigma_b * t); exact relative std increment is (sigma_now - sigma_snap),
    // preventing quadratic sqrt(var_now - var_snap) over-inflation on late multi-stage courses.
    const double d_std_xy = std::max(0.0, std::sqrt(cur_xy) - std::sqrt(odom_var_xy_at_lock_));
    const double d_std_yaw = std::max(0.0, std::sqrt(cur_yaw) - std::sqrt(odom_var_yaw_at_lock_));
    const double d_xy = d_std_xy * d_std_xy;
    const double d_yaw = d_std_yaw * d_std_yaw;
    rel.pose_cov_6x6[0] = 0.5 * d_xy;
    rel.pose_cov_6x6[7] = 0.5 * d_xy;
    rel.pose_cov_6x6[35] = d_yaw;
    return rel;
}

bool MissionManager::build_ext_pre_stage_align_path(const LegOdomState& odom) noexcept {
    const double ca = std::cos(action_request_.axis_yaw_odom);
    const double sa = std::sin(action_request_.axis_yaw_odom);
    const double gx = action_request_.trigger_odom[0] - action_request_.standoff_m * ca;
    const double gy = action_request_.trigger_odom[1] - action_request_.standoff_m * sa;
    const double rx = odom.pos_odom[0];
    const double ry = odom.pos_odom[1];
    const double dx = gx - rx;
    const double dy = gy - ry;
    const double lon = ca * dx + sa * dy;
    const double lat = -sa * dx + ca * dy;

    Path2D p{};
    if (lon >= 0.25 && std::abs(lat) >= 0.02) {
        QuinticSCurveConfig sc{};
        sc.start_x = rx;
        sc.start_y = ry;
        sc.longitudinal_length_m = lon;
        sc.lateral_offset_m = lat;
        sc.frame_yaw_rad = action_request_.axis_yaw_odom;
        sc.ds_m = 0.02;
        sc.nominal_vx_m_s = 0.26;
        sc.max_lateral_vel_m_s = 0.22;
        sc.keep_heading_aligned_to_frame = true;
        if (generate_quintic_scurve_path(sc, p) != Status::kOk) {
            if (generate_straight_path(
                    Eigen::Vector2d(rx, ry), Eigen::Vector2d(gx, gy), 0.02, p,
                    true, action_request_.axis_yaw_odom, action_request_.axis_yaw_odom) != Status::kOk) {
                return false;
            }
        }
    } else if (std::hypot(dx, dy) >= 0.03) {
        if (generate_straight_path(
                Eigen::Vector2d(rx, ry), Eigen::Vector2d(gx, gy), 0.02, p,
                true, action_request_.axis_yaw_odom, action_request_.axis_yaw_odom) != Status::kOk) {
            return false;
        }
    } else {
        has_ext_align_path_ = false;
        return true;
    }

    ext_align_path_ = std::move(p);
    has_ext_align_path_ = true;
    ext_align_tracker_.set_path(ext_align_path_);
    return true;
}

void MissionManager::activate_current_stage(double sim_time_s, const LegOdomState& odom) noexcept {
    if (stage_index_ >= cfg_.num_stages) {
        mission_state_ = MissionState::kMissionComplete;
        return;
    }
    // Do not transfer a previous stage's depth, votes or locks to the next stage.
    stage_start_stamp_s_ = odom.sim_time_s;
    has_shared_grid_ = false;
    bridge_track_.reset();
    bridge_track_.push_odom(make_relative_cov_odom(odom));
    bridge_det_.reset();
    bridge_fsm_.reset();
    pole_det_.reset();
    pole_fsm_.reset();
    last_pole_fsm_out_ = PoleSlalomFsmOutput{};
    ramp_stairs_det_.reset();
    ramp_stairs_fsm_.reset();
    rough_pit_det_.reset();
    rough_pit_fsm_.reset();
    ext_det_.reset();

    const auto& spec = cfg_.stages[static_cast<std::size_t>(stage_index_)];
    active_stage_width_m_ = spec.nominal_width_m;
    active_stage_length_m_ = spec.nominal_length_m;

    if (spec.obstacle_type == ObstacleType::kNarrowBridge) {
        BridgeFsmConfig bcfg = cfg_.bridge_fsm;
        bcfg.default_bridge_length_m = spec.nominal_length_m;
        bcfg.default_bridge_width_m = spec.nominal_width_m;
        bcfg.search_max_dist_m = std::max(0.20, spec.transition_hint.max_safe_advance_m);
        // Multi-stage transitions can briefly touch DEGRADED (conf ~0.18-0.24) with feet grounded;
        // AIRBORNE still triggers 1-tick immediate HOLD inside BridgeSkillFSM!
        bcfg.min_odom_confidence_align = std::min(bcfg.min_odom_confidence_align, 0.16);
        bridge_fsm_.configure(bcfg);
    } else if (spec.obstacle_type == ObstacleType::kPoleSlalom) {
        PoleSlalomFsmConfig pcfg = cfg_.pole_fsm;
        pcfg.default_l_turn_sign = (spec.l_turn_deg >= 0.0) ? 1 : -1;
        pcfg.search_max_dist_m = std::max(0.20, spec.transition_hint.max_safe_advance_m);
        pole_fsm_.configure(pcfg);
    } else if (spec.obstacle_type == ObstacleType::kRamp) {
        RampStairsFsmConfig rcfg = cfg_.ramp_fsm;
        rcfg.target_type = ObstacleType::kRamp;
        rcfg.expect_descending = spec.expect_descending;
        rcfg.nominal_length_m = spec.nominal_length_m;
        rcfg.search_max_dist_m = std::max(0.20, spec.transition_hint.max_safe_advance_m);
        ramp_stairs_fsm_.configure(rcfg);
    } else if (spec.obstacle_type == ObstacleType::kStairs) {
        RampStairsFsmConfig scfg = cfg_.stairs_fsm;
        scfg.target_type = ObstacleType::kStairs;
        scfg.expect_descending = spec.expect_descending;
        scfg.nominal_length_m = spec.nominal_length_m;
        scfg.search_max_dist_m = std::max(0.20, spec.transition_hint.max_safe_advance_m);
        ramp_stairs_fsm_.configure(scfg);
    } else if (spec.obstacle_type == ObstacleType::kRoughPit) {
        RoughPitFsmConfig rcfg = cfg_.rough_pit_fsm;
        rcfg.arm1_length_m = spec.nominal_length_m;
        rcfg.arm2_length_m = spec.arm2_length_m;
        rcfg.l_turn_deg = spec.l_turn_deg;
        rcfg.search_max_dist_m = std::max(0.20, spec.transition_hint.max_safe_advance_m);
        rough_pit_fsm_.configure(rcfg);
    }

    ext_vote_window_.clear();
    has_ext_align_path_ = false;
    ext_align_settle_ticks_ = 0;
    last_settle_stamp_s_ = -1.0;
    action_request_ = ActionRequest{};
    action_feedback_ = ActionFeedback{};

    snapshot_odom_cov_at_lock(odom);
    active_target_locked_ = false;
    active_anchor_odom_ = odom.pos_odom;
    active_axis_yaw_odom_ = quat_to_yaw(odom.quat_odom_body_wxyz);
    active_skill_state_ = BridgeFsmState::kSearch;
    hold_reason_ = BridgeHoldReason::kNone;
    action_gate_ = ActionGateLabel::kPassableWalk;
    failure_attr_ = MissionFailureAttribution::kNone;
    tracker_sat_ticks_ = 0;
    search_scan_phase_ = 0;
    search_base_yaw_ = active_axis_yaw_odom_;
    search_origin_x_ = odom.pos_odom[0];
    search_origin_y_ = odom.pos_odom[1];
    cliff_guard_active_ = false;

    auto& log = stage_logs_[static_cast<std::size_t>(stage_index_)];
    log.stage_index = stage_index_;
    log.obstacle_type = spec.obstacle_type;
    log.entered = true;
    log.enter_time_s = sim_time_s;
    mission_state_ = MissionState::kRunningStage;
}

void MissionManager::finish_current_stage(double sim_time_s, const LegOdomState& odom) noexcept {
    record_stage_tombstone(odom);
    auto& log = stage_logs_[static_cast<std::size_t>(stage_index_)];
    log.completed = true;
    log.clear_time_s = sim_time_s;
    log.failure_attribution = MissionFailureAttribution::kNone;
    ++completed_stages_;
    action_feedback_ = ActionFeedback{};
    action_request_ = ActionRequest{};
    hold_reason_ = BridgeHoldReason::kNone;
    failure_attr_ = MissionFailureAttribution::kNone;
    action_gate_ = ActionGateLabel::kPassableWalk;
    active_target_locked_ = false;

    const auto& prev_spec = cfg_.stages[static_cast<std::size_t>(stage_index_)];
    const double turn_deg = (std::abs(prev_spec.transition_hint.transit_turn_deg) > 1e-3)
        ? prev_spec.transition_hint.transit_turn_deg
        : prev_spec.post_stage_turn_deg;

    ++stage_index_;
    if (stage_index_ >= cfg_.num_stages) {
        mission_state_ = MissionState::kMissionComplete;
        active_skill_state_ = BridgeFsmState::kNext;
        return;
    }
    if (std::abs(turn_deg) > 3.0) {
        // Carbon P0: anchor transition turn strictly to PREVIOUS LOCKED EXIT AXIS, not noisy instantaneous ryaw!
        const double base_yaw = has_prev_exit_anchor_
            ? prev_exit_axis_yaw_odom_
            : quat_to_yaw(odom.quat_odom_body_wxyz);
        transition_target_yaw_ = wrap_angle(base_yaw + turn_deg * (kPi / 180.0));
        transition_settle_ticks_ = 0;
        mission_state_ = MissionState::kStageTransition;
    } else {
        activate_current_stage(sim_time_s, odom);
    }
}

void MissionManager::enter_safety_hold(
    BridgeHoldReason reason,
    MissionFailureAttribution attr,
    MissionOutput& out) noexcept {
    action_feedback_ = ActionFeedback{};
    action_request_ = ActionRequest{};
    mission_state_ = MissionState::kSafetyHold;
    active_skill_state_ = BridgeFsmState::kHold;
    hold_reason_ = reason;
    failure_attr_ = attr;
    if (stage_index_ < cfg_.num_stages) {
        stage_logs_[static_cast<std::size_t>(stage_index_)].failure_attribution = attr;
    }
    out.vx_cmd = 0.0;
    out.vy_cmd = 0.0;
    out.wz_cmd = 0.0;
}

void MissionManager::populate_output(
    double sim_time_s, const LegOdomState& odom, MissionOutput& out) const noexcept {
    out.mission_state = mission_state_;
    out.active_skill_state = active_skill_state_;
    out.hold_reason = hold_reason_;
    out.action_gate = action_gate_;
    out.failure_attribution = failure_attr_;
    out.active_stage_index = std::min(stage_index_, std::max(0, cfg_.num_stages - 1));
    out.num_stages = cfg_.num_stages;
    out.completed_stages = completed_stages_;
    out.active_obstacle_type = (stage_index_ < cfg_.num_stages)
        ? cfg_.stages[static_cast<std::size_t>(stage_index_)].obstacle_type
        : ObstacleType::kUnknown;
    out.mission_completed = (mission_state_ == MissionState::kMissionComplete);
    out.active_target_locked = active_target_locked_;
    out.active_anchor_odom = active_anchor_odom_;
    out.active_axis_yaw_odom = active_axis_yaw_odom_;
    out.trigger_ready = action_request_.trigger_ready;
    out.cliff_guard_active = cliff_guard_active_;

    const double cur_xy = std::max(0.0, odom.pose_cov_6x6[0] + odom.pose_cov_6x6[7]);
    const double cur_yaw = std::max(0.0, odom.pose_cov_6x6[35]);
    out.rel_odom_pos_std_m = has_cov_snapshot_
        ? std::max(0.0, std::sqrt(cur_xy) - std::sqrt(odom_var_xy_at_lock_))
        : std::sqrt(cur_xy);
    out.rel_odom_yaw_std_rad = has_cov_snapshot_
        ? std::max(0.0, std::sqrt(cur_yaw) - std::sqrt(odom_var_yaw_at_lock_))
        : std::sqrt(cur_yaw);

    if (stage_index_ < cfg_.num_stages && stage_logs_[static_cast<std::size_t>(stage_index_)].entered) {
        out.active_stage_elapsed_s = std::max(
            0.0, sim_time_s - stage_logs_[static_cast<std::size_t>(stage_index_)].enter_time_s);
    }
}

Status MissionManager::step(
    double sim_time_s,
    const LegOdomState& odom_state,
    double odom_age_s,
    const std::array<double, kNumJoints>& q_joints,
    const DepthFrameView* depth_frame_opt,
    const std::array<double, 4>* imu_quat_wxyz_opt,
    MissionOutput& out) noexcept {
    out = MissionOutput{};
    if (!std::isfinite(sim_time_s) || !std::isfinite(odom_age_s) || !std::isfinite(odom_state.confidence)) {
        enter_safety_hold(BridgeHoldReason::kInvalidInput, MissionFailureAttribution::kOdomDrift, out);
        populate_output(sim_time_s, odom_state, out);
        return Status::kNonFiniteValue;
    }
    const auto finite = [](const auto& a) {
        return std::all_of(a.begin(), a.end(), [](double x) { return std::isfinite(x); });
    };
    if (!std::isfinite(odom_state.sim_time_s) || !finite(odom_state.pos_odom) ||
        !finite(odom_state.quat_odom_body_wxyz) || !finite(odom_state.vel_body) ||
        !finite(odom_state.vel_odom) || !finite(odom_state.ang_vel_body) ||
        !finite(odom_state.pose_cov_6x6) || !finite(odom_state.twist_cov_6x6)) {
        enter_safety_hold(BridgeHoldReason::kInvalidInput, MissionFailureAttribution::kOdomDrift, out);
        return Status::kNonFiniteValue;
    }
    if (odom_age_s < 0.0 || odom_state.confidence < 0.0 || odom_state.confidence > 1.0 ||
        odom_state.active_stance_legs < 0 || odom_state.active_stance_legs > 4) {
        enter_safety_hold(BridgeHoldReason::kInvalidInput, MissionFailureAttribution::kOdomDrift, out);
        populate_output(sim_time_s, odom_state, out);
        return Status::kInvalidArgument;
    }
    for (double q : q_joints) {
        if (!std::isfinite(q)) {
            enter_safety_hold(BridgeHoldReason::kInvalidInput, MissionFailureAttribution::kOdomDrift, out);
            populate_output(sim_time_s, odom_state, out);
            return Status::kNonFiniteValue;
        }
    }

    // Always push 50 Hz REP-105 relative-cov odom into OdomHistoryBuffer for T_OB(t_capture) projection!
    if (odom_state.initialized) {
        bridge_track_.push_odom(make_relative_cov_odom(odom_state));
    }

    // Immediate fault / timeout e-stop; honor suppress_airborne_estop during external jump execution!
    if (!odom_state.initialized ||
        odom_state.health == LegOdomHealth::kUninitialized ||
        odom_state.health == LegOdomHealth::kFault ||
        (odom_state.health != LegOdomHealth::kAirborne && odom_state.confidence < cfg_.min_odom_confidence) ||
        odom_age_s > cfg_.odom_timeout_s) {
        const auto reason = (odom_age_s > cfg_.odom_timeout_s)
            ? BridgeHoldReason::kOdomTimeout
            : BridgeHoldReason::kOdomLowConfidence;
        enter_safety_hold(reason, MissionFailureAttribution::kOdomDrift, out);
        populate_output(sim_time_s, odom_state, out);
        return Status::kOk;
    }
    const bool jumping = executing_jump(mission_state_, stage_index_, action_request_, action_feedback_);
    const bool descending_stairs_cross =
        (mission_state_ == MissionState::kRunningStage &&
         stage_index_ < cfg_.num_stages &&
         cfg_.stages[static_cast<std::size_t>(stage_index_)].obstacle_type == ObstacleType::kStairs &&
         cfg_.stages[static_cast<std::size_t>(stage_index_)].expect_descending &&
         active_skill_state_ == BridgeFsmState::kCross);
    if (odom_state.health == LegOdomHealth::kAirborne && !jumping) {
        ++airborne_ticks_;
        if (airborne_ticks_ >= 8) {
            enter_safety_hold(BridgeHoldReason::kOdomLowConfidence, MissionFailureAttribution::kOdomDrift, out);
            populate_output(sim_time_s, odom_state, out);
            return Status::kOk;
        }
        const bool brief_stair_flight =
            descending_stairs_cross && airborne_ticks_ <= 4 &&
            quat_to_tilt(odom_state.quat_odom_body_wxyz) <= 0.55 &&
            odom_state.confidence >= 0.15;
        if (!brief_stair_flight) {
            out.vx_cmd = 0.0;
            out.vy_cmd = 0.0;
            out.wz_cmd = 0.0;
            populate_output(sim_time_s, odom_state, out);
            return Status::kOk;
        }
    } else {
        airborne_ticks_ = 0;
    }

    // When external action controller (jump/crouch/foothold) is executing with airborne exemption,
    // keep MissionManager alive & yield velocity control cleanly without inner walk-FSM e-stop.
    if (odom_state.health == LegOdomHealth::kAirborne && jumping) {
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        populate_output(sim_time_s, odom_state, out);
        return Status::kOk;
    }

    if (quat_to_tilt(odom_state.quat_odom_body_wxyz) > cfg_.max_tilt_stop_rad) {
        enter_safety_hold(BridgeHoldReason::kTiltExceeded, MissionFailureAttribution::kGaitFail, out);
        populate_output(sim_time_s, odom_state, out);
        return Status::kOk;
    }

    if (mission_state_ == MissionState::kIdle) {
        activate_current_stage(sim_time_s, odom_state);
    }

    // Handle external ActionFeedback while in CAPABILITY_HOLD (e.g., future jump/crouch/foothold controller!)
    if (mission_state_ == MissionState::kCapabilityHold) {
        if (action_feedback_.completed) {
            finish_current_stage(sim_time_s, odom_state);
            populate_output(sim_time_s, odom_state, out);
            return Status::kOk;
        }
        if (action_feedback_.failed) {
            enter_safety_hold(BridgeHoldReason::kClearanceMarginInsufficient, MissionFailureAttribution::kGaitFail, out);
            populate_output(sim_time_s, odom_state, out);
            return Status::kOk;
        }
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        populate_output(sim_time_s, odom_state, out);
        return Status::kOk;
    }

    if (mission_state_ == MissionState::kMissionComplete ||
        mission_state_ == MissionState::kSafetyHold ||
        mission_state_ == MissionState::kFailed) {
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        populate_output(sim_time_s, odom_state, out);
        return Status::kOk;
    }

    // Between-stage turn anchored to previous locked exit axis
    if (mission_state_ == MissionState::kStageTransition) {
        const double ryaw = quat_to_yaw(odom_state.quat_odom_body_wxyz);
        const double err = wrap_angle(transition_target_yaw_ - ryaw);
        if (std::abs(err) <= 0.08) {
            out.vx_cmd = 0.0;
            out.vy_cmd = 0.0;
            out.wz_cmd = 0.0;
            ++transition_settle_ticks_;
            if (transition_settle_ticks_ >= 4) {
                activate_current_stage(sim_time_s, odom_state);
            }
        } else {
            out.vx_cmd = 0.0;
            out.vy_cmd = 0.0;
            out.wz_cmd = std::clamp(
                1.6 * err, -cfg_.transition_turn_speed_rad_s, cfg_.transition_turn_speed_rad_s);
            transition_settle_ticks_ = 0;
        }
        populate_output(sim_time_s, odom_state, out);
        return Status::kOk;
    }

    const auto& spec = cfg_.stages[static_cast<std::size_t>(stage_index_)];
    auto& log = stage_logs_[static_cast<std::size_t>(stage_index_)];
    if (sim_time_s - log.enter_time_s > spec.timeout_s) {
        enter_safety_hold(BridgeHoldReason::kBlindTimeLimitExceeded, MissionFailureAttribution::kTimeout, out);
        populate_output(sim_time_s, odom_state, out);
        return Status::kOk;
    }

    // Carbon P2: Single-pass shared per-frame depth projection + support plane segmentation (25 Hz)
    bool has_depth = depth_frame_opt && imu_quat_wxyz_opt &&
        depth_frame_opt->sim_time_s > last_shared_depth_time_s_ + 1e-9 &&
        depth_frame_opt->sim_time_s >= stage_start_stamp_s_ &&
        depth_frame_opt->sim_time_s <= odom_state.sim_time_s + 1e-9 &&
        odom_state.sim_time_s - depth_frame_opt->sim_time_s <= cfg_.bridge_track.max_odom_age_s;
    bool new_shared_grid = false;
    LegOdomState odom_at_capture = odom_state;
    if (has_depth) {
        // Interpolate T_OB(t_capture) from 50 Hz OdomHistoryBuffer to absorb 40-100ms vision latency!
        LegOdomState interp{};
        if (bridge_track_.interpolate_odom(depth_frame_opt->sim_time_s, interp) == Status::kOk &&
            interp.initialized && interp.health != LegOdomHealth::kFault &&
            interp.health != LegOdomHealth::kAirborne && interp.health != LegOdomHealth::kUninitialized &&
            interp.confidence >= cfg_.min_odom_confidence) {
            odom_at_capture = interp;
            if (build_projected_ray_grid(
                    *depth_frame_opt, *imu_quat_wxyz_opt, cfg_.bridge_detector.support, shared_grid_) == Status::kOk &&
                segment_support_surfaces(shared_grid_, cfg_.bridge_detector.support, shared_seg_) == Status::kOk) {
                has_shared_grid_ = true;
                new_shared_grid = true;
                last_shared_depth_time_s_ = depth_frame_opt->sim_time_s;
            }
        } else {
            has_depth = false;
        }
    }
    if (odom_state.sim_time_s - last_shared_depth_time_s_ > cfg_.odom_timeout_s) has_shared_grid_ = false;

    // Relative-covariance odom state for REP-105 continuous odom clearance gates
    const LegOdomState rel_odom = make_relative_cov_odom(odom_state);

    // Helper: check if a candidate anchor in B_g (projected using T_OB(t_capture)) is valid
    // (not in tombstone, not behind previous exit, and no foreground hazard for >1.8m candidates)
    auto candidate_passes_guards = [&](double bg_x, double bg_y) -> bool {
        const double cy = std::cos(quat_to_yaw(odom_at_capture.quat_odom_body_wxyz));
        const double sy = std::sin(quat_to_yaw(odom_at_capture.quat_odom_body_wxyz));
        const double ox = odom_at_capture.pos_odom[0] + cy * bg_x - sy * bg_y;
        const double oy = odom_at_capture.pos_odom[1] + sy * bg_x + cy * bg_y;
        if (is_in_tombstone_or_behind_exit(ox, oy)) {
            return false;
        }
        const double dist = std::hypot(bg_x, bg_y);
        if (has_shared_grid_ && dist > 1.80 && has_foreground_corridor_hazard(shared_grid_, dist, bg_y)) {
            return false;
        }
        return true;
    };

    // Cliff-safe check when searching on elevated platforms (e.g. max_safe_advance_m <= 0.30 m)
    if (active_skill_state_ == BridgeFsmState::kSearch && !active_target_locked_ &&
        spec.transition_hint.max_safe_advance_m <= 0.35) {
        cliff_guard_active_ = !has_shared_grid_ || !is_cliff_safe_ahead(shared_grid_);
    } else {
        cliff_guard_active_ = false;
    }

    if (spec.obstacle_type == ObstacleType::kNarrowBridge) {
        BridgeTrackState tr_state{};
        const BridgeTrackState* tr_ptr = nullptr;
        BridgeDeckAheadObs deck_obs{};
        const BridgeDeckAheadObs* obs_ptr = nullptr;
        bool vis_valid = false;

        const auto cur_bridge_state = bridge_fsm_.state();
        bool bridge_has_depth = has_depth;
        if (has_depth) {
            const double vr = compute_depth_valid_ratio(*depth_frame_opt);
            vis_valid = (vr >= 0.08);
            // Strictly require healthy odometry at both capture and current step before feeding
            // bridge entrance/exit geometry updates. In locked states (kLock/kAlign/kCross/kVerify),
            // treat degraded frames as "no usable geometry observation this tick" (bridge_has_depth=false)
            // so BridgeSkillFSM NEVER mistakes withheld degraded geometry for visual occlusion and
            // NEVER prematurely freezes entrance_frozen_ or exit_frozen_! Only unlocked kSearch/kReacquire
            // keeps vis_valid for camera liveness without modifying any locked geometry.
            const bool odom_pose_healthy =
                (odom_state.health == LegOdomHealth::kHealthy) &&
                (odom_at_capture.health == LegOdomHealth::kHealthy);
            if (!odom_pose_healthy) {
                if (cur_bridge_state != BridgeFsmState::kSearch &&
                    cur_bridge_state != BridgeFsmState::kReacquire) {
                    bridge_has_depth = false;
                    vis_valid = false;
                }
            } else if (cur_bridge_state == BridgeFsmState::kSearch ||
                       cur_bridge_state == BridgeFsmState::kLock ||
                       cur_bridge_state == BridgeFsmState::kAlign ||
                       cur_bridge_state == BridgeFsmState::kReacquire) {
                BridgeDetectionResult det{};
                if (bridge_det_.detect(*depth_frame_opt, *imu_quat_wxyz_opt, det) == Status::kOk) {
                    if (det.verdict == EvidenceStatus::kPass &&
                        !candidate_passes_guards(det.entrance_bg[0], det.entrance_bg[1])) {
                        det.verdict = EvidenceStatus::kReject;
                    }
                    // Carbon P0: time-aligned update_from_buffer using T_OB(t_capture)!
                    if (bridge_track_.update_from_buffer(det, tr_state) == Status::kOk) {
                        tr_ptr = &tr_state;
                    }
                }
            } else if (cur_bridge_state == BridgeFsmState::kCross) {
                const double exp_yaw_bg = wrap_angle(
                    active_axis_yaw_odom_ - quat_to_yaw(odom_at_capture.quat_odom_body_wxyz));
                const double dx = odom_at_capture.pos_odom[0] - active_anchor_odom_[0];
                const double dy = odom_at_capture.pos_odom[1] - active_anchor_odom_[1];
                const double y_h = -std::sin(active_axis_yaw_odom_) * dx + std::cos(active_axis_yaw_odom_) * dy;
                if (observe_bridge_deck_ahead(
                        *depth_frame_opt, *imu_quat_wxyz_opt,
                        spec.nominal_width_m, cfg_.bridge_detector.nominal_height_m,
                        exp_yaw_bg, -y_h, deck_obs) == Status::kOk) {
                    // BridgeSkillFSM consumes observations in the *current* gravity
                    // frame. Carry both the signed centreline and the exit across
                    // the capture delay before applying any lateral/length update.
                    if (deck_obs.deck_visible && odom_at_capture.sim_time_s != odom_state.sim_time_s) {
                        const double a = quat_to_yaw(odom_at_capture.quat_odom_body_wxyz);
                        const double b = quat_to_yaw(odom_state.quat_odom_body_wxyz);
                        const double axis = a + deck_obs.deck_yaw_bg_rad;
                        const double dx = odom_at_capture.pos_odom[0] - odom_state.pos_odom[0];
                        const double dy = odom_at_capture.pos_odom[1] - odom_state.pos_odom[1];
                        deck_obs.lateral_center_bg_m += -std::sin(axis) * dx + std::cos(axis) * dy;
                        deck_obs.deck_yaw_bg_rad = wrap_angle(axis - b);
                        if (deck_obs.exit_edge_visible) {
                            const auto e = deck_obs.exit_pos_bg;
                            deck_obs.exit_pos_bg = {
                                std::cos(b)*dx + std::sin(b)*dy + std::cos(a-b)*e[0] - std::sin(a-b)*e[1],
                               -std::sin(b)*dx + std::cos(b)*dy + std::sin(a-b)*e[0] + std::cos(a-b)*e[1],
                                odom_at_capture.pos_odom[2] - odom_state.pos_odom[2] + e[2]};
                        }
                    }
                    obs_ptr = &deck_obs;
                    vis_valid = deck_obs.valid_frame;
                }
            }
        }

        BridgeFsmOutput bout{};
        bridge_fsm_.step(
            sim_time_s, rel_odom, odom_age_s, q_joints,
            tr_ptr, bridge_has_depth, vis_valid, obs_ptr, bout);
        bridge_evidence_ = bout;
        active_skill_state_ = bout.state;
        hold_reason_ = bout.hold_reason;
        out.vx_cmd = (cliff_guard_active_ && bout.state == BridgeFsmState::kSearch) ? 0.0 : bout.vx_cmd;
        out.vy_cmd = bout.vy_cmd;
        out.wz_cmd = bout.wz_cmd;
        if (bout.state != BridgeFsmState::kSearch && bout.state != BridgeFsmState::kHold) {
            active_target_locked_ = true;
            active_anchor_odom_ = bout.p2_odom;
            active_axis_yaw_odom_ = bout.bridge_axis_yaw_odom;
            active_stage_width_m_ = bout.bridge_width_m;
            active_stage_length_m_ = bout.bridge_length_m;
            if (!log.locked) {
                snapshot_odom_cov_at_lock(odom_state);
                log.locked = true;
                log.first_lock_time_s = sim_time_s;
                log.first_lock_dist_m = std::hypot(
                    bout.p2_odom[0] - odom_state.pos_odom[0],
                    bout.p2_odom[1] - odom_state.pos_odom[1]);
            }
        }
        if (bout.tracker_out.saturated) ++tracker_sat_ticks_;
        if (bout.state == BridgeFsmState::kNext) {
            finish_current_stage(sim_time_s, odom_state);
        } else if (bout.state == BridgeFsmState::kHold) {
            enter_safety_hold(bout.hold_reason, map_hold_reason_to_attr(bout.hold_reason), out);
        }
    } else if (spec.obstacle_type == ObstacleType::kPoleSlalom) {
        PoleSlalomDetectionResult pdet{};
        const PoleSlalomDetectionResult* pdet_ptr = nullptr;
        if (new_shared_grid) {
            if (pole_det_.detect_from_grid(last_shared_depth_time_s_, shared_grid_, shared_seg_, pdet) == Status::kOk) {
                if (pdet.verdict == EvidenceStatus::kPass && pdet.num_poles > 0) {
                    // Project poles using T_OB(t_capture) and filter tombstones
                    const double yaw_cap = quat_to_yaw(odom_at_capture.quat_odom_body_wxyz);
                    const double yaw_now = quat_to_yaw(odom_state.quat_odom_body_wxyz);
                    const double dyaw = wrap_angle(yaw_cap - yaw_now);
                    const double cd = std::cos(dyaw), sd = std::sin(dyaw);
                    const double dx_o = odom_at_capture.pos_odom[0] - odom_state.pos_odom[0];
                    const double dy_o = odom_at_capture.pos_odom[1] - odom_state.pos_odom[1];
                    const double cn = std::cos(yaw_now), sn = std::sin(yaw_now);
                    const double d_bg_x = cn * dx_o + sn * dy_o;
                    const double d_bg_y = -sn * dx_o + cn * dy_o;
                    int32_t w_idx = 0;
                    for (int32_t i = 0; i < pdet.num_poles; ++i) {
                        const auto& dp = pdet.poles[static_cast<std::size_t>(i)];
                        if (!candidate_passes_guards(dp.center_bg[0], dp.center_bg[1])) continue;
                        // Compensate capture-time motion into current body frame so PoleSlalomSkillFSM maps cleanly to odom
                        DetectedPole adj = dp;
                        adj.center_bg[0] = d_bg_x + cd * dp.center_bg[0] - sd * dp.center_bg[1];
                        adj.center_bg[1] = d_bg_y + sd * dp.center_bg[0] + cd * dp.center_bg[1];
                        pdet.poles[static_cast<std::size_t>(w_idx++)] = adj;
                    }
                    pdet.num_poles = w_idx;
                    if (w_idx == 0) pdet.verdict = EvidenceStatus::kReject;
                }
                pdet_ptr = &pdet;
            }
        }
        PoleSlalomFsmOutput pout{};
        pole_fsm_.step(sim_time_s, rel_odom, odom_age_s, q_joints, pdet_ptr, pout);
        last_pole_fsm_out_ = pout;
        active_skill_state_ = pout.state;
        hold_reason_ = pout.hold_reason;
        out.vx_cmd = pout.vx_cmd;
        out.vy_cmd = pout.vy_cmd;
        out.wz_cmd = pout.wz_cmd;
        if (pout.state != BridgeFsmState::kSearch) {
            active_target_locked_ = true;
            active_anchor_odom_ = {pout.circle_a_odom[0], pout.circle_a_odom[1], odom_state.pos_odom[2]};
            active_axis_yaw_odom_ = std::atan2(
                pout.circle_b_odom[1] - pout.estimated_poles_odom[3][1],
                pout.circle_b_odom[0] - pout.estimated_poles_odom[3][0]);
            if (!log.locked) {
                snapshot_odom_cov_at_lock(odom_state);
                log.locked = true;
                log.first_lock_time_s = sim_time_s;
                log.first_lock_dist_m = std::hypot(
                    pout.estimated_poles_odom[0][0] - odom_state.pos_odom[0],
                    pout.estimated_poles_odom[0][1] - odom_state.pos_odom[1]);
            }
        }
        if (pout.state == BridgeFsmState::kNext) {
            finish_current_stage(sim_time_s, odom_state);
        } else if (pout.state == BridgeFsmState::kHold) {
            enter_safety_hold(pout.hold_reason, map_hold_reason_to_attr(pout.hold_reason), out);
        }
    } else if (spec.obstacle_type == ObstacleType::kRamp || spec.obstacle_type == ObstacleType::kStairs) {
        RampStairsDetectionResult rdet{};
        const RampStairsDetectionResult* rdet_ptr = nullptr;
        if (new_shared_grid && (ramp_stairs_fsm_.state() == BridgeFsmState::kSearch ||
                                ramp_stairs_fsm_.state() == BridgeFsmState::kAlign)) {
            if (ramp_stairs_det_.detect_from_grid(
                    last_shared_depth_time_s_, shared_grid_, shared_seg_, rdet) == Status::kOk) {
                if (rdet.verdict == EvidenceStatus::kPass) {
                    if (!candidate_passes_guards(rdet.entrance_bg[0], rdet.entrance_bg[1])) {
                        rdet.verdict = EvidenceStatus::kReject;
                    } else {
                        // Compensate T_OB(t_capture) -> T_OB(t_now)
                        const double yaw_cap = quat_to_yaw(odom_at_capture.quat_odom_body_wxyz);
                        const double yaw_now = quat_to_yaw(odom_state.quat_odom_body_wxyz);
                        const double dyaw = wrap_angle(yaw_cap - yaw_now);
                        const double cd = std::cos(dyaw), sd = std::sin(dyaw);
                        const double dx_o = odom_at_capture.pos_odom[0] - odom_state.pos_odom[0];
                        const double dy_o = odom_at_capture.pos_odom[1] - odom_state.pos_odom[1];
                        const double cn = std::cos(yaw_now), sn = std::sin(yaw_now);
                        const double ex = rdet.entrance_bg[0], ey = rdet.entrance_bg[1];
                        rdet.entrance_bg[0] = (cn * dx_o + sn * dy_o) + cd * ex - sd * ey;
                        rdet.entrance_bg[1] = (-sn * dx_o + cn * dy_o) + sd * ex + cd * ey;
                        rdet.axis_yaw_bg = wrap_angle(rdet.axis_yaw_bg + dyaw);
                    }
                }
                rdet_ptr = &rdet;
            }
        }
        RampStairsFsmOutput rout{};
        ramp_stairs_fsm_.step(sim_time_s, rel_odom, odom_age_s, q_joints, rdet_ptr, rout);
        active_skill_state_ = rout.state;
        hold_reason_ = rout.hold_reason;
        out.vx_cmd = (cliff_guard_active_ && rout.state == BridgeFsmState::kSearch) ? 0.0 : rout.vx_cmd;
        out.vy_cmd = rout.vy_cmd;
        out.wz_cmd = rout.wz_cmd;
        if (rout.state != BridgeFsmState::kSearch) {
            active_target_locked_ = true;
            active_anchor_odom_ = rout.entrance_odom;
            active_axis_yaw_odom_ = rout.axis_yaw_odom;
            if (!log.locked) {
                snapshot_odom_cov_at_lock(odom_state);
                log.locked = true;
                log.first_lock_time_s = sim_time_s;
                log.first_lock_dist_m = std::hypot(
                    rout.entrance_odom[0] - odom_state.pos_odom[0],
                    rout.entrance_odom[1] - odom_state.pos_odom[1]);
            }
        }
        if (rout.state == BridgeFsmState::kNext) {
            finish_current_stage(sim_time_s, odom_state);
        } else if (rout.state == BridgeFsmState::kHold) {
            enter_safety_hold(rout.hold_reason, map_hold_reason_to_attr(rout.hold_reason), out);
        }
    } else if (spec.obstacle_type == ObstacleType::kRoughPit) {
        // Carbon P1: keep RoughPitDetector running in BOTH SEARCH and CROSS for centerline/wall correction!
        RoughPitDetectionResult pdet{};
        const RoughPitDetectionResult* pdet_ptr = nullptr;
        if (new_shared_grid && (rough_pit_fsm_.state() == BridgeFsmState::kSearch ||
                                rough_pit_fsm_.state() == BridgeFsmState::kCross)) {
            if (rough_pit_det_.detect_from_grid(
                    last_shared_depth_time_s_, shared_grid_, shared_seg_, pdet) == Status::kOk) {
                if (pdet.verdict == EvidenceStatus::kPass &&
                    rough_pit_fsm_.state() == BridgeFsmState::kSearch &&
                    !candidate_passes_guards(pdet.entrance_bg[0], pdet.entrance_bg[1])) {
                    pdet.verdict = EvidenceStatus::kReject;
                } else if (pdet.verdict == EvidenceStatus::kPass ||
                           (rough_pit_fsm_.state() == BridgeFsmState::kCross &&
                            (pdet.paired_wall_ends || pdet.corridor_valid || pdet.far_dropoff_valid))) {
                    const double yaw_cap = quat_to_yaw(odom_at_capture.quat_odom_body_wxyz);
                    const double yaw_now = quat_to_yaw(odom_state.quat_odom_body_wxyz);
                    const double dyaw = wrap_angle(yaw_cap - yaw_now);
                    const double cd = std::cos(dyaw), sd = std::sin(dyaw);
                    const double dx_o = odom_at_capture.pos_odom[0] - odom_state.pos_odom[0];
                    const double dy_o = odom_at_capture.pos_odom[1] - odom_state.pos_odom[1];
                    const double cn = std::cos(yaw_now), sn = std::sin(yaw_now);
                    const double ex = pdet.entrance_bg[0], ey = pdet.entrance_bg[1];
                    pdet.entrance_bg[0] = (cn * dx_o + sn * dy_o) + cd * ex - sd * ey;
                    pdet.entrance_bg[1] = (-sn * dx_o + cn * dy_o) + sd * ex + cd * ey;
                    if (pdet.paired_wall_ends) {
                        const auto e = pdet.far_edge_bg;
                        pdet.far_edge_bg = {
                            (cn * dx_o + sn * dy_o) + cd * e[0] - sd * e[1],
                            (-sn * dx_o + cn * dy_o) + sd * e[0] + cd * e[1],
                        };
                    }
                    if (pdet.far_dropoff_valid) {
                        const auto f = pdet.far_dropoff_bg;
                        pdet.far_dropoff_bg = {
                            (cn * dx_o + sn * dy_o) + cd * f[0] - sd * f[1],
                            (-sn * dx_o + cn * dy_o) + sd * f[0] + cd * f[1],
                        };
                    }
                    if (pdet.corridor_valid) {
                        const auto cp = pdet.corridor_point_bg;
                        pdet.corridor_point_bg = {
                            (cn * dx_o + sn * dy_o) + cd * cp[0] - sd * cp[1],
                            (-sn * dx_o + cn * dy_o) + sd * cp[0] + cd * cp[1],
                        };
                        pdet.corridor_yaw_bg = wrap_angle(pdet.corridor_yaw_bg + dyaw);
                    }
                    const double cx = pdet.rough_center_bg[0], cy_p = pdet.rough_center_bg[1];
                    pdet.rough_center_bg[0] = (cn * dx_o + sn * dy_o) + cd * cx - sd * cy_p;
                    pdet.rough_center_bg[1] = (-sn * dx_o + cn * dy_o) + sd * cx + cd * cy_p;
                    pdet.axis_yaw_bg = wrap_angle(pdet.axis_yaw_bg + dyaw);
                }
                pdet_ptr = &pdet;
            }
        }
        RoughPitFsmOutput rout{};
        rough_pit_fsm_.step(sim_time_s, rel_odom, odom_age_s, q_joints, pdet_ptr, rout);
        active_skill_state_ = rout.state;
        hold_reason_ = rout.hold_reason;
        out.vx_cmd = rout.vx_cmd;
        out.vy_cmd = rout.vy_cmd;
        out.wz_cmd = rout.wz_cmd;
        if (rout.state != BridgeFsmState::kSearch) {
            active_target_locked_ = true;
            active_anchor_odom_ = rout.entrance_odom;
            active_axis_yaw_odom_ = rout.exit_yaw_odom;
            if (!log.locked) {
                snapshot_odom_cov_at_lock(odom_state);
                log.locked = true;
                log.first_lock_time_s = sim_time_s;
                log.first_lock_dist_m = std::hypot(
                    rout.entrance_odom[0] - odom_state.pos_odom[0],
                    rout.entrance_odom[1] - odom_state.pos_odom[1]);
            }
        }
        if (rout.state == BridgeFsmState::kNext) {
            finish_current_stage(sim_time_s, odom_state);
        } else if (rout.state == BridgeFsmState::kHold) {
            enter_safety_hold(rout.hold_reason, map_hold_reason_to_attr(rout.hold_reason), out);
        }
    } else if (is_capability_gated_obstacle(spec.obstacle_type)) {
        // Carbon P1: spatially consistent 3-of-5 lock -> PRE_STAGE_ALIGN to standoff -> ActionRequest + CAPABILITY_HOLD!
        if (mission_state_ == MissionState::kPreStageAlign) {
            const double ca = std::cos(action_request_.axis_yaw_odom);
            const double sa = std::sin(action_request_.axis_yaw_odom);
            const double tx = action_request_.trigger_odom[0] - action_request_.standoff_m * ca;
            const double ty = action_request_.trigger_odom[1] - action_request_.standoff_m * sa;
            const double dx = odom_state.pos_odom[0] - tx;
            const double dy = odom_state.pos_odom[1] - ty;
            const double x_err = ca * dx + sa * dy;
            const double y_err = -sa * dx + ca * dy;
            const double yaw_err = wrap_angle(quat_to_yaw(odom_state.quat_odom_body_wxyz) - action_request_.axis_yaw_odom);
            const double spd = std::hypot(odom_state.vel_body[0], odom_state.vel_body[1]);

            const bool pose_aligned =
                (std::abs(x_err) <= 0.06 && std::abs(y_err) <= 0.025 && std::abs(yaw_err) <= 2.5 * (kPi / 180.0));

            if (!pose_aligned) ext_align_settle_ticks_ = 0;
            if (pose_aligned || !has_ext_align_path_) {
                out.vx_cmd = 0.0;
                out.vy_cmd = 0.0;
                out.wz_cmd = (std::abs(yaw_err) > 0.03) ? std::clamp(-1.4 * yaw_err, -0.45, 0.45) : 0.0;
                if (pose_aligned && spd <= 0.06) {
                    // Repeated timer callbacks on the same odometry are not settling evidence.
                    if (odom_state.sim_time_s > last_settle_stamp_s_) {
                        ++ext_align_settle_ticks_;
                        last_settle_stamp_s_ = odom_state.sim_time_s;
                    }
                } else {
                    ext_align_settle_ticks_ = 0;
                }
                if (ext_align_settle_ticks_ >= 3) {
                    action_request_.trigger_ready = true;
                    mission_state_ = MissionState::kCapabilityHold;
                    active_skill_state_ = BridgeFsmState::kHold;
                    hold_reason_ = BridgeHoldReason::kClearanceMarginInsufficient;
                    failure_attr_ = MissionFailureAttribution::kCapabilityGate;
                    log.failure_attribution = MissionFailureAttribution::kCapabilityGate;
                    out.vx_cmd = 0.0; out.vy_cmd = 0.0; out.wz_cmd = 0.0;
                }
            } else {
                TrackerOutput tout{};
                ext_align_tracker_.track(rel_odom, 0.02, tout, odom_age_s);
                out.vx_cmd = tout.vx_cmd;
                out.vy_cmd = tout.vy_cmd;
                out.wz_cmd = tout.wz_cmd;
                if (tout.reached) {
                    has_ext_align_path_ = false;
                }
            }
            populate_output(sim_time_s, odom_state, out);
            return Status::kOk;
        }

        // Searching & locking extended obstacle with 3-of-5 spatial consistency window
        if (new_shared_grid) {
            // Count every new frame in the five-frame window, including rejections.
            ext_vote_window_.emplace_back();
            while (ext_vote_window_.size() > 5) ext_vote_window_.pop_front();
            ExtObstacleDetectionResult edet{};
            if (ext_det_.detect_from_grid(
                    spec.obstacle_type, last_shared_depth_time_s_, shared_grid_, shared_seg_, edet) == Status::kOk &&
                edet.verdict == EvidenceStatus::kPass &&
                candidate_passes_guards(edet.trigger_bg[0], edet.trigger_bg[1])) {
                const double yaw_cap = quat_to_yaw(odom_at_capture.quat_odom_body_wxyz);
                const double cy = std::cos(yaw_cap);
                const double sy = std::sin(yaw_cap);
                const double tx_o = odom_at_capture.pos_odom[0] + cy * edet.trigger_bg[0] - sy * edet.trigger_bg[1];
                const double ty_o = odom_at_capture.pos_odom[1] + sy * edet.trigger_bg[0] + cy * edet.trigger_bg[1];
                const double tz_o = odom_at_capture.pos_odom[2] + edet.trigger_bg[2];
                const double tyaw_o = wrap_angle(yaw_cap + edet.axis_yaw_bg);

                ext_vote_window_.back() = ExtLockVote{true, tx_o, ty_o, tz_o, tyaw_o};

                // Count spatially consistent votes in the 5-frame window (pos <= 0.12m, yaw <= 10 deg)
                int32_t consistent = 0;
                double sx = 0.0, sy_s = 0.0, sz = 0.0;
                for (const auto& v : ext_vote_window_) {
                    if (!v.valid) continue;
                    const double dp = std::hypot(v.x - tx_o, v.y - ty_o);
                    const double dy = std::abs(wrap_angle(v.yaw - tyaw_o)) * (180.0 / kPi);
                    if (dp <= 0.12 && dy <= 10.0) {
                        ++consistent;
                        sx += v.x; sy_s += v.y; sz += v.z;
                    }
                }
                if (consistent >= 3) {
                    const double inv_c = 1.0 / static_cast<double>(consistent);
                    active_target_locked_ = true;
                    active_anchor_odom_ = {sx * inv_c, sy_s * inv_c, sz * inv_c};
                    active_axis_yaw_odom_ = tyaw_o;
                    action_gate_ = edet.action_gate;
                    snapshot_odom_cov_at_lock(odom_state);

                    if (!log.locked) {
                        log.locked = true;
                        log.first_lock_time_s = sim_time_s;
                        log.first_lock_dist_m = std::hypot(edet.trigger_bg[0], edet.trigger_bg[1]);
                    }
                    log.action_gate = edet.action_gate;

                    // Populate complete ActionRequest in odom frame
                    action_request_ = ActionRequest{};
                    action_request_.valid = true;
                    action_request_.trigger_ready = false;
                    action_request_.stage_index = stage_index_;
                    action_request_.obstacle_type = spec.obstacle_type;
                    action_request_.action_gate = edet.action_gate;
                    action_request_.trigger_odom = active_anchor_odom_;
                    action_request_.axis_yaw_odom = active_axis_yaw_odom_;
                    action_request_.standoff_m = standoff_for_ext_obstacle(spec.obstacle_type);
                    action_request_.width_m = edet.width_m;
                    action_request_.height_m = edet.height_m;
                    action_request_.gap_or_pitch_m = edet.gap_or_pitch_m;
                    action_request_.exit_odom = {
                        active_anchor_odom_[0] + spec.nominal_length_m * std::cos(active_axis_yaw_odom_),
                        active_anchor_odom_[1] + spec.nominal_length_m * std::sin(active_axis_yaw_odom_),
                        active_anchor_odom_[2],
                    };
                    action_request_.num_footholds = edet.num_sub_targets;
                    for (int32_t fi = 0; fi < edet.num_sub_targets && fi < static_cast<int32_t>(kMaxExtSubTargets); ++fi) {
                        const auto& sub = edet.sub_targets[static_cast<std::size_t>(fi)];
                        action_request_.foothold_targets_odom[static_cast<std::size_t>(fi)] = {
                            odom_at_capture.pos_odom[0] + cy * sub.center_bg[0] - sy * sub.center_bg[1],
                            odom_at_capture.pos_odom[1] + sy * sub.center_bg[0] + cy * sub.center_bg[1],
                            odom_at_capture.pos_odom[2] + sub.center_bg[2],
                        };
                    }

                    // Enter PRE_STAGE_ALIGN to dock cleanly to standoff before trigger_ready!
                    mission_state_ = MissionState::kPreStageAlign;
                    active_skill_state_ = BridgeFsmState::kAlign;
                    ext_align_settle_ticks_ = 0;
                    if (!build_ext_pre_stage_align_path(odom_state)) {
                        enter_safety_hold(BridgeHoldReason::kInvalidInput, MissionFailureAttribution::kTrackerSat, out);
                    }
                    populate_output(sim_time_s, odom_state, out);
                    return Status::kOk;
                }
            }
        }

        // Three-phase cliff-safe search when not yet locked:
        // Phase 0..2: in-place yaw scan 0 -> +half -> -half -> 0; Phase 3: cliff-safe forward advance <= max_safe_advance_m
        const double scan_half = spec.transition_hint.search_yaw_half_deg * (kPi / 180.0);
        const double ryaw = quat_to_yaw(odom_state.quat_odom_body_wxyz);
        const double moved = std::hypot(
            odom_state.pos_odom[0] - search_origin_x_, odom_state.pos_odom[1] - search_origin_y_);
        if (search_scan_phase_ < 3 && scan_half > 0.05 && sim_time_s - log.enter_time_s > 0.40) {
            mission_state_ = MissionState::kTransitionSearch;
            double tgt = search_base_yaw_;
            if (search_scan_phase_ == 0) tgt = wrap_angle(search_base_yaw_ + scan_half);
            else if (search_scan_phase_ == 1) tgt = wrap_angle(search_base_yaw_ - scan_half);
            else tgt = search_base_yaw_;
            const double err = wrap_angle(tgt - ryaw);
            if (std::abs(err) <= 0.06) {
                ++search_scan_phase_;
                out.vx_cmd = 0.0; out.vy_cmd = 0.0; out.wz_cmd = 0.0;
            } else {
                out.vx_cmd = 0.0; out.vy_cmd = 0.0;
                out.wz_cmd = std::clamp(1.2 * err, -0.45, 0.45);
            }
        } else {
            if (moved >= spec.transition_hint.max_safe_advance_m) {
                enter_safety_hold(BridgeHoldReason::kUnexpectedEarlyVisionLoss, MissionFailureAttribution::kVisionFail, out);
            } else if (!has_shared_grid_ || !is_cliff_safe_ahead(shared_grid_)) {
                cliff_guard_active_ = true;
                out.vx_cmd = 0.0; out.vy_cmd = 0.0; out.wz_cmd = 0.0;
            } else {
                out.vx_cmd = 0.22; out.vy_cmd = 0.0; out.wz_cmd = 0.0;
            }
        }
    }

    populate_output(sim_time_s, odom_state, out);
    return Status::kOk;
}

}  // namespace quad_nav_core
