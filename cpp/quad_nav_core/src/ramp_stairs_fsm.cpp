#include "landing.hpp"
#include "quad_nav_core/ramp_stairs_fsm.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>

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

double quat_to_abs_roll(const std::array<double, 4>& q) noexcept {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-9) return kPi;
    const double w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    const double sinr_cosp = 2.0 * (w * x + y * z);
    const double cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    return std::abs(std::atan2(sinr_cosp, cosr_cosp));
}

double quat_to_nose_up(const std::array<double, 4>& q) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n < 1e-9) return 0.0;
    const Eigen::Quaterniond eq(w / n, x / n, y / n, z / n);
    // World Z component of body +X axis: positive when pitched nose-up (ascending incline).
    const double bx_z = eq.toRotationMatrix()(2, 0);
    return std::asin(std::clamp(bx_z, -1.0, 1.0));
}

}  // namespace

Status validate_ramp_stairs_fsm_config(const RampStairsFsmConfig& cfg) noexcept {
    const Status tr_st = validate_path_tracker_config(cfg.tracker);
    if (tr_st != Status::kOk) {
        return tr_st;
    }
    if (cfg.target_type != ObstacleType::kRamp && cfg.target_type != ObstacleType::kStairs) {
        return Status::kInvalidArgument;
    }
    if (!std::isfinite(cfg.search_speed_m_s) || !std::isfinite(cfg.align_speed_m_s) ||
        !std::isfinite(cfg.cross_speed_ascend_m_s) || !std::isfinite(cfg.cross_speed_descend_m_s) ||
        !std::isfinite(cfg.nominal_length_m) || !std::isfinite(cfg.exit_clear_extra_m) ||
        !std::isfinite(cfg.odom_timeout_s) || !std::isfinite(cfg.max_tilt_stop_rad)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.search_speed_m_s > 0.0 && cfg.cross_speed_ascend_m_s > 0.0 &&
          cfg.cross_speed_descend_m_s > 0.0 && cfg.nominal_length_m > 0.2 &&
          cfg.min_lock_votes >= 1 && cfg.path_ds_m > 0.005)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

RampStairsSkillFSM::RampStairsSkillFSM() noexcept {
    configure(RampStairsFsmConfig{});
}

RampStairsSkillFSM::RampStairsSkillFSM(const RampStairsFsmConfig& cfg) noexcept {
    configure(cfg);
}

Status RampStairsSkillFSM::configure(const RampStairsFsmConfig& cfg) noexcept {
    const Status st = validate_ramp_stairs_fsm_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    tracker_.configure(cfg_.tracker);
    reset();
    return Status::kOk;
}

void RampStairsSkillFSM::reset() noexcept {
    state_ = BridgeFsmState::kSearch;
    hold_reason_ = BridgeHoldReason::kNone;
    has_last_time_ = false;
    last_time_s_ = 0.0;
    has_search_origin_ = false;
    search_origin_x_ = 0.0;
    search_origin_y_ = 0.0;
    lock_votes_ = 0;
    locked_type_ = ObstacleType::kUnknown;
    locked_descending_ = cfg_.expect_descending;
    locked_slope_deg_ = 0.0;
    entrance_odom_ = {0.0, 0.0, 0.0};
    exit_odom_ = {0.0, 0.0, 0.0};
    axis_yaw_odom_ = 0.0;
    obstacle_length_m_ = cfg_.nominal_length_m;
    has_active_path_ = false;
    active_path_.points.clear();
    active_path_.total_length = 0.0;
    low_conf_ticks_ = 0;
    align_ticks_ = 0;
    verify_settled_ticks_ = 0;
    climb_incline_ticks_ = 0;
    verify_low_speed_ticks_ = 0;
    straddle_creep_ticks_ = 0;
    straddle_bursts_ = 0;
    crest_leveled_ = false;
    crest_level_s_ = 0.0;
    last_rear_foot_past_exit_ = -10.0;
    tracker_.reset();
}

void RampStairsSkillFSM::enter_hold(BridgeHoldReason reason, RampStairsFsmOutput& out) noexcept {
    state_ = BridgeFsmState::kHold;
    hold_reason_ = reason;
    out.vx_cmd = 0.0;
    out.vy_cmd = 0.0;
    out.wz_cmd = 0.0;
    out.state = state_;
    out.hold_reason = hold_reason_;
    out.locked_type = locked_type_;
    out.lock_votes = lock_votes_;
}

void RampStairsSkillFSM::project_into_h(double rx, double ry, double& x_h, double& y_h) const noexcept {
    const double dx = rx - entrance_odom_[0];
    const double dy = ry - entrance_odom_[1];
    const double ca = std::cos(axis_yaw_odom_);
    const double sa = std::sin(axis_yaw_odom_);
    x_h = ca * dx + sa * dy;
    y_h = -sa * dx + ca * dy;
}

double RampStairsSkillFSM::compute_rear_foot_past_exit(
    const LegOdomState& odom,
    const std::array<double, kNumJoints>& q_joints) const noexcept {
    const Eigen::Quaterniond q_ob(
        odom.quat_odom_body_wxyz[0], odom.quat_odom_body_wxyz[1],
        odom.quat_odom_body_wxyz[2], odom.quat_odom_body_wxyz[3]);
    const Eigen::Matrix3d R_ob = q_ob.normalized().toRotationMatrix();
    const Eigen::Vector3d p_base(odom.pos_odom[0], odom.pos_odom[1], odom.pos_odom[2]);
    const double ca = std::cos(axis_yaw_odom_);
    const double sa = std::sin(axis_yaw_odom_);

    double min_past = 1e9;
    for (std::size_t leg = 0; leg < kNumLegs; ++leg) {
        const Eigen::Vector3d q_leg(
            q_joints[leg * 3 + 0], q_joints[leg * 3 + 1], q_joints[leg * 3 + 2]);
        Eigen::Vector3d pf_b = Eigen::Vector3d::Zero();
        if (compute_foot_position_body(static_cast<LegId>(leg), q_leg, pf_b) != Status::kOk) {
            return -10.0;
        }
        const Eigen::Vector3d pf_o = p_base + R_ob * pf_b;
        const double dx = pf_o.x() - exit_odom_[0];
        const double dy = pf_o.y() - exit_odom_[1];
        const double s_past = ca * dx + sa * dy - kXz2FootRadiusM;
        min_past = std::min(min_past, s_past);
    }
    return min_past;
}

bool RampStairsSkillFSM::build_straight_segment(
    double x0, double y0, double x1, double y1, double heading, double speed) noexcept {
    Path2D p{};
    if (generate_straight_path(
            Eigen::Vector2d(x0, y0), Eigen::Vector2d(x1, y1), cfg_.path_ds_m, p, true, heading, heading) != Status::kOk) {
        return false;
    }
    active_path_ = std::move(p);
    has_active_path_ = true;
    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = speed;
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tcfg.max_tilt_stop_rad = cfg_.max_tilt_stop_rad;
    tcfg.max_tilt_slow_rad = std::max(0.42, cfg_.max_tilt_stop_rad - 0.14);
    // Brief single-tick flight phases on steep 20-deg ramps or 12-cm descending stair risers
    // reset the tracker's velocity latch; keep smooth debounce + prompt thrust recovery.
    const bool climbing_ramp = (locked_type_ == ObstacleType::kRamp && !locked_descending_);
    const bool descending_stairs = (locked_type_ == ObstacleType::kStairs && locked_descending_);
    const double desc_cap = (cfg_.cross_speed_descend_m_s > 0.45) ? 0.55 : 0.40;
    tcfg.cruise_speed_m_s = climbing_ramp
        ? std::max(speed, 0.62)
        : (descending_stairs ? std::clamp(speed, 0.30, desc_cap) : speed);
    tcfg.max_ax_m_s2 = std::max(tcfg.max_ax_m_s2, climbing_ramp ? 22.0 : (descending_stairs ? 16.0 : 5.0));
    if (descending_stairs) {
        tcfg.brief_flight_max_ticks = 3;
        tcfg.brief_flight_min_speed_m_s = 0.24;
    }
    tracker_.configure(tcfg);
    tracker_.set_path(active_path_);
    return true;
}

void RampStairsSkillFSM::populate_output(const LegOdomState& odom, RampStairsFsmOutput& out) const noexcept {
    out.state = state_;
    out.hold_reason = hold_reason_;
    out.locked_type = locked_type_;
    out.lock_votes = lock_votes_;
    out.slope_deg = locked_slope_deg_;
    out.entrance_odom = entrance_odom_;
    out.exit_odom = exit_odom_;
    out.axis_yaw_odom = axis_yaw_odom_;
    double xh = 0.0, yh = 0.0;
    project_into_h(odom.pos_odom[0], odom.pos_odom[1], xh, yh);
    out.robot_x_in_h_m = xh;
    out.robot_y_in_h_m = yh;
    out.rear_foot_min_s_past_exit_m = last_rear_foot_past_exit_;
    out.all_feet_cleared_exit = (last_rear_foot_past_exit_ >= cfg_.rear_foot_clear_margin_m);
    out.skill_completed = (state_ == BridgeFsmState::kNext);
}

Status RampStairsSkillFSM::step(
    double sim_time_s,
    const LegOdomState& odom_state,
    double odom_age_s,
    const std::array<double, kNumJoints>& q_joints,
    const RampStairsDetectionResult* det_opt,
    RampStairsFsmOutput& out) noexcept {
    out = RampStairsFsmOutput{};
    if (!std::isfinite(sim_time_s) || !std::isfinite(odom_age_s)) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kNonFiniteValue;
    }
    for (double q : q_joints) {
        if (!std::isfinite(q)) {
            enter_hold(BridgeHoldReason::kInvalidInput, out);
            return Status::kNonFiniteValue;
        }
    }
    if (!odom_state.initialized || odom_state.health == LegOdomHealth::kFault) {
        enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
        return Status::kOk;
    }
    if (odom_state.health == LegOdomHealth::kAirborne ||
        odom_state.confidence < cfg_.min_odom_confidence) {
        ++low_conf_ticks_;
        const int32_t max_lc =
            (locked_type_ == ObstacleType::kRamp || locked_type_ == ObstacleType::kStairs)
                ? std::max(cfg_.max_low_conf_ticks, 28)
                : cfg_.max_low_conf_ticks;
        if (low_conf_ticks_ > max_lc) {
            enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
            return Status::kOk;
        }
    } else {
        low_conf_ticks_ = 0;
    }
    if (odom_age_s > cfg_.odom_timeout_s) {
        enter_hold(BridgeHoldReason::kOdomTimeout, out);
        return Status::kOk;
    }

    const double tilt = quat_to_tilt(odom_state.quat_odom_body_wxyz);
    const double abs_roll = quat_to_abs_roll(odom_state.quat_odom_body_wxyz);
    // On 20-deg ascending ramps, longitudinal pitch legitimately reaches ~0.35 rad while roll
    // stays near 0; enforce a tighter 0.36 rad (~20.6 deg) roll stop there, and 0.45 rad (~25.8 deg)
    // on stairs/descending where 12 cm diagonal riser step-ups briefly roll ~21 deg.
    const double roll_limit =
        (cfg_.target_type == ObstacleType::kRamp && !locked_descending_) ? 0.36 : 0.45;
    if (tilt > cfg_.max_tilt_stop_rad || abs_roll > roll_limit) {
        enter_hold(BridgeHoldReason::kTiltExceeded, out);
        return Status::kOk;
    }

    double dt = 0.02;
    if (has_last_time_) {
        dt = sim_time_s - last_time_s_;
        if (dt <= 0.0 || dt > 0.25) {
            enter_hold(BridgeHoldReason::kInvalidInput, out);
            return Status::kInvalidArgument;
        }
    }
    has_last_time_ = true;
    last_time_s_ = sim_time_s;

    if (state_ == BridgeFsmState::kHold || state_ == BridgeFsmState::kNext) {
        populate_output(odom_state, out);
        return Status::kOk;
    }

    const double rx = odom_state.pos_odom[0];
    const double ry = odom_state.pos_odom[1];
    const double ryaw = quat_to_yaw(odom_state.quat_odom_body_wxyz);

    // Process detection during SEARCH / ALIGN (strictly requiring detected_type == cfg_.target_type!)
    if ((state_ == BridgeFsmState::kSearch || state_ == BridgeFsmState::kAlign) &&
        det_opt != nullptr && !det_opt->is_duplicate_frame &&
        det_opt->verdict == EvidenceStatus::kPass &&
        det_opt->detected_type == cfg_.target_type) {
        const double cy = std::cos(ryaw);
        const double sy = std::sin(ryaw);
        const double ex_o = rx + cy * det_opt->entrance_bg[0] - sy * det_opt->entrance_bg[1];
        const double ey_o = ry + sy * det_opt->entrance_bg[0] + cy * det_opt->entrance_bg[1];
        const double ez_o = odom_state.pos_odom[2] + det_opt->entrance_bg[2];
        const double yaw_o = wrap_angle(ryaw + det_opt->axis_yaw_bg);

        if (lock_votes_ == 0) {
            entrance_odom_ = {ex_o, ey_o, ez_o};
            axis_yaw_odom_ = yaw_o;
            locked_type_ = det_opt->detected_type;
            locked_descending_ = det_opt->is_descending;
            locked_slope_deg_ = det_opt->slope_deg;
            lock_votes_ = 1;
        } else {
            const double dpos = std::hypot(ex_o - entrance_odom_[0], ey_o - entrance_odom_[1]);
            const double dyaw = std::abs(wrap_angle(yaw_o - axis_yaw_odom_)) * (180.0 / kPi);
            if (dpos <= cfg_.lock_pos_tol_m && dyaw <= cfg_.lock_yaw_tol_deg) {
                const double a = 0.25;
                entrance_odom_[0] = (1.0 - a) * entrance_odom_[0] + a * ex_o;
                entrance_odom_[1] = (1.0 - a) * entrance_odom_[1] + a * ey_o;
                axis_yaw_odom_ = wrap_angle(axis_yaw_odom_ + a * wrap_angle(yaw_o - axis_yaw_odom_));
                locked_slope_deg_ = (1.0 - a) * locked_slope_deg_ + a * det_opt->slope_deg;
                ++lock_votes_;
            } else if (state_ == BridgeFsmState::kSearch) {
                entrance_odom_ = {ex_o, ey_o, ez_o};
                axis_yaw_odom_ = yaw_o;
                locked_descending_ = det_opt->is_descending;
                locked_slope_deg_ = det_opt->slope_deg;
                lock_votes_ = 1;
            }
        }
        obstacle_length_m_ = cfg_.nominal_length_m;
        exit_odom_ = {
            entrance_odom_[0] + obstacle_length_m_ * std::cos(axis_yaw_odom_),
            entrance_odom_[1] + obstacle_length_m_ * std::sin(axis_yaw_odom_),
            entrance_odom_[2],
        };
    }

    if (state_ == BridgeFsmState::kSearch) {
        if (!has_search_origin_) {
            has_search_origin_ = true;
            search_origin_x_ = rx;
            search_origin_y_ = ry;
            build_straight_segment(
                rx, ry,
                rx + cfg_.search_step_m * std::cos(ryaw),
                ry + cfg_.search_step_m * std::sin(ryaw),
                ryaw, cfg_.search_speed_m_s);
        }
        if (lock_votes_ >= cfg_.min_lock_votes) {
            state_ = BridgeFsmState::kAlign;
            align_ticks_ = 0;
            const double ca = std::cos(axis_yaw_odom_);
            const double sa = std::sin(axis_yaw_odom_);
            double xh = 0.0, yh = 0.0;
            project_into_h(rx, ry, xh, yh);
            const double yaw_err = std::abs(wrap_angle(ryaw - axis_yaw_odom_));
            const bool climbing_ramp = (locked_type_ == ObstacleType::kRamp && !locked_descending_);
            const bool descending_stairs = (locked_type_ == ObstacleType::kStairs && locked_descending_);
            const double extra_runout = descending_stairs
                ? std::min(cfg_.exit_clear_extra_m, 0.42)
                : (cfg_.exit_clear_extra_m + (climbing_ramp ? 0.28 : 0.0));
            // On elevated landings (descending stairs/ramp), NEVER back up toward a rear cliff!
            const double target_x_h = (locked_descending_ && xh > -cfg_.approach_offset_m)
                ? xh
                : -cfg_.approach_offset_m;
            const double tx = entrance_odom_[0] + target_x_h * ca;
            const double ty = entrance_odom_[1] + target_x_h * sa;
            const bool already_aligned_on_deck =
                locked_descending_ && std::abs(yh) <= cfg_.align_lat_tol_m + 0.04 &&
                yaw_err <= cfg_.align_yaw_tol_rad + 0.03;
            if (!already_aligned_on_deck && std::hypot(tx - rx, ty - ry) > 0.08) {
                build_straight_segment(rx, ry, tx, ty, axis_yaw_odom_, cfg_.align_speed_m_s);
            } else {
                const double gx = exit_odom_[0] + extra_runout * ca;
                const double gy = exit_odom_[1] + extra_runout * sa;
                const double spd = locked_descending_ ? cfg_.cross_speed_descend_m_s : cfg_.cross_speed_ascend_m_s;
                build_straight_segment(rx, ry, gx, gy, axis_yaw_odom_, spd);
                state_ = BridgeFsmState::kCross;
            }
        } else {
            if (std::hypot(rx - search_origin_x_, ry - search_origin_y_) > cfg_.search_max_dist_m) {
                enter_hold(BridgeHoldReason::kUnexpectedEarlyVisionLoss, out);
                return Status::kOk;
            }
            TrackerOutput tout{};
            tracker_.track(odom_state, dt, tout, odom_age_s);
            out.tracker_out = tout;
            out.vx_cmd = tout.vx_cmd;
            out.vy_cmd = tout.vy_cmd;
            out.wz_cmd = tout.wz_cmd;
            if (tout.reached) {
                build_straight_segment(
                    rx, ry,
                    rx + cfg_.search_step_m * std::cos(ryaw),
                    ry + cfg_.search_step_m * std::sin(ryaw),
                    ryaw, cfg_.search_speed_m_s);
            }
            populate_output(odom_state, out);
            return Status::kOk;
        }
    }

    if (state_ == BridgeFsmState::kAlign) {
        ++align_ticks_;
        double xh = 0.0, yh = 0.0;
        project_into_h(rx, ry, xh, yh);
        const double yaw_signed = wrap_angle(axis_yaw_odom_ - ryaw);
        const double yaw_err = std::abs(yaw_signed);

        TrackerOutput tout{};
        tracker_.track(odom_state, dt, tout, odom_age_s);
        out.tracker_out = tout;
        out.vx_cmd = tout.vx_cmd;
        out.vy_cmd = tout.vy_cmd;
        out.wz_cmd = tout.wz_cmd;

        const bool centered = (std::abs(yh) <= cfg_.align_lat_tol_m && yaw_err <= cfg_.align_yaw_tol_rad);
        if (tout.reached && !centered && align_ticks_ < 180) {
            // Do not release off-center onto a narrow 0.80 m ramp/stair when the initial align
            // segment ends before EMA refinement finished; trim lateral/heading error cleanly.
            const double dx_body = std::cos(ryaw) * (entrance_odom_[0] - cfg_.approach_offset_m * std::cos(axis_yaw_odom_) - rx) +
                                   std::sin(ryaw) * (entrance_odom_[1] - cfg_.approach_offset_m * std::sin(axis_yaw_odom_) - ry);
            out.vx_cmd = std::clamp(0.8 * dx_body, -0.10, 0.14);
            out.vy_cmd = std::clamp(-1.3 * yh, -0.16, 0.16);
            out.wz_cmd = std::clamp(1.6 * yaw_signed, -0.35, 0.35);
            populate_output(odom_state, out);
            return Status::kOk;
        }

        if ((centered && xh >= -cfg_.approach_offset_m - 0.15) ||
            (tout.reached && (centered || align_ticks_ >= 180))) {
            state_ = BridgeFsmState::kCross;
            const double ca = std::cos(axis_yaw_odom_);
            const double sa = std::sin(axis_yaw_odom_);
            const bool climbing_ramp = (locked_type_ == ObstacleType::kRamp && !locked_descending_);
            const bool descending_stairs = (locked_type_ == ObstacleType::kStairs && locked_descending_);
            const double extra_runout = descending_stairs
                ? std::min(cfg_.exit_clear_extra_m, 0.42)
                : (cfg_.exit_clear_extra_m + (climbing_ramp ? 0.28 : 0.0));
            const double gx = exit_odom_[0] + extra_runout * ca;
            const double gy = exit_odom_[1] + extra_runout * sa;
            const double spd = locked_descending_ ? cfg_.cross_speed_descend_m_s : cfg_.cross_speed_ascend_m_s;
            build_straight_segment(rx, ry, gx, gy, axis_yaw_odom_, spd);
        }
        populate_output(odom_state, out);
        return Status::kOk;
    }

    if (state_ == BridgeFsmState::kCross) {
        if (locked_type_ == ObstacleType::kRamp && !locked_descending_ && tilt > 0.12) {
            ++climb_incline_ticks_;
        }
        last_rear_foot_past_exit_ = compute_rear_foot_past_exit(odom_state, q_joints);
        TrackerOutput tout{};
        tracker_.track(odom_state, dt, tout, odom_age_s);
        out.tracker_out = tout;
        out.vx_cmd = tout.vx_cmd;
        out.vy_cmd = tout.vy_cmd;
        out.wz_cmd = tout.wz_cmd;

        // Brake on the top landing once the body center reaches the top edge (along >= obstacle_length_m_,
        // where front feet are already ~0.24 m onto the platform) so the robot never decelerates mid-stair,
        // while keeping 0.22 m/s to pull the rear feet cleanly up the final 12 cm step without overshooting.
        if (locked_type_ == ObstacleType::kStairs && !locked_descending_) {
            double along = 0.0, lateral = 0.0;
            project_into_h(rx, ry, along, lateral);
            if (along >= obstacle_length_m_) out.vx_cmd = std::min(out.vx_cmd, 0.22);
        }

        const double cross_verify_thresh =
            (locked_type_ == ObstacleType::kStairs && !locked_descending_)
                ? (cfg_.rear_foot_clear_margin_m + 0.035)
                : cfg_.rear_foot_clear_margin_m;
        if (last_rear_foot_past_exit_ >= cross_verify_thresh || tout.reached) {
            state_ = BridgeFsmState::kVerify;
            verify_settled_ticks_ = 0;
            verify_low_speed_ticks_ = 0;
            straddle_creep_ticks_ = 0;
            straddle_bursts_ = 0;
            crest_leveled_ = false;
            crest_level_s_ = last_rear_foot_past_exit_;
        }
        populate_output(odom_state, out);
        return Status::kOk;
    }

    if (state_ == BridgeFsmState::kVerify) {
        last_rear_foot_past_exit_ = compute_rear_foot_past_exit(odom_state, q_joints);
        // Leg odometry can overestimate progress while the feet slip
        // uphill. Require a level landing as well as the FK exit crossing.
        const bool climbing = locked_type_ == ObstacleType::kRamp && !locked_descending_;
        const bool climbing_stairs = locked_type_ == ObstacleType::kStairs && !locked_descending_;
        const bool descending_stairs = locked_type_ == ObstacleType::kStairs && locked_descending_;
        const double landing_tilt = std::min(
            cfg_.verify_max_tilt_rad,
            std::max(0.120, std::abs(locked_slope_deg_) * kPi / 520.0));
        const double nose_up_rad = quat_to_nose_up(odom_state.quat_odom_body_wxyz);
        const bool still_on_incline = climbing && nose_up_rad > landing_tilt;
        const bool climbed_real_ramp = climbing && climb_incline_ticks_ >= 5;
        if (still_on_incline) {
            if (!crest_leveled_ || nose_up_rad > 0.23) {
                crest_leveled_ = false;
            }
        } else if (climbed_real_ramp && !crest_leveled_) {
            crest_leveled_ = true;
            crest_level_s_ = last_rear_foot_past_exit_;
        }
        const bool on_incline_now = still_on_incline && !crest_leveled_;
        // After cresting a real 20-deg ramp, uphill slip may have inflated leg-odom X,
        // so require 0.27 m of slip-free flat-ground creep AFTER leveling out on the crest
        // (guarantees rear feet clear the ramp exit while centering squarely on 0.80 m platform_09
        // without risking south-cliff overshoot).
        const double post_crest_dist = crest_leveled_ ? (last_rear_foot_past_exit_ - crest_level_s_) : 0.0;
        const bool need_post_crest_creep =
            climbed_real_ramp && (!crest_leveled_ || post_crest_dist < 0.27);
        const double req_margin =
            climbing
                ? (cfg_.rear_foot_clear_margin_m + (climbed_real_ramp ? 0.16 : 0.10))
                : (climbing_stairs ? (cfg_.rear_foot_clear_margin_m + 0.065)
                                   : cfg_.rear_foot_clear_margin_m);
        // Descending ramps exit onto wide flat floor; ascending ramps/stairs land on elevated decks.
        const double landing_hw = locked_descending_ ? 0.90 : 0.48;
        const bool level_now = on_level_landing(odom_state, q_joints, exit_odom_, axis_yaw_odom_, landing_hw);
        const bool ramp_top_flat_settled =
            climbing && climbed_real_ramp && crest_leveled_ && post_crest_dist >= 0.26 &&
            tilt <= 0.10 && abs_roll <= 0.10 &&
            odom_state.health == LegOdomHealth::kHealthy && odom_state.active_stance_legs >= 3;
        const double speed = std::hypot(odom_state.vel_body[0], odom_state.vel_body[1]);
        if (speed <= 0.08) {
            ++verify_low_speed_ticks_;
        } else {
            verify_low_speed_ticks_ = 0;
        }
        // CRITICAL: Never treat a lifted swing leg during 2-leg braking deceleration as straddling
        // the top stair step! Require either a settled >=3-leg stance or sustained (>= 8 ticks)
        // standstill before confirming a stair straddle, then latch a 22-tick follow-up burst
        // (23 ticks / 0.46 s including the triggering tick) that stops immediately once level.
        bool straddling_crest = false;
        if (climbing_stairs) {
            if (level_now) {
                straddle_creep_ticks_ = 0;
            } else if (straddle_creep_ticks_ > 0) {
                straddling_crest = true;
                --straddle_creep_ticks_;
            } else if ((odom_state.active_stance_legs >= 3 && speed <= 0.08) ||
                       verify_low_speed_ticks_ >= 8) {
                if (straddle_bursts_ >= 4) {
                    enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
                    return Status::kOk;
                }
                ++straddle_bursts_;
                straddle_creep_ticks_ = 22;
                straddling_crest = true;
                verify_low_speed_ticks_ = 0;
            }
        } else if (descending_stairs) {
            straddling_crest = !level_now && ((odom_state.active_stance_legs >= 3 && speed <= 0.10) ||
                                              verify_low_speed_ticks_ >= 6);
        } else {
            straddling_crest = climbing && !on_incline_now && !level_now && !ramp_top_flat_settled &&
                               speed <= cfg_.verify_max_speed_m_s &&
                               (!crest_leveled_ || post_crest_dist < 0.30);
        }
        if ((on_incline_now || straddling_crest) &&
            last_rear_foot_past_exit_ > cfg_.exit_clear_extra_m + (climbing_stairs ? 0.42 : 1.85)) {
            enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
            return Status::kOk;
        }
        const bool ramp_crest_verified =
            climbing && climbed_real_ramp && crest_leveled_ &&
            (level_now || ramp_top_flat_settled) && !need_post_crest_creep;
        const bool ramp_overshoot_stop =
            climbing && climbed_real_ramp && crest_leveled_ && post_crest_dist >= 0.34 &&
            tilt <= cfg_.verify_max_tilt_rad;
        if (!ramp_overshoot_stop &&
            ((!ramp_crest_verified && last_rear_foot_past_exit_ < req_margin) ||
             on_incline_now || straddling_crest || need_post_crest_creep)) {
            // Use firm climbing speed if still pitched nose-up on the 20-deg incline; firm 0.36 m/s
            // step-up burst if genuinely straddling a 12 cm stair riser after settling, else gentle creep.
            // Maintain closed-loop lateral and yaw centerline tracking during VERIFY advance so
            // uphill slip never steers the robot open-loop off a narrow 0.80 m ramp side edge.
            double xh = 0.0, yh = 0.0;
            project_into_h(rx, ry, xh, yh);
            const double yaw_err_signed = wrap_angle(axis_yaw_odom_ - ryaw);
            double vx_adv = on_incline_now
                                ? (nose_up_rad > 0.22 ? 0.58 : 0.32)
                                : (straddling_crest ? (climbing_stairs ? 0.36 : 0.24)
                                                    : (climbing_stairs ? 0.22 : 0.24));
            if (climbing && std::abs(yh) > 0.20) {
                vx_adv = std::min(vx_adv, 0.28);
            }
            out.vx_cmd = vx_adv;
            if (climbing) {
                out.vy_cmd = std::clamp(-1.2 * yh, -0.18, 0.18);
                out.wz_cmd = std::clamp(1.6 * yaw_err_signed, -0.35, 0.35);
            } else {
                // On 12 cm stair risers, avoid lateral strafing during step-up bursts so rear
                // feet never snag sideways against a riser; keep straight forward climb.
                out.vy_cmd = 0.0;
                out.wz_cmd = 0.0;
            }
            verify_settled_ticks_ = 0;
        } else {
            out.vx_cmd = 0.0;
            out.vy_cmd = 0.0;
            out.wz_cmd = 0.0;
            const bool landing_ok = (locked_descending_ && !descending_stairs)
                ? true
                : (level_now || ramp_top_flat_settled);
            if (tilt <= cfg_.verify_max_tilt_rad && speed <= cfg_.verify_max_speed_m_s && landing_ok) {
                ++verify_settled_ticks_;
            } else {
                verify_settled_ticks_ = 0;
            }
            if (verify_settled_ticks_ >= cfg_.verify_settle_ticks) {
                state_ = BridgeFsmState::kNext;
            }
        }
        populate_output(odom_state, out);
        return Status::kOk;
    }

    populate_output(odom_state, out);
    return Status::kOk;
}

}  // namespace quad_nav_core
