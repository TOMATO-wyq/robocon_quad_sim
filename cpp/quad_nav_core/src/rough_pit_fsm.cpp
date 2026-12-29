#include "landing.hpp"
#include "quad_nav_core/rough_pit_fsm.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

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

}  // namespace

Status validate_rough_pit_fsm_config(const RoughPitFsmConfig& cfg) noexcept {
    const Status tr_st = validate_path_tracker_config(cfg.tracker);
    if (tr_st != Status::kOk) {
        return tr_st;
    }
    if (!std::isfinite(cfg.search_speed_m_s) || !std::isfinite(cfg.cross_speed_m_s) ||
        !std::isfinite(cfg.arm1_length_m) || !std::isfinite(cfg.arm2_length_m) ||
        !std::isfinite(cfg.l_turn_deg) || !std::isfinite(cfg.exit_clear_extra_m) ||
        !std::isfinite(cfg.odom_timeout_s) || !std::isfinite(cfg.max_tilt_stop_rad)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.search_speed_m_s > 0.0 && cfg.cross_speed_m_s > 0.0 &&
          cfg.arm1_length_m > 0.3 && cfg.arm2_length_m >= 0.0 &&
          cfg.min_lock_votes >= 1 && cfg.path_ds_m > 0.005)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

RoughPitSkillFSM::RoughPitSkillFSM() noexcept {
    configure(RoughPitFsmConfig{});
}

RoughPitSkillFSM::RoughPitSkillFSM(const RoughPitFsmConfig& cfg) noexcept {
    configure(cfg);
}

Status RoughPitSkillFSM::configure(const RoughPitFsmConfig& cfg) noexcept {
    const Status st = validate_rough_pit_fsm_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    tracker_.configure(cfg_.tracker);
    reset();
    return Status::kOk;
}

void RoughPitSkillFSM::reset() noexcept {
    state_ = BridgeFsmState::kSearch;
    hold_reason_ = BridgeHoldReason::kNone;
    has_last_time_ = false;
    last_time_s_ = 0.0;
    has_search_origin_ = false;
    search_origin_x_ = 0.0;
    search_origin_y_ = 0.0;
    lock_votes_ = 0;
    locked_roughness_m_ = 0.0;
    entrance_odom_ = {0.0, 0.0, 0.0};
    exit_odom_ = {0.0, 0.0, 0.0};
    axis_yaw_odom_ = 0.0;
    exit_yaw_odom_ = 0.0;
    has_active_path_ = false;
    active_path_.points.clear();
    active_path_.total_length = 0.0;
    low_conf_ticks_ = 0;
    verify_settled_ticks_ = 0;
    edge_votes_ = 0;
    edge_stamp_ = -1.0;
    candidate_edge_ = 0.0;
    measured_edge_ = 0.0;
    confirmed_edge_ = false;
    last_rear_foot_past_exit_ = -10.0;
    tracker_.reset();
}

void RoughPitSkillFSM::enter_hold(BridgeHoldReason reason, RoughPitFsmOutput& out) noexcept {
    state_ = BridgeFsmState::kHold;
    hold_reason_ = reason;
    out.vx_cmd = 0.0;
    out.vy_cmd = 0.0;
    out.wz_cmd = 0.0;
    populate_output(out);
}

double RoughPitSkillFSM::compute_rear_foot_past_exit(
    const LegOdomState& odom,
    const std::array<double, kNumJoints>& q_joints) const noexcept {
    const Eigen::Quaterniond q_ob(
        odom.quat_odom_body_wxyz[0], odom.quat_odom_body_wxyz[1],
        odom.quat_odom_body_wxyz[2], odom.quat_odom_body_wxyz[3]);
    const Eigen::Matrix3d R_ob = q_ob.normalized().toRotationMatrix();
    const Eigen::Vector3d p_base(odom.pos_odom[0], odom.pos_odom[1], odom.pos_odom[2]);
    const double ca = std::cos(exit_yaw_odom_);
    const double sa = std::sin(exit_yaw_odom_);

    // Never shorten the nominal path on a possibly truncated observation.
    const double extension = confirmed_edge_
        ? std::max(0.0, measured_edge_ - ca * exit_odom_[0] - sa * exit_odom_[1])
        : 0.0;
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
    return min_past - extension;
}

bool RoughPitSkillFSM::build_pit_traversal_path(double rx, double ry) noexcept {
    const double ca = std::cos(axis_yaw_odom_);
    const double sa = std::sin(axis_yaw_odom_);
    const double corner_x = entrance_odom_[0] + cfg_.arm1_length_m * ca;
    const double corner_y = entrance_odom_[1] + cfg_.arm1_length_m * sa;

    Path2D p{};
    if (cfg_.arm2_length_m > 0.2 && std::abs(cfg_.l_turn_deg) > 10.0) {
        exit_yaw_odom_ = wrap_angle(axis_yaw_odom_ + cfg_.l_turn_deg * (kPi / 180.0));
        const double cb = std::cos(exit_yaw_odom_);
        const double sb = std::sin(exit_yaw_odom_);
        exit_odom_ = {
            corner_x + cfg_.arm2_length_m * cb,
            corner_y + cfg_.arm2_length_m * sb,
            entrance_odom_[2],
        };
        // L-pit: go straight down arm 1 centerline to corner, blend heading at corner, straight out arm 2!
        std::vector<Eigen::Vector2d> wps = {
            Eigen::Vector2d(rx, ry),
            Eigen::Vector2d(entrance_odom_[0], entrance_odom_[1]),
            Eigen::Vector2d(entrance_odom_[0] + 0.55 * cfg_.arm1_length_m * ca, entrance_odom_[1] + 0.55 * cfg_.arm1_length_m * sa),
            Eigen::Vector2d(corner_x, corner_y),
            Eigen::Vector2d(corner_x + 0.50 * cfg_.arm2_length_m * cb, corner_y + 0.50 * cfg_.arm2_length_m * sb),
            Eigen::Vector2d(exit_odom_[0] + cfg_.exit_clear_extra_m * cb, exit_odom_[1] + cfg_.exit_clear_extra_m * sb),
        };
        if (generate_catmull_rom_path(wps, cfg_.path_ds_m, p, false, axis_yaw_odom_, 0.5) != Status::kOk) {
            return false;
        }
        double s_corner = 0.5 * p.total_length;
        double best_cd = 1e9;
        for (const auto& pt : p.points) {
            const double d = std::hypot(pt.x - corner_x, pt.y - corner_y);
            if (d < best_cd) { best_cd = d; s_corner = pt.s; }
        }
        const double dyaw = wrap_angle(exit_yaw_odom_ - axis_yaw_odom_);
        for (auto& pt : p.points) {
            const double u = std::clamp((pt.s - (s_corner - 0.35)) / 0.70, 0.0, 1.0);
            const double alpha = u * u * (3.0 - 2.0 * u);
            pt.heading_yaw = wrap_angle(axis_yaw_odom_ + alpha * dyaw);
        }
    } else {
        exit_yaw_odom_ = axis_yaw_odom_;
        exit_odom_ = {corner_x, corner_y, entrance_odom_[2]};
        const double gx = exit_odom_[0] + cfg_.exit_clear_extra_m * ca;
        const double gy = exit_odom_[1] + cfg_.exit_clear_extra_m * sa;
        if (generate_straight_path(
                Eigen::Vector2d(rx, ry), Eigen::Vector2d(gx, gy), cfg_.path_ds_m, p, true, axis_yaw_odom_, exit_yaw_odom_) !=
            Status::kOk) {
            return false;
        }
    }

    active_path_ = std::move(p);
    has_active_path_ = true;
    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = cfg_.cross_speed_m_s;
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tcfg.max_tilt_stop_rad = cfg_.max_tilt_stop_rad;
    tcfg.max_tilt_slow_rad = std::max(0.42, cfg_.max_tilt_stop_rad - 0.14);
    tcfg.max_ax_m_s2 = std::max(tcfg.max_ax_m_s2, 5.0);
    tracker_.configure(tcfg);
    tracker_.set_path(active_path_);
    return true;
}

bool RoughPitSkillFSM::build_search_path(double rx, double ry, double ryaw) noexcept {
    Path2D p{};
    if (generate_straight_path(
            Eigen::Vector2d(rx, ry),
            Eigen::Vector2d(rx + cfg_.search_step_m * std::cos(ryaw), ry + cfg_.search_step_m * std::sin(ryaw)),
            cfg_.path_ds_m, p, true, ryaw, ryaw) != Status::kOk) {
        return false;
    }
    active_path_ = std::move(p);
    has_active_path_ = true;
    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = cfg_.search_speed_m_s;
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tracker_.configure(tcfg);
    tracker_.set_path(active_path_);
    return true;
}

void RoughPitSkillFSM::populate_output(RoughPitFsmOutput& out) const noexcept {
    out.state = state_;
    out.hold_reason = hold_reason_;
    out.lock_votes = lock_votes_;
    out.roughness_p90_p10_m = locked_roughness_m_;
    out.entrance_odom = entrance_odom_;
    out.exit_odom = exit_odom_;
    out.axis_yaw_odom = axis_yaw_odom_;
    out.exit_yaw_odom = exit_yaw_odom_;
    out.rear_foot_min_s_past_exit_m = last_rear_foot_past_exit_;
    out.all_feet_cleared_exit =
        confirmed_edge_ && (last_rear_foot_past_exit_ >= cfg_.rear_foot_clear_margin_m);
    out.skill_completed = (state_ == BridgeFsmState::kNext);
}

Status RoughPitSkillFSM::step(
    double sim_time_s,
    const LegOdomState& odom_state,
    double odom_age_s,
    const std::array<double, kNumJoints>& q_joints,
    const RoughPitDetectionResult* det_opt,
    RoughPitFsmOutput& out) noexcept {
    out = RoughPitFsmOutput{};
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
        if (low_conf_ticks_ > cfg_.max_low_conf_ticks) {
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
    if (tilt > cfg_.max_tilt_stop_rad) {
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
        populate_output(out);
        return Status::kOk;
    }

    const double rx = odom_state.pos_odom[0];
    const double ry = odom_state.pos_odom[1];
    const double ryaw = quat_to_yaw(odom_state.quat_odom_body_wxyz);

    if (state_ == BridgeFsmState::kSearch &&
        det_opt != nullptr && !det_opt->is_duplicate_frame &&
        det_opt->verdict == EvidenceStatus::kPass) {
        const double cy = std::cos(ryaw);
        const double sy = std::sin(ryaw);
        const double ex_o = rx + cy * det_opt->entrance_bg[0] - sy * det_opt->entrance_bg[1];
        const double ey_o = ry + sy * det_opt->entrance_bg[0] + cy * det_opt->entrance_bg[1];
        const double ez_o = odom_state.pos_odom[2] + det_opt->entrance_bg[2];
        const double yaw_o = wrap_angle(ryaw + det_opt->axis_yaw_bg);

        if (lock_votes_ == 0) {
            entrance_odom_ = {ex_o, ey_o, ez_o};
            axis_yaw_odom_ = yaw_o;
            locked_roughness_m_ = det_opt->roughness_p90_p10_median_m;
            lock_votes_ = 1;
        } else {
            const double dpos = std::hypot(ex_o - entrance_odom_[0], ey_o - entrance_odom_[1]);
            const double dyaw = std::abs(wrap_angle(yaw_o - axis_yaw_odom_)) * (180.0 / kPi);
            if (dpos <= cfg_.lock_pos_tol_m && dyaw <= cfg_.lock_yaw_tol_deg) {
                const double a = 0.25;
                entrance_odom_[0] = (1.0 - a) * entrance_odom_[0] + a * ex_o;
                entrance_odom_[1] = (1.0 - a) * entrance_odom_[1] + a * ey_o;
                axis_yaw_odom_ = wrap_angle(axis_yaw_odom_ + a * wrap_angle(yaw_o - axis_yaw_odom_));
                locked_roughness_m_ = (1.0 - a) * locked_roughness_m_ + a * det_opt->roughness_p90_p10_median_m;
                ++lock_votes_;
            } else {
                entrance_odom_ = {ex_o, ey_o, ez_o};
                axis_yaw_odom_ = yaw_o;
                locked_roughness_m_ = det_opt->roughness_p90_p10_median_m;
                lock_votes_ = 1;
            }
        }
    }

    if (state_ == BridgeFsmState::kSearch) {
        if (!has_search_origin_) {
            has_search_origin_ = true;
            search_origin_x_ = rx;
            search_origin_y_ = ry;
            build_search_path(rx, ry, ryaw);
        }
        if (lock_votes_ >= cfg_.min_lock_votes) {
            state_ = BridgeFsmState::kCross;
            build_pit_traversal_path(rx, ry);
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
                build_search_path(rx, ry, ryaw);
            }
            populate_output(out);
            return Status::kOk;
        }
    }

    if (state_ == BridgeFsmState::kCross) {
        // Carbon P1: keep live pit visual feedback during CROSS to gently correct lateral centerline drift
        // and confirm the real paired-wall exit line!
        if (det_opt != nullptr && !det_opt->is_duplicate_frame) {
            const double cy = std::cos(ryaw);
            const double sy = std::sin(ryaw);
            if (det_opt->paired_wall_ends && det_opt->sim_time_s > edge_stamp_ &&
                std::abs(wrap_angle(ryaw + det_opt->axis_yaw_bg - exit_yaw_odom_)) < 0.24) {
                const auto& e = det_opt->far_edge_bg;
                const double a = std::cos(exit_yaw_odom_);
                const double b = std::sin(exit_yaw_odom_);
                const double edge = a * (rx + cy * e[0] - sy * e[1]) + b * (ry + sy * e[0] + cy * e[1]);
                if (std::abs(edge - a * exit_odom_[0] - b * exit_odom_[1]) < 0.45) {
                    if (edge_stamp_ >= 0.0 &&
                        (det_opt->sim_time_s - edge_stamp_ > 0.20 || std::abs(candidate_edge_ - edge) > 0.08)) {
                        edge_votes_ = 0;
                    }
                    candidate_edge_ = edge;
                    edge_stamp_ = det_opt->sim_time_s;
                    const int32_t req_edge_votes = std::max(2, cfg_.min_lock_votes - 1);
                    if (++edge_votes_ >= req_edge_votes) {
                        measured_edge_ = confirmed_edge_ ? std::max(measured_edge_, edge) : edge;
                        confirmed_edge_ = true;
                    }
                }
            }
            if (det_opt->verdict == EvidenceStatus::kPass) {
                const double cx_o = rx + cy * det_opt->rough_center_bg[0] - sy * det_opt->rough_center_bg[1];
                const double cy_o = ry + sy * det_opt->rough_center_bg[0] + cy * det_opt->rough_center_bg[1];
                const double ca = std::cos(axis_yaw_odom_);
                const double sa = std::sin(axis_yaw_odom_);
                // Only apply lateral centerline correction along arm 1 before turning into arm 2
                const double prog = ca * (rx - entrance_odom_[0]) + sa * (ry - entrance_odom_[1]);
                if (prog >= -0.20 && prog <= 0.70 * cfg_.arm1_length_m) {
                    const double lat_err = -sa * (cx_o - entrance_odom_[0]) + ca * (cy_o - entrance_odom_[1]);
                    if (std::abs(lat_err) <= 0.14) {
                        const double shift = 0.12 * lat_err;
                        entrance_odom_[0] += -sa * shift;
                        entrance_odom_[1] += ca * shift;
                        exit_odom_[0] += -sa * shift;
                        exit_odom_[1] += ca * shift;
                    }
                }
            }
        }
        last_rear_foot_past_exit_ = compute_rear_foot_past_exit(odom_state, q_joints);
        TrackerOutput tout{};
        tracker_.track(odom_state, dt, tout, odom_age_s);
        out.tracker_out = tout;
        out.vx_cmd = tout.vx_cmd;
        out.vy_cmd = tout.vy_cmd;
        out.wz_cmd = tout.wz_cmd;

        // Loose footing can advance FK odometry while the body is still in the pit.
        // On a straight traversal, keep the planned run-out up to the tracker goal.
        // A turn uses the second arm's exit line, which can move with wall observations.
        const bool turning = cfg_.arm2_length_m > 0.2 && std::abs(cfg_.l_turn_deg) > 10.0;
        if (tout.reached || (turning && last_rear_foot_past_exit_ >= cfg_.rear_foot_clear_margin_m)) {
            state_ = BridgeFsmState::kVerify;
            verify_settled_ticks_ = 0;
        }
        populate_output(out);
        return Status::kOk;
    }

    if (state_ == BridgeFsmState::kVerify) {
        last_rear_foot_past_exit_ = compute_rear_foot_past_exit(odom_state, q_joints);
        // Add extra run-out clearance beyond the confirmed wall end to absorb loose-gravel slip.
        const double clear_req = cfg_.rear_foot_clear_margin_m + 0.08;
        if (last_rear_foot_past_exit_ < clear_req) {
            out.vx_cmd = 0.22;
            out.vy_cmd = 0.0;
            out.wz_cmd = 0.0;
            verify_settled_ticks_ = 0;
        } else {
            out.vx_cmd = 0.0;
            out.vy_cmd = 0.0;
            out.wz_cmd = 0.0;
            const double speed = std::hypot(odom_state.vel_body[0], odom_state.vel_body[1]);
            if (tilt <= cfg_.verify_max_tilt_rad && speed <= cfg_.verify_max_speed_m_s &&
                on_level_landing(odom_state, q_joints, exit_odom_, exit_yaw_odom_, 0.475)) {
                ++verify_settled_ticks_;
            } else {
                verify_settled_ticks_ = 0;
            }
            if (verify_settled_ticks_ >= cfg_.verify_settle_ticks) {
                // Neither a nominal path length nor a level stance proves that
                // the rear feet cleared the rough bed after slip or a turn.
                if (!confirmed_edge_) {
                    enter_hold(BridgeHoldReason::kSupportLengthInsufficient, out);
                    return Status::kOk;
                }
                state_ = BridgeFsmState::kNext;
            }
        }
        populate_output(out);
        return Status::kOk;
    }

    populate_output(out);
    return Status::kOk;
}

}  // namespace quad_nav_core
