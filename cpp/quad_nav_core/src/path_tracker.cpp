#include "quad_nav_core/path_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <Eigen/Core>

namespace quad_nav_core {

namespace {

inline bool finite_pos(double v) noexcept {
    return std::isfinite(v) && v > 0.0;
}

inline bool finite_nonneg(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

inline uint64_t hash_double_mix(uint64_t h, double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    h ^= bits + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

// Extract ZYX Euler (roll, pitch, yaw) from unit quaternion [w, x, y, z].
bool quat_wxyz_to_rpy(
    const std::array<double, 4>& q_in,
    double& roll_out,
    double& pitch_out,
    double& yaw_out) noexcept {
    for (double v : q_in) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    const double norm = std::sqrt(
        q_in[0] * q_in[0] + q_in[1] * q_in[1] + q_in[2] * q_in[2] + q_in[3] * q_in[3]);
    if (!std::isfinite(norm) || norm < 1e-9) {
        return false;
    }
    const double w = q_in[0] / norm;
    const double x = q_in[1] / norm;
    const double y = q_in[2] / norm;
    const double z = q_in[3] / norm;

    const double sinr_cosp = 2.0 * (w * x + y * z);
    const double cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    roll_out = std::atan2(sinr_cosp, cosr_cosp);

    const double sinp = std::clamp(2.0 * (w * y - z * x), -1.0, 1.0);
    pitch_out = std::asin(sinp);

    const double siny_cosp = 2.0 * (w * z + x * y);
    const double cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    yaw_out = std::atan2(siny_cosp, cosy_cosp);
    return true;
}

}  // namespace

const char* tracker_status_to_string(TrackerStatus status) noexcept {
    switch (status) {
        case TrackerStatus::kTracking:
            return "TRACKING";
        case TrackerStatus::kReached:
            return "REACHED";
        case TrackerStatus::kNoPath:
            return "NO_PATH";
        case TrackerStatus::kSafetyStopLowConfidence:
            return "SAFETY_STOP_LOW_CONFIDENCE";
        case TrackerStatus::kSafetyStopTimeout:
            return "SAFETY_STOP_TIMEOUT";
        case TrackerStatus::kSafetyStopInvalidInput:
            return "SAFETY_STOP_INVALID_INPUT";
        case TrackerStatus::kSafetyStopTilt:
            return "SAFETY_STOP_TILT";
    }
    return "UNKNOWN";
}

Status validate_path_tracker_config(const PathTrackerConfig& cfg) noexcept {
    if (!finite_pos(cfg.cruise_speed_m_s) ||
        !finite_nonneg(cfg.min_approach_speed_m_s) ||
        !finite_pos(cfg.decel_m_s2) ||
        !finite_pos(cfg.max_lat_accel_m_s2) ||
        !finite_pos(cfg.max_vy_ff_m_s) ||
        !finite_pos(cfg.lookahead_min_m) ||
        !finite_pos(cfg.lookahead_max_m) ||
        !finite_nonneg(cfg.lookahead_vel_gain_s) ||
        !finite_pos(cfg.proj_search_window_m) ||
        !finite_nonneg(cfg.kp_xy) ||
        !finite_nonneg(cfg.kd_xy) ||
        !finite_nonneg(cfg.ki_xy) ||
        !finite_nonneg(cfg.max_int_xy_m_s) ||
        !finite_nonneg(cfg.kp_yaw) ||
        !finite_nonneg(cfg.kd_yaw) ||
        !finite_nonneg(cfg.ki_yaw) ||
        !finite_nonneg(cfg.max_int_yaw_rad_s) ||
        !std::isfinite(cfg.vx_bias_comp_m_s) ||
        !std::isfinite(cfg.vy_bias_comp_m_s) ||
        !std::isfinite(cfg.wz_bias_comp_rad_s) ||
        !finite_nonneg(cfg.min_active_cmd_norm) ||
        !finite_pos(cfg.max_vx_fwd_m_s) ||
        !finite_pos(cfg.max_vx_bwd_m_s) ||
        !finite_pos(cfg.max_vy_m_s) ||
        !finite_pos(cfg.max_wz_rad_s) ||
        !finite_pos(cfg.max_ax_m_s2) ||
        !finite_pos(cfg.max_ay_m_s2) ||
        !finite_pos(cfg.max_awz_rad_s2) ||
        !finite_pos(cfg.goal_pos_tol_m) ||
        !finite_pos(cfg.goal_yaw_tol_rad) ||
        !finite_nonneg(cfg.brake_lead_time_s) ||
        !finite_nonneg(cfg.min_confidence) ||
        !finite_pos(cfg.odom_timeout_s) ||
        !finite_pos(cfg.max_dt_s) ||
        !finite_pos(cfg.max_tilt_slow_rad) ||
        !finite_pos(cfg.max_tilt_stop_rad) ||
        !finite_nonneg(cfg.brief_flight_min_speed_m_s)) {
        return Status::kInvalidArgument;
    }
    if (cfg.lookahead_max_m < cfg.lookahead_min_m ||
        cfg.min_confidence > 1.0 ||
        cfg.max_tilt_stop_rad < cfg.max_tilt_slow_rad ||
        cfg.max_vx_fwd_m_s > 1.0 ||
        cfg.max_vx_bwd_m_s > 1.0 ||
        cfg.max_vy_m_s > 1.0 ||
        cfg.max_wz_rad_s > 1.0 ||
        cfg.brief_flight_max_ticks < 0 ||
        cfg.brief_flight_max_ticks > 3 ||
        (cfg.brief_flight_max_ticks > 0 && cfg.brief_flight_min_speed_m_s <= 0.0)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

PathTracker::PathTracker(const PathTrackerConfig& cfg) noexcept {
    if (validate_path_tracker_config(cfg) == Status::kOk) {
        cfg_ = cfg;
    }
}

Status PathTracker::configure(const PathTrackerConfig& cfg) noexcept {
    const Status st = validate_path_tracker_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    return Status::kOk;
}

void PathTracker::reset_integrators() noexcept {
    int_ex_o_ = 0.0;
    int_ey_o_ = 0.0;
    int_eyaw_ = 0.0;
}

void PathTracker::reset() noexcept {
    has_progress_ = false;
    last_s_proj_ = 0.0;
    reached_ = false;
    reset_integrators();
    prev_vx_cmd_ = 0.0;
    prev_vy_cmd_ = 0.0;
    prev_wz_cmd_ = 0.0;
    brief_flight_streak_ = 0;
}

uint64_t PathTracker::compute_path_signature(const Path2D& path) noexcept {
    uint64_t h = static_cast<uint64_t>(path.points.size()) * 0x100000001b3ULL;
    h = hash_double_mix(h, path.total_length);
    if (!path.points.empty()) {
        const auto& p0 = path.points.front();
        const auto& pm = path.points[path.points.size() / 2];
        const auto& p1 = path.points.back();
        for (const PathPoint2D* p : {&p0, &pm, &p1}) {
            h = hash_double_mix(h, p->x);
            h = hash_double_mix(h, p->y);
            h = hash_double_mix(h, p->heading_yaw);
        }
    }
    if (!path.speed_profile_m_s.empty()) {
        h ^= static_cast<uint64_t>(path.speed_profile_m_s.size()) * 0x9e3779b97f4a7c15ULL;
        h = hash_double_mix(h, path.speed_profile_m_s.front());
        h = hash_double_mix(h, path.speed_profile_m_s[path.speed_profile_m_s.size() / 2]);
        h = hash_double_mix(h, path.speed_profile_m_s.back());
    }
    return h;
}

Status PathTracker::set_path(const Path2D& path) noexcept {
    const Status st = validate_path2d(path);
    if (st != Status::kOk) {
        return st;
    }
    active_path_ = path;
    active_path_sig_ = compute_path_signature(active_path_);
    has_path_ = true;
    has_progress_ = false;
    last_s_proj_ = 0.0;
    reached_ = false;
    brief_flight_streak_ = 0;
    reset_integrators();
    return Status::kOk;
}

Status PathTracker::update_path_in_place(const Path2D& path) noexcept {
    const Status st = validate_path2d(path);
    if (st != Status::kOk) {
        return st;
    }
    active_path_ = path;
    active_path_sig_ = compute_path_signature(active_path_);
    has_path_ = true;
    has_progress_ = false;
    last_s_proj_ = 0.0;
    reached_ = false;
    return Status::kOk;
}

void PathTracker::emit_safety_stop(TrackerStatus reason, TrackerOutput& out) noexcept {
    out = TrackerOutput{};
    out.vx_cmd = 0.0;
    out.vy_cmd = 0.0;
    out.wz_cmd = 0.0;
    out.reached = false;
    out.saturated = false;
    out.tracker_status = reason;
    reset_integrators();
    prev_vx_cmd_ = 0.0;
    prev_vy_cmd_ = 0.0;
    prev_wz_cmd_ = 0.0;
    // CRITICAL: Do NOT reset brief_flight_streak_ here!
    // Clearing the streak on a safety stop while the robot is still unsupported
    // (active_stance_legs == 0) would grant a fresh debounce budget on the next tick
    // and cause a sawtooth stop/restart cycle. The streak is cleared ONLY upon real
    // foot contact (active_stance_legs > 0 && health != kAirborne) or explicit reset()/set_path().
}

double PathTracker::project_monotonic(const Path2D& path, double px, double py) noexcept {
    const auto& pts = path.points;
    const std::size_t n = pts.size();
    const double s_min = has_progress_ ? last_s_proj_ : 0.0;
    const double s_max = has_progress_
        ? std::min(path.total_length, last_s_proj_ + cfg_.proj_search_window_m)
        : path.total_length;

    double best_dist2 = std::numeric_limits<double>::infinity();
    double best_s = s_min;

    for (std::size_t i = 0; i + 1 < n; ++i) {
        const auto& a = pts[i];
        const auto& b = pts[i + 1];
        if (b.s < s_min - 1e-9) {
            continue;
        }
        if (a.s > s_max + 1e-9) {
            break;
        }
        const double sx = b.x - a.x;
        const double sy = b.y - a.y;
        const double seg_len2 = sx * sx + sy * sy;
        double t = 0.0;
        if (seg_len2 > 1e-12) {
            t = ((px - a.x) * sx + (py - a.y) * sy) / seg_len2;
            t = std::clamp(t, 0.0, 1.0);
        }
        const double s_cand = a.s + t * (b.s - a.s);
        if (s_cand < s_min - 1e-9 || s_cand > s_max + 1e-9) {
            // Clamp candidate onto [s_min, s_max] within this segment
            const double ds_seg = b.s - a.s;
            if (ds_seg > 1e-12) {
                const double s_cl = std::clamp(s_cand, s_min, s_max);
                t = std::clamp((s_cl - a.s) / ds_seg, 0.0, 1.0);
            }
        }
        const double qx = a.x + t * sx;
        const double qy = a.y + t * sy;
        const double dx = px - qx;
        const double dy = py - qy;
        const double d2 = dx * dx + dy * dy;
        const double s_proj = std::clamp(a.s + t * (b.s - a.s), s_min, s_max);
        if (d2 < best_dist2) {
            best_dist2 = d2;
            best_s = s_proj;
        }
    }

    last_s_proj_ = std::max(s_min, best_s);
    has_progress_ = true;
    return last_s_proj_;
}

Status PathTracker::track(
    const LegOdomState& odom_state,
    double dt,
    TrackerOutput& out,
    double odom_age_s) noexcept {
    if (!has_path_) {
        emit_safety_stop(TrackerStatus::kNoPath, out);
        return Status::kInvalidArgument;
    }
    return track(odom_state, active_path_, dt, out, odom_age_s);
}

Status PathTracker::track(
    const LegOdomState& odom_state,
    const Path2D& path,
    double dt,
    TrackerOutput& out,
    double odom_age_s) noexcept {
    // 1. Strict dt & odom_age validation
    if (!std::isfinite(dt) || !std::isfinite(odom_age_s)) {
        emit_safety_stop(TrackerStatus::kSafetyStopInvalidInput, out);
        return Status::kNonFiniteValue;
    }
    if (dt <= 0.0 || dt > cfg_.max_dt_s || odom_age_s < 0.0) {
        emit_safety_stop(TrackerStatus::kSafetyStopInvalidInput, out);
        return Status::kInvalidArgument;
    }
    if (odom_age_s > cfg_.odom_timeout_s) {
        emit_safety_stop(TrackerStatus::kSafetyStopTimeout, out);
        return Status::kOk;
    }

    // 2. Validate Path2D
    const Status path_st = validate_path2d(path);
    if (path_st != Status::kOk) {
        emit_safety_stop(TrackerStatus::kNoPath, out);
        return path_st;
    }

    // Detect path switch and clear segment progress + integrators
    const uint64_t sig = compute_path_signature(path);
    if (!has_path_ || sig != active_path_sig_) {
        active_path_ = path;
        active_path_sig_ = sig;
        has_path_ = true;
        has_progress_ = false;
        last_s_proj_ = 0.0;
        reached_ = false;
        reset_integrators();
    }

    // 3. Whitelist LegOdomState finiteness & health/confidence validation
    const auto finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
    };
    if (!std::isfinite(odom_state.sim_time_s) || !std::isfinite(odom_state.confidence) ||
        !finite(odom_state.pos_odom) || !finite(odom_state.quat_odom_body_wxyz) ||
        !finite(odom_state.vel_odom) || !finite(odom_state.vel_body) || !finite(odom_state.ang_vel_body) ||
        !finite(odom_state.gyro_bias) || !finite(odom_state.acc_bias) || !finite(odom_state.stance_prob) ||
        !finite(odom_state.pose_cov_6x6) || !finite(odom_state.twist_cov_6x6)) {
        emit_safety_stop(TrackerStatus::kSafetyStopInvalidInput, out);
        return Status::kNonFiniteValue;
    }
    if (odom_state.confidence < 0.0 || odom_state.confidence > 1.0 ||
        odom_state.active_stance_legs < 0 || odom_state.active_stance_legs > 4 ||
        std::any_of(odom_state.stance_prob.begin(), odom_state.stance_prob.end(),
                    [](double p) { return p < 0.0 || p > 1.0; })) {
        emit_safety_stop(TrackerStatus::kSafetyStopInvalidInput, out);
        return Status::kInvalidArgument;
    }

    double roll = 0.0, pitch = 0.0, yaw = 0.0;
    if (!quat_wxyz_to_rpy(odom_state.quat_odom_body_wxyz, roll, pitch, yaw)) {
        emit_safety_stop(TrackerStatus::kSafetyStopInvalidInput, out);
        return Status::kInvalidQuaternion;
    }

    // 4. Attitude safety check & support/airborne protection
    const double max_tilt = std::max(std::abs(roll), std::abs(pitch));
    const bool hard_odom_fault =
        !odom_state.initialized ||
        odom_state.health == LegOdomHealth::kUninitialized ||
        odom_state.health == LegOdomHealth::kFault ||
        odom_state.confidence < cfg_.min_confidence;
    if (hard_odom_fault) {
        emit_safety_stop(TrackerStatus::kSafetyStopLowConfidence, out);
        return Status::kOk;
    }

    // Confidence is filtered. On the first two unsupported ticks it can
    // remain high even though no leg contributed to the current estimate.
    // Default behavior (cfg_.brief_flight_max_ticks == 0) strictly preserves
    // Stage 3's zero-support immediate same-tick stop.
    // When explicitly enabled (1..3 ticks) for high-speed trot cruise, tolerate
    // at most brief_flight_max_ticks consecutive unsupported ticks ONLY while
    // cruising fast, upright (max_tilt <= max_tilt_slow_rad), and confidence has
    // not collapsed (>= max(min_confidence, 0.15)). Exceeding the tick budget or
    // failing any guard triggers immediate emit_safety_stop().
    const bool unsupported_now =
        (odom_state.active_stance_legs == 0) ||
        (odom_state.health == LegOdomHealth::kAirborne);
    if (unsupported_now) {
        const double body_speed = std::hypot(odom_state.vel_body[0], odom_state.vel_body[1]);
        const double prev_cmd_speed = std::hypot(prev_vx_cmd_, prev_vy_cmd_);
        const bool fast_cruise_active =
            (cfg_.cruise_speed_m_s >= cfg_.brief_flight_min_speed_m_s) &&
            (body_speed >= 0.70 * cfg_.brief_flight_min_speed_m_s ||
             prev_cmd_speed >= 0.85 * cfg_.brief_flight_min_speed_m_s);
        const bool attitude_normal = (max_tilt <= cfg_.max_tilt_slow_rad);
        const bool not_collapsed_airborne =
            (odom_state.confidence >= std::max(cfg_.min_confidence, 0.15));
        if (cfg_.brief_flight_max_ticks > 0 &&
            fast_cruise_active &&
            attitude_normal &&
            not_collapsed_airborne &&
            brief_flight_streak_ < cfg_.brief_flight_max_ticks) {
            ++brief_flight_streak_;
        } else {
            // Saturate streak while still unsupported so subsequent unsupported ticks
            // stay strictly at zero velocity until genuine touchdown resets the streak.
            brief_flight_streak_ = std::max(brief_flight_streak_, cfg_.brief_flight_max_ticks);
            emit_safety_stop(TrackerStatus::kSafetyStopLowConfidence, out);
            return Status::kOk;
        }
    } else {
        brief_flight_streak_ = 0;
    }

    if (max_tilt > cfg_.max_tilt_stop_rad) {
        emit_safety_stop(TrackerStatus::kSafetyStopTilt, out);
        return Status::kOk;
    }
    double tilt_scale = 1.0;
    if (max_tilt > cfg_.max_tilt_slow_rad) {
        const double denom = std::max(1e-6, cfg_.max_tilt_stop_rad - cfg_.max_tilt_slow_rad);
        tilt_scale = std::clamp(1.0 - (max_tilt - cfg_.max_tilt_slow_rad) / denom, 0.2, 1.0);
    }

    // 5. Monotonic forward projection onto Path2D
    const double px = odom_state.pos_odom[0];
    const double py = odom_state.pos_odom[1];
    const double vx_o = odom_state.vel_odom[0];
    const double vy_o = odom_state.vel_odom[1];
    const double omega_z = odom_state.ang_vel_body[2];

    const double s_proj = project_monotonic(path, px, py);
    const double s_rem = std::max(0.0, path.total_length - s_proj);

    PathPoint2D pt_proj{};
    double v_prof_proj = -1.0;
    sample_path2d_at_s(path, s_proj, pt_proj, nullptr, &v_prof_proj);

    const double ct_dx = px - pt_proj.x;
    const double ct_dy = py - pt_proj.y;
    const double cross_track_err =
        -std::sin(pt_proj.tangent_yaw) * ct_dx + std::cos(pt_proj.tangent_yaw) * ct_dy;

    const PathPoint2D& goal = path.points.back();
    const double gx = goal.x - px;
    const double gy = goal.y - py;
    const double dist_to_goal = std::hypot(gx, gy);
    const double yaw_err_goal = wrap_angle_rad(goal.heading_yaw - yaw);

    // Predicted stopping position accounting for small braking lead time
    const double pred_gx = goal.x - (px + vx_o * cfg_.brake_lead_time_s);
    const double pred_gy = goal.y - (py + vy_o * cfg_.brake_lead_time_s);
    const double pred_dist_to_goal = std::hypot(pred_gx, pred_gy);

    // 6. Goal reached check (stable zero-velocity stop)
    const bool direct_reached =
        (dist_to_goal <= cfg_.goal_pos_tol_m) && (std::abs(yaw_err_goal) <= cfg_.goal_yaw_tol_rad);
    const bool brake_lead_reached =
        (s_rem <= cfg_.goal_pos_tol_m * 1.5) &&
        (dist_to_goal <= cfg_.goal_pos_tol_m * 1.35) &&
        (pred_dist_to_goal <= cfg_.goal_pos_tol_m * 0.85) &&
        (std::abs(yaw_err_goal) <= cfg_.goal_yaw_tol_rad);

    if (reached_ || direct_reached || brake_lead_reached) {
        reached_ = true;
        reset_integrators();
        prev_vx_cmd_ = 0.0;
        prev_vy_cmd_ = 0.0;
        prev_wz_cmd_ = 0.0;
        brief_flight_streak_ = 0;

        out = TrackerOutput{};
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        out.reached = true;
        out.saturated = false;
        out.tracker_status = TrackerStatus::kReached;
        out.s_proj = s_proj;
        out.s_remaining = s_rem;
        out.cross_track_error_m = cross_track_err;
        out.heading_error_rad = yaw_err_goal;
        out.dist_to_goal_m = dist_to_goal;
        out.ref_x = goal.x;
        out.ref_y = goal.y;
        out.ref_heading_rad = goal.heading_yaw;
        out.ref_speed_m_s = 0.0;
        return Status::kOk;
    }

    // 7. Short lookahead target & reference velocity scheduling
    const double speed_curr = std::hypot(vx_o, vy_o);
    const double L_d = std::clamp(
        cfg_.lookahead_min_m + cfg_.lookahead_vel_gain_s * speed_curr,
        cfg_.lookahead_min_m,
        cfg_.lookahead_max_m);
    const double s_look = std::min(path.total_length, s_proj + L_d);

    PathPoint2D pt_look{};
    double dheading_ds = 0.0;
    double v_prof_look = -1.0;
    sample_path2d_at_s(path, s_look, pt_look, &dheading_ds, &v_prof_look);

    double v_ref = cfg_.cruise_speed_m_s * tilt_scale;
    if (v_prof_proj >= 0.0 && v_prof_look >= 0.0) {
        v_ref = std::min(v_ref, std::min(v_prof_proj, v_prof_look) * tilt_scale);
    }

    // Limit speed in curves for lateral acceleration & lateral velocity capability
    const double max_kappa = std::max(std::abs(pt_proj.curvature), std::abs(pt_look.curvature));
    if (max_kappa > 1e-4) {
        v_ref = std::min(v_ref, std::sqrt(cfg_.max_lat_accel_m_s2 / max_kappa));
    }
    const double crab_angle = wrap_angle_rad(pt_look.tangent_yaw - pt_look.heading_yaw);
    const double abs_sin_crab = std::abs(std::sin(crab_angle));
    if (abs_sin_crab > 1e-3) {
        v_ref = std::min(v_ref, cfg_.max_vy_ff_m_s / abs_sin_crab);
    }

    // Smooth deceleration near endpoint
    const double v_decel = std::sqrt(std::max(0.0, 2.0 * cfg_.decel_m_s2 * s_rem));
    v_ref = std::min(v_ref, v_decel);

    // Blend feedforward velocity smoothly to zero in the final few centimeters
    const double ff_fade = std::clamp(s_rem / std::max(0.04, cfg_.lookahead_min_m), 0.0, 1.0);
    if (s_rem > cfg_.goal_pos_tol_m && v_ref < cfg_.min_approach_speed_m_s) {
        v_ref = cfg_.min_approach_speed_m_s * ff_fade;
    }

    const double vx_star_o = v_ref * std::cos(pt_look.tangent_yaw);
    const double vy_star_o = v_ref * std::sin(pt_look.tangent_yaw);

    // Target position p*: track closest projected path point during cruise (zero corner-cutting
    // and zero longitudinal lookahead bias), blending to exact goal in the final approach window.
    const bool near_goal = (s_rem <= L_d);
    const double p_star_x = near_goal ? goal.x : pt_proj.x;
    const double p_star_y = near_goal ? goal.y : pt_proj.y;
    const double psi_star = near_goal ? goal.heading_yaw : pt_look.heading_yaw;
    const double psi_dot_star = std::clamp(dheading_ds * v_ref, -cfg_.max_wz_rad_s, cfg_.max_wz_rad_s);

    // 8. Omnidirectional decoupled velocity law:
    //    v_cmd_B = Rz(-psi) * [v* + Kp*(p* - p) + Kd*(v* - v) + I_p]
    //    wz      = psi_dot* + k_psi*wrap(psi* - psi) - k_d_psi*(omega_z - psi_dot*) + I_psi
    const double ex_o = p_star_x - px;
    const double ey_o = p_star_y - py;
    const double evx_o = vx_star_o - vx_o;
    const double evy_o = vy_star_o - vy_o;
    const double e_psi = wrap_angle_rad(psi_star - yaw);

    const double vx_o_des = vx_star_o + cfg_.kp_xy * ex_o + cfg_.kd_xy * evx_o + int_ex_o_;
    const double vy_o_des = vy_star_o + cfg_.kp_xy * ey_o + cfg_.kd_xy * evy_o + int_ey_o_;

    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    double vx_b = cy * vx_o_des + sy * vy_o_des + cfg_.vx_bias_comp_m_s;
    double vy_b = -sy * vx_o_des + cy * vy_o_des + cfg_.vy_bias_comp_m_s;
    double wz_b = psi_dot_star + cfg_.kp_yaw * e_psi - cfg_.kd_yaw * (omega_z - psi_dot_star)
                + int_eyaw_ + cfg_.wz_bias_comp_rad_s;

    // Keep command above policy.onnx stand_vel_threshold while still outside goal tolerance
    const double cmd_norm = std::sqrt(vx_b * vx_b + vy_b * vy_b + wz_b * wz_b);
    if (cfg_.min_active_cmd_norm > 0.0 && cmd_norm > 1e-4 && cmd_norm < cfg_.min_active_cmd_norm) {
        const double scale = cfg_.min_active_cmd_norm / cmd_norm;
        vx_b *= scale;
        vy_b *= scale;
        wz_b *= scale;
    }

    // 9. Conservative velocity clamping
    const double vx_clamped = std::clamp(vx_b, -cfg_.max_vx_bwd_m_s, cfg_.max_vx_fwd_m_s);
    const double vy_clamped = std::clamp(vy_b, -cfg_.max_vy_m_s, cfg_.max_vy_m_s);
    const double wz_clamped = std::clamp(wz_b, -cfg_.max_wz_rad_s, cfg_.max_wz_rad_s);
    const bool lin_vel_sat =
        (std::abs(vx_clamped - vx_b) > 1e-9) || (std::abs(vy_clamped - vy_b) > 1e-9);
    const bool yaw_vel_sat = (std::abs(wz_clamped - wz_b) > 1e-9);

    // 10. Acceleration / slew-rate limiter
    const double max_dvx = cfg_.max_ax_m_s2 * dt;
    const double max_dvy = cfg_.max_ay_m_s2 * dt;
    const double max_dwz = cfg_.max_awz_rad_s2 * dt;
    const double vx_rate = std::clamp(vx_clamped, prev_vx_cmd_ - max_dvx, prev_vx_cmd_ + max_dvx);
    const double vy_rate = std::clamp(vy_clamped, prev_vy_cmd_ - max_dvy, prev_vy_cmd_ + max_dvy);
    const double wz_rate = std::clamp(wz_clamped, prev_wz_cmd_ - max_dwz, prev_wz_cmd_ + max_dwz);
    const bool lin_rate_sat =
        (std::abs(vx_rate - vx_clamped) > 1e-9) || (std::abs(vy_rate - vy_clamped) > 1e-9);
    const bool yaw_rate_sat = (std::abs(wz_rate - wz_clamped) > 1e-9);
    const bool lin_sat = lin_vel_sat || lin_rate_sat;
    const bool yaw_sat = yaw_vel_sat || yaw_rate_sat;
    const bool saturated = lin_sat || yaw_sat;

    // 11. Small clamped anti-windup integral: clear immediately on saturation, degraded health, or brief flight
    if (odom_state.health != LegOdomHealth::kHealthy || unsupported_now) {
        reset_integrators();
    } else {
        if (lin_sat) {
            int_ex_o_ = 0.0;
            int_ey_o_ = 0.0;
        } else {
            int_ex_o_ = std::clamp(int_ex_o_ + cfg_.ki_xy * ex_o * dt, -cfg_.max_int_xy_m_s, cfg_.max_int_xy_m_s);
            int_ey_o_ = std::clamp(int_ey_o_ + cfg_.ki_xy * ey_o * dt, -cfg_.max_int_xy_m_s, cfg_.max_int_xy_m_s);
        }
        if (yaw_sat) {
            int_eyaw_ = 0.0;
        } else {
            int_eyaw_ = std::clamp(int_eyaw_ + cfg_.ki_yaw * e_psi * dt, -cfg_.max_int_yaw_rad_s, cfg_.max_int_yaw_rad_s);
        }
    }

    prev_vx_cmd_ = vx_rate;
    prev_vy_cmd_ = vy_rate;
    prev_wz_cmd_ = wz_rate;

    out = TrackerOutput{};
    out.vx_cmd = vx_rate;
    out.vy_cmd = vy_rate;
    out.wz_cmd = wz_rate;
    out.reached = false;
    out.saturated = saturated;
    out.tracker_status = TrackerStatus::kTracking;
    out.s_proj = s_proj;
    out.s_remaining = s_rem;
    out.cross_track_error_m = cross_track_err;
    out.heading_error_rad = e_psi;
    out.dist_to_goal_m = dist_to_goal;
    out.ref_x = p_star_x;
    out.ref_y = p_star_y;
    out.ref_heading_rad = psi_star;
    out.ref_speed_m_s = v_ref;
    return Status::kOk;
}

}  // namespace quad_nav_core
