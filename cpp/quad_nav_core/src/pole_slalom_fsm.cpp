#include "quad_nav_core/pole_slalom_fsm.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Core>

namespace quad_nav_core {

namespace {

constexpr double kExitBrakeWindowM = 0.14;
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

inline double quintic_smooth(double u) noexcept {
    const double c = std::clamp(u, 0.0, 1.0);
    return c * c * c * (10.0 + c * (-15.0 + 6.0 * c));
}

inline double cubic_smooth(double u) noexcept {
    const double c = std::clamp(u, 0.0, 1.0);
    return c * c * (3.0 - 2.0 * c);
}

bool compute_internal_bitangent(
    const Eigen::Vector2d& c1, double r1, int32_t s1,
    const Eigen::Vector2d& c2, double r2, int32_t s2,
    Eigen::Vector2d& t1_out, Eigen::Vector2d& t2_out) noexcept {
    if (s1 * s2 != -1) return false;
    const Eigen::Vector2d d = c2 - c1;
    const double dist = d.norm();
    if (!std::isfinite(dist) || dist <= r1 + r2 + 0.03) {
        return false;
    }
    const double phi = std::atan2(d.y(), d.x());
    const double cos_a = std::clamp((r1 + r2) / dist, -1.0, 1.0);
    const double alpha = std::acos(cos_a);
    double ang1 = 0.0;
    double ang2 = 0.0;
    if (s1 == -1) {
        ang1 = phi + alpha;
        ang2 = ang1 + kPi;
    } else {
        ang1 = phi - alpha;
        ang2 = ang1 - kPi;
    }
    t1_out = c1 + r1 * Eigen::Vector2d(std::cos(ang1), std::sin(ang1));
    t2_out = c2 + r2 * Eigen::Vector2d(std::cos(ang2), std::sin(ang2));
    return true;
}

bool compute_point_to_circle_tangent(
    const Eigen::Vector2d& pt,
    const Eigen::Vector2d& c, double r, int32_t spin,
    bool is_entering,
    Eigen::Vector2d& t_out) noexcept {
    const Eigen::Vector2d v = pt - c;
    const double dist = v.norm();
    if (!std::isfinite(dist) || dist <= r + 0.03) {
        return false;
    }
    const double phi = std::atan2(v.y(), v.x());
    const double alpha = std::acos(std::clamp(r / dist, -1.0, 1.0));
    const double cands[2] = {phi + alpha, phi - alpha};
    for (double ang : cands) {
        const Eigen::Vector2d T = c + r * Eigen::Vector2d(std::cos(ang), std::sin(ang));
        const Eigen::Vector2d rad = T - c;
        const Eigen::Vector2d vel = is_entering ? (T - pt) : (pt - T);
        const double cross = rad.x() * vel.y() - rad.y() * vel.x();
        if (cross * static_cast<double>(spin) > 0.0) {
            t_out = T;
            return true;
        }
    }
    return false;
}

void append_segment_points(
    const Eigen::Vector2d& a,
    const Eigen::Vector2d& b,
    double ds_fine,
    std::vector<Eigen::Vector2d>& pts) {
    const double len = (b - a).norm();
    const int n = std::max(2, static_cast<int>(std::ceil(len / ds_fine)));
    const int start_i = pts.empty() ? 0 : 1;
    for (int i = start_i; i <= n; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n);
        pts.push_back((1.0 - u) * a + u * b);
    }
}

bool append_arc_points(
    const Eigen::Vector2d& c, double r,
    const Eigen::Vector2d& p_start, const Eigen::Vector2d& p_end,
    int32_t spin, double ds_fine,
    std::vector<Eigen::Vector2d>& pts) {
    const double a0 = std::atan2(p_start.y() - c.y(), p_start.x() - c.x());
    const double a1 = std::atan2(p_end.y() - c.y(), p_end.x() - c.x());
    double da = a1 - a0;
    if (spin > 0) {
        while (da <= 0.0) da += 2.0 * kPi;
    } else {
        while (da >= 0.0) da -= 2.0 * kPi;
    }
    if (std::abs(da) > 1.75 * kPi) {
        return false;
    }
    const int n = std::max(4, static_cast<int>(std::ceil(std::abs(da) * r / ds_fine)));
    const int start_i = pts.empty() ? 0 : 1;
    for (int i = start_i; i <= n; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n);
        const double ang = a0 + u * da;
        pts.emplace_back(c.x() + r * std::cos(ang), c.y() + r * std::sin(ang));
    }
    return true;
}

bool resample_polyline_uniform(
    const std::vector<Eigen::Vector2d>& raw,
    double ds_target,
    std::vector<double>& s_out,
    std::vector<Eigen::Vector2d>& xy_out) {
    if (raw.size() < 2) return false;
    std::vector<Eigen::Vector2d> clean;
    clean.reserve(raw.size());
    clean.push_back(raw.front());
    for (std::size_t i = 1; i < raw.size(); ++i) {
        if ((raw[i] - clean.back()).norm() > 1e-7) {
            clean.push_back(raw[i]);
        }
    }
    if (clean.size() < 2) return false;
    std::vector<double> cum_s(clean.size(), 0.0);
    for (std::size_t i = 1; i < clean.size(); ++i) {
        cum_s[i] = cum_s[i - 1] + (clean[i] - clean[i - 1]).norm();
    }
    const double total_len = cum_s.back();
    if (!std::isfinite(total_len) || total_len <= 1e-4) return false;
    const std::size_t n_seg = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(total_len / ds_target)));
    s_out.resize(n_seg + 1);
    xy_out.resize(n_seg + 1);
    std::size_t j = 0;
    for (std::size_t i = 0; i <= n_seg; ++i) {
        const double sq = (static_cast<double>(i) / static_cast<double>(n_seg)) * total_len;
        s_out[i] = sq;
        while (j + 2 < clean.size() && cum_s[j + 1] < sq) {
            ++j;
        }
        const double dseg = cum_s[j + 1] - cum_s[j];
        const double a = (dseg > 1e-12) ? std::clamp((sq - cum_s[j]) / dseg, 0.0, 1.0) : 0.0;
        xy_out[i] = (1.0 - a) * clean[j] + a * clean[j + 1];
    }
    return true;
}

std::vector<double> gaussian_smooth_1d_edge(
    const std::vector<double>& vals, double ds, double sigma_m) {
    const std::size_t n = vals.size();
    if (n < 3 || sigma_m <= 1e-6 || ds <= 1e-6) {
        return vals;
    }
    const int rad = std::max(1, static_cast<int>(std::llround(3.0 * sigma_m / ds)));
    std::vector<double> ker(static_cast<std::size_t>(2 * rad + 1), 0.0);
    double sum_k = 0.0;
    for (int k = -rad; k <= rad; ++k) {
        const double x = static_cast<double>(k) * ds / sigma_m;
        const double w = std::exp(-0.5 * x * x);
        ker[static_cast<std::size_t>(k + rad)] = w;
        sum_k += w;
    }
    for (double& w : ker) w /= sum_k;
    std::vector<double> out(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -rad; k <= rad; ++k) {
            const int idx = std::clamp(static_cast<int>(i) + k, 0, static_cast<int>(n) - 1);
            acc += ker[static_cast<std::size_t>(k + rad)] * vals[static_cast<std::size_t>(idx)];
        }
        out[i] = acc;
    }
    return out;
}

void compute_coupled_speed_profile(
    const std::vector<double>& s,
    const std::vector<double>& tangent_unwrapped,
    const std::vector<double>& heading_unwrapped,
    double v_cruise,
    double a_lat_max,
    double wz_ff_max,
    double vy_ff_max,
    double ax_max,
    double decel_max,
    double awz_plan_max,
    double v_end,
    std::vector<double>& v_out) {
    const std::size_t n = s.size();
    v_out.assign(n, v_cruise);
    if (n < 2) return;

    std::vector<double> kappa(n, 0.0);
    std::vector<double> psi_p(n, 0.0);
    std::vector<double> psi_pp(n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        if (i == 0) {
            const double ds = std::max(1e-6, s[1] - s[0]);
            kappa[i] = (tangent_unwrapped[1] - tangent_unwrapped[0]) / ds;
            psi_p[i] = (heading_unwrapped[1] - heading_unwrapped[0]) / ds;
        } else if (i + 1 == n) {
            const double ds = std::max(1e-6, s[n - 1] - s[n - 2]);
            kappa[i] = (tangent_unwrapped[n - 1] - tangent_unwrapped[n - 2]) / ds;
            psi_p[i] = (heading_unwrapped[n - 1] - heading_unwrapped[n - 2]) / ds;
        } else {
            const double ds = std::max(1e-6, s[i + 1] - s[i - 1]);
            kappa[i] = (tangent_unwrapped[i + 1] - tangent_unwrapped[i - 1]) / ds;
            psi_p[i] = (heading_unwrapped[i + 1] - heading_unwrapped[i - 1]) / ds;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (i == 0) {
            const double ds = std::max(1e-6, s[1] - s[0]);
            psi_pp[i] = (psi_p[1] - psi_p[0]) / ds;
        } else if (i + 1 == n) {
            const double ds = std::max(1e-6, s[n - 1] - s[n - 2]);
            psi_pp[i] = (psi_p[n - 1] - psi_p[n - 2]) / ds;
        } else {
            const double ds = std::max(1e-6, s[i + 1] - s[i - 1]);
            psi_pp[i] = (psi_p[i + 1] - psi_p[i - 1]) / ds;
        }
    }

    // Static coupled speed caps: cruise, lateral accel, yaw ff rate, lateral ff velocity, steady-state yaw accel
    for (std::size_t i = 0; i < n; ++i) {
        double vc = v_cruise;
        const double ak = std::abs(kappa[i]);
        if (ak > 1e-3) {
            vc = std::min(vc, std::sqrt(a_lat_max / ak));
        }
        const double ap = std::abs(psi_p[i]);
        if (ap > 1e-3) {
            vc = std::min(vc, wz_ff_max / ap);
        }
        const double crab = wrap_angle(tangent_unwrapped[i] - heading_unwrapped[i]);
        const double sc = std::abs(std::sin(crab));
        if (sc > 1e-3) {
            vc = std::min(vc, vy_ff_max / sc);
        }
        const double app = std::abs(psi_pp[i]);
        if (app > 1e-3) {
            vc = std::min(vc, std::sqrt(awz_plan_max / app));
        }
        v_out[i] = std::max(0.0, vc);
    }
    v_out.back() = std::min(v_out.back(), std::max(0.0, v_end));

    // Coupled forward-backward passes respecting ax_max, decel_max, and |psi'' * v^2 + psi' * a_t| <= awz_plan_max
    for (int iter = 0; iter < 2; ++iter) {
        for (std::size_t i = 0; i + 1 < n; ++i) {
            const double ds = std::max(1e-6, s[i + 1] - s[i]);
            const double pm = 0.5 * (psi_p[i] + psi_p[i + 1]);
            const double ppm = 0.5 * (psi_pp[i] + psi_pp[i + 1]);
            double at_max = ax_max;
            if (std::abs(pm) > 1e-3) {
                const double base_awz = ppm * v_out[i] * v_out[i];
                const double b1 = (awz_plan_max - base_awz) / pm;
                const double b2 = (-awz_plan_max - base_awz) / pm;
                const double hi = std::max(b1, b2);
                at_max = std::min(at_max, std::max(0.15, hi));
            }
            const double v_next_cap = std::sqrt(std::max(0.0, v_out[i] * v_out[i] + 2.0 * at_max * ds));
            v_out[i + 1] = std::min(v_out[i + 1], v_next_cap);
        }
        v_out.back() = std::min(v_out.back(), std::max(0.0, v_end));
        for (std::size_t idx = n - 1; idx > 0; --idx) {
            const std::size_t i = idx - 1;
            const double ds = std::max(1e-6, s[i + 1] - s[i]);
            const double pm = 0.5 * (psi_p[i] + psi_p[i + 1]);
            const double ppm = 0.5 * (psi_pp[i] + psi_pp[i + 1]);
            double ab_max = decel_max;
            if (std::abs(pm) > 1e-3) {
                const double base_awz = ppm * v_out[i + 1] * v_out[i + 1];
                // a_t = -a_b <= 0 -> -awz_plan_max <= base_awz - pm * a_b <= awz_plan_max
                const double b1 = (base_awz - awz_plan_max) / pm;
                const double b2 = (base_awz + awz_plan_max) / pm;
                const double hi = std::max(b1, b2);
                ab_max = std::min(ab_max, std::max(0.25, hi));
            }
            const double v_prev_cap = std::sqrt(std::max(0.0, v_out[i + 1] * v_out[i + 1] + 2.0 * ab_max * ds));
            v_out[i] = std::min(v_out[i], v_prev_cap);
        }
    }
}

}  // namespace

Status validate_pole_slalom_fsm_config(const PoleSlalomFsmConfig& cfg) noexcept {
    const Status tr_st = validate_path_tracker_config(cfg.tracker);
    if (tr_st != Status::kOk) {
        return tr_st;
    }
    if (!std::isfinite(cfg.search_speed_m_s) || !std::isfinite(cfg.slalom_cruise_speed_m_s) ||
        !std::isfinite(cfg.slalom_lateral_offset_m) || !std::isfinite(cfg.pole_pitch_m) ||
        !std::isfinite(cfg.required_circle_offset_m) || !std::isfinite(cfg.path_ds_m) ||
        !std::isfinite(cfg.odom_timeout_s) || !std::isfinite(cfg.max_tilt_stop_rad) ||
        !std::isfinite(cfg.tight_pole_radius_m) || !std::isfinite(cfg.tight_corner_radius_m) ||
        !std::isfinite(cfg.tight_xy_smooth_sigma_m) || !std::isfinite(cfg.tight_yaw_smooth_sigma_m) ||
        !std::isfinite(cfg.tight_heading_gain) || !std::isfinite(cfg.tight_heading_max_dev_deg) ||
        !std::isfinite(cfg.tight_yaw_lookahead_m) || !std::isfinite(cfg.tight_cruise_speed_m_s) ||
        !std::isfinite(cfg.tight_max_vx_fwd_m_s) || !std::isfinite(cfg.tight_max_vy_ff_m_s) ||
        !std::isfinite(cfg.tight_max_vy_m_s) || !std::isfinite(cfg.tight_max_wz_ff_rad_s) ||
        !std::isfinite(cfg.tight_max_wz_rad_s) || !std::isfinite(cfg.tight_max_lat_accel_m_s2) ||
        !std::isfinite(cfg.tight_max_ax_m_s2) || !std::isfinite(cfg.tight_decel_m_s2) ||
        !std::isfinite(cfg.tight_max_awz_plan_rad_s2) || !std::isfinite(cfg.tight_max_awz_rad_s2) ||
        !std::isfinite(cfg.tight_entry_preturn_dist_m) || !std::isfinite(cfg.tight_entry_align_tol_deg) ||
        !std::isfinite(cfg.tight_exit_clear_p5_dist_m) || !std::isfinite(cfg.tight_circle_a_ecc_m) ||
        !std::isfinite(cfg.tight_circle_b_ecc_m) || !std::isfinite(cfg.tight_exit_speed_m_s)) {
        return Status::kNonFiniteValue;
    }
    const bool valid_mode =
        (cfg.curve_mode == PoleSlalomCurveMode::kLegacyWide ||
         cfg.curve_mode == PoleSlalomCurveMode::kTightTangent);
    if (!(valid_mode &&
          cfg.search_speed_m_s > 0.0 && cfg.slalom_cruise_speed_m_s > 0.0 &&
          cfg.slalom_lateral_offset_m >= 0.25 && cfg.slalom_lateral_offset_m <= 0.70 &&
          cfg.pole_pitch_m > 0.4 && cfg.path_ds_m > 0.005 &&
          cfg.min_pole_votes >= 1 && cfg.min_confirmed_poles_to_start >= 2 &&
          (cfg.default_l_turn_sign == 1 || cfg.default_l_turn_sign == -1) &&
          (cfg.first_weave_sign == 1 || cfg.first_weave_sign == -1) &&
          cfg.tight_pole_radius_m >= 0.26 && cfg.tight_pole_radius_m <= 0.50 &&
          cfg.tight_corner_radius_m >= 0.28 && cfg.tight_corner_radius_m <= 0.55 &&
          cfg.tight_xy_smooth_sigma_m >= 0.0 && cfg.tight_xy_smooth_sigma_m <= 0.25 &&
          cfg.tight_yaw_smooth_sigma_m >= 0.0 && cfg.tight_yaw_smooth_sigma_m <= 0.35 &&
          cfg.tight_heading_gain >= 0.0 && cfg.tight_heading_gain <= 1.5 &&
          cfg.tight_heading_max_dev_deg >= 15.0 && cfg.tight_heading_max_dev_deg <= 90.0 &&
          cfg.tight_yaw_lookahead_m >= 0.0 && cfg.tight_yaw_lookahead_m <= 0.15 &&
          cfg.tight_cruise_speed_m_s > 0.0 && cfg.tight_cruise_speed_m_s <= 1.0 &&
          cfg.tight_max_vx_fwd_m_s > 0.0 && cfg.tight_max_vx_fwd_m_s <= 1.0 &&
          cfg.tight_max_vy_ff_m_s > 0.0 && cfg.tight_max_vy_ff_m_s <= 1.0 &&
          cfg.tight_max_vy_m_s > 0.0 && cfg.tight_max_vy_m_s <= 1.0 &&
          cfg.tight_max_wz_ff_rad_s > 0.0 && cfg.tight_max_wz_ff_rad_s <= 1.0 &&
          cfg.tight_max_wz_rad_s > 0.0 && cfg.tight_max_wz_rad_s <= 1.0 &&
          cfg.tight_max_lat_accel_m_s2 > 0.0 && cfg.tight_max_ax_m_s2 > 0.0 &&
          cfg.tight_decel_m_s2 > 0.0 && cfg.tight_max_awz_plan_rad_s2 > 0.0 &&
          cfg.tight_max_awz_rad_s2 > 0.0 &&
          cfg.tight_entry_preturn_dist_m >= 0.15 && cfg.tight_entry_preturn_dist_m <= 1.50 &&
          cfg.tight_entry_align_tol_deg >= 1.0 && cfg.tight_entry_align_tol_deg <= 45.0 &&
          cfg.tight_exit_clear_p5_dist_m >= 0.45 && cfg.tight_exit_clear_p5_dist_m <= 1.00 &&
          cfg.tight_circle_a_ecc_m >= 0.0 && cfg.tight_circle_a_ecc_m <= 0.115 &&
          cfg.tight_circle_b_ecc_m >= 0.0 && cfg.tight_circle_b_ecc_m <= 0.115 &&
          cfg.tight_exit_speed_m_s >= 0.0 && cfg.tight_exit_speed_m_s <= 0.80)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

PoleSlalomSkillFSM::PoleSlalomSkillFSM() noexcept {
    configure(PoleSlalomFsmConfig{});
}

PoleSlalomSkillFSM::PoleSlalomSkillFSM(const PoleSlalomFsmConfig& cfg) noexcept {
    configure(cfg);
}

Status PoleSlalomSkillFSM::configure(const PoleSlalomFsmConfig& cfg) noexcept {
    const Status st = validate_pole_slalom_fsm_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    tracker_.configure(cfg_.tracker);
    reset();
    return Status::kOk;
}

void PoleSlalomSkillFSM::reset() noexcept {
    state_ = BridgeFsmState::kSearch;
    hold_reason_ = BridgeHoldReason::kNone;
    has_last_time_ = false;
    last_time_s_ = 0.0;
    has_search_origin_ = false;
    search_origin_x_ = 0.0;
    search_origin_y_ = 0.0;
    pole_map_.clear();
    l_locked_ = false;
    upstream_clear_seen_ = false;
    corner_observed_ = false;
    active_turn_sign_ = cfg_.default_l_turn_sign;
    next_pole_ = 0;
    have_previous_ = false;
    previous_xy_ = {0.0, 0.0};
    approaching_a_ = false;
    circle_a_reached_ = false;
    circle_c_reached_ = false;
    circle_b_reached_ = false;
    has_active_path_ = false;
    active_path_.points.clear();
    active_path_.speed_profile_m_s.clear();
    active_path_.total_length = 0.0;
    plan_version_ = 0;
    verify_settled_ticks_ = 0;
    turn_sign_locked_ = false;
    turn_sign_confirmed_ = false;
    turn_sign_conflict_ = false;
    turn_sign_confirmed_time_s_ = -1.0;
    turn_sign_confirmed_next_pole_ = -1;
    last_short_arm_obs_time_s_ = -1.0;
    last_short_arm_obs_dist_to_b_m_ = -1.0;
    entry_preturn_start_dist_m_ = cfg_.tight_entry_preturn_dist_m;
    entry_start_yaw_ = 0.0;
    tight_entry_aligning_at_a_ = false;
    entry_a_heading_err_deg_ = 0.0;
    has_monotone_entry_start_ = false;
    monotone_entry_start_odom_ = {0.0, 0.0};
    tracker_.reset();
}

void PoleSlalomSkillFSM::enter_hold(BridgeHoldReason reason, PoleSlalomFsmOutput& out) noexcept {
    state_ = BridgeFsmState::kHold;
    hold_reason_ = reason;
    out.vx_cmd = 0.0;
    out.vy_cmd = 0.0;
    out.wz_cmd = 0.0;
    populate_output(out);
}

void PoleSlalomSkillFSM::populate_output(PoleSlalomFsmOutput& out) const noexcept {
    out.state = state_;
    out.hold_reason = hold_reason_;
    int32_t conf = 0;
    for (const auto& p : pole_map_) {
        if (p.votes >= cfg_.min_pole_votes) {
            ++conf;
        }
    }
    out.confirmed_pole_count = conf;
    out.corner_observed = corner_observed_;
    out.circle_a_reached = circle_a_reached_;
    out.circle_c_reached = circle_c_reached_;
    out.circle_b_reached = circle_b_reached_;
    out.skill_completed = (state_ == BridgeFsmState::kNext);
    out.plan_version = plan_version_;
    out.circle_a_odom = circle_a_odom_;
    out.circle_c_odom = circle_c_odom_;
    out.circle_b_odom = circle_b_odom_;
    out.estimated_poles_odom = est_poles_odom_;
    out.next_pole = next_pole_;
    out.approaching_a = approaching_a_;
    out.turn_sign_confirmed = turn_sign_confirmed_;
    out.turn_sign_confirmed_time_s = turn_sign_confirmed_time_s_;
    out.turn_sign_confirmed_next_pole = turn_sign_confirmed_next_pole_;
    out.last_short_arm_obs_time_s = last_short_arm_obs_time_s_;
    out.last_short_arm_obs_dist_to_b_m = last_short_arm_obs_dist_to_b_m_;
    out.entry_a_heading_err_deg = entry_a_heading_err_deg_;
}

bool PoleSlalomSkillFSM::update_pole_map(
    double sim_time_s,
    const LegOdomState& odom,
    const PoleSlalomDetectionResult& det) noexcept {
    if (det.is_duplicate_frame || det.num_poles <= 0) {
        return false;
    }
    if (det.upstream_clear_verified) {
        upstream_clear_seen_ = true;
    }
    const double yaw = quat_to_yaw(odom.quat_odom_body_wxyz);
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    const double rx = odom.pos_odom[0];
    const double ry = odom.pos_odom[1];

    bool significant_shift = false;
    for (int32_t i = 0; i < det.num_poles && i < static_cast<int32_t>(kMaxDetectedPoles); ++i) {
        const auto& dp = det.poles[static_cast<std::size_t>(i)];
        if (!dp.valid) {
            continue;
        }
        const double px_o = rx + cy * dp.center_bg[0] - sy * dp.center_bg[1];
        const double py_o = ry + sy * dp.center_bg[0] + cy * dp.center_bg[1];
        if (!std::isfinite(px_o) || !std::isfinite(py_o)) {
            continue;
        }

        int32_t best_idx = -1;
        double best_d = cfg_.pole_assoc_dist_m;
        for (std::size_t j = 0; j < pole_map_.size(); ++j) {
            const double d = std::hypot(px_o - pole_map_[j].x, py_o - pole_map_[j].y);
            if (d < best_d) {
                best_d = d;
                best_idx = static_cast<int32_t>(j);
            }
        }
        if (best_idx >= 0) {
            auto& tp = pole_map_[static_cast<std::size_t>(best_idx)];
            double a = cfg_.pole_ema_alpha;
            if (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent &&
                circle_c_reached_ && next_pole_ < 5) {
                // Accelerate post-C P4/P5 convergence during the ~1.3 s co-visibility window
                a = ((sim_time_s - tp.last_seen_s) > 1.0) ? 0.45 : std::max(a, 0.35);
            }
            tp.x = (1.0 - a) * tp.x + a * px_o;
            tp.y = (1.0 - a) * tp.y + a * py_o;
            ++tp.votes;
            tp.last_seen_s = sim_time_s;
            // Compare cumulative shift since last replan (a single EMA step of 0.25*err
            // can miss 40-100 mm drifts if tested against the 35 mm single-step threshold).
            const double cum_shift = std::hypot(tp.x - tp.plan_x, tp.y - tp.plan_y);
            if (tp.votes == cfg_.min_pole_votes ||
                (tp.votes > cfg_.min_pole_votes &&
                 cum_shift > std::min(cfg_.replan_pole_shift_thresh_m, 0.015))) {
                tp.plan_x = tp.x;
                tp.plan_y = tp.y;
                significant_shift = true;
            }
        } else if (pole_map_.size() < 24) {
            pole_map_.push_back(TrackedPole{px_o, py_o, px_o, py_o, 1, sim_time_s});
        }
    }
    return significant_shift;
}

bool PoleSlalomSkillFSM::reconstruct_l_array_and_circles(const LegOdomState& odom) noexcept {
    std::vector<Eigen::Vector2d> conf;
    for (const auto& p : pole_map_) {
        if (p.votes >= cfg_.min_pole_votes) {
            conf.emplace_back(p.x, p.y);
        }
    }
    if (static_cast<int32_t>(conf.size()) < cfg_.min_confirmed_poles_to_start) {
        return false;
    }

    const double pitch = cfg_.pole_pitch_m;
    const double pitch_lo = pitch - 0.14;
    const double pitch_hi = pitch + 0.14;

    if (!l_locked_) {
        // Initial lock: find a pair/chain spaced by ~0.90m oriented away from the robot
        const Eigen::Vector2d r_pos(odom.pos_odom[0], odom.pos_odom[1]);
        const double ryaw = quat_to_yaw(odom.quat_odom_body_wxyz);
        const Eigen::Vector2d r_fwd(std::cos(ryaw), std::sin(ryaw));

        int32_t best_a = -1, best_b = -1;
        double best_score = -1e9;
        for (std::size_t i = 0; i < conf.size(); ++i) {
            for (std::size_t j = 0; j < conf.size(); ++j) {
                if (i == j) continue;
                const Eigen::Vector2d v = conf[j] - conf[i];
                const double d = v.norm();
                if (d < pitch_lo || d > pitch_hi) continue;
                const Eigen::Vector2d u = v / d;
                // Prefer arm direction aligned with robot forward heading and nearest start pole
                const double align = u.dot(r_fwd);
                if (align < 0.35) continue;
                const double score = align * 2.0 - (conf[i] - r_pos).norm();
                if (score > best_score) {
                    best_score = score;
                    best_a = static_cast<int32_t>(i);
                    best_b = static_cast<int32_t>(j);
                }
            }
        }
        if (best_a < 0) {
            return false;
        }
        Eigen::Vector2d u_long = (conf[best_b] - conf[best_a]).normalized();
        // Find all confirmed poles collinear along this arm and pick the most upstream one as P0
        std::vector<Eigen::Vector2d> arm_pts;
        for (const auto& pt : conf) {
            const Eigen::Vector2d d = pt - conf[best_a];
            const double lat = std::abs(-u_long.y() * d.x() + u_long.x() * d.y());
            if (lat <= 0.16) {
                arm_pts.push_back(pt);
            }
        }
        std::sort(arm_pts.begin(), arm_pts.end(), [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
            return a.dot(u_long) < b.dot(u_long);
        });
        if (arm_pts.size() >= 2) {
            u_long = (arm_pts.back() - arm_pts.front()).normalized();
        }
        const Eigen::Vector2d p0 = arm_pts.front();
        long_arm_yaw_odom_ = std::atan2(u_long.y(), u_long.x());
        active_turn_sign_ = cfg_.default_l_turn_sign;
        short_arm_yaw_odom_ = wrap_angle(long_arm_yaw_odom_ + active_turn_sign_ * 0.5 * kPi);

        const Eigen::Vector2d u_short(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
        for (int k = 0; k < 4; ++k) {
            const Eigen::Vector2d pk = p0 + static_cast<double>(k) * pitch * u_long;
            est_poles_odom_[static_cast<std::size_t>(k)] = {pk.x(), pk.y()};
        }
        const Eigen::Vector2d p3(est_poles_odom_[3][0], est_poles_odom_[3][1]);
        for (int k = 1; k <= 2; ++k) {
            const Eigen::Vector2d pk = p3 + static_cast<double>(k) * pitch * u_short;
            est_poles_odom_[static_cast<std::size_t>(3 + k)] = {pk.x(), pk.y()};
        }
        l_locked_ = true;
    }

    // Dynamic rolling upstream shift: NEVER permanently deadlock P0 on a wrong pole!
    // If a confirmed pole appears ~1 pitch upstream of current P0 (before Circle C is reached), shift slots forward!
    const Eigen::Vector2d u_long_cur(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
    if (!circle_c_reached_) {
        const Eigen::Vector2d p0_cur(est_poles_odom_[0][0], est_poles_odom_[0][1]);
        const Eigen::Vector2d p_up_pred = p0_cur - pitch * u_long_cur;
        for (const auto& pt : conf) {
            if ((pt - p_up_pred).norm() < 0.24) {
                // A newly discovered upstream slot invalidates progress on the old indexing.
                circle_a_reached_ = false;
                next_pole_ = 0;
                have_previous_ = false;
                for (int k = 0; k < 4; ++k) {
                    const Eigen::Vector2d pk = pt + static_cast<double>(k) * pitch * u_long_cur;
                    est_poles_odom_[static_cast<std::size_t>(k)] = {pk.x(), pk.y()};
                }
                const Eigen::Vector2d u_s(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
                const Eigen::Vector2d p3_n(est_poles_odom_[3][0], est_poles_odom_[3][1]);
                est_poles_odom_[4] = {p3_n.x() + pitch * u_s.x(), p3_n.y() + pitch * u_s.y()};
                est_poles_odom_[5] = {p3_n.x() + 2.0 * pitch * u_s.x(), p3_n.y() + 2.0 * pitch * u_s.y()};
                break;
            }
        }
    }

    // Rolling update: snap any estimated pole P0..P5 to confirmed observed poles within 0.28 m,
    // and auto-detect actual short-arm turn sign if a confirmed pole appears beside the corner pole!
    const int32_t corner_slot = cfg_.entry_from_short_arm ? (cfg_.short_arm_pole_count - 1) : (cfg_.long_arm_pole_count - 1);
    const Eigen::Vector2d u_long(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
    const Eigen::Vector2d p3_cur(est_poles_odom_[static_cast<std::size_t>(corner_slot)][0],
                                 est_poles_odom_[static_cast<std::size_t>(corner_slot)][1]);
    if (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent) {
        // Codex item 2: Lock short-arm turn sign once weaving past P0 (next_pole_ >= 1) so
        // weave direction NEVER flips mid-slalom. Before P2, monitor P4 (+ P5 corroboration)
        // to confirm direction or halt safely on genuine contradiction.
        if (next_pole_ >= 1) {
            turn_sign_locked_ = true;
        }
        int32_t best_sign = 0;
        int32_t best_score = 0;
        double best_short_yaw = short_arm_yaw_odom_;
        for (const auto& tp : pole_map_) {
            if (tp.votes < cfg_.min_pole_votes) continue;
            const Eigen::Vector2d pt(tp.x, tp.y);
            const Eigen::Vector2d d3 = pt - p3_cur;
            const double dist3 = d3.norm();
            if (dist3 >= pitch_lo && dist3 <= pitch_hi) {
                const double cross = u_long.x() * d3.y() - u_long.y() * d3.x();
                const double dot = u_long.dot(d3);
                if (std::abs(dot) < 0.25 && std::abs(cross) > 0.65) {
                    const int32_t cand_sign = (cross > 0.0) ? 1 : -1;
                    int32_t score = tp.votes;
                    // Check P5 corroboration at ~2*pitch along same perpendicular side
                    for (const auto& tp5 : pole_map_) {
                        if (tp5.votes < cfg_.min_pole_votes) continue;
                        const Eigen::Vector2d d5(tp5.x - p3_cur.x(), tp5.y - p3_cur.y());
                        const double dist5 = d5.norm();
                        if (dist5 >= 2.0 * pitch - 0.25 && dist5 <= 2.0 * pitch + 0.25) {
                            const double c5 = u_long.x() * d5.y() - u_long.y() * d5.x();
                            const double dot5 = u_long.dot(d5);
                            if (std::abs(dot5) < 0.35 && c5 * static_cast<double>(cand_sign) > 1.40) {
                                score += 2;
                                break;
                            }
                        }
                    }
                    if (score > best_score) {
                        best_score = score;
                        best_sign = cand_sign;
                        best_short_yaw = std::atan2(d3.y(), d3.x());
                    }
                }
            }
        }
        if (best_sign != 0) {
            if (!turn_sign_locked_) {
                const bool sign_changed = (best_sign != active_turn_sign_);
                active_turn_sign_ = best_sign;
                corner_observed_ = true;
                short_arm_yaw_odom_ = best_short_yaw;
                if (sign_changed) {
                    // Immediately re-project P4/P5 slots along updated short arm even if P3 isn't directly snapped yet
                    const Eigen::Vector2d u_s_new(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
                    est_poles_odom_[4] = {p3_cur.x() + pitch * u_s_new.x(), p3_cur.y() + pitch * u_s_new.y()};
                    est_poles_odom_[5] = {p3_cur.x() + 2.0 * pitch * u_s_new.x(), p3_cur.y() + 2.0 * pitch * u_s_new.y()};
                }
                if (!turn_sign_confirmed_) {
                    turn_sign_confirmed_ = true;
                    turn_sign_confirmed_time_s_ = last_time_s_;
                    turn_sign_confirmed_next_pole_ = next_pole_;
                }
            } else if (best_sign == active_turn_sign_) {
                corner_observed_ = true;
                short_arm_yaw_odom_ = best_short_yaw;
                if (!turn_sign_confirmed_) {
                    turn_sign_confirmed_ = true;
                    turn_sign_confirmed_time_s_ = last_time_s_;
                    turn_sign_confirmed_next_pole_ = next_pole_;
                }
            } else if (best_score >= 3 && !circle_c_reached_) {
                // Strong contradicting short-arm evidence after weave already started:
                // NEVER flip weave direction online; flag conflict for safe HOLD!
                turn_sign_conflict_ = true;
            }
        }
    } else {
        for (const auto& pt : conf) {
            // Check if pt is a short-arm pole at ~0.90m +/- 90 deg from P3
            const Eigen::Vector2d d3 = pt - p3_cur;
            const double dist3 = d3.norm();
            if (dist3 >= pitch_lo && dist3 <= pitch_hi) {
                const double cross = u_long.x() * d3.y() - u_long.y() * d3.x();
                const double dot = u_long.dot(d3);
                if (std::abs(dot) < 0.25 && std::abs(cross) > 0.65) {
                    active_turn_sign_ = (cross > 0.0) ? 1 : -1;
                    corner_observed_ = true;
                    short_arm_yaw_odom_ = std::atan2(d3.y(), d3.x());
                    if (!turn_sign_confirmed_) {
                        turn_sign_confirmed_ = true;
                        turn_sign_confirmed_time_s_ = last_time_s_;
                        turn_sign_confirmed_next_pole_ = next_pole_;
                    }
                }
            }
        }
    }

    // Update each pole slot P0..P5 from matching confirmed poles.
    // Once Circle C is reached, freeze P0..P3 and Circle A/C while continuing
    // to refine P4, P5, short-arm heading and Circle B from head-on observations.
    const int k_start = circle_c_reached_ ? 4 : 0;
    bool snapped_p4 = false;
    bool snapped_p5 = false;
    const Eigen::Vector2d u_short(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
    for (int k = k_start; k < 6; ++k) {
        const Eigen::Vector2d pred(est_poles_odom_[static_cast<std::size_t>(k)][0],
                                   est_poles_odom_[static_cast<std::size_t>(k)][1]);
        double best_d = 0.26;
        int32_t best_i = -1;
        for (std::size_t i = 0; i < conf.size(); ++i) {
            const double d = (conf[i] - pred).norm();
            if (d < best_d) {
                best_d = d;
                best_i = static_cast<int32_t>(i);
            }
        }
        if (best_i >= 0) {
            est_poles_odom_[static_cast<std::size_t>(k)] = {conf[best_i].x(), conf[best_i].y()};
            if (k == 3) {
                // Re-project P4 and P5 cleanly from updated corner P3 if not yet observed directly
                const Eigen::Vector2d p3_new(est_poles_odom_[3][0], est_poles_odom_[3][1]);
                est_poles_odom_[4] = {p3_new.x() + pitch * u_short.x(), p3_new.y() + pitch * u_short.y()};
                est_poles_odom_[5] = {p3_new.x() + 2.0 * pitch * u_short.x(), p3_new.y() + 2.0 * pitch * u_short.y()};
            } else if (k == 4) {
                snapped_p4 = true;
            } else if (k == 5) {
                snapped_p5 = true;
            }
        }
    }
    if (snapped_p4 && snapped_p5) {
        const Eigen::Vector2d d45(
            est_poles_odom_[5][0] - est_poles_odom_[4][0],
            est_poles_odom_[5][1] - est_poles_odom_[4][1]);
        if (d45.norm() >= pitch_lo && d45.norm() <= pitch_hi) {
            short_arm_yaw_odom_ = std::atan2(d45.y(), d45.x());
        }
    } else if (snapped_p4 && !snapped_p5) {
        const Eigen::Vector2d u_s_cur(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
        est_poles_odom_[5] = {
            est_poles_odom_[4][0] + pitch * u_s_cur.x(),
            est_poles_odom_[4][1] + pitch * u_s_cur.y(),
        };
    }

    // Recompute required circles A, C, B in odom
    const Eigen::Vector2d u_short_fin(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
    const Eigen::Vector2d p0(est_poles_odom_[0][0], est_poles_odom_[0][1]);
    const Eigen::Vector2d p3(est_poles_odom_[3][0], est_poles_odom_[3][1]);
    const Eigen::Vector2d p5(est_poles_odom_[5][0], est_poles_odom_[5][1]);
    const double off = cfg_.required_circle_offset_m;
    if (!circle_c_reached_) {
        const Eigen::Vector2d ca = p0 - off * u_long;
        const Eigen::Vector2d diag_out = (u_long - u_short_fin).normalized();
        const Eigen::Vector2d cc = p3 + off * diag_out;
        circle_a_odom_ = {ca.x(), ca.y()};
        circle_c_odom_ = {cc.x(), cc.y()};
    }
    const Eigen::Vector2d cb = p5 + off * u_short_fin;
    circle_b_odom_ = {cb.x(), cb.y()};
    if (snapped_p4 || snapped_p5) {
        last_short_arm_obs_time_s_ = last_time_s_;
        last_short_arm_obs_dist_to_b_m_ = std::hypot(
            odom.pos_odom[0] - circle_b_odom_[0],
            odom.pos_odom[1] - circle_b_odom_[1]);
    }
    return true;
}

// Evaluate both samples against the same current post estimate so a map
// refinement alone cannot generate a crossing. The corner uses the bisector.
bool PoleSlalomSkillFSM::track_passages(double x, double y) noexcept {
    const Eigen::Vector2d now(x, y);
    const Eigen::Vector2d prev(previous_xy_[0], previous_xy_[1]);
    previous_xy_ = {x, y};
    auto near = [&](const std::array<double, 2>& point, double extra) {
        return std::hypot(x - point[0], y - point[1]) <= cfg_.required_circle_hit_tol_m + extra;
    };
    if (next_pole_ == 0 && near(circle_a_odom_, 0.0)) {
        circle_a_reached_ = true;
    }
    if (next_pole_ == 3 && circle_a_reached_ && near(circle_c_odom_, 0.08)) {
        circle_c_reached_ = true;
    }

    if (have_previous_ && next_pole_ < 6) {
        const auto& pole = est_poles_odom_[static_cast<std::size_t>(next_pole_)];
        const Eigen::Vector2d p(pole[0], pole[1]);
        const Eigen::Vector2d u(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
        const Eigen::Vector2d v(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
        Eigen::Vector2d tangent = (next_pole_ < 3) ? u : v;
        if (next_pole_ == 3) {
            tangent = (u + v).normalized();
        }
        const double a = (prev - p).dot(tangent);
        const double b = (now - p).dot(tangent);
        if ((a < 0.0 && b >= 0.0) || (a >= 0.0 && b >= 0.0 && b <= 0.18)) {
            if (!circle_a_reached_ || (next_pole_ >= 3 && !circle_c_reached_)) {
                return false;
            }
            const Eigen::Vector2d crossing =
                (a < 0.0) ? Eigen::Vector2d(prev - p - (a / (b - a)) * (now - prev))
                          : Eigen::Vector2d(now - p);
            const double side = tangent.x() * crossing.y() - tangent.y() * crossing.x();
            const int sign = active_turn_sign_ * (next_pole_ < 3 ? cfg_.first_weave_sign : 1);
            if (side * sign * ((next_pole_ % 2) ? -1 : 1) <= 0.05) {
                return false;
            }
            ++next_pole_;
        }
    }
    have_previous_ = true;
    if (next_pole_ == 6 && near(circle_b_odom_, 0.10)) {
        circle_b_reached_ = true;
    }
    return true;
}

bool PoleSlalomSkillFSM::compute_tight_entry_heading_at_a(double& out_psi_at_a) const noexcept {
    const Eigen::Vector2d u_long(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
    const Eigen::Vector2d n_long(-u_long.y(), u_long.x());
    const int32_t s_long = active_turn_sign_ * cfg_.first_weave_sign;
    const Eigen::Vector2d ca =
        Eigen::Vector2d(circle_a_odom_[0], circle_a_odom_[1]) +
        (static_cast<double>(s_long) * cfg_.tight_circle_a_ecc_m) * n_long;
    const Eigen::Vector2d p0(est_poles_odom_[0][0], est_poles_odom_[0][1]);
    const int32_t spin0 = -s_long;
    Eigen::Vector2d t_in_0{};
    if (!compute_point_to_circle_tangent(ca, p0, cfg_.tight_pole_radius_m, spin0, true, t_in_0)) {
        return false;
    }
    const double raw_yaw = std::atan2(t_in_0.y() - ca.y(), t_in_0.x() - ca.x());
    const double rel = wrap_angle(raw_yaw - long_arm_yaw_odom_);
    const double max_dev = cfg_.tight_heading_max_dev_deg * (kPi / 180.0);
    out_psi_at_a = wrap_angle(
        long_arm_yaw_odom_ + std::clamp(cfg_.tight_heading_gain * rel, -max_dev, max_dev));
    return true;
}

bool PoleSlalomSkillFSM::build_tight_entry_to_a_path(const LegOdomState& odom) noexcept {
    const Eigen::Vector2d r_pos(odom.pos_odom[0], odom.pos_odom[1]);
    const Eigen::Vector2d ca(circle_a_odom_[0], circle_a_odom_[1]);
    const double dist = (ca - r_pos).norm();
    if (dist < 0.04) {
        return false;
    }
    double psi_at_a = long_arm_yaw_odom_;
    if (!compute_tight_entry_heading_at_a(psi_at_a)) {
        return false;
    }

    // Build straight position path r_pos -> Circle A with smooth quintic pre-turn over the
    // final entry_preturn_start_dist_m_ meters so robot reaches Circle A aligned to psi_at_a!
    Path2D seg{};
    if (generate_straight_path(r_pos, ca, cfg_.path_ds_m, seg, true, entry_start_yaw_, psi_at_a) != Status::kOk ||
        seg.points.size() < 2) {
        return false;
    }
    const double pre_dist = std::max(0.18, entry_preturn_start_dist_m_);
    const double settle_lead = std::min(0.08, 0.25 * pre_dist);
    const double eff_span = std::max(0.10, pre_dist - settle_lead);
    std::vector<double> s_vec(seg.points.size(), 0.0);
    std::vector<double> tan_unw(seg.points.size(), 0.0);
    std::vector<double> head_unw(seg.points.size(), 0.0);
    const double dyaw_total = wrap_angle(psi_at_a - entry_start_yaw_);
    for (std::size_t i = 0; i < seg.points.size(); ++i) {
        auto& pt = seg.points[i];
        const double d_rem = std::max(0.0, seg.total_length - pt.s);
        // Complete quintic pre-turn slightly before Circle A center so yaw settles within <=5 deg on arrival
        const double u = std::clamp(1.0 - (d_rem - settle_lead) / eff_span, 0.0, 1.0);
        const double h_unw = entry_start_yaw_ + dyaw_total * quintic_smooth(u);
        pt.heading_yaw = wrap_angle(h_unw);
        s_vec[i] = pt.s;
        tan_unw[i] = pt.tangent_yaw;
        head_unw[i] = h_unw;
    }
    // Coupled speed profile during A-entry: slows forward motion automatically if pre-turn
    // is short, ensuring heading reaches psi_at_a before arriving at Circle A!
    compute_coupled_speed_profile(
        s_vec, tan_unw, head_unw,
        std::min(cfg_.tight_cruise_speed_m_s, 0.48),
        cfg_.tight_max_lat_accel_m_s2,
        std::min(cfg_.tight_max_wz_ff_rad_s, 0.74),
        0.24,  // allow modest lateral speed during pre-turn alignment onto Circle A
        cfg_.tight_max_ax_m_s2,
        cfg_.tight_decel_m_s2,
        cfg_.tight_max_awz_plan_rad_s2,
        0.32,  // fly-through speed into Circle A when aligned
        seg.speed_profile_m_s);

    active_path_ = std::move(seg);
    has_active_path_ = true;
    ++plan_version_;

    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = std::min(cfg_.tight_cruise_speed_m_s, 0.48);
    tcfg.max_vx_fwd_m_s = cfg_.tight_max_vx_fwd_m_s;
    tcfg.max_vy_ff_m_s = 0.24;
    tcfg.max_vy_m_s = cfg_.tight_max_vy_m_s;
    tcfg.max_wz_rad_s = cfg_.tight_max_wz_rad_s;
    tcfg.max_lat_accel_m_s2 = cfg_.tight_max_lat_accel_m_s2;
    tcfg.max_ax_m_s2 = cfg_.tight_max_ax_m_s2;
    tcfg.max_ay_m_s2 = 1.50;
    tcfg.decel_m_s2 = cfg_.tight_decel_m_s2;
    tcfg.max_awz_rad_s2 = cfg_.tight_max_awz_rad_s2;
    tcfg.lookahead_min_m = 0.035;
    tcfg.lookahead_max_m = 0.055;
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tcfg.goal_pos_tol_m = 0.08;
    tcfg.goal_yaw_tol_rad = std::max(0.08, cfg_.tight_entry_align_tol_deg * (kPi / 180.0));
    tracker_.configure(tcfg);
    tracker_.set_path(active_path_);
    return true;
}

bool PoleSlalomSkillFSM::build_entry_to_a_path(const LegOdomState& odom) noexcept {
    if (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent) {
        return build_tight_entry_to_a_path(odom);
    }
    const Eigen::Vector2d r_pos(odom.pos_odom[0], odom.pos_odom[1]);
    const Eigen::Vector2d ca(circle_a_odom_[0], circle_a_odom_[1]);
    const Eigen::Vector2d u_long(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
    const Eigen::Vector2d n_long(-u_long.y(), u_long.x());
    if ((ca - r_pos).norm() < 0.04) {
        return false;
    }
    const double s_long = static_cast<double>(active_turn_sign_ * cfg_.first_weave_sign);
    const Eigen::Vector2d out0 = s_long * cfg_.slalom_lateral_offset_m * n_long;
    // Curve smoothly through Circle A while beginning the outward turn around P0 so
    // forward momentum never carries the robot straight toward P0 upon exiting Circle A.
    std::vector<Eigen::Vector2d> wps;
    wps.reserve(4);
    wps.push_back(r_pos);
    if ((ca - r_pos).norm() > 0.30) {
        wps.push_back(0.5 * (r_pos + ca));
    }
    wps.push_back(ca);
    wps.push_back(ca + 0.10 * u_long + 0.34 * out0);
    Path2D seg{};
    if (generate_catmull_rom_path(
            wps, cfg_.path_ds_m, seg, false, long_arm_yaw_odom_, 0.5) != Status::kOk ||
        seg.points.size() < 3) {
        return false;
    }
    const double max_dev = cfg_.heading_max_dev_deg * (kPi / 180.0);
    for (auto& pt : seg.points) {
        const double rel_t = wrap_angle(pt.tangent_yaw - long_arm_yaw_odom_);
        pt.heading_yaw = wrap_angle(
            long_arm_yaw_odom_ + std::clamp(0.50 * rel_t, -max_dev, max_dev));
    }
    active_path_ = std::move(seg);
    has_active_path_ = true;
    ++plan_version_;
    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = std::min(cfg_.slalom_cruise_speed_m_s, 0.44);
    tcfg.max_vx_fwd_m_s = std::max(tcfg.max_vx_fwd_m_s, 0.54);
    tcfg.max_lat_accel_m_s2 = std::max(tcfg.max_lat_accel_m_s2, 0.41);
    tcfg.lookahead_max_m = 0.06;
    tcfg.decel_m_s2 = std::max(tcfg.decel_m_s2, 0.90);
    tcfg.max_wz_rad_s = std::max(tcfg.max_wz_rad_s, 0.85);
    tcfg.max_awz_rad_s2 = std::max(tcfg.max_awz_rad_s2, 2.40);
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tcfg.max_ax_m_s2 = std::max(tcfg.max_ax_m_s2, 3.5);
    tcfg.goal_pos_tol_m = 0.08;
    tracker_.configure(tcfg);
    tracker_.set_path(active_path_);
    return true;
}

bool PoleSlalomSkillFSM::build_slalom_spline_path(
    const LegOdomState& odom,
    bool preserve_progress) noexcept {
    if (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent) {
        return build_tight_slalom_path(odom, preserve_progress);
    }
    return build_legacy_slalom_spline_path(odom, preserve_progress);
}

bool PoleSlalomSkillFSM::build_tight_slalom_path(
    const LegOdomState& odom,
    bool preserve_progress) noexcept {
    const Eigen::Vector2d r_pos(odom.pos_odom[0], odom.pos_odom[1]);
    const Eigen::Vector2d u_long(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
    const Eigen::Vector2d n_long(-u_long.y(), u_long.x());
    const Eigen::Vector2d u_short(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
    const Eigen::Vector2d n_short(-u_short.y(), u_short.x());

    std::array<Eigen::Vector2d, 6> poles{};
    for (int k = 0; k < 6; ++k) {
        poles[static_cast<std::size_t>(k)] = Eigen::Vector2d(
            est_poles_odom_[static_cast<std::size_t>(k)][0],
            est_poles_odom_[static_cast<std::size_t>(k)][1]);
    }
    const Eigen::Vector2d ca(circle_a_odom_[0], circle_a_odom_[1]);
    const Eigen::Vector2d cc(circle_c_odom_[0], circle_c_odom_[1]);
    const Eigen::Vector2d cb(circle_b_odom_[0], circle_b_odom_[1]);

    const double r_p = cfg_.tight_pole_radius_m;
    const double r_c = cfg_.tight_corner_radius_m;
    std::array<double, 6> radii = {r_p, r_p, r_p, r_c, r_p, r_p};
    if (circle_c_reached_) {
        // After Circle C, P0..P3 are frozen while P4/P5 snap to fresh D435i observations.
        // If accumulated long-arm odom drift compresses ||P4 - P3||, gracefully tighten the
        // already-passed P3 arc radius so the P3->P4 internal bitangent stays feasible and
        // fresh P4/P5/B updates are never dropped.
        const double d34 = (poles[4] - poles[3]).norm();
        if (std::isfinite(d34) && d34 > 0.62 && d34 <= radii[3] + radii[4] + 0.04) {
            radii[3] = std::clamp(d34 - radii[4] - 0.04, 0.26, r_c);
        }
    }
    const int32_t s_long = active_turn_sign_ * cfg_.first_weave_sign;
    const int32_t s_short = active_turn_sign_;
    const std::array<int32_t, 6> spins = {
        -s_long, s_long, -s_long, s_short, -s_short, s_short};

    const Eigen::Vector2d ca_eff = ca + (static_cast<double>(s_long) * cfg_.tight_circle_a_ecc_m) * n_long;
    const Eigen::Vector2d cb_eff = cb - (static_cast<double>(s_short) * cfg_.tight_circle_b_ecc_m) * n_short;

    auto fail_safe = [&]() noexcept -> bool {
        if (preserve_progress && has_active_path_) {
            // Keep already-validated active_path_ rather than jumping between poles!
            return true;
        }
        return build_legacy_slalom_spline_path(odom, preserve_progress);
    };

    // 1. Construct exact internal-bitangent + circular-arc geometry on ds_fine = 5 mm grid
    constexpr double kDsFine = 0.005;
    Eigen::Vector2d t_in_0{};
    if (!compute_point_to_circle_tangent(ca_eff, poles[0], radii[0], spins[0], true, t_in_0)) {
        return fail_safe();
    }
    std::vector<Eigen::Vector2d> raw_pts;
    raw_pts.reserve(2200);
    if (cfg_.tight_monotone_entry && has_monotone_entry_start_) {
        const Eigen::Vector2d p_start(monotone_entry_start_odom_[0], monotone_entry_start_odom_[1]);
        const double along_s = (ca_eff - p_start).dot(u_long);
        if (along_s > 0.08) {
            // Strictly monotone cubic Bezier from p_start -> ca_eff tangent to (t_in_0 - ca_eff):
            // guarantees zero reverse lateral hook while arriving inside Circle A aligned with P0 tangent!
            const Eigen::Vector2d w_dir = static_cast<double>(s_long) * n_long;
            const Eigen::Vector2d u_t0 = (t_in_0 - ca_eff).normalized();
            const double y0 = (p_start - ca).dot(w_dir);
            const double y3 = (ca_eff - ca).dot(w_dir);
            const double ty = u_t0.dot(w_dir);
            const double L = along_s;
            double max_d2 = 0.45 * L;
            if (ty > 1e-3 && y3 > y0) {
                // Keep B2.y >= y0 so control polygon lateral coordinates are monotonically non-decreasing!
                max_d2 = std::min(max_d2, (y3 - y0) / ty);
            }
            const double d2_hi = std::max(0.0, max_d2);
            const double d2_lo = std::min(0.03, d2_hi);
            const double d2 = std::clamp(0.36 * L, d2_lo, d2_hi);
            const double d1_hi = std::max(0.0, 0.45 * L);
            const double d1_lo = std::min(0.04, d1_hi);
            const double d1 = std::clamp(0.38 * L, d1_lo, d1_hi);
            const Eigen::Vector2d b0 = p_start;
            const Eigen::Vector2d b1 = p_start + d1 * u_long;
            const Eigen::Vector2d b2 = ca_eff - d2 * u_t0;
            const Eigen::Vector2d b3 = ca_eff;
            const int n_bez = std::max(12, static_cast<int>(std::ceil((ca_eff - p_start).norm() / kDsFine)));
            for (int i = 0; i <= n_bez; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(n_bez);
                const double mt = 1.0 - t;
                const Eigen::Vector2d pt =
                    (mt * mt * mt) * b0 +
                    (3.0 * mt * mt * t) * b1 +
                    (3.0 * mt * t * t) * b2 +
                    (t * t * t) * b3;
                raw_pts.push_back(pt);
            }
        }
    }
    append_segment_points(ca_eff, t_in_0, kDsFine, raw_pts);

    Eigen::Vector2d t_in_cur = t_in_0;
    for (int k = 0; k < 5; ++k) {
        Eigen::Vector2d t_out_k{}, t_in_next{};
        if (!compute_internal_bitangent(
                poles[static_cast<std::size_t>(k)], radii[static_cast<std::size_t>(k)],
                spins[static_cast<std::size_t>(k)],
                poles[static_cast<std::size_t>(k + 1)], radii[static_cast<std::size_t>(k + 1)],
                spins[static_cast<std::size_t>(k + 1)],
                t_out_k, t_in_next)) {
            return fail_safe();
        }
        if (!append_arc_points(
                poles[static_cast<std::size_t>(k)], radii[static_cast<std::size_t>(k)],
                t_in_cur, t_out_k, spins[static_cast<std::size_t>(k)], kDsFine, raw_pts)) {
            return fail_safe();
        }
        append_segment_points(t_out_k, t_in_next, kDsFine, raw_pts);
        t_in_cur = t_in_next;
    }

    Eigen::Vector2d t_out_5{};
    if (!compute_point_to_circle_tangent(cb_eff, poles[5], radii[5], spins[5], false, t_out_5)) {
        return fail_safe();
    }
    if (!append_arc_points(poles[5], radii[5], t_in_cur, t_out_5, spins[5], kDsFine, raw_pts)) {
        return fail_safe();
    }
    append_segment_points(t_out_5, cb_eff, kDsFine, raw_pts);

    // Codex item 4: Delayed re-alignment past Circle B!
    // Continue straight along exit tangent through Circle B until dist(p_clear, P5) >= tight_exit_clear_p5_dist_m
    // (nominally 0.62 m, ~0.235 m past B) BEFORE turning back to short_arm_yaw_odom.
    const Eigen::Vector2d u_exit = (cb_eff - t_out_5).normalized();
    const double d_along_b = (cb_eff - poles[5]).dot(u_exit);
    const double r_perp_sq = std::max(0.0, (cb_eff - poles[5]).squaredNorm() - d_along_b * d_along_b);
    const double r_clear = std::max(cfg_.tight_exit_clear_p5_dist_m, (cb_eff - poles[5]).norm() + 0.02);
    const double d_total_clear = std::sqrt(std::max(0.0, r_clear * r_clear - r_perp_sq));
    const double d_pullout = (cfg_.tight_exit_realign_enabled || cfg_.tight_exit_speed_m_s > 0.0)
        ? std::max(0.05, d_total_clear - d_along_b)
        : 0.0;
    const Eigen::Vector2d p_clear = cb_eff + d_pullout * u_exit;
    if (d_pullout > 1e-3) {
        append_segment_points(cb_eff, p_clear, kDsFine, raw_pts);
    }

    // 2. Resample uniformly at 5 mm and apply coordinate Gaussian smoothing (sigma_xy) with A & p_clear pinned
    std::vector<double> s_u;
    std::vector<Eigen::Vector2d> xy_u;
    if (!resample_polyline_uniform(raw_pts, kDsFine, s_u, xy_u) || xy_u.size() < 10) {
        return fail_safe();
    }
    const std::size_t n_main = xy_u.size();
    const double ds_actual = s_u.back() / static_cast<double>(n_main - 1);
    std::vector<double> x0(n_main), y0(n_main);
    for (std::size_t i = 0; i < n_main; ++i) {
        x0[i] = xy_u[i].x();
        y0[i] = xy_u[i].y();
    }
    const std::vector<double> x_sm = gaussian_smooth_1d_edge(x0, ds_actual, cfg_.tight_xy_smooth_sigma_m);
    const std::vector<double> y_sm = gaussian_smooth_1d_edge(y0, ds_actual, cfg_.tight_xy_smooth_sigma_m);

    std::vector<Eigen::Vector2d> main_fin(n_main);
    for (std::size_t i = 0; i < n_main; ++i) {
        const double ws = quintic_smooth(s_u[i] / 0.24);
        const double we = quintic_smooth((s_u.back() - s_u[i]) / 0.24);
        const double wp = ws * we;
        main_fin[i] = Eigen::Vector2d(
            x0[i] + wp * (x_sm[i] - x0[i]),
            y0[i] + wp * (y_sm[i] - y0[i]));
    }
    std::vector<double> s_main;
    std::vector<Eigen::Vector2d> xy_main;
    if (!resample_polyline_uniform(main_fin, kDsFine, s_main, xy_main) || xy_main.size() < 10) {
        return fail_safe();
    }

    // 3. Geometric feasibility & safety margin verification on 5 mm curve
    double min_a_dist = 1e9;
    double min_c_dist = 1e9;
    double min_b_dist = 1e9;
    double s_c_closest = 0.5 * s_main.back();
    double min_pole_clr = 1e9;
    for (std::size_t i = 0; i < xy_main.size(); ++i) {
        min_a_dist = std::min(min_a_dist, (xy_main[i] - ca).norm());
        const double dc = (xy_main[i] - cc).norm();
        if (dc < min_c_dist) {
            min_c_dist = dc;
            s_c_closest = s_main[i];
        }
        min_b_dist = std::min(min_b_dist, (xy_main[i] - cb).norm());
        for (int k = 0; k < 6; ++k) {
            min_pole_clr = std::min(min_pole_clr, (xy_main[i] - poles[static_cast<std::size_t>(k)]).norm());
        }
    }
    // Enforce >= 0.27 m center-to-pole clearance, <= 0.14 m Circle A/C/B entry (keeping >= 15-35 mm inside R=150 mm)
    const double max_a_dist = std::min(0.135, std::max(0.06, cfg_.tight_circle_a_ecc_m + 0.035));
    const double max_b_dist = std::min(0.135, std::max(0.06, cfg_.tight_circle_b_ecc_m + 0.035));
    if (min_pole_clr < 0.27 || min_a_dist > max_a_dist || min_c_dist > 0.14 || min_b_dist > max_b_dist) {
        return fail_safe();
    }

    // 4. Tangent angles, unwrapped Gaussian heading smoothing (sigma_yaw), +-60 deg protective guard
    const std::size_t nm = xy_main.size();
    const double ds_m_main = s_main.back() / static_cast<double>(nm - 1);
    std::vector<double> tan_main(nm, 0.0);
    for (std::size_t i = 0; i < nm; ++i) {
        Eigen::Vector2d d;
        if (i == 0) d = xy_main[1] - xy_main[0];
        else if (i + 1 == nm) d = xy_main[nm - 1] - xy_main[nm - 2];
        else d = xy_main[i + 1] - xy_main[i - 1];
        tan_main[i] = (d.norm() > 1e-12) ? std::atan2(d.y(), d.x()) : long_arm_yaw_odom_;
    }
    std::vector<double> tan_unw_main(nm, 0.0);
    tan_unw_main[0] = tan_main[0];
    for (std::size_t i = 1; i < nm; ++i) {
        tan_unw_main[i] = tan_unw_main[i - 1] + wrap_angle(tan_main[i] - tan_main[i - 1]);
    }
    const std::vector<double> psi_sm = gaussian_smooth_1d_edge(
        tan_unw_main, ds_m_main, cfg_.tight_yaw_smooth_sigma_m);

    // Smoothly transitioning local arm axis across corner P3 (for +-60 deg protective guard)
    const double dyaw_arm = wrap_angle(short_arm_yaw_odom_ - long_arm_yaw_odom_);
    const double max_dev = cfg_.tight_heading_max_dev_deg * (kPi / 180.0);
    std::vector<double> head_unw_main(nm, 0.0);
    for (std::size_t i = 0; i < nm; ++i) {
        const double u_arm = cubic_smooth((s_main[i] - (s_c_closest - 0.55)) / 1.10);
        const double arm_axis = long_arm_yaw_odom_ + u_arm * dyaw_arm;
        const double rel = wrap_angle(psi_sm[i] - arm_axis);
        const double h_clamped = arm_axis + std::clamp(cfg_.tight_heading_gain * rel, -max_dev, max_dev);
        if (i == 0) {
            head_unw_main[i] = h_clamped;
        } else {
            head_unw_main[i] = head_unw_main[i - 1] + wrap_angle(h_clamped - head_unw_main[i - 1]);
        }
    }
    // Optional extra yaw lookahead (default 0.0 m; PathTracker already has L_d lookahead)
    if (cfg_.tight_yaw_lookahead_m > 1e-4) {
        const std::size_t shift = static_cast<std::size_t>(std::llround(cfg_.tight_yaw_lookahead_m / ds_m_main));
        std::vector<double> shifted(nm, 0.0);
        for (std::size_t i = 0; i < nm; ++i) {
            shifted[i] = head_unw_main[std::min(nm - 1, i + shift)];
        }
        head_unw_main = std::move(shifted);
    }

    // 5. Append delayed post-B re-alignment glide (ONLY after dist(pos, P5) >= 0.62 m!)
    std::vector<double> s_all = s_main;
    std::vector<Eigen::Vector2d> xy_all = xy_main;
    std::vector<double> tan_unw_all = tan_unw_main;
    std::vector<double> head_unw_all = head_unw_main;

    if (cfg_.tight_exit_realign_enabled) {
        const Eigen::Vector2d p_start_realign = xy_all.back();
        const double s_start_realign = s_all.back();
        const double h_start_realign = head_unw_all.back();
        const double h_target_realign =
            h_start_realign + wrap_angle(short_arm_yaw_odom_ - h_start_realign);

        const double along_clear = (p_start_realign - poles[5]).dot(u_short);
        const double lat_clear = (p_start_realign - poles[5]).dot(n_short);
        const Eigen::Vector2d p_end =
            poles[5] + std::max(r_clear + 0.06, along_clear + 0.08) * u_short + (0.30 * lat_clear) * n_short;
        const double glide_len = (p_end - p_start_realign).norm();
        if (glide_len > 0.02) {
            const double glide_tan = std::atan2(p_end.y() - p_start_realign.y(), p_end.x() - p_start_realign.x());
            const double glide_tan_unw =
                tan_unw_all.back() + wrap_angle(glide_tan - tan_unw_all.back());
            const int n_g = std::max(6, static_cast<int>(std::ceil(glide_len / kDsFine)));
            for (int j = 1; j <= n_g; ++j) {
                const double u = static_cast<double>(j) / static_cast<double>(n_g);
                const Eigen::Vector2d pt = (1.0 - u) * p_start_realign + u * p_end;
                s_all.push_back(s_start_realign + u * glide_len);
                xy_all.push_back(pt);
                tan_unw_all.push_back(glide_tan_unw);
                head_unw_all.push_back(h_start_realign + (h_target_realign - h_start_realign) * quintic_smooth(u));
            }
        }
    }

    // 6. Jointly coupled forward-backward speed profile on 5 mm fine grid
    std::vector<double> v_fine;
    const double v_exit_end = cfg_.tight_exit_realign_enabled ? 0.0 : cfg_.tight_exit_speed_m_s;
    compute_coupled_speed_profile(
        s_all, tan_unw_all, head_unw_all,
        cfg_.tight_cruise_speed_m_s,
        cfg_.tight_max_lat_accel_m_s2,
        cfg_.tight_max_wz_ff_rad_s,
        cfg_.tight_max_vy_ff_m_s,
        cfg_.tight_max_ax_m_s2,
        cfg_.tight_decel_m_s2,
        cfg_.tight_max_awz_plan_rad_s2,
        v_exit_end,
        v_fine);

    // 7. Build Path2D resampled at cfg_.path_ds_m (with curvature & speed_profile_m_s)
    const double total_len = s_all.back();
    const std::size_t n_fine = s_all.size();
    std::vector<double> kappa_fine(n_fine, 0.0);
    for (std::size_t i = 0; i < n_fine; ++i) {
        if (i == 0) {
            const double ds = std::max(1e-6, s_all[1] - s_all[0]);
            kappa_fine[i] = (tan_unw_all[1] - tan_unw_all[0]) / ds;
        } else if (i + 1 == n_fine) {
            const double ds = std::max(1e-6, s_all[n_fine - 1] - s_all[n_fine - 2]);
            kappa_fine[i] = (tan_unw_all[n_fine - 1] - tan_unw_all[n_fine - 2]) / ds;
        } else {
            const double ds = std::max(1e-6, s_all[i + 1] - s_all[i - 1]);
            kappa_fine[i] = (tan_unw_all[i + 1] - tan_unw_all[i - 1]) / ds;
        }
    }

    const std::size_t n_out = std::max<std::size_t>(
        4, static_cast<std::size_t>(std::ceil(total_len / cfg_.path_ds_m)));
    Path2D cand{};
    cand.points.reserve(n_out + 1);
    cand.speed_profile_m_s.reserve(n_out + 1);
    std::size_t j = 0;
    double max_abs_k = 0.0;
    for (std::size_t i = 0; i <= n_out; ++i) {
        const double sq = (static_cast<double>(i) / static_cast<double>(n_out)) * total_len;
        while (j + 2 < n_fine && s_all[j + 1] < sq) {
            ++j;
        }
        const double dseg = s_all[j + 1] - s_all[j];
        const double a = (dseg > 1e-12) ? std::clamp((sq - s_all[j]) / dseg, 0.0, 1.0) : 0.0;
        PathPoint2D pt{};
        pt.x = (1.0 - a) * xy_all[j].x() + a * xy_all[j + 1].x();
        pt.y = (1.0 - a) * xy_all[j].y() + a * xy_all[j + 1].y();
        pt.s = sq;
        pt.tangent_yaw = wrap_angle(tan_unw_all[j] + a * (tan_unw_all[j + 1] - tan_unw_all[j]));
        pt.heading_yaw = wrap_angle(head_unw_all[j] + a * (head_unw_all[j + 1] - head_unw_all[j]));
        pt.curvature = kappa_fine[j] + a * (kappa_fine[j + 1] - kappa_fine[j]);
        max_abs_k = std::max(max_abs_k, std::abs(pt.curvature));
        cand.points.push_back(pt);
        cand.speed_profile_m_s.push_back(v_fine[j] + a * (v_fine[j + 1] - v_fine[j]));
    }
    cand.total_length = cand.points.back().s;
    cand.max_abs_curvature = max_abs_k;
    if (validate_path2d(cand) != Status::kOk) {
        return fail_safe();
    }

    // 8. Mid-slalom replan continuity check & progress preservation (NEVER trim past Circle A before circle_a_reached_!)
    const bool allow_trim = preserve_progress && (circle_a_reached_ || (cfg_.tight_monotone_entry && has_monotone_entry_start_));
    if (allow_trim) {
        std::size_t best_k = 0;
        double best_d = 1e9;
        for (std::size_t k = 0; k < cand.points.size(); ++k) {
            const double d = std::hypot(cand.points[k].x - r_pos.x(), cand.points[k].y - r_pos.y());
            if (d < best_d) {
                best_d = d;
                best_k = k;
            }
        }
        if (has_active_path_ && best_d > 0.25) {
            // Sudden pole jump: keep already-validated active_path_!
            return true;
        }
        if (!circle_a_reached_) {
            // Never trim past Circle A before circle_a_reached_ is confirmed!
            std::size_t a_k = 0;
            double best_a_d = 1e9;
            for (std::size_t k = 0; k < cand.points.size(); ++k) {
                const double da = std::hypot(cand.points[k].x - ca_eff.x(), cand.points[k].y - ca_eff.y());
                if (da < best_a_d) {
                    best_a_d = da;
                    a_k = k;
                }
            }
            best_k = std::min(best_k, a_k);
        }
        if (best_k > 0 && best_k + 3 < cand.points.size()) {
            Path2D trimmed{};
            const double s0 = cand.points[best_k].s;
            trimmed.points.reserve(cand.points.size() - best_k);
            trimmed.speed_profile_m_s.reserve(cand.points.size() - best_k);
            double trim_max_k = 0.0;
            for (std::size_t k = best_k; k < cand.points.size(); ++k) {
                PathPoint2D pt = cand.points[k];
                pt.s -= s0;
                trim_max_k = std::max(trim_max_k, std::abs(pt.curvature));
                trimmed.points.push_back(pt);
                trimmed.speed_profile_m_s.push_back(cand.speed_profile_m_s[k]);
            }
            trimmed.total_length = trimmed.points.back().s;
            trimmed.max_abs_curvature = trim_max_k;
            cand = std::move(trimmed);
        }
    }

    // 9. Configure independent PathTracker envelope (bypassing legacy std::max lower-bound floor!)
    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = cfg_.tight_cruise_speed_m_s;
    tcfg.max_vx_fwd_m_s = cfg_.tight_max_vx_fwd_m_s;
    tcfg.max_vy_ff_m_s = cfg_.tight_max_vy_ff_m_s;
    tcfg.max_vy_m_s = cfg_.tight_max_vy_m_s;
    tcfg.max_wz_rad_s = cfg_.tight_max_wz_rad_s;
    tcfg.max_lat_accel_m_s2 = cfg_.tight_max_lat_accel_m_s2;
    tcfg.max_ax_m_s2 = cfg_.tight_max_ax_m_s2;
    tcfg.max_ay_m_s2 = 1.50;
    tcfg.decel_m_s2 = cfg_.tight_decel_m_s2;
    tcfg.max_awz_rad_s2 = cfg_.tight_max_awz_rad_s2;
    tcfg.lookahead_min_m = 0.035;
    tcfg.lookahead_max_m = 0.055;
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tcfg.goal_pos_tol_m = 0.04;
    tcfg.goal_yaw_tol_rad = 0.08;

    active_path_ = std::move(cand);
    has_active_path_ = true;
    ++plan_version_;
    tracker_.configure(tcfg);
    if (allow_trim) {
        tracker_.update_path_in_place(active_path_);
    } else {
        tracker_.set_path(active_path_);
    }
    return true;
}

bool PoleSlalomSkillFSM::build_legacy_slalom_spline_path(
    const LegOdomState& odom,
    bool preserve_progress) noexcept {
    const Eigen::Vector2d u_long(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
    const Eigen::Vector2d n_long(-u_long.y(), u_long.x());
    const Eigen::Vector2d u_short(std::cos(short_arm_yaw_odom_), std::sin(short_arm_yaw_odom_));
    const Eigen::Vector2d n_short(-u_short.y(), u_short.x());

    // Smooth high-curvature circular-arc S-curve:
    // Each pole is wrapped by a continuous circular arc (radius ~w) with NO right-angle
    // corners and NO perpendicular sideways wall segments, giving fast forward carving
    // with generous swept-foot clearance around every pole.
    const double w = cfg_.slalom_lateral_offset_m;
    // Choose initial weave sign so P2->P3 transitions smoothly outside corner P3 through Circle C!
    const double s_long = static_cast<double>(active_turn_sign_ * cfg_.first_weave_sign);
    const double s_short = static_cast<double>(active_turn_sign_);

    const Eigen::Vector2d r_pos(odom.pos_odom[0], odom.pos_odom[1]);
    const Eigen::Vector2d p0(est_poles_odom_[0][0], est_poles_odom_[0][1]);
    const Eigen::Vector2d p1(est_poles_odom_[1][0], est_poles_odom_[1][1]);
    const Eigen::Vector2d p2(est_poles_odom_[2][0], est_poles_odom_[2][1]);
    const Eigen::Vector2d p3(est_poles_odom_[3][0], est_poles_odom_[3][1]);
    const Eigen::Vector2d p4(est_poles_odom_[4][0], est_poles_odom_[4][1]);
    const Eigen::Vector2d p5(est_poles_odom_[5][0], est_poles_odom_[5][1]);
    const Eigen::Vector2d ca(circle_a_odom_[0], circle_a_odom_[1]);
    const Eigen::Vector2d cc(circle_c_odom_[0], circle_c_odom_[1]);
    const Eigen::Vector2d cb(circle_b_odom_[0], circle_b_odom_[1]);
    // Anchor the short-arm gap midpoints to the freshly observed short-arm posts (P4, P5)
    // so accumulated long-arm odom drift along u_short does not pull wp8/wp10 backward.
    const Eigen::Vector2d p3_short = p4 - cfg_.pole_pitch_m * u_short;

    std::vector<Eigen::Vector2d> wps;
    wps.reserve(32);
    if (!preserve_progress && !circle_a_reached_ && (r_pos - ca).norm() > 0.12) {
        wps.push_back(r_pos);
    }
    wps.push_back(ca);

    const double mid_shift = 0.04 * cfg_.pole_pitch_m;
    const Eigen::Vector2d diag_out = (u_long - u_short).normalized();

    // Smooth circular-arc helper around each pole: three points lying on a smooth arc of
    // radius ~w (w=0.550 m, arc_in=0.21 m, arc_out=0.24 m) so the spline curves cleanly
    // around every pole with generous upstream FR_foot & rear-leg clearance and no right-angle hooks.
    const double arc_in = 0.21;
    const double arc_out = 0.24;
    const double arc_lat = 0.90;  // cos(26 deg) = 0.90 -> smooth constant-radius circular arc
    auto arc_around = [&](const Eigen::Vector2d& pole,
                          const Eigen::Vector2d& outward_vec,
                          const Eigen::Vector2d& tangent) {
        wps.push_back(pole - arc_in * tangent + arc_lat * outward_vec);
        wps.push_back(pole + outward_vec);
        wps.push_back(pole + arc_out * tangent + arc_lat * outward_vec);
    };

    const Eigen::Vector2d out0 = s_long * w * n_long;
    const Eigen::Vector2d out1 = -s_long * w * n_long;
    const Eigen::Vector2d out2 = s_long * w * n_long;
    const Eigen::Vector2d out4 = s_short * w * n_short;
    const Eigen::Vector2d out5 = -s_short * (w + 0.015) * n_short;

    // Smooth wide curved launch out of Circle A around P0 (carves cleanly outboard of P0)
    wps.push_back(ca + 0.04 * u_long + 0.62 * out0);
    arc_around(p0, out0, u_long);
    wps.push_back(0.5 * (p0 + p1) + mid_shift * u_long);
    arc_around(p1, out1, u_long);
    wps.push_back(0.5 * (p1 + p2) + mid_shift * u_long);
    arc_around(p2, out2, u_long);
    wps.push_back(0.5 * (p2 + p3) + mid_shift * u_long);

    // Smooth outer circular arc around corner P3 passing cleanly inside Circle C (150 mm)
    // while keeping generous outer-foot margin inside elevated L-platform edges (+0.75 m past P3).
    const double w_c = std::min(w, 0.50);
    wps.push_back(p3 - arc_in * u_long - s_long * (arc_lat * w) * n_long);
    wps.push_back(p3 - s_long * w * n_long);
    const Eigen::Vector2d wp_c_mid = cc + 0.03 * diag_out;
    wps.push_back(wp_c_mid);
    wps.push_back(p3 + w_c * u_long);
    wps.push_back(p3_short + arc_out * u_short + (arc_lat * w) * u_long);

    wps.push_back(0.5 * (p3_short + p4) + mid_shift * u_short);
    arc_around(p4, out4, u_short);
    wps.push_back(0.5 * (p4 + p5) + mid_shift * u_short);
    arc_around(p5, out5, u_short);

    // Smooth wide J-arc past P5 so the trailing leg clears P5 cleanly before curving into Circle B
    const Eigen::Vector2d goal = cb + 0.080 * u_short;
    wps.push_back(p5 + 0.46 * u_short + 0.78 * out5);
    wps.push_back(cb + 0.075 * u_short + 0.38 * out5);
    wps.push_back(goal);

    Path2D spline{};
    const Status st = generate_catmull_rom_path(
        wps, cfg_.path_ds_m, spline, false, long_arm_yaw_odom_, 0.5);
    if (st != Status::kOk || spline.points.size() < 4) {
        return false;
    }

    // Assign smooth tangent-following heading schedule with corner pre-yaw:
    // - On both arms, smoothly steer the nose toward the local curve tangent (clamped to
    //   heading_max_dev_deg so upcoming poles stay inside D435i's +-44.4 deg half-FOV).
    // - Across the corner arc around P3, blend smoothly from long_arm_yaw to short_arm_yaw
    //   while fading the tangent-lead term cleanly to avoid any heading discontinuity.
    double s_corner = 0.5 * spline.total_length;
    double best_c_d = 1e9;
    for (const auto& pt : spline.points) {
        const double d = std::hypot(pt.x - wp_c_mid.x(), pt.y - wp_c_mid.y());
        if (d < best_c_d) {
            best_c_d = d;
            s_corner = pt.s;
        }
    }
    const double dyaw = wrap_angle(short_arm_yaw_odom_ - long_arm_yaw_odom_);
    const double max_dev = cfg_.heading_max_dev_deg * (kPi / 180.0);
    const double pre_yaw_rad = cfg_.corner_pre_yaw_deg * (kPi / 180.0);
    const double pre_dist = std::max(0.25, cfg_.corner_pre_yaw_dist_m);
    const double post_dist = 0.50;
    const double target_at_c = (dyaw >= 0.0 ? 1.0 : -1.0) * std::max(pre_yaw_rad, 0.50 * std::abs(dyaw));
    for (auto& pt : spline.points) {
        double base_yaw = long_arm_yaw_odom_;
        if (pt.s < s_corner - pre_dist) {
            const double rel_t = wrap_angle(pt.tangent_yaw - long_arm_yaw_odom_);
            const double fade = std::clamp((s_corner - pre_dist - pt.s) / 0.25, 0.0, 1.0);
            base_yaw = wrap_angle(
                long_arm_yaw_odom_ + fade * std::clamp(cfg_.heading_tangent_gain * rel_t, -max_dev, max_dev));
        } else if (pt.s <= s_corner) {
            const double u = (pt.s - (s_corner - pre_dist)) / pre_dist;
            const double s_curve = u * u * (3.0 - 2.0 * u);
            base_yaw = wrap_angle(long_arm_yaw_odom_ + s_curve * target_at_c);
        } else if (pt.s <= s_corner + post_dist) {
            const double u = (pt.s - s_corner) / post_dist;
            const double s_curve = u * u * (3.0 - 2.0 * u);
            base_yaw = wrap_angle(long_arm_yaw_odom_ + target_at_c + s_curve * (dyaw - target_at_c));
        } else {
            const double rel_t = wrap_angle(pt.tangent_yaw - short_arm_yaw_odom_);
            const double fade_in = std::clamp((pt.s - (s_corner + post_dist)) / 0.25, 0.0, 1.0);
            const double fade_end = std::clamp((spline.total_length - pt.s) / 0.12, 0.0, 1.0);
            base_yaw = wrap_angle(
                short_arm_yaw_odom_ +
                fade_in * fade_end * std::clamp(cfg_.heading_tangent_gain * rel_t, -max_dev, max_dev));
        }
        pt.heading_yaw = base_yaw;
    }

    active_path_ = std::move(spline);
    has_active_path_ = true;
    ++plan_version_;

    PathTrackerConfig tcfg = cfg_.tracker;
    // Fast, fluid S-arc carving balanced with policy.onnx corner stability (zero falls/holds):
    tcfg.cruise_speed_m_s = std::max(cfg_.slalom_cruise_speed_m_s, 0.50);
    tcfg.max_vx_fwd_m_s = std::max(tcfg.max_vx_fwd_m_s, 0.56);
    tcfg.max_lat_accel_m_s2 = std::max(tcfg.max_lat_accel_m_s2, 0.41);
    tcfg.lookahead_max_m = 0.06;
    tcfg.decel_m_s2 = std::max(tcfg.decel_m_s2, 0.90);
    tcfg.max_vy_m_s = std::max(tcfg.max_vy_m_s, 0.30);
    tcfg.max_vy_ff_m_s = std::max(tcfg.max_vy_ff_m_s, 0.29);
    tcfg.max_wz_rad_s = std::max(tcfg.max_wz_rad_s, 0.85);
    tcfg.max_awz_rad_s2 = std::max(tcfg.max_awz_rad_s2, 2.40);
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tcfg.max_ax_m_s2 = std::max(tcfg.max_ax_m_s2, 3.0);
    tcfg.max_ay_m_s2 = std::max(tcfg.max_ay_m_s2, 2.0);
    tracker_.configure(tcfg);
    tracker_.set_path(active_path_);
    // CRITICAL (Carbon P0): NEVER trim Circle A out of the path before circle_a_reached_ is true!
    if (preserve_progress && circle_a_reached_) {
        // Advance tracker projection near current robot pose without losing monotonic progress
        // (PathTracker projects within window; calling set_path on full spline starting near A is fine
        // only if we slice from nearest point ahead of current pose!)
        std::size_t best_k = 0;
        double best_d = 1e9;
        for (std::size_t k = 0; k < active_path_.points.size(); ++k) {
            const double d = std::hypot(
                active_path_.points[k].x - r_pos.x(), active_path_.points[k].y - r_pos.y());
            if (d < best_d) {
                best_d = d;
                best_k = k;
            }
        }
        if (best_k > 0 && best_k + 3 < active_path_.points.size()) {
            Path2D trimmed{};
            const double s0 = active_path_.points[best_k].s;
            trimmed.points.reserve(active_path_.points.size() - best_k);
            for (std::size_t k = best_k; k < active_path_.points.size(); ++k) {
                PathPoint2D pt = active_path_.points[k];
                pt.s -= s0;
                trimmed.points.push_back(pt);
            }
            trimmed.total_length = trimmed.points.back().s;
            active_path_ = std::move(trimmed);
            tracker_.set_path(active_path_);
        }
    }
    return true;
}

bool PoleSlalomSkillFSM::build_search_path(double rx, double ry, double ryaw) noexcept {
    Path2D p{};
    const double x1 = rx + cfg_.search_step_m * std::cos(ryaw);
    const double y1 = ry + cfg_.search_step_m * std::sin(ryaw);
    if (generate_straight_path(
            Eigen::Vector2d(rx, ry), Eigen::Vector2d(x1, y1), cfg_.path_ds_m, p, true, ryaw, ryaw) != Status::kOk) {
        return false;
    }
    active_path_ = std::move(p);
    has_active_path_ = true;
    ++plan_version_;
    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = std::max(cfg_.search_speed_m_s, 0.44);
    tcfg.min_confidence = cfg_.min_odom_confidence;
    tracker_.configure(tcfg);
    tracker_.set_path(active_path_);
    return true;
}

Status PoleSlalomSkillFSM::step(
    double sim_time_s,
    const LegOdomState& odom_state,
    double odom_age_s,
    const std::array<double, kNumJoints>& q_joints,
    const PoleSlalomDetectionResult* det_opt,
    PoleSlalomFsmOutput& out) noexcept {
    out = PoleSlalomFsmOutput{};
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
    if (!odom_state.initialized ||
        odom_state.health == LegOdomHealth::kFault) {
        enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
        return Status::kOk;
    }
    if (odom_state.health == LegOdomHealth::kAirborne ||
        odom_state.confidence < cfg_.min_odom_confidence) {
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        populate_output(out);
        return Status::kOk;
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
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        populate_output(out);
        return Status::kOk;
    }

    const double rx = odom_state.pos_odom[0];
    const double ry = odom_state.pos_odom[1];
    const double ryaw = quat_to_yaw(odom_state.quat_odom_body_wxyz);

    // Update rolling pole map whenever a new whitelisted detection arrives
    bool pole_updated = false;
    if (det_opt != nullptr && !det_opt->is_duplicate_frame) {
        pole_updated = update_pole_map(sim_time_s, odom_state, *det_opt);
    }

    if (state_ == BridgeFsmState::kSearch) {
        if (!has_search_origin_) {
            has_search_origin_ = true;
            search_origin_x_ = rx;
            search_origin_y_ = ry;
            build_search_path(rx, ry, ryaw);
        }
        if (reconstruct_l_array_and_circles(odom_state)) {
            state_ = BridgeFsmState::kCross;
            const Eigen::Vector2d u_long(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
            const double dist_a = std::hypot(rx - circle_a_odom_[0], ry - circle_a_odom_[1]);
            const double along_a =
                (rx - circle_a_odom_[0]) * u_long.x() + (ry - circle_a_odom_[1]) * u_long.y();
            if (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent) {
                if (cfg_.tight_monotone_entry && along_a <= 0.12 && dist_a > 0.09) {
                    // Seamless monotone cubic Bezier + tangent arc directly through eccentric Circle A onto P0:
                    // zero reverse hook and zero stop-and-rotate stall at Circle A!
                    has_monotone_entry_start_ = true;
                    monotone_entry_start_odom_ = {rx, ry};
                    approaching_a_ = false;
                    tight_entry_aligning_at_a_ = false;
                    previous_xy_ = {rx, ry};
                    have_previous_ = true;
                    build_slalom_spline_path(odom_state, false);
                } else {
                    entry_preturn_start_dist_m_ =
                        std::min(cfg_.tight_entry_preturn_dist_m, std::max(0.25, dist_a));
                    entry_start_yaw_ = ryaw;
                    tight_entry_aligning_at_a_ = false;
                    double psi_at_a = long_arm_yaw_odom_;
                    const bool have_psi = compute_tight_entry_heading_at_a(psi_at_a);
                    const double yaw_err_a = have_psi ? std::abs(wrap_angle(psi_at_a - ryaw)) : 0.0;
                    const double align_tol = cfg_.tight_entry_align_tol_deg * (kPi / 180.0);
                    if (dist_a <= 0.09 && yaw_err_a <= align_tol) {
                        entry_a_heading_err_deg_ = yaw_err_a * (180.0 / kPi);
                        circle_a_reached_ = true;
                        approaching_a_ = false;
                        build_slalom_spline_path(odom_state, false);
                    } else if (dist_a <= 0.09) {
                        // Already at Circle A but heading not aligned -> finish in-place pre-turn before P0!
                        approaching_a_ = true;
                        tight_entry_aligning_at_a_ = true;
                    } else if (along_a <= 0.12 && build_entry_to_a_path(odom_state)) {
                        approaching_a_ = true;
                    } else {
                        approaching_a_ = false;
                        build_slalom_spline_path(odom_state, false);
                    }
                }
            } else {
                if (dist_a <= 0.09) {
                    circle_a_reached_ = true;
                    approaching_a_ = false;
                    build_slalom_spline_path(odom_state, false);
                } else if (along_a <= 0.12 && build_entry_to_a_path(odom_state)) {
                    approaching_a_ = true;
                } else {
                    approaching_a_ = false;
                    build_slalom_spline_path(odom_state, false);
                }
            }
        } else {
            const double moved = std::hypot(rx - search_origin_x_, ry - search_origin_y_);
            if (moved > cfg_.search_max_dist_m) {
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
        if (approaching_a_) {
            if (pole_updated) {
                if (reconstruct_l_array_and_circles(odom_state) && !tight_entry_aligning_at_a_) {
                    build_entry_to_a_path(odom_state);
                }
            }
            const double dist_a = std::hypot(rx - circle_a_odom_[0], ry - circle_a_odom_[1]);
            const Eigen::Vector2d u_long_a(std::cos(long_arm_yaw_odom_), std::sin(long_arm_yaw_odom_));
            const double along_a =
                (rx - circle_a_odom_[0]) * u_long_a.x() + (ry - circle_a_odom_[1]) * u_long_a.y();
            if (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent) {
                double psi_at_a = long_arm_yaw_odom_;
                const bool have_psi = compute_tight_entry_heading_at_a(psi_at_a);
                const double yaw_err_a = have_psi ? wrap_angle(psi_at_a - ryaw) : 0.0;
                const double align_tol = cfg_.tight_entry_align_tol_deg * (kPi / 180.0);
                const bool in_a_zone = (dist_a <= 0.11 || (along_a >= -0.02 && dist_a <= 0.13));
                if (in_a_zone || tight_entry_aligning_at_a_) {
                    if (std::abs(yaw_err_a) <= align_tol) {
                        entry_a_heading_err_deg_ = std::abs(yaw_err_a) * (180.0 / kPi);
                        circle_a_reached_ = true;
                        approaching_a_ = false;
                        tight_entry_aligning_at_a_ = false;
                        previous_xy_ = {rx, ry};
                        have_previous_ = true;
                        build_slalom_spline_path(odom_state, false);
                    } else {
                        // Codex item 1: Gated pre-turn completion at Circle A before launching past P0
                        tight_entry_aligning_at_a_ = true;
                        const double ex_o = circle_a_odom_[0] - rx;
                        const double ey_o = circle_a_odom_[1] - ry;
                        const double cy = std::cos(ryaw), sy = std::sin(ryaw);
                        out.vx_cmd = std::clamp(1.2 * (cy * ex_o + sy * ey_o), -0.10, 0.10);
                        out.vy_cmd = std::clamp(1.2 * (-sy * ex_o + cy * ey_o), -0.10, 0.10);
                        out.wz_cmd = std::clamp(
                            3.5 * yaw_err_a, -cfg_.tight_max_wz_ff_rad_s, cfg_.tight_max_wz_ff_rad_s);
                        populate_output(out);
                        return Status::kOk;
                    }
                } else {
                    TrackerOutput tout{};
                    tracker_.track(odom_state, dt, tout, odom_age_s);
                    out.tracker_out = tout;
                    out.vx_cmd = tout.vx_cmd;
                    out.vy_cmd = tout.vy_cmd;
                    out.wz_cmd = tout.wz_cmd;
                    if (tout.reached) {
                        if (std::abs(yaw_err_a) <= align_tol) {
                            entry_a_heading_err_deg_ = std::abs(yaw_err_a) * (180.0 / kPi);
                            if (dist_a <= cfg_.required_circle_hit_tol_m) {
                                circle_a_reached_ = true;
                            }
                            approaching_a_ = false;
                            previous_xy_ = {rx, ry};
                            have_previous_ = true;
                            build_slalom_spline_path(odom_state, false);
                        } else {
                            tight_entry_aligning_at_a_ = true;
                        }
                    }
                    populate_output(out);
                    return Status::kOk;
                }
            } else {
                if (dist_a <= 0.11 || (along_a >= -0.02 && dist_a <= 0.13)) {
                    circle_a_reached_ = true;
                    approaching_a_ = false;
                    previous_xy_ = {rx, ry};
                    have_previous_ = true;
                    build_slalom_spline_path(odom_state, false);
                } else {
                    TrackerOutput tout{};
                    tracker_.track(odom_state, dt, tout, odom_age_s);
                    out.tracker_out = tout;
                    out.vx_cmd = tout.vx_cmd;
                    out.vy_cmd = tout.vy_cmd;
                    out.wz_cmd = tout.wz_cmd;
                    if (tout.reached) {
                        if (dist_a <= cfg_.required_circle_hit_tol_m) {
                            circle_a_reached_ = true;
                        }
                        approaching_a_ = false;
                        previous_xy_ = {rx, ry};
                        have_previous_ = true;
                        build_slalom_spline_path(odom_state, false);
                    }
                    populate_output(out);
                    return Status::kOk;
                }
            }
        }

        if (pole_updated && next_pole_ < 5) {
            if (reconstruct_l_array_and_circles(odom_state)) {
                if (turn_sign_conflict_) {
                    enter_hold(BridgeHoldReason::kClearanceMarginInsufficient, out);
                    return Status::kOk;
                }
                build_slalom_spline_path(odom_state, true);
            }
        }
        if (!track_passages(rx, ry)) {
            enter_hold(BridgeHoldReason::kClearanceMarginInsufficient, out);
            return Status::kOk;
        }

        TrackerOutput tout{};
        tracker_.track(odom_state, dt, tout, odom_age_s);
        out.tracker_out = tout;
        out.vx_cmd = tout.vx_cmd;
        out.vy_cmd = tout.vy_cmd;
        out.wz_cmd = tout.wz_cmd;

        const bool tight_flythrough_done =
            (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent) &&
            !cfg_.tight_exit_realign_enabled &&
            cfg_.tight_exit_speed_m_s > 0.0 &&
            next_pole_ == 6 && circle_b_reached_ &&
            (tout.reached || tout.dist_to_goal_m <= 0.08);
        const bool tight_near_goal =
            (cfg_.curve_mode == PoleSlalomCurveMode::kTightTangent) &&
            (tout.tracker_status == TrackerStatus::kTracking) &&
            next_pole_ == 6 && circle_b_reached_ &&
            tout.dist_to_goal_m <= 0.045 &&
            (!cfg_.tight_exit_realign_enabled || std::abs(tout.heading_error_rad) <= 0.12);
        const bool legacy_near_goal =
            (cfg_.curve_mode == PoleSlalomCurveMode::kLegacyWide) &&
            next_pole_ == 6 && circle_b_reached_ && tout.dist_to_goal_m <= 0.035;
        if (tight_flythrough_done && tilt <= cfg_.verify_max_tilt_rad) {
            state_ = BridgeFsmState::kNext;
        } else if (tout.reached || tight_near_goal || legacy_near_goal) {
            if (next_pole_ == 6 && circle_b_reached_) {
                state_ = BridgeFsmState::kVerify;
                verify_settled_ticks_ = 0;
            } else if (tout.reached) {
                enter_hold(BridgeHoldReason::kClearanceMarginInsufficient, out);
                return Status::kOk;
            }
        }
        populate_output(out);
        return Status::kOk;
    }

    if (state_ == BridgeFsmState::kVerify) {
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        const double speed = std::hypot(odom_state.vel_body[0], odom_state.vel_body[1]);
        if (tilt <= cfg_.verify_max_tilt_rad && speed <= cfg_.verify_max_speed_m_s) {
            ++verify_settled_ticks_;
        } else {
            verify_settled_ticks_ = 0;
        }
        if (verify_settled_ticks_ >= cfg_.verify_settle_ticks) {
            state_ = BridgeFsmState::kNext;
        }
        populate_output(out);
        return Status::kOk;
    }

    populate_output(out);
    return Status::kOk;
}

}  // namespace quad_nav_core
