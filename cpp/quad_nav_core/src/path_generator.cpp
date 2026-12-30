#include "quad_nav_core/path_generator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace quad_nav_core {

namespace {

constexpr double kMinPathLengthM = 1e-6;
constexpr double kMinDsM = 1e-4;
constexpr double kMaxSamples = 200000.0;

inline bool is_finite_scalar(double v) noexcept {
    return std::isfinite(v);
}

inline bool is_finite_vec2(const Eigen::Vector2d& v) noexcept {
    return std::isfinite(v.x()) && std::isfinite(v.y());
}

inline double quintic_blend(double u) noexcept {
    const double u2 = u * u;
    const double u3 = u2 * u;
    return u3 * (10.0 + u * (-15.0 + 6.0 * u));
}

void finalize_path_metadata(Path2D& path) noexcept {
    if (path.points.empty()) {
        path.total_length = 0.0;
        path.max_abs_curvature = 0.0;
        return;
    }
    path.total_length = path.points.back().s;
    double max_k = 0.0;
    for (const auto& pt : path.points) {
        max_k = std::max(max_k, std::abs(pt.curvature));
    }
    path.max_abs_curvature = max_k;
}

Eigen::Vector2d eval_catmull_rom_segment(
    const Eigen::Vector2d& p0,
    const Eigen::Vector2d& p1,
    const Eigen::Vector2d& p2,
    const Eigen::Vector2d& p3,
    double t0,
    double t1,
    double t2,
    double t3,
    double t) noexcept {
    const double d10 = std::max(1e-9, t1 - t0);
    const double d21 = std::max(1e-9, t2 - t1);
    const double d32 = std::max(1e-9, t3 - t2);
    const double d20 = std::max(1e-9, t2 - t0);
    const double d31 = std::max(1e-9, t3 - t1);

    const Eigen::Vector2d A1 = ((t1 - t) / d10) * p0 + ((t - t0) / d10) * p1;
    const Eigen::Vector2d A2 = ((t2 - t) / d21) * p1 + ((t - t1) / d21) * p2;
    const Eigen::Vector2d A3 = ((t3 - t) / d32) * p2 + ((t - t2) / d32) * p3;

    const Eigen::Vector2d B1 = ((t2 - t) / d20) * A1 + ((t - t0) / d20) * A2;
    const Eigen::Vector2d B2 = ((t3 - t) / d31) * A2 + ((t - t1) / d31) * A3;

    return ((t2 - t) / d21) * B1 + ((t - t1) / d21) * B2;
}

}  // namespace

double wrap_angle_rad(double angle_rad) noexcept {
    if (!std::isfinite(angle_rad)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::atan2(std::sin(angle_rad), std::cos(angle_rad));
}

double lerp_angle_rad(double a_rad, double b_rad, double alpha) noexcept {
    const double diff = wrap_angle_rad(b_rad - a_rad);
    return wrap_angle_rad(a_rad + alpha * diff);
}

double compute_quintic_scurve_peak_vy(
    double longitudinal_length_m,
    double lateral_offset_m,
    double nominal_vx_m_s) noexcept {
    if (!is_finite_scalar(longitudinal_length_m) ||
        !is_finite_scalar(lateral_offset_m) ||
        !is_finite_scalar(nominal_vx_m_s)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (longitudinal_length_m <= kMinPathLengthM || nominal_vx_m_s < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return 1.875 * std::abs(lateral_offset_m) * nominal_vx_m_s / longitudinal_length_m;
}

Status validate_path2d(const Path2D& path) noexcept {
    if (path.points.size() < 2) {
        return Status::kInvalidArgument;
    }
    if (!is_finite_scalar(path.total_length) || path.total_length <= kMinPathLengthM ||
        !is_finite_scalar(path.max_abs_curvature) || path.max_abs_curvature < 0.0) {
        return Status::kNonFiniteValue;
    }
    for (std::size_t i = 0; i < path.points.size(); ++i) {
        const auto& pt = path.points[i];
        if (!is_finite_scalar(pt.x) || !is_finite_scalar(pt.y) ||
            !is_finite_scalar(pt.s) || !is_finite_scalar(pt.tangent_yaw) ||
            !is_finite_scalar(pt.heading_yaw) || !is_finite_scalar(pt.curvature)) {
            return Status::kNonFiniteValue;
        }
        if (i == 0) {
            if (std::abs(pt.s) > 1e-6) {
                return Status::kInvalidArgument;
            }
        } else {
            if (pt.s < path.points[i - 1].s - 1e-12) {
                return Status::kInvalidArgument;
            }
        }
    }
    if (std::abs(path.points.back().s - path.total_length) > 1e-4) {
        return Status::kInvalidArgument;
    }
    if (!path.speed_profile_m_s.empty()) {
        if (path.speed_profile_m_s.size() != path.points.size()) {
            return Status::kInvalidArgument;
        }
        for (double v : path.speed_profile_m_s) {
            if (!is_finite_scalar(v) || v < 0.0) {
                return Status::kInvalidArgument;
            }
        }
    }
    return Status::kOk;
}

Status sample_path2d_at_s(
    const Path2D& path,
    double s_query,
    PathPoint2D& out_point,
    double* out_dheading_ds,
    double* out_speed_limit_m_s) noexcept {
    const Status st = validate_path2d(path);
    if (st != Status::kOk) {
        return st;
    }
    if (!is_finite_scalar(s_query)) {
        return Status::kNonFiniteValue;
    }

    const double s_clamped = std::clamp(s_query, 0.0, path.total_length);
    const auto& pts = path.points;
    const bool has_speed_prof = (path.speed_profile_m_s.size() == pts.size());

    if (s_clamped <= pts.front().s) {
        out_point = pts.front();
        if (out_dheading_ds != nullptr) {
            const double ds = pts[1].s - pts[0].s;
            *out_dheading_ds = (ds > 1e-9) ? (wrap_angle_rad(pts[1].heading_yaw - pts[0].heading_yaw) / ds) : 0.0;
        }
        if (out_speed_limit_m_s != nullptr) {
            *out_speed_limit_m_s = has_speed_prof ? path.speed_profile_m_s.front() : -1.0;
        }
        return Status::kOk;
    }
    if (s_clamped >= pts.back().s) {
        out_point = pts.back();
        if (out_dheading_ds != nullptr) {
            const std::size_t n = pts.size();
            const double ds = pts[n - 1].s - pts[n - 2].s;
            *out_dheading_ds = (ds > 1e-9) ? (wrap_angle_rad(pts[n - 1].heading_yaw - pts[n - 2].heading_yaw) / ds) : 0.0;
        }
        if (out_speed_limit_m_s != nullptr) {
            *out_speed_limit_m_s = has_speed_prof ? path.speed_profile_m_s.back() : -1.0;
        }
        return Status::kOk;
    }

    auto it = std::lower_bound(
        pts.begin(), pts.end(), s_clamped,
        [](const PathPoint2D& p, double s_val) { return p.s < s_val; });
    std::size_t hi = static_cast<std::size_t>(std::distance(pts.begin(), it));
    if (hi == 0) {
        hi = 1;
    }
    if (hi >= pts.size()) {
        hi = pts.size() - 1;
    }
    const std::size_t lo = hi - 1;

    const PathPoint2D& p0 = pts[lo];
    const PathPoint2D& p1 = pts[hi];
    const double ds = p1.s - p0.s;
    const double alpha = (ds > 1e-12) ? std::clamp((s_clamped - p0.s) / ds, 0.0, 1.0) : 0.0;

    out_point.x = p0.x + alpha * (p1.x - p0.x);
    out_point.y = p0.y + alpha * (p1.y - p0.y);
    out_point.s = s_clamped;
    out_point.tangent_yaw = lerp_angle_rad(p0.tangent_yaw, p1.tangent_yaw, alpha);
    out_point.heading_yaw = lerp_angle_rad(p0.heading_yaw, p1.heading_yaw, alpha);
    out_point.curvature = p0.curvature + alpha * (p1.curvature - p0.curvature);

    if (out_dheading_ds != nullptr) {
        *out_dheading_ds = (ds > 1e-9) ? (wrap_angle_rad(p1.heading_yaw - p0.heading_yaw) / ds) : 0.0;
    }
    if (out_speed_limit_m_s != nullptr) {
        if (has_speed_prof) {
            *out_speed_limit_m_s = path.speed_profile_m_s[lo] +
                alpha * (path.speed_profile_m_s[hi] - path.speed_profile_m_s[lo]);
        } else {
            *out_speed_limit_m_s = -1.0;
        }
    }
    return Status::kOk;
}

Status generate_straight_path(
    const Eigen::Vector2d& start_xy,
    const Eigen::Vector2d& end_xy,
    double ds_m,
    Path2D& out_path,
    bool use_custom_heading,
    double start_heading_rad,
    double end_heading_rad) noexcept {
    if (!is_finite_vec2(start_xy) || !is_finite_vec2(end_xy) || !is_finite_scalar(ds_m)) {
        return Status::kNonFiniteValue;
    }
    if (use_custom_heading && (!is_finite_scalar(start_heading_rad) || !is_finite_scalar(end_heading_rad))) {
        return Status::kNonFiniteValue;
    }
    if (ds_m < kMinDsM) {
        return Status::kInvalidArgument;
    }

    const Eigen::Vector2d delta = end_xy - start_xy;
    const double length = delta.norm();
    if (!is_finite_scalar(length) || length <= kMinPathLengthM) {
        return Status::kInvalidArgument;
    }

    const double est_steps = std::ceil(length / ds_m);
    if (!is_finite_scalar(est_steps) || est_steps > kMaxSamples) {
        return Status::kInvalidArgument;
    }
    const std::size_t num_segs = std::max<std::size_t>(1, static_cast<std::size_t>(est_steps));
    const double tangent_yaw = std::atan2(delta.y(), delta.x());
    const double h0 = use_custom_heading ? wrap_angle_rad(start_heading_rad) : tangent_yaw;
    const double h1 = use_custom_heading ? wrap_angle_rad(end_heading_rad) : tangent_yaw;

    Path2D result{};
    result.points.reserve(num_segs + 1);
    for (std::size_t i = 0; i <= num_segs; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(num_segs);
        PathPoint2D pt{};
        pt.x = start_xy.x() + u * delta.x();
        pt.y = start_xy.y() + u * delta.y();
        pt.s = u * length;
        pt.tangent_yaw = tangent_yaw;
        pt.heading_yaw = use_custom_heading ? lerp_angle_rad(h0, h1, quintic_blend(u)) : tangent_yaw;
        pt.curvature = 0.0;
        result.points.push_back(pt);
    }
    finalize_path_metadata(result);
    out_path = std::move(result);
    return Status::kOk;
}

Status generate_straight_path_from_heading(
    const Eigen::Vector2d& start_xy,
    double direction_yaw_rad,
    double length_m,
    double ds_m,
    Path2D& out_path,
    bool keep_heading_along_dir,
    double fixed_heading_rad) noexcept {
    if (!is_finite_vec2(start_xy) || !is_finite_scalar(direction_yaw_rad) ||
        !is_finite_scalar(length_m) || !is_finite_scalar(ds_m)) {
        return Status::kNonFiniteValue;
    }
    if (!keep_heading_along_dir && !is_finite_scalar(fixed_heading_rad)) {
        return Status::kNonFiniteValue;
    }
    if (length_m <= kMinPathLengthM || ds_m < kMinDsM) {
        return Status::kInvalidArgument;
    }
    const Eigen::Vector2d end_xy(
        start_xy.x() + length_m * std::cos(direction_yaw_rad),
        start_xy.y() + length_m * std::sin(direction_yaw_rad));
    return generate_straight_path(
        start_xy,
        end_xy,
        ds_m,
        out_path,
        !keep_heading_along_dir,
        fixed_heading_rad,
        fixed_heading_rad);
}

Status generate_quintic_scurve_path(
    const QuinticSCurveConfig& cfg,
    Path2D& out_path) noexcept {
    if (!is_finite_scalar(cfg.start_x) || !is_finite_scalar(cfg.start_y) ||
        !is_finite_scalar(cfg.longitudinal_length_m) || !is_finite_scalar(cfg.lateral_offset_m) ||
        !is_finite_scalar(cfg.frame_yaw_rad) || !is_finite_scalar(cfg.ds_m) ||
        !is_finite_scalar(cfg.nominal_vx_m_s) || !is_finite_scalar(cfg.max_lateral_vel_m_s)) {
        return Status::kNonFiniteValue;
    }
    if (!cfg.keep_heading_aligned_to_frame &&
        (!is_finite_scalar(cfg.start_heading_rad) || !is_finite_scalar(cfg.end_heading_rad))) {
        return Status::kNonFiniteValue;
    }
    if (cfg.longitudinal_length_m <= kMinPathLengthM ||
        cfg.ds_m < kMinDsM ||
        cfg.nominal_vx_m_s < 0.0 ||
        cfg.max_lateral_vel_m_s <= 0.0) {
        return Status::kInvalidArgument;
    }

    // Analytical peak lateral velocity check: v_y_peak = 1.875 * |Delta_y| * vx / S
    const double peak_vy = compute_quintic_scurve_peak_vy(
        cfg.longitudinal_length_m, cfg.lateral_offset_m, cfg.nominal_vx_m_s);
    if (!is_finite_scalar(peak_vy) || peak_vy > cfg.max_lateral_vel_m_s + 1e-12) {
        return Status::kInvalidArgument;
    }

    const double S = cfg.longitudinal_length_m;
    const double dy = cfg.lateral_offset_m;
    const double cf = std::cos(cfg.frame_yaw_rad);
    const double sf = std::sin(cfg.frame_yaw_rad);
    const double approx_len = std::hypot(S, dy);
    const double est_steps = std::ceil(approx_len / cfg.ds_m);
    if (!is_finite_scalar(est_steps) || est_steps > kMaxSamples) {
        return Status::kInvalidArgument;
    }

    // Oversample densely first to integrate accurate arc length, then resample at uniform arc length.
    const std::size_t dense_n = std::max<std::size_t>(200, static_cast<std::size_t>(est_steps) * 4);
    if (dense_n > static_cast<std::size_t>(kMaxSamples) * 4) {
        return Status::kInvalidArgument;
    }

    std::vector<PathPoint2D> dense;
    dense.reserve(dense_n + 1);
    double cum_s = 0.0;
    double prev_x = 0.0;
    double prev_y = 0.0;

    const double frame_yaw_wrapped = wrap_angle_rad(cfg.frame_yaw_rad);
    const double h0 = cfg.keep_heading_aligned_to_frame ? frame_yaw_wrapped : wrap_angle_rad(cfg.start_heading_rad);
    const double h1 = cfg.keep_heading_aligned_to_frame ? frame_yaw_wrapped : wrap_angle_rad(cfg.end_heading_rad);

    for (std::size_t i = 0; i <= dense_n; ++i) {
        const double u = std::clamp(static_cast<double>(i) / static_cast<double>(dense_n), 0.0, 1.0);
        const double x_loc = u * S;
        const double blend = quintic_blend(u);
        const double y_loc = dy * blend;

        // Exact analytical 1st and 2nd derivatives w.r.t. x_loc (strictly 0 at u=0 and u=1)
        const double one_m_u = 1.0 - u;
        const double dy_dx = (30.0 * dy / S) * (u * u) * (one_m_u * one_m_u);
        const double d2y_dx2 = (60.0 * dy / (S * S)) * u * one_m_u * (1.0 - 2.0 * u);

        const double denom = std::pow(1.0 + dy_dx * dy_dx, 1.5);
        const double kappa = d2y_dx2 / std::max(1e-12, denom);
        const double tangent_local = std::atan2(dy_dx, 1.0);

        const double x_o = cfg.start_x + cf * x_loc - sf * y_loc;
        const double y_o = cfg.start_y + sf * x_loc + cf * y_loc;
        if (i > 0) {
            cum_s += std::hypot(x_o - prev_x, y_o - prev_y);
        }
        prev_x = x_o;
        prev_y = y_o;

        PathPoint2D pt{};
        pt.x = x_o;
        pt.y = y_o;
        pt.s = cum_s;
        pt.tangent_yaw = wrap_angle_rad(cfg.frame_yaw_rad + tangent_local);
        pt.heading_yaw = cfg.keep_heading_aligned_to_frame ? frame_yaw_wrapped : lerp_angle_rad(h0, h1, blend);
        pt.curvature = kappa;
        dense.push_back(pt);
    }

    Path2D dense_path{};
    dense_path.points = std::move(dense);
    finalize_path_metadata(dense_path);

    const std::size_t out_segs = std::max<std::size_t>(
        2, static_cast<std::size_t>(std::ceil(dense_path.total_length / cfg.ds_m)));
    Path2D result{};
    result.points.reserve(out_segs + 1);
    for (std::size_t i = 0; i <= out_segs; ++i) {
        const double s_q = (static_cast<double>(i) / static_cast<double>(out_segs)) * dense_path.total_length;
        PathPoint2D pt{};
        const Status st = sample_path2d_at_s(dense_path, s_q, pt);
        if (st != Status::kOk) {
            return st;
        }
        result.points.push_back(pt);
    }
    // Enforce exact analytical endpoint tangent/curvature (0 curvature, frame_yaw tangent)
    result.points.front().x = dense_path.points.front().x;
    result.points.front().y = dense_path.points.front().y;
    result.points.front().s = 0.0;
    result.points.front().tangent_yaw = frame_yaw_wrapped;
    result.points.front().curvature = 0.0;
    result.points.back().x = dense_path.points.back().x;
    result.points.back().y = dense_path.points.back().y;
    result.points.back().s = dense_path.total_length;
    result.points.back().tangent_yaw = frame_yaw_wrapped;
    result.points.back().curvature = 0.0;

    finalize_path_metadata(result);
    out_path = std::move(result);
    return Status::kOk;
}

Status generate_catmull_rom_path(
    const std::vector<Eigen::Vector2d>& waypoints,
    double ds_m,
    Path2D& out_path,
    bool heading_follow_tangent,
    double fixed_heading_rad,
    double alpha) noexcept {
    if (waypoints.size() < 2) {
        return Status::kInvalidArgument;
    }
    if (!is_finite_scalar(ds_m) || !is_finite_scalar(alpha) ||
        (!heading_follow_tangent && !is_finite_scalar(fixed_heading_rad))) {
        return Status::kNonFiniteValue;
    }
    if (ds_m < kMinDsM || alpha < 0.0 || alpha > 1.0) {
        return Status::kInvalidArgument;
    }
    for (std::size_t i = 0; i < waypoints.size(); ++i) {
        if (!is_finite_vec2(waypoints[i])) {
            return Status::kNonFiniteValue;
        }
        if (i > 0 && (waypoints[i] - waypoints[i - 1]).norm() <= kMinPathLengthM) {
            return Status::kInvalidArgument;
        }
    }

    if (waypoints.size() == 2) {
        return generate_straight_path(
            waypoints[0],
            waypoints[1],
            ds_m,
            out_path,
            !heading_follow_tangent,
            fixed_heading_rad,
            fixed_heading_rad);
    }

    // Build padded control points with mirrored phantom endpoints
    const std::size_t n = waypoints.size();
    std::vector<Eigen::Vector2d> ctrl;
    ctrl.reserve(n + 2);
    ctrl.push_back(2.0 * waypoints[0] - waypoints[1]);
    for (const auto& wp : waypoints) {
        ctrl.push_back(wp);
    }
    ctrl.push_back(2.0 * waypoints[n - 1] - waypoints[n - 2]);

    std::vector<Eigen::Vector2d> dense_xy;
    dense_xy.reserve((n - 1) * 40 + 1);
    for (std::size_t seg = 0; seg + 1 < n; ++seg) {
        const Eigen::Vector2d& p0 = ctrl[seg];
        const Eigen::Vector2d& p1 = ctrl[seg + 1];
        const Eigen::Vector2d& p2 = ctrl[seg + 2];
        const Eigen::Vector2d& p3 = ctrl[seg + 3];

        const double t0 = 0.0;
        const double t1 = t0 + std::pow(std::max(1e-9, (p1 - p0).norm()), alpha);
        const double t2 = t1 + std::pow(std::max(1e-9, (p2 - p1).norm()), alpha);
        const double t3 = t2 + std::pow(std::max(1e-9, (p3 - p2).norm()), alpha);

        const double seg_chord = (p2 - p1).norm();
        const std::size_t sub = std::max<std::size_t>(
            16, std::min<std::size_t>(2000, static_cast<std::size_t>(std::ceil(seg_chord / (0.25 * ds_m)))));

        const std::size_t start_k = (seg == 0) ? 0 : 1;
        for (std::size_t k = start_k; k <= sub; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(sub);
            const double t = t1 + frac * (t2 - t1);
            dense_xy.push_back(eval_catmull_rom_segment(p0, p1, p2, p3, t0, t1, t2, t3, t));
        }
    }

    if (dense_xy.size() < 2) {
        return Status::kInvalidArgument;
    }

    // Build dense Path2D with finite-difference tangents & curvature
    const std::size_t m = dense_xy.size();
    Path2D dense_path{};
    dense_path.points.resize(m);
    double cum_s = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        if (i > 0) {
            cum_s += (dense_xy[i] - dense_xy[i - 1]).norm();
        }
        dense_path.points[i].x = dense_xy[i].x();
        dense_path.points[i].y = dense_xy[i].y();
        dense_path.points[i].s = cum_s;
    }
    if (cum_s <= kMinPathLengthM) {
        return Status::kInvalidArgument;
    }

    const double fixed_h = wrap_angle_rad(fixed_heading_rad);
    for (std::size_t i = 0; i < m; ++i) {
        Eigen::Vector2d d;
        if (i == 0) {
            d = dense_xy[1] - dense_xy[0];
        } else if (i + 1 == m) {
            d = dense_xy[m - 1] - dense_xy[m - 2];
        } else {
            d = dense_xy[i + 1] - dense_xy[i - 1];
        }
        const double ty = (d.norm() > 1e-12) ? std::atan2(d.y(), d.x()) : 0.0;
        dense_path.points[i].tangent_yaw = ty;
        dense_path.points[i].heading_yaw = heading_follow_tangent ? ty : fixed_h;
    }
    for (std::size_t i = 0; i < m; ++i) {
        if (i == 0) {
            const double ds = dense_path.points[1].s - dense_path.points[0].s;
            dense_path.points[i].curvature =
                (ds > 1e-9) ? (wrap_angle_rad(dense_path.points[1].tangent_yaw - dense_path.points[0].tangent_yaw) / ds) : 0.0;
        } else if (i + 1 == m) {
            const double ds = dense_path.points[m - 1].s - dense_path.points[m - 2].s;
            dense_path.points[i].curvature =
                (ds > 1e-9) ? (wrap_angle_rad(dense_path.points[m - 1].tangent_yaw - dense_path.points[m - 2].tangent_yaw) / ds) : 0.0;
        } else {
            const double ds = dense_path.points[i + 1].s - dense_path.points[i - 1].s;
            dense_path.points[i].curvature =
                (ds > 1e-9) ? (wrap_angle_rad(dense_path.points[i + 1].tangent_yaw - dense_path.points[i - 1].tangent_yaw) / ds) : 0.0;
        }
    }
    finalize_path_metadata(dense_path);

    const double est_out = std::ceil(dense_path.total_length / ds_m);
    if (!is_finite_scalar(est_out) || est_out > kMaxSamples) {
        return Status::kInvalidArgument;
    }
    const std::size_t out_segs = std::max<std::size_t>(2, static_cast<std::size_t>(est_out));
    Path2D result{};
    result.points.reserve(out_segs + 1);
    for (std::size_t i = 0; i <= out_segs; ++i) {
        const double s_q = (static_cast<double>(i) / static_cast<double>(out_segs)) * dense_path.total_length;
        PathPoint2D pt{};
        const Status st = sample_path2d_at_s(dense_path, s_q, pt);
        if (st != Status::kOk) {
            return st;
        }
        result.points.push_back(pt);
    }
    finalize_path_metadata(result);
    out_path = std::move(result);
    return Status::kOk;
}

Status build_path2d_from_poses(
    const std::vector<Eigen::Vector3d>& x_y_heading,
    Path2D& out_path) noexcept {
    if (x_y_heading.size() < 2) {
        return Status::kInvalidArgument;
    }
    for (const auto& p : x_y_heading) {
        if (!is_finite_scalar(p.x()) || !is_finite_scalar(p.y()) || !is_finite_scalar(p.z())) {
            return Status::kNonFiniteValue;
        }
    }

    // Filter out consecutive duplicate XY points while preserving first & last
    std::vector<Eigen::Vector3d> clean;
    clean.reserve(x_y_heading.size());
    clean.push_back(x_y_heading.front());
    for (std::size_t i = 1; i < x_y_heading.size(); ++i) {
        const double d = std::hypot(
            x_y_heading[i].x() - clean.back().x(),
            x_y_heading[i].y() - clean.back().y());
        if (d > 1e-6) {
            clean.push_back(x_y_heading[i]);
        }
    }
    if (clean.size() < 2) {
        return Status::kInvalidArgument;
    }

    const std::size_t m = clean.size();
    Path2D result{};
    result.points.resize(m);
    double cum_s = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        if (i > 0) {
            cum_s += std::hypot(clean[i].x() - clean[i - 1].x(), clean[i].y() - clean[i - 1].y());
        }
        result.points[i].x = clean[i].x();
        result.points[i].y = clean[i].y();
        result.points[i].s = cum_s;
        result.points[i].heading_yaw = wrap_angle_rad(clean[i].z());
    }
    if (cum_s <= kMinPathLengthM) {
        return Status::kInvalidArgument;
    }

    for (std::size_t i = 0; i < m; ++i) {
        double dx = 0.0;
        double dy = 0.0;
        if (i == 0) {
            dx = clean[1].x() - clean[0].x();
            dy = clean[1].y() - clean[0].y();
        } else if (i + 1 == m) {
            dx = clean[m - 1].x() - clean[m - 2].x();
            dy = clean[m - 1].y() - clean[m - 2].y();
        } else {
            dx = clean[i + 1].x() - clean[i - 1].x();
            dy = clean[i + 1].y() - clean[i - 1].y();
        }
        result.points[i].tangent_yaw = std::atan2(dy, dx);
    }
    for (std::size_t i = 0; i < m; ++i) {
        if (i == 0) {
            const double ds = result.points[1].s - result.points[0].s;
            result.points[i].curvature =
                (ds > 1e-9) ? (wrap_angle_rad(result.points[1].tangent_yaw - result.points[0].tangent_yaw) / ds) : 0.0;
        } else if (i + 1 == m) {
            const double ds = result.points[m - 1].s - result.points[m - 2].s;
            result.points[i].curvature =
                (ds > 1e-9) ? (wrap_angle_rad(result.points[m - 1].tangent_yaw - result.points[m - 2].tangent_yaw) / ds) : 0.0;
        } else {
            const double ds = result.points[i + 1].s - result.points[i - 1].s;
            result.points[i].curvature =
                (ds > 1e-9) ? (wrap_angle_rad(result.points[i + 1].tangent_yaw - result.points[i - 1].tangent_yaw) / ds) : 0.0;
        }
    }

    finalize_path_metadata(result);
    out_path = std::move(result);
    return Status::kOk;
}

}  // namespace quad_nav_core
