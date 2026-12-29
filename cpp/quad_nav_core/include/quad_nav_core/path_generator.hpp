#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Core>

#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

struct PathPoint2D {
    double x = 0.0;            // O-frame x (m)
    double y = 0.0;            // O-frame y (m)
    double s = 0.0;            // cumulative arc length from start (m)
    double tangent_yaw = 0.0;  // path tangent angle atan2(dy, dx), rad in (-pi, pi]
    double heading_yaw = 0.0;  // desired robot body heading psi*, rad in (-pi, pi]
    double curvature = 0.0;    // signed geometric curvature d(tangent_yaw)/ds (1/m)
};

struct Path2D {
    std::vector<PathPoint2D> points;
    double total_length = 0.0;
    double max_abs_curvature = 0.0;
    // Optional per-point coupled reference speed envelope (m/s).
    // Empty for legacy paths (tracker uses its standard speed scheduling unchanged).
    std::vector<double> speed_profile_m_s;
};

struct QuinticSCurveConfig {
    double start_x = 0.0;
    double start_y = 0.0;
    double longitudinal_length_m = 2.0;  // S > 0
    double lateral_offset_m = 0.20;      // Delta_y (m): +left, -right
    double frame_yaw_rad = 0.0;          // corridor forward direction in O frame
    double ds_m = 0.02;                  // nominal sampling interval (m)
    double nominal_vx_m_s = 0.40;        // nominal forward speed for peak vy check
    double max_lateral_vel_m_s = 0.35;   // analytical peak vy upper bound (> 0)
    bool keep_heading_aligned_to_frame = true;
    double start_heading_rad = 0.0;      // used when keep_heading_aligned_to_frame == false
    double end_heading_rad = 0.0;        // used when keep_heading_aligned_to_frame == false
};

double wrap_angle_rad(double angle_rad) noexcept;
double lerp_angle_rad(double a_rad, double b_rad, double alpha) noexcept;

// Analytical peak lateral speed of a quintic S-curve: v_y_peak = 1.875 * |Delta_y| * vx / S.
// Returns NaN if inputs are non-finite or S <= 0 or vx < 0.
double compute_quintic_scurve_peak_vy(
    double longitudinal_length_m,
    double lateral_offset_m,
    double nominal_vx_m_s) noexcept;

Status validate_path2d(const Path2D& path) noexcept;

// Interpolate Path2D at arc length s_query (clamped to [0, total_length]).
// Optionally computes d(heading_yaw)/ds in rad/m and optional speed profile cap (m/s, <0 if absent).
Status sample_path2d_at_s(
    const Path2D& path,
    double s_query,
    PathPoint2D& out_point,
    double* out_dheading_ds = nullptr,
    double* out_speed_limit_m_s = nullptr) noexcept;

// 1a. Straight line segment between start_xy and end_xy.
Status generate_straight_path(
    const Eigen::Vector2d& start_xy,
    const Eigen::Vector2d& end_xy,
    double ds_m,
    Path2D& out_path,
    bool use_custom_heading = false,
    double start_heading_rad = 0.0,
    double end_heading_rad = 0.0) noexcept;

// 1b. Straight line segment from start_xy along direction_yaw_rad with given length_m > 0.
Status generate_straight_path_from_heading(
    const Eigen::Vector2d& start_xy,
    double direction_yaw_rad,
    double length_m,
    double ds_m,
    Path2D& out_path,
    bool keep_heading_along_dir = true,
    double fixed_heading_rad = 0.0) noexcept;

// 2. Quintic polynomial smooth S-curve:
//    u = clip(x_local / S, 0, 1)
//    y_local(u) = Delta_y * (10*u^3 - 15*u^4 + 6*u^5)
//    Zero 1st and 2nd derivatives at both endpoints; analytically validates peak vy <= max_lateral_vel_m_s.
Status generate_quintic_scurve_path(
    const QuinticSCurveConfig& cfg,
    Path2D& out_path) noexcept;

// 3. Centripetal Catmull-Rom spline through 2D waypoints (default alpha = 0.5).
Status generate_catmull_rom_path(
    const std::vector<Eigen::Vector2d>& waypoints,
    double ds_m,
    Path2D& out_path,
    bool heading_follow_tangent = true,
    double fixed_heading_rad = 0.0,
    double alpha = 0.5) noexcept;

// Build a validated Path2D from raw (x, y, heading_yaw) poses (e.g., ROS 2 nav_msgs/Path).
Status build_path2d_from_poses(
    const std::vector<Eigen::Vector3d>& x_y_heading,
    Path2D& out_path) noexcept;

}  // namespace quad_nav_core
