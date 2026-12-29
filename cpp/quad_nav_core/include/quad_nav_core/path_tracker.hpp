#pragma once

#include <cstdint>

#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

enum class TrackerStatus : int32_t {
    kTracking = 0,
    kReached = 1,
    kNoPath = 2,
    kSafetyStopLowConfidence = 3,
    kSafetyStopTimeout = 4,
    kSafetyStopInvalidInput = 5,
    kSafetyStopTilt = 6,
};

const char* tracker_status_to_string(TrackerStatus status) noexcept;

struct PathTrackerConfig {
    // Reference velocity & lookahead scheduling
    double cruise_speed_m_s = 0.38;
    double min_approach_speed_m_s = 0.125;
    double decel_m_s2 = 0.30;
    double max_lat_accel_m_s2 = 0.30;
    double max_vy_ff_m_s = 0.24;
    double lookahead_min_m = 0.04;
    double lookahead_max_m = 0.09;
    double lookahead_vel_gain_s = 0.12;
    double proj_search_window_m = 0.80;

    // Omnidirectional decoupled PD + clamped anti-windup I gains
    double kp_xy = 2.6;
    double kd_xy = 0.15;
    double ki_xy = 0.45;
    double max_int_xy_m_s = 0.08;

    double kp_yaw = 4.2;
    double kd_yaw = 0.15;
    double ki_yaw = 0.60;
    double max_int_yaw_rad_s = 0.12;

    // Calibrated command compensation for XZ2 policy.onnx characteristics
    double vx_bias_comp_m_s = 0.0;
    double vy_bias_comp_m_s = -0.005;
    double wz_bias_comp_rad_s = 0.0;
    double min_active_cmd_norm = 0.115;  // above policy.onnx stand_vel_threshold=0.10

    // Conservative velocity & acceleration (rate-limiter) limits
    double max_vx_fwd_m_s = 0.55;
    double max_vx_bwd_m_s = 0.30;
    double max_vy_m_s = 0.30;
    double max_wz_rad_s = 0.55;
    double max_ax_m_s2 = 1.20;
    double max_ay_m_s2 = 1.00;
    double max_awz_rad_s2 = 1.80;

    // Goal tolerances & braking lead
    double goal_pos_tol_m = 0.022;
    double goal_yaw_tol_rad = 0.030;     // ~1.7 deg
    double brake_lead_time_s = 0.12;

    // Safety protection thresholds (whitelist odom health/confidence/timeout/tilt)
    double min_confidence = 0.25;
    double odom_timeout_s = 0.15;
    double max_dt_s = 0.25;
    double max_tilt_slow_rad = 0.24;     // ~13.8 deg: start scaling down speed
    double max_tilt_stop_rad = 0.45;     // ~25.8 deg: immediate zero-velocity safety stop

    // Configurable high-speed fast-gait brief-flight debounce:
    // - Why needed: Above ~0.55 m/s, policy.onnx enters a natural trot flight phase
    //   (1-2 ticks = 20-40 ms at 50 Hz) where LegOdom reports active_stance_legs == 0.
    //   Zeroing vx_cmd & prev_vx_cmd_ on every 1-2 tick flight causes sawtooth braking
    //   and caps bridge speed below 0.50 m/s.
    // - Default behavior: brief_flight_max_ticks = 0 (DISABLED), strictly preserving
    //   the Stage 3 accepted safety contract ("zero support -> immediate same-tick stop").
    // - Immediate-stop boundaries even when enabled (brief_flight_max_ticks in [1, 3]):
    //   1) consecutive unsupported ticks > brief_flight_max_ticks (e.g., >= 3 ticks when set to 2),
    //   2) true suspension / collapsed confidence (confidence < max(min_confidence, 0.15)),
    //   3) uninitialized or kFault odometry,
    //   4) abnormal attitude / falling (max(|roll|, |pitch|) > max_tilt_slow_rad),
    //   5) low speed / stationary (cruise_speed < brief_flight_min_speed_m_s or robot not cruising fast).
    int32_t brief_flight_max_ticks = 0;
    double brief_flight_min_speed_m_s = 0.45;
};

struct TrackerOutput {
    double vx_cmd = 0.0;
    double vy_cmd = 0.0;
    double wz_cmd = 0.0;
    bool reached = false;
    bool saturated = false;
    TrackerStatus tracker_status = TrackerStatus::kNoPath;
    double s_proj = 0.0;
    double s_remaining = 0.0;
    double cross_track_error_m = 0.0;
    double heading_error_rad = 0.0;
    double dist_to_goal_m = 0.0;
    double ref_x = 0.0;
    double ref_y = 0.0;
    double ref_heading_rad = 0.0;
    double ref_speed_m_s = 0.0;
};

Status validate_path_tracker_config(const PathTrackerConfig& cfg) noexcept;

// 50 Hz Omnidirectional Decoupled Path Tracker.
// STRICT WHITELIST CONTRACT: consumes ONLY Stage 2 LegOdomState and O-frame Path2D.
class PathTracker {
public:
    PathTracker() noexcept = default;
    explicit PathTracker(const PathTrackerConfig& cfg) noexcept;

    Status configure(const PathTrackerConfig& cfg) noexcept;
    void reset() noexcept;

    const PathTrackerConfig& config() const noexcept { return cfg_; }

    // Set/replace active path (resets monotonic progress & integrators on new path).
    Status set_path(const Path2D& path) noexcept;
    // Refresh active path geometry in-place without clearing anti-windup integrators
    // (used for smooth high-rate visual centerline refinement during bridge crossing).
    Status update_path_in_place(const Path2D& path) noexcept;
    bool has_path() const noexcept { return has_path_; }
    const Path2D& path() const noexcept { return active_path_; }

    // Track using previously set path.
    Status track(
        const LegOdomState& odom_state,
        double dt,
        TrackerOutput& out,
        double odom_age_s = 0.0) noexcept;

    // Track against an explicit Path2D (automatically detects path change & resets segment state).
    Status track(
        const LegOdomState& odom_state,
        const Path2D& path,
        double dt,
        TrackerOutput& out,
        double odom_age_s = 0.0) noexcept;

private:
    static uint64_t compute_path_signature(const Path2D& path) noexcept;
    void reset_integrators() noexcept;
    void emit_safety_stop(TrackerStatus reason, TrackerOutput& out) noexcept;
    double project_monotonic(const Path2D& path, double px, double py) noexcept;

    PathTrackerConfig cfg_{};
    bool has_path_ = false;
    Path2D active_path_{};
    uint64_t active_path_sig_ = 0;

    bool has_progress_ = false;
    double last_s_proj_ = 0.0;
    bool reached_ = false;

    double int_ex_o_ = 0.0;
    double int_ey_o_ = 0.0;
    double int_eyaw_ = 0.0;

    double prev_vx_cmd_ = 0.0;
    double prev_vy_cmd_ = 0.0;
    double prev_wz_cmd_ = 0.0;
    int32_t brief_flight_streak_ = 0;
};

}  // namespace quad_nav_core
