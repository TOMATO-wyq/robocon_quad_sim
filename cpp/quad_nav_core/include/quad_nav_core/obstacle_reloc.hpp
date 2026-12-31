#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <string>

#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

enum class RelocDofMode : int32_t {
    kFull3Dof = 0,       // Observe full (x, y, yaw) — e.g., narrow bridge, L-poles, full-width stairs/ramp/wall
    kLonAndYaw2Dof = 1,  // Observe only (longitudinal along prior axis, yaw); transverse axis preserved verbatim
};

enum class RelocStatus : int32_t {
    kIdle = 0,
    kVoting = 1,
    kAccepted = 2,
    kSkippedSmallDelta = 3,
    kRejectedOdomUnhealthy = 4,
    kRejectedHighSpeed = 5,
    kRejectedHighTilt = 6,
    kRejectedLowQuality = 7,
    kRejectedPriorSector = 8,
    kRejectedInnovationLimit = 9,
    kRejectedDuplicateStamp = 10,
};

struct Pose2D {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
};

struct ObstacleRelocConfig {
    // Odometry health & low-speed / settled gating
    double min_odom_confidence = 0.20;
    int32_t min_stance_legs = 2;
    double max_lin_speed_m_s = 0.16;
    double max_ang_speed_rad_s = 0.24;
    double max_tilt_rad = 0.22;

    // Detection quality gating
    double min_det_confidence = 0.40;
    double max_fit_rms_m = 0.040;

    // Tight frame-to-frame consistency gate (rejects single-frame jitter / moving objects)
    int32_t min_consistent_votes = 3;
    double max_vote_span_s = 1.40;
    double frame_consist_pos_m = 0.055;
    double frame_consist_yaw_deg = 2.8;

    // Generous prior-sector & drift-correction gate (pulls back real IMU/odom drift up to ±0.60m / ±20°)
    double max_drift_pos_m = 0.65;
    double max_drift_yaw_deg = 22.0;

    // Minimum meaningful correction to commit (avoids spamming micro-updates when already aligned)
    double min_commit_pos_m = 0.008;
    double min_commit_yaw_deg = 0.40;
};

struct ObstacleRelocObservation {
    double sim_time_s = 0.0;
    int32_t landmark_id = 0;
    RelocDofMode dof_mode = RelocDofMode::kFull3Dof;

    // Feature pose measured in odom frame: (fx_o, fy_o, fyaw_o)
    Pose2D feature_odom{};
    // Known static obstacle prior pose in map frame: (px_m, py_m, pyaw_m)
    Pose2D prior_map{};

    double det_confidence = 1.0;
    double fit_rms_m = 0.0;  // <= 0 if not provided
};

struct ObstacleRelocResult {
    RelocStatus status = RelocStatus::kIdle;
    bool applied = false;
    RelocDofMode dof_mode = RelocDofMode::kFull3Dof;
    int32_t landmark_id = 0;
    int32_t pending_votes = 0;
    int32_t required_votes = 3;

    // Updated (or current unchanged) map -> odom transform & body pose in map
    Pose2D T_map_odom{};
    Pose2D map_body{};

    // Applied step jump on body pose in map (zero if not applied)
    double delta_pos_m = 0.0;
    double delta_yaw_rad = 0.0;
    double delta_x_m = 0.0;
    double delta_y_m = 0.0;
};

const char* reloc_status_to_string(RelocStatus s) noexcept;
const char* reloc_dof_mode_to_string(RelocDofMode m) noexcept;

Status validate_obstacle_reloc_config(const ObstacleRelocConfig& cfg) noexcept;

// Pure mathematical helper: project a single feature observation into a proposed T_map_odom
// respecting strictly the observable DOFs (Full 3-DOF or Longitudinal+Yaw 2-DOF).
Status compute_observable_reloc_proposal(
    const Pose2D& cur_T_map_odom,
    const Pose2D& odom_body,
    const Pose2D& feature_odom,
    const Pose2D& prior_map,
    RelocDofMode dof_mode,
    Pose2D& out_proposed_T_map_odom,
    Pose2D& out_proposed_map_body) noexcept;

class ObstacleRelocalizer {
public:
    ObstacleRelocalizer() noexcept = default;
    explicit ObstacleRelocalizer(const ObstacleRelocConfig& cfg) noexcept;

    Status configure(const ObstacleRelocConfig& cfg) noexcept;
    void reset(const Pose2D& initial_T_map_odom) noexcept;
    void set_map_odom(const Pose2D& T_map_odom) noexcept;
    void clear_votes() noexcept;

    const ObstacleRelocConfig& config() const noexcept { return cfg_; }
    const Pose2D& T_map_odom() const noexcept { return T_map_odom_; }
    int32_t applied_count() const noexcept { return applied_count_; }
    int32_t pending_votes() const noexcept { return static_cast<int32_t>(votes_.size()); }

    Pose2D compose_map_body(const Pose2D& odom_body) const noexcept;
    Pose2D compose_map_body(const LegOdomState& odom_state) const noexcept;

    Status observe(
        const ObstacleRelocObservation& obs,
        const LegOdomState& odom_state,
        ObstacleRelocResult& out) noexcept;

private:
    struct VoteEntry {
        double sim_time_s = 0.0;
        int32_t landmark_id = 0;
        RelocDofMode dof_mode = RelocDofMode::kFull3Dof;
        Pose2D proposal_T_map_odom{};
        Pose2D proposal_map_body{};
    };

    ObstacleRelocConfig cfg_{};
    Pose2D T_map_odom_{};
    std::deque<VoteEntry> votes_;
    double last_obs_time_s_ = -1.0;
    double last_obs_odom_time_s_ = -1.0;
    int32_t last_obs_landmark_id_ = -1;
    int32_t applied_count_ = 0;
};

}  // namespace quad_nav_core
