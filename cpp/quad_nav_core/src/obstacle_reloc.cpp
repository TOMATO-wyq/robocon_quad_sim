#include "quad_nav_core/obstacle_reloc.hpp"

#include <algorithm>
#include <cmath>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

inline double wrap_angle(double a) noexcept {
    return std::atan2(std::sin(a), std::cos(a));
}

inline bool is_finite_pose(const Pose2D& p) noexcept {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.yaw);
}

inline Pose2D compose_pose(const Pose2D& a, const Pose2D& b) noexcept {
    const double c = std::cos(a.yaw);
    const double s = std::sin(a.yaw);
    return Pose2D{
        a.x + c * b.x - s * b.y,
        a.y + s * b.x + c * b.y,
        wrap_angle(a.yaw + b.yaw),
    };
}

inline double quat_to_yaw(const std::array<double, 4>& q) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

inline double quat_to_tilt(const std::array<double, 4>& q) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    if (!std::isfinite(n) || n < 1e-9) {
        return kPi;
    }
    const double gz = 1.0 - 2.0 * ((x / n) * (x / n) + (y / n) * (y / n));
    return std::acos(std::clamp(gz, -1.0, 1.0));
}

inline Pose2D odom_to_pose2d(const LegOdomState& odom) noexcept {
    return Pose2D{
        odom.pos_odom[0],
        odom.pos_odom[1],
        quat_to_yaw(odom.quat_odom_body_wxyz),
    };
}

}  // namespace

const char* reloc_status_to_string(RelocStatus s) noexcept {
    switch (s) {
        case RelocStatus::kIdle: return "IDLE";
        case RelocStatus::kVoting: return "VOTING";
        case RelocStatus::kAccepted: return "ACCEPTED";
        case RelocStatus::kSkippedSmallDelta: return "ALIGNED";
        case RelocStatus::kRejectedOdomUnhealthy: return "REJECTED_ODOM_UNHEALTHY";
        case RelocStatus::kRejectedHighSpeed: return "REJECTED_HIGH_SPEED";
        case RelocStatus::kRejectedHighTilt: return "REJECTED_HIGH_TILT";
        case RelocStatus::kRejectedLowQuality: return "REJECTED_LOW_QUALITY";
        case RelocStatus::kRejectedPriorSector: return "REJECTED_PRIOR_SECTOR";
        case RelocStatus::kRejectedInnovationLimit: return "REJECTED_INNOVATION_LIMIT";
        case RelocStatus::kRejectedDuplicateStamp: return "REJECTED_DUPLICATE_STAMP";
        default: return "UNKNOWN";
    }
}

const char* reloc_dof_mode_to_string(RelocDofMode m) noexcept {
    switch (m) {
        case RelocDofMode::kFull3Dof: return "3-DOF(x,y,yaw)";
        case RelocDofMode::kLonAndYaw2Dof: return "2-DOF(s,yaw)";
        default: return "UNKNOWN";
    }
}

Status validate_obstacle_reloc_config(const ObstacleRelocConfig& cfg) noexcept {
    const double vals[] = {
        cfg.min_odom_confidence, cfg.max_lin_speed_m_s, cfg.max_ang_speed_rad_s,
        cfg.max_tilt_rad, cfg.min_det_confidence, cfg.max_fit_rms_m,
        cfg.max_vote_span_s, cfg.frame_consist_pos_m, cfg.frame_consist_yaw_deg,
        cfg.max_drift_pos_m, cfg.max_drift_yaw_deg,
        cfg.min_commit_pos_m, cfg.min_commit_yaw_deg,
    };
    for (double v : vals) {
        if (!std::isfinite(v)) {
            return Status::kNonFiniteValue;
        }
    }
    if (cfg.min_odom_confidence < 0.0 || cfg.min_odom_confidence > 1.0 ||
        cfg.min_stance_legs < 1 || cfg.min_stance_legs > 4 ||
        cfg.max_lin_speed_m_s <= 0.0 || cfg.max_ang_speed_rad_s <= 0.0 ||
        cfg.max_tilt_rad <= 0.02 || cfg.max_tilt_rad > 1.0 ||
        cfg.min_det_confidence < 0.0 || cfg.min_det_confidence > 1.0 ||
        cfg.max_fit_rms_m <= 0.0 ||
        cfg.min_consistent_votes < 1 || cfg.min_consistent_votes > 32 ||
        cfg.max_vote_span_s <= 0.0 ||
        cfg.frame_consist_pos_m <= 0.0 || cfg.frame_consist_yaw_deg <= 0.0 ||
        cfg.max_drift_pos_m <= 0.0 || cfg.max_drift_yaw_deg <= 0.0 || cfg.max_drift_yaw_deg > 90.0 ||
        cfg.min_commit_pos_m < 0.0 || cfg.min_commit_yaw_deg < 0.0) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

Status compute_observable_reloc_proposal(
    const Pose2D& cur_T_map_odom,
    const Pose2D& odom_body,
    const Pose2D& feature_odom,
    const Pose2D& prior_map,
    RelocDofMode dof_mode,
    Pose2D& out_proposed_T_map_odom,
    Pose2D& out_proposed_map_body) noexcept {
    if (!is_finite_pose(cur_T_map_odom) || !is_finite_pose(odom_body) ||
        !is_finite_pose(feature_odom) || !is_finite_pose(prior_map)) {
        return Status::kNonFiniteValue;
    }
    if (dof_mode != RelocDofMode::kFull3Dof && dof_mode != RelocDofMode::kLonAndYaw2Dof) {
        return Status::kInvalidArgument;
    }

    // 1. Full 3-DOF rigid alignment of observed feature_odom to static prior_map
    const double yaw_full = wrap_angle(prior_map.yaw - feature_odom.yaw);
    const double cf = std::cos(yaw_full);
    const double sf = std::sin(yaw_full);
    const Pose2D T_full{
        prior_map.x - (cf * feature_odom.x - sf * feature_odom.y),
        prior_map.y - (sf * feature_odom.x + cf * feature_odom.y),
        yaw_full,
    };
    const Pose2D body_full = compose_pose(T_full, odom_body);

    if (dof_mode == RelocDofMode::kFull3Dof) {
        out_proposed_T_map_odom = T_full;
        out_proposed_map_body = body_full;
        return Status::kOk;
    }

    // 2. Strictly Observable 2-DOF Projection: (longitudinal along prior axis, yaw).
    //    Unobserved transverse coordinate t_old relative to prior_map is preserved VERBATIM!
    const Pose2D body_old = compose_pose(cur_T_map_odom, odom_body);
    const double ux = std::cos(prior_map.yaw);
    const double uy = std::sin(prior_map.yaw);
    const double vx = -uy;
    const double vy = ux;

    const double s_new = (body_full.x - prior_map.x) * ux + (body_full.y - prior_map.y) * uy;
    const double t_old = (body_old.x - prior_map.x) * vx + (body_old.y - prior_map.y) * vy;

    const Pose2D body_proj{
        prior_map.x + s_new * ux + t_old * vx,
        prior_map.y + s_new * uy + t_old * vy,
        body_full.yaw,
    };

    // Recover T_proj such that T_proj * odom_body == body_proj
    const double yaw_proj = wrap_angle(body_proj.yaw - odom_body.yaw);
    const double cp = std::cos(yaw_proj);
    const double sp = std::sin(yaw_proj);
    out_proposed_T_map_odom = Pose2D{
        body_proj.x - (cp * odom_body.x - sp * odom_body.y),
        body_proj.y - (sp * odom_body.x + cp * odom_body.y),
        yaw_proj,
    };
    out_proposed_map_body = body_proj;
    return Status::kOk;
}

ObstacleRelocalizer::ObstacleRelocalizer(const ObstacleRelocConfig& cfg) noexcept {
    if (validate_obstacle_reloc_config(cfg) == Status::kOk) {
        cfg_ = cfg;
    }
}

Status ObstacleRelocalizer::configure(const ObstacleRelocConfig& cfg) noexcept {
    const Status st = validate_obstacle_reloc_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    return Status::kOk;
}

void ObstacleRelocalizer::reset(const Pose2D& initial_T_map_odom) noexcept {
    if (is_finite_pose(initial_T_map_odom)) {
        T_map_odom_ = Pose2D{
            initial_T_map_odom.x,
            initial_T_map_odom.y,
            wrap_angle(initial_T_map_odom.yaw),
        };
    } else {
        T_map_odom_ = Pose2D{};
    }
    votes_.clear();
    last_obs_time_s_ = -1.0;
    last_obs_odom_time_s_ = -1.0;
    last_obs_landmark_id_ = -1;
    applied_count_ = 0;
}

void ObstacleRelocalizer::set_map_odom(const Pose2D& T_map_odom) noexcept {
    if (is_finite_pose(T_map_odom)) {
        T_map_odom_ = Pose2D{T_map_odom.x, T_map_odom.y, wrap_angle(T_map_odom.yaw)};
        votes_.clear();
    }
}

void ObstacleRelocalizer::clear_votes() noexcept {
    votes_.clear();
}

Pose2D ObstacleRelocalizer::compose_map_body(const Pose2D& odom_body) const noexcept {
    return compose_pose(T_map_odom_, odom_body);
}

Pose2D ObstacleRelocalizer::compose_map_body(const LegOdomState& odom_state) const noexcept {
    return compose_pose(T_map_odom_, odom_to_pose2d(odom_state));
}

Status ObstacleRelocalizer::observe(
    const ObstacleRelocObservation& obs,
    const LegOdomState& odom_state,
    ObstacleRelocResult& out) noexcept {
    out = ObstacleRelocResult{};
    out.dof_mode = obs.dof_mode;
    out.landmark_id = obs.landmark_id;
    out.required_votes = cfg_.min_consistent_votes;
    out.T_map_odom = T_map_odom_;

    if (!std::isfinite(obs.det_confidence) ||
        !std::isfinite(obs.fit_rms_m) ||
        !is_finite_pose(obs.feature_odom) || !is_finite_pose(obs.prior_map)) {
        return Status::kNonFiniteValue;
    }

    const Pose2D op = odom_to_pose2d(odom_state);
    if (!is_finite_pose(op)) {
        return Status::kNonFiniteValue;
    }
    const Pose2D body_old = compose_pose(T_map_odom_, op);
    out.map_body = body_old;
    out.pending_votes = static_cast<int32_t>(votes_.size());

    // Gate 0: Strict positive finite timestamp, zero-tolerance future-stamp, & sub-ms/same-odom-tick guard.
    // Unconditionally reject zero, negative, or non-finite odom/observation clocks BEFORE any voting.
    if (!std::isfinite(odom_state.sim_time_s) || odom_state.sim_time_s <= 0.0) {
        out.status = RelocStatus::kRejectedOdomUnhealthy;
        return Status::kOk;
    }
    if (!std::isfinite(obs.sim_time_s) || obs.sim_time_s <= 0.0) {
        out.status = RelocStatus::kRejectedDuplicateStamp;
        return Status::kOk;
    }
    // Strictly reject ANY future observation timestamp ahead of odom_state.sim_time_s (0 tolerance).
    if (obs.sim_time_s > odom_state.sim_time_s) {
        out.status = RelocStatus::kRejectedDuplicateStamp;
        return Status::kOk;
    }
    // Same landmark must advance by > 1 ms in observation time AND advance odom clock (blocks same-tick multi-voting).
    if (obs.landmark_id == last_obs_landmark_id_ &&
        last_obs_time_s_ >= 0.0 &&
        (obs.sim_time_s <= last_obs_time_s_ + 1e-3 ||
         odom_state.sim_time_s <= last_obs_odom_time_s_ + 1e-9)) {
        out.status = RelocStatus::kRejectedDuplicateStamp;
        return Status::kOk;
    }

    // Gate 1: Strict Odometry HEALTHY gate (never update on DEGRADED/AIRBORNE/FAULT!)
    if (!odom_state.initialized ||
        odom_state.health != LegOdomHealth::kHealthy ||
        odom_state.active_stance_legs < cfg_.min_stance_legs ||
        !std::isfinite(odom_state.confidence) ||
        odom_state.confidence < cfg_.min_odom_confidence) {
        votes_.clear();
        out.pending_votes = 0;
        out.status = RelocStatus::kRejectedOdomUnhealthy;
        return Status::kOk;
    }

    // Gate 2: Settled / Low-speed gate
    const double lin_spd = std::hypot(odom_state.vel_body[0], odom_state.vel_body[1]);
    const double yaw_rate = std::abs(odom_state.ang_vel_body[2]);
    if (!std::isfinite(lin_spd) || !std::isfinite(yaw_rate) ||
        lin_spd > cfg_.max_lin_speed_m_s || yaw_rate > cfg_.max_ang_speed_rad_s) {
        votes_.clear();
        out.pending_votes = 0;
        out.status = RelocStatus::kRejectedHighSpeed;
        return Status::kOk;
    }

    // Gate 3: Level-body tilt gate (never relocalize mid-climb or mid-fall)
    const double tilt = quat_to_tilt(odom_state.quat_odom_body_wxyz);
    if (!std::isfinite(tilt) || tilt > cfg_.max_tilt_rad) {
        votes_.clear();
        out.pending_votes = 0;
        out.status = RelocStatus::kRejectedHighTilt;
        return Status::kOk;
    }

    // Gate 4: Detection quality gate
    if (obs.det_confidence < cfg_.min_det_confidence ||
        (obs.fit_rms_m > 0.0 && obs.fit_rms_m > cfg_.max_fit_rms_m)) {
        out.status = RelocStatus::kRejectedLowQuality;
        return Status::kOk;
    }

    // Gate 5: Prior spatial sector check (anti-wrong-obstacle / anti-180-deg-flip)
    const Pose2D feat_est_map = compose_pose(T_map_odom_, obs.feature_odom);
    const double sector_yaw_err = std::abs(wrap_angle(feat_est_map.yaw - obs.prior_map.yaw));
    const double max_drift_yaw_rad = cfg_.max_drift_yaw_deg * kDegToRad;
    if (sector_yaw_err > max_drift_yaw_rad) {
        votes_.clear();
        out.pending_votes = 0;
        out.status = RelocStatus::kRejectedPriorSector;
        return Status::kOk;
    }
    // Check feature position falls inside expected prior sector (allowing yaw-lever-arm amplification!)
    const double feat_dist = std::hypot(obs.feature_odom.x - op.x, obs.feature_odom.y - op.y);
    const double sector_pos_tol = cfg_.max_drift_pos_m + feat_dist * std::sin(std::min(0.45, max_drift_yaw_rad)) + 0.10;
    const double feat_pos_err = std::hypot(feat_est_map.x - obs.prior_map.x, feat_est_map.y - obs.prior_map.y);
    if (feat_pos_err > sector_pos_tol) {
        votes_.clear();
        out.pending_votes = 0;
        out.status = RelocStatus::kRejectedPriorSector;
        return Status::kOk;
    }

    // Compute observable-DOF projected proposal
    Pose2D prop_T{};
    Pose2D prop_body{};
    const Status prop_st = compute_observable_reloc_proposal(
        T_map_odom_, op, obs.feature_odom, obs.prior_map, obs.dof_mode, prop_T, prop_body);
    if (prop_st != Status::kOk) {
        return prop_st;
    }

    // Gate 6: Drift-innovation bound on resulting robot pose in map
    const double innov_pos = std::hypot(prop_body.x - body_old.x, prop_body.y - body_old.y);
    const double innov_yaw = std::abs(wrap_angle(prop_body.yaw - body_old.yaw));
    if (innov_pos > cfg_.max_drift_pos_m || innov_yaw > max_drift_yaw_rad) {
        votes_.clear();
        out.pending_votes = 0;
        out.status = RelocStatus::kRejectedInnovationLimit;
        return Status::kOk;
    }

    last_obs_time_s_ = obs.sim_time_s;
    last_obs_odom_time_s_ = odom_state.sim_time_s;
    last_obs_landmark_id_ = obs.landmark_id;

    // Gate 7: Tight multi-frame consistency voting
    // Drop votes from a different landmark, different DOF mode, or expired time window
    while (!votes_.empty() &&
           (votes_.front().landmark_id != obs.landmark_id ||
            votes_.front().dof_mode != obs.dof_mode ||
            obs.sim_time_s - votes_.front().sim_time_s > cfg_.max_vote_span_s)) {
        votes_.pop_front();
    }

    const double consist_yaw_rad = cfg_.frame_consist_yaw_deg * kDegToRad;
    bool consistent_with_all = true;
    for (const auto& v : votes_) {
        const Pose2D vb_now = compose_pose(v.proposal_T_map_odom, op);
        const double dp = std::hypot(prop_body.x - vb_now.x, prop_body.y - vb_now.y);
        const double dy = std::abs(wrap_angle(prop_body.yaw - vb_now.yaw));
        if (dp > cfg_.frame_consist_pos_m || dy > consist_yaw_rad) {
            consistent_with_all = false;
            break;
        }
    }
    if (!consistent_with_all) {
        votes_.clear();
    }

    votes_.push_back(VoteEntry{obs.sim_time_s, obs.landmark_id, obs.dof_mode, prop_T, prop_body});
    out.pending_votes = static_cast<int32_t>(votes_.size());

    if (static_cast<int32_t>(votes_.size()) < cfg_.min_consistent_votes) {
        out.status = RelocStatus::kVoting;
        return Status::kOk;
    }

    // Average all consistent votes cleanly (circular mean for yaw)
    double sum_x = 0.0, sum_y = 0.0, sum_c = 0.0, sum_s = 0.0;
    for (const auto& v : votes_) {
        sum_x += v.proposal_T_map_odom.x;
        sum_y += v.proposal_T_map_odom.y;
        sum_c += std::cos(v.proposal_T_map_odom.yaw);
        sum_s += std::sin(v.proposal_T_map_odom.yaw);
    }
    const double inv_n = 1.0 / static_cast<double>(votes_.size());
    Pose2D avg_T{
        sum_x * inv_n,
        sum_y * inv_n,
        std::atan2(sum_s, sum_c),
    };
    Pose2D avg_body = compose_pose(avg_T, op);

    // For 2-DOF (longitudinal + yaw) commits, strictly re-project the averaged pose onto
    // the observable subspace at the LATEST body pose `op` so the unobserved transverse
    // coordinate `t_old` changes by exactly 0.000000 mm (eliminates -v*dt*sin(yaw) leakage).
    if (obs.dof_mode == RelocDofMode::kLonAndYaw2Dof) {
        const double ux = std::cos(obs.prior_map.yaw);
        const double uy = std::sin(obs.prior_map.yaw);
        const double vx = -uy;
        const double vy = ux;
        const double s_avg = (avg_body.x - obs.prior_map.x) * ux +
                             (avg_body.y - obs.prior_map.y) * uy;
        const double t_old = (body_old.x - obs.prior_map.x) * vx +
                             (body_old.y - obs.prior_map.y) * vy;
        const Pose2D body_proj{
            obs.prior_map.x + s_avg * ux + t_old * vx,
            obs.prior_map.y + s_avg * uy + t_old * vy,
            avg_body.yaw,
        };
        const double yaw_proj = wrap_angle(body_proj.yaw - op.yaw);
        const double cp = std::cos(yaw_proj);
        const double sp = std::sin(yaw_proj);
        avg_T = Pose2D{
            body_proj.x - (cp * op.x - sp * op.y),
            body_proj.y - (sp * op.x + cp * op.y),
            yaw_proj,
        };
        avg_body = compose_pose(avg_T, op);
    }

    const double dx = avg_body.x - body_old.x;
    const double dy = avg_body.y - body_old.y;
    const double dpos = std::hypot(dx, dy);
    const double dyaw = wrap_angle(avg_body.yaw - body_old.yaw);

    // Clear votes after resolution so next update requires fresh consistent evidence
    votes_.clear();
    out.pending_votes = 0;

    if (dpos > cfg_.max_drift_pos_m || std::abs(dyaw) > max_drift_yaw_rad) {
        out.status = RelocStatus::kRejectedInnovationLimit;
        return Status::kOk;
    }

    // Skip trivial sub-centimeter/sub-degree micro-jitter when already aligned
    if (dpos < cfg_.min_commit_pos_m &&
        std::abs(dyaw) < cfg_.min_commit_yaw_deg * kDegToRad) {
        out.status = RelocStatus::kSkippedSmallDelta;
        out.T_map_odom = T_map_odom_;
        out.map_body = body_old;
        return Status::kOk;
    }

    // Commit atomic map -> odom update!
    T_map_odom_ = avg_T;
    ++applied_count_;

    out.status = RelocStatus::kAccepted;
    out.applied = true;
    out.T_map_odom = T_map_odom_;
    out.map_body = avg_body;
    out.delta_pos_m = dpos;
    out.delta_yaw_rad = dyaw;
    out.delta_x_m = dx;
    out.delta_y_m = dy;
    return Status::kOk;
}

}  // namespace quad_nav_core
