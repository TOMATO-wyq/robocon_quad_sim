#include "quad_nav_core/obstacle_track.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;

inline double wrap_angle_rad(double a) noexcept {
    return std::atan2(std::sin(a), std::cos(a));
}

inline Eigen::Matrix3d quat_wxyz_to_mat(const std::array<double, 4>& q_wxyz) noexcept {
    Eigen::Quaterniond q(q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3]);
    q.normalize();
    return q.toRotationMatrix();
}

inline Eigen::Matrix3d array9_to_mat(const std::array<double, 9>& m) noexcept {
    Eigen::Matrix3d R;
    R << m[0], m[1], m[2],
         m[3], m[4], m[5],
         m[6], m[7], m[8];
    return R;
}

inline bool is_valid_rotmat(const std::array<double, 9>& m) noexcept {
    for (double v : m) {
        if (!std::isfinite(v)) return false;
    }
    const Eigen::Matrix3d R = array9_to_mat(m);
    const double err = (R.transpose() * R - Eigen::Matrix3d::Identity()).norm();
    const double det = R.determinant();
    return std::isfinite(err) && err < 1e-2 && std::abs(det - 1.0) < 1e-2;
}

}  // namespace

const char* track_state_to_string(TrackState state) noexcept {
    switch (state) {
        case TrackState::kNone:
            return "NONE";
        case TrackState::kTentative:
            return "TENTATIVE";
        case TrackState::kLocked:
            return "LOCKED";
        case TrackState::kLost:
            return "LOST";
        default:
            return "UNKNOWN";
    }
}

Status validate_obstacle_track_config(const ObstacleTrackConfig& cfg) noexcept {
    const double vals[] = {
        cfg.max_pos_innov_m, cfg.max_z_innov_m, cfg.max_yaw_innov_deg,
        cfg.max_width_innov_m, cfg.max_height_innov_m,
        cfg.max_odom_pos_var_m2, cfg.max_odom_yaw_var_rad2,
        cfg.min_odom_confidence, cfg.max_odom_age_s,
        cfg.smooth_alpha_pos, cfg.smooth_alpha_yaw, cfg.smooth_alpha_dim,
        cfg.approach_offset_a_m,
    };
    for (double v : vals) {
        if (!std::isfinite(v)) {
            return Status::kNonFiniteValue;
        }
    }
    if (cfg.window_size < 1 || cfg.window_size > 64 ||
        cfg.min_consistent_votes < 1 || cfg.min_consistent_votes > cfg.window_size ||
        cfg.max_pos_innov_m <= 0.0 || cfg.max_z_innov_m <= 0.0 ||
        cfg.max_yaw_innov_deg <= 0.0 || cfg.max_yaw_innov_deg > 90.0 ||
        cfg.max_width_innov_m <= 0.0 || cfg.max_height_innov_m <= 0.0 ||
        cfg.max_odom_pos_var_m2 <= 0.0 || cfg.max_odom_yaw_var_rad2 <= 0.0 ||
        cfg.min_odom_confidence < 0.0 || cfg.min_odom_confidence > 1.0 ||
        cfg.max_odom_age_s <= 0.0 ||
        cfg.smooth_alpha_pos <= 0.0 || cfg.smooth_alpha_pos > 1.0 ||
        cfg.smooth_alpha_yaw <= 0.0 || cfg.smooth_alpha_yaw > 1.0 ||
        cfg.smooth_alpha_dim <= 0.0 || cfg.smooth_alpha_dim > 1.0 ||
        cfg.approach_offset_a_m <= 0.0 ||
        cfg.min_length_votes < 1 ||
        cfg.max_tentative_misses < 1 || cfg.max_locked_misses < 1 ||
        cfg.odom_buffer_capacity < 4 || cfg.odom_buffer_capacity > 4096) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

ObstacleTrackBank::ObstacleTrackBank(const ObstacleTrackConfig& cfg) {
    if (validate_obstacle_track_config(cfg) == Status::kOk) {
        cfg_ = cfg;
    }
}

Status ObstacleTrackBank::configure(const ObstacleTrackConfig& cfg) noexcept {
    const Status st = validate_obstacle_track_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    while (static_cast<int32_t>(odom_buffer_.size()) > cfg_.odom_buffer_capacity) {
        odom_buffer_.pop_front();
    }
    return Status::kOk;
}

void ObstacleTrackBank::reset() noexcept {
    odom_buffer_.clear();
    tracks_.clear();
    next_track_id_ = 1;
    has_last_depth_time_ = false;
    last_depth_time_s_ = 0.0;
}

bool ObstacleTrackBank::validate_odom_state(const LegOdomState& odom, bool check_cov_gate) const noexcept {
    if (!odom.initialized || !std::isfinite(odom.sim_time_s) || odom.sim_time_s <= 0.0) {
        return false;
    }
    if (!std::isfinite(odom.confidence) || odom.confidence < 0.0 || odom.confidence > 1.0) {
        return false;
    }
    for (double v : odom.pos_odom) {
        if (!std::isfinite(v)) return false;
    }
    double qn2 = 0.0;
    for (double v : odom.quat_odom_body_wxyz) {
        if (!std::isfinite(v)) return false;
        qn2 += v * v;
    }
    if (!std::isfinite(qn2) || qn2 < 1e-12) {
        return false;
    }
    for (double v : odom.pose_cov_6x6) {
        if (!std::isfinite(v)) return false;
    }
    const double var_x = odom.pose_cov_6x6[0];
    const double var_y = odom.pose_cov_6x6[7];
    const double var_z = odom.pose_cov_6x6[14];
    const double var_yaw = odom.pose_cov_6x6[35];
    if (var_x < 0.0 || var_y < 0.0 || var_z < 0.0 || var_yaw < 0.0) {
        return false;
    }
    if (check_cov_gate) {
        if (odom.health == LegOdomHealth::kUninitialized ||
            odom.health == LegOdomHealth::kAirborne ||
            odom.health == LegOdomHealth::kFault) {
            return false;
        }
        if (odom.confidence < cfg_.min_odom_confidence || odom.confidence > 1.0) {
            return false;
        }
        if (var_x > cfg_.max_odom_pos_var_m2 ||
            var_y > cfg_.max_odom_pos_var_m2 ||
            var_yaw > cfg_.max_odom_yaw_var_rad2) {
            return false;
        }
    }
    return true;
}

Status ObstacleTrackBank::push_odom(const LegOdomState& odom_state) noexcept {
    if (!validate_odom_state(odom_state, false)) {
        return Status::kInvalidArgument;
    }
    if (!odom_buffer_.empty() && odom_state.sim_time_s <= odom_buffer_.back().sim_time_s + 1e-9) {
        return Status::kNonMonotonicTimestamp;
    }
    odom_buffer_.push_back(odom_state);
    while (static_cast<int32_t>(odom_buffer_.size()) > cfg_.odom_buffer_capacity) {
        odom_buffer_.pop_front();
    }
    return Status::kOk;
}

Status ObstacleTrackBank::interpolate_odom(double t_capture_s, LegOdomState& out_state) const noexcept {
    out_state = LegOdomState{};
    if (!std::isfinite(t_capture_s) || t_capture_s <= 0.0) {
        return Status::kNonMonotonicTimestamp;
    }
    if (odom_buffer_.empty()) {
        return Status::kInvalidArgument;
    }

    // Check bounds within max_odom_age_s
    const double t_front = odom_buffer_.front().sim_time_s;
    const double t_back = odom_buffer_.back().sim_time_s;
    if (t_capture_s < t_front - cfg_.max_odom_age_s || t_capture_s > t_back + cfg_.max_odom_age_s) {
        return Status::kTimestampMismatch;
    }

    if (t_capture_s <= t_front) {
        out_state = odom_buffer_.front();
        return Status::kOk;
    }
    if (t_capture_s >= t_back) {
        out_state = odom_buffer_.back();
        return Status::kOk;
    }

    // Binary search for bracketing pair [it-1, it]
    auto it = std::lower_bound(
        odom_buffer_.begin(),
        odom_buffer_.end(),
        t_capture_s,
        [](const LegOdomState& s, double t) { return s.sim_time_s < t; });
    if (it == odom_buffer_.begin() || it->sim_time_s == t_capture_s) {
        out_state = *it;
        return Status::kOk;
    }
    const LegOdomState& s1 = *it;
    const LegOdomState& s0 = *(it - 1);
    const double dt = s1.sim_time_s - s0.sim_time_s;
    if (dt <= 1e-9) {
        out_state = s1;
        return Status::kOk;
    }
    if (dt > cfg_.max_odom_age_s * 2.5) {
        return Status::kTimestampMismatch;
    }

    const double alpha = std::clamp((t_capture_s - s0.sim_time_s) / dt, 0.0, 1.0);
    out_state = s1;
    out_state.sim_time_s = t_capture_s;
    out_state.confidence = (1.0 - alpha) * s0.confidence + alpha * s1.confidence;
    if (s0.health == LegOdomHealth::kFault || s1.health == LegOdomHealth::kFault) {
        out_state.health = LegOdomHealth::kFault;
    } else if (s0.health == LegOdomHealth::kAirborne || s1.health == LegOdomHealth::kAirborne) {
        out_state.health = LegOdomHealth::kAirborne;
    } else if (s0.health == LegOdomHealth::kUninitialized || s1.health == LegOdomHealth::kUninitialized) {
        out_state.health = LegOdomHealth::kUninitialized;
    } else if (s0.health == LegOdomHealth::kDegraded || s1.health == LegOdomHealth::kDegraded) {
        out_state.health = LegOdomHealth::kDegraded;
    }
    for (int i = 0; i < 3; ++i) {
        out_state.pos_odom[i] = (1.0 - alpha) * s0.pos_odom[i] + alpha * s1.pos_odom[i];
        out_state.vel_odom[i] = (1.0 - alpha) * s0.vel_odom[i] + alpha * s1.vel_odom[i];
        out_state.vel_body[i] = (1.0 - alpha) * s0.vel_body[i] + alpha * s1.vel_body[i];
        out_state.ang_vel_body[i] = (1.0 - alpha) * s0.ang_vel_body[i] + alpha * s1.ang_vel_body[i];
    }

    Eigen::Quaterniond q0(s0.quat_odom_body_wxyz[0], s0.quat_odom_body_wxyz[1], s0.quat_odom_body_wxyz[2], s0.quat_odom_body_wxyz[3]);
    Eigen::Quaterniond q1(s1.quat_odom_body_wxyz[0], s1.quat_odom_body_wxyz[1], s1.quat_odom_body_wxyz[2], s1.quat_odom_body_wxyz[3]);
    q0.normalize();
    q1.normalize();
    if (q0.dot(q1) < 0.0) {
        q1.coeffs() = -q1.coeffs();
    }
    Eigen::Quaterniond qi = q0.slerp(alpha, q1);
    qi.normalize();
    out_state.quat_odom_body_wxyz = {qi.w(), qi.x(), qi.y(), qi.z()};

    // Conservative covariance interpolation (max diagonal)
    for (int i = 0; i < 36; ++i) {
        out_state.pose_cov_6x6[i] = (1.0 - alpha) * s0.pose_cov_6x6[i] + alpha * s1.pose_cov_6x6[i];
    }
    out_state.pose_cov_6x6[0] = std::max(s0.pose_cov_6x6[0], s1.pose_cov_6x6[0]);
    out_state.pose_cov_6x6[7] = std::max(s0.pose_cov_6x6[7], s1.pose_cov_6x6[7]);
    out_state.pose_cov_6x6[14] = std::max(s0.pose_cov_6x6[14], s1.pose_cov_6x6[14]);
    out_state.pose_cov_6x6[35] = std::max(s0.pose_cov_6x6[35], s1.pose_cov_6x6[35]);
    return Status::kOk;
}

const ObstacleTrackBank::InternalTrack* ObstacleTrackBank::select_primary_track() const noexcept {
    const InternalTrack* best = nullptr;
    for (const auto& tr : tracks_) {
        if (tr.state == TrackState::kLost) {
            continue;
        }
        if (best == nullptr) {
            best = &tr;
            continue;
        }
        // Always prefer LOCKED over TENTATIVE; break ties by votes, total hits, then confidence
        if (tr.state == TrackState::kLocked && best->state != TrackState::kLocked) {
            best = &tr;
        } else if (tr.state == best->state) {
            int32_t v_tr = 0, v_best = 0;
            for (uint8_t b : tr.vote_window) v_tr += b;
            for (uint8_t b : best->vote_window) v_best += b;
            if (v_tr > v_best || (v_tr == v_best && tr.total_hits > best->total_hits)) {
                best = &tr;
            }
        }
    }
    return best;
}

bool ObstacleTrackBank::has_locked_track() const noexcept {
    for (const auto& tr : tracks_) {
        if (tr.state == TrackState::kLocked) {
            return true;
        }
    }
    return false;
}

void ObstacleTrackBank::fill_track_output(
    const InternalTrack& tr,
    const LegOdomState& odom,
    const std::array<double, 9>& R_bg_b_arr,
    bool is_duplicate,
    BridgeTrackState& out) const noexcept {
    out = BridgeTrackState{};
    out.track_id = tr.track_id;
    out.state = tr.state;
    out.is_locked = (tr.state == TrackState::kLocked);
    out.is_duplicate_frame = is_duplicate;
    out.last_update_time_s = tr.last_update_time_s;
    out.entrance_odom = tr.entrance_odom;
    out.axis_yaw_odom = tr.axis_yaw_odom;
    out.width_m = tr.width_m;
    out.height_m = tr.height_m;
    out.length_known = tr.length_known;
    out.length_m = tr.length_known ? tr.length_m : std::numeric_limits<double>::quiet_NaN();

    int32_t votes = 0;
    for (uint8_t b : tr.vote_window) votes += static_cast<int32_t>(b);
    out.consistent_votes = votes;
    out.window_count = static_cast<int32_t>(tr.vote_window.size());
    out.total_hits = tr.total_hits;
    out.consecutive_misses = tr.consecutive_misses;
    out.last_pos_innov_m = tr.last_pos_innov_m;
    out.last_yaw_innov_deg = tr.last_yaw_innov_deg;
    out.confidence = tr.confidence;

    // Project from odom -> current base_link -> current gravity-aligned B_g
    const Eigen::Vector3d p_ob(odom.pos_odom[0], odom.pos_odom[1], odom.pos_odom[2]);
    const Eigen::Matrix3d R_ob = quat_wxyz_to_mat(odom.quat_odom_body_wxyz);
    Eigen::Matrix3d R_bg_b = Eigen::Matrix3d::Identity();
    if (is_valid_rotmat(R_bg_b_arr)) {
        R_bg_b = array9_to_mat(R_bg_b_arr);
    } else {
        std::array<double, 9> r_tmp{};
        if (compute_gravity_alignment_rotation(odom.quat_odom_body_wxyz, r_tmp) == Status::kOk) {
            R_bg_b = array9_to_mat(r_tmp);
        }
    }
    const Eigen::Matrix3d R_bg_o = R_bg_b * R_ob.transpose();

    const Eigen::Vector3d e_odom(tr.entrance_odom[0], tr.entrance_odom[1], tr.entrance_odom[2]);
    const Eigen::Vector3d e_bg = R_bg_o * (e_odom - p_ob);
    const Eigen::Vector3d u_odom(std::cos(tr.axis_yaw_odom), std::sin(tr.axis_yaw_odom), 0.0);
    const Eigen::Vector3d u_bg = R_bg_o * u_odom;

    out.entrance_bg_pred = {e_bg.x(), e_bg.y(), e_bg.z()};
    out.axis_yaw_bg_pred = std::atan2(u_bg.y(), u_bg.x());

    // Compute H-frame anchors: P1=(-a,0), P2=(0,0), P3=(L/2,0), P4=(L,0)
    const double ca = std::cos(tr.axis_yaw_odom);
    const double sa = std::sin(tr.axis_yaw_odom);
    auto make_anchor = [&](double hx, double hy, std::array<double, 3>& odom_out, std::array<double, 3>& bg_out) {
        const Eigen::Vector3d po(
            e_odom.x() + hx * ca - hy * sa,
            e_odom.y() + hx * sa + hy * ca,
            e_odom.z());
        const Eigen::Vector3d pb = R_bg_o * (po - p_ob);
        odom_out = {po.x(), po.y(), po.z()};
        bg_out = {pb.x(), pb.y(), pb.z()};
    };

    out.anchors.p1_valid = true;
    make_anchor(-cfg_.approach_offset_a_m, 0.0, out.anchors.p1_odom, out.anchors.p1_bg);

    out.anchors.p2_valid = true;
    make_anchor(0.0, 0.0, out.anchors.p2_odom, out.anchors.p2_bg);

    if (tr.length_known && std::isfinite(tr.length_m) && tr.length_m > 0.0) {
        out.anchors.p3_valid = true;
        make_anchor(0.5 * tr.length_m, 0.0, out.anchors.p3_odom, out.anchors.p3_bg);

        out.anchors.p4_valid = true;
        make_anchor(tr.length_m, 0.0, out.anchors.p4_odom, out.anchors.p4_bg);
    } else {
        out.anchors.p3_valid = false;
        out.anchors.p4_valid = false;
    }
}

Status ObstacleTrackBank::predict_for_odom(
    const LegOdomState& current_odom,
    const std::array<double, 9>* R_bg_b_opt,
    BridgeTrackState& out_primary_track) const noexcept {
    out_primary_track = BridgeTrackState{};
    if (!validate_odom_state(current_odom, false)) {
        return Status::kInvalidArgument;
    }
    const InternalTrack* primary = select_primary_track();
    if (primary == nullptr) {
        return Status::kOk;
    }
    std::array<double, 9> r_bg_b = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (R_bg_b_opt != nullptr && is_valid_rotmat(*R_bg_b_opt)) {
        r_bg_b = *R_bg_b_opt;
    } else {
        compute_gravity_alignment_rotation(current_odom.quat_odom_body_wxyz, r_bg_b);
    }
    fill_track_output(*primary, current_odom, r_bg_b, false, out_primary_track);
    return Status::kOk;
}

Status ObstacleTrackBank::update(
    const BridgeDetectionResult& det,
    const LegOdomState& odom_at_capture,
    BridgeTrackState& out_primary_track) noexcept {
    out_primary_track = BridgeTrackState{};

    if (!std::isfinite(det.sim_time_s) || det.sim_time_s <= 0.0) {
        return Status::kNonMonotonicTimestamp;
    }
    if (!validate_odom_state(odom_at_capture, false)) {
        return Status::kInvalidArgument;
    }
    if (std::abs(det.sim_time_s - odom_at_capture.sim_time_s) > cfg_.max_odom_age_s + 1e-9) {
        return Status::kTimestampMismatch;
    }
    if (!std::isfinite(det.confidence) || det.confidence < 0.0 || det.confidence > 1.0) {
        return Status::kInvalidArgument;
    }

    // Step 1/6 duplicate depth frame guard: NEVER vote on duplicate/non-new depth timestamp!
    if (det.is_duplicate_frame || (has_last_depth_time_ && det.sim_time_s <= last_depth_time_s_ + 1e-9)) {
        const InternalTrack* primary = select_primary_track();
        if (primary != nullptr) {
            fill_track_output(*primary, odom_at_capture, det.R_bg_b, true, out_primary_track);
        } else {
            out_primary_track.is_duplicate_frame = true;
        }
        return Status::kDuplicateDepthTimestamp;
    }
    has_last_depth_time_ = true;
    last_depth_time_s_ = det.sim_time_s;

    const bool odom_gate_ok = validate_odom_state(odom_at_capture, true);
    const bool det_valid_pass =
        (det.verdict == EvidenceStatus::kPass) &&
        (det.bridge_vs_platform_status == EvidenceStatus::kPass) &&
        std::isfinite(det.entrance_bg[0]) && std::isfinite(det.entrance_bg[1]) && std::isfinite(det.entrance_bg[2]) &&
        std::isfinite(det.axis_yaw_bg) && std::isfinite(det.width_m) && std::isfinite(det.height_m) &&
        is_valid_rotmat(det.R_bg_b);

    int32_t matched_idx = -1;

    if (det_valid_pass && odom_gate_ok) {
        // Transform Obs_Bg -> Obs_B -> Obs_Odom via T_OB(t_capture)
        const Eigen::Vector3d p_ob(odom_at_capture.pos_odom[0], odom_at_capture.pos_odom[1], odom_at_capture.pos_odom[2]);
        const Eigen::Matrix3d R_ob = quat_wxyz_to_mat(odom_at_capture.quat_odom_body_wxyz);
        const Eigen::Matrix3d R_bg_b = array9_to_mat(det.R_bg_b);
        const Eigen::Matrix3d R_o_bg = R_ob * R_bg_b.transpose();

        const Eigen::Vector3d e_bg(det.entrance_bg[0], det.entrance_bg[1], det.entrance_bg[2]);
        const Eigen::Vector3d e_odom = p_ob + R_o_bg * e_bg;
        const Eigen::Vector3d u_bg(std::cos(det.axis_yaw_bg), std::sin(det.axis_yaw_bg), 0.0);
        const Eigen::Vector3d u_odom = R_o_bg * u_bg;
        const double yaw_odom = std::atan2(u_odom.y(), u_odom.x());

        // One-to-one association with strict innovation & dimension gating
        double best_cost = 1e18;
        double best_pos_innov = 0.0;
        double best_yaw_innov_deg = 0.0;

        for (std::size_t i = 0; i < tracks_.size(); ++i) {
            const auto& tr = tracks_[i];
            if (tr.state == TrackState::kLost) {
                continue;
            }
            const double dx = e_odom.x() - tr.entrance_odom[0];
            const double dy = e_odom.y() - tr.entrance_odom[1];
            const double dz = std::abs(e_odom.z() - tr.entrance_odom[2]);
            const double pos_innov = std::hypot(dx, dy);
            const double yaw_innov_deg = std::abs(wrap_angle_rad(yaw_odom - tr.axis_yaw_odom)) * kRadToDeg;
            const double dw = std::abs(det.width_m - tr.width_m);
            const double dh = std::abs(det.height_m - tr.height_m);

            if (pos_innov <= cfg_.max_pos_innov_m &&
                dz <= cfg_.max_z_innov_m &&
                yaw_innov_deg <= cfg_.max_yaw_innov_deg &&
                dw <= cfg_.max_width_innov_m &&
                dh <= cfg_.max_height_innov_m) {
                const double cost =
                    (pos_innov / cfg_.max_pos_innov_m) +
                    (yaw_innov_deg / cfg_.max_yaw_innov_deg);
                if (cost < best_cost) {
                    best_cost = cost;
                    matched_idx = static_cast<int32_t>(i);
                    best_pos_innov = pos_innov;
                    best_yaw_innov_deg = yaw_innov_deg;
                }
            }
        }

        if (matched_idx >= 0) {
            auto& tr = tracks_[static_cast<std::size_t>(matched_idx)];
            tr.total_hits += 1;
            tr.consecutive_misses = 0;
            tr.last_update_time_s = det.sim_time_s;
            tr.last_pos_innov_m = best_pos_innov;
            tr.last_yaw_innov_deg = best_yaw_innov_deg;

            tr.vote_window.push_back(1U);
            while (static_cast<int32_t>(tr.vote_window.size()) > cfg_.window_size) {
                tr.vote_window.pop_front();
            }

            // Small-gain smooth fusion (shortest-arc angle fusion)
            const double a_p = cfg_.smooth_alpha_pos;
            const double a_y = cfg_.smooth_alpha_yaw;
            const double a_d = cfg_.smooth_alpha_dim;
            tr.entrance_odom[0] = (1.0 - a_p) * tr.entrance_odom[0] + a_p * e_odom.x();
            tr.entrance_odom[1] = (1.0 - a_p) * tr.entrance_odom[1] + a_p * e_odom.y();
            tr.entrance_odom[2] = (1.0 - a_p) * tr.entrance_odom[2] + a_p * e_odom.z();
            tr.axis_yaw_odom = wrap_angle_rad(
                tr.axis_yaw_odom + a_y * wrap_angle_rad(yaw_odom - tr.axis_yaw_odom));
            tr.width_m = (1.0 - a_d) * tr.width_m + a_d * det.width_m;
            tr.height_m = (1.0 - a_d) * tr.height_m + a_d * det.height_m;
            tr.confidence = (1.0 - a_d) * tr.confidence + a_d * det.confidence;

            // Field-by-field length locking (NEVER fabricate length if exit wasn't observed!)
            if (det.length_known && std::isfinite(det.length_m) && det.length_m > 0.0) {
                if (tr.length_votes == 0 || !std::isfinite(tr.length_m)) {
                    tr.length_m = det.length_m;
                    tr.length_votes = 1;
                } else if (std::abs(det.length_m - tr.length_m) <= 0.15) {
                    tr.length_m = (1.0 - a_d) * tr.length_m + a_d * det.length_m;
                    tr.length_votes += 1;
                }
                if (tr.length_votes >= cfg_.min_length_votes) {
                    tr.length_known = true;
                }
            }

            // Check 4/6 lock threshold + odom covariance gate
            int32_t votes = 0;
            for (uint8_t b : tr.vote_window) votes += static_cast<int32_t>(b);
            if (votes >= cfg_.min_consistent_votes && odom_gate_ok) {
                tr.state = TrackState::kLocked;
            }
        } else {
            // Spawn a new TENTATIVE track with 1 consistent vote
            InternalTrack tr{};
            tr.track_id = next_track_id_++;
            tr.state = TrackState::kTentative;
            tr.last_update_time_s = det.sim_time_s;
            tr.entrance_odom = {e_odom.x(), e_odom.y(), e_odom.z()};
            tr.axis_yaw_odom = yaw_odom;
            tr.width_m = det.width_m;
            tr.height_m = det.height_m;
            if (det.length_known && std::isfinite(det.length_m) && det.length_m > 0.0) {
                tr.length_m = det.length_m;
                tr.length_votes = 1;
                tr.length_known = (cfg_.min_length_votes <= 1);
            }
            tr.vote_window.push_back(1U);
            tr.total_hits = 1;
            tr.consecutive_misses = 0;
            tr.confidence = det.confidence;
            if (cfg_.min_consistent_votes <= 1 && odom_gate_ok) {
                tr.state = TrackState::kLocked;
            }
            if (tracks_.size() < 8) {
                tracks_.push_back(std::move(tr));
                matched_idx = static_cast<int32_t>(tracks_.size()) - 1;
            }
        }
    }

    // Record misses for all unmatched existing tracks
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        if (static_cast<int32_t>(i) == matched_idx) {
            continue;
        }
        auto& tr = tracks_[i];
        if (tr.state == TrackState::kLost) {
            continue;
        }
        tr.consecutive_misses += 1;
        tr.vote_window.push_back(0U);
        while (static_cast<int32_t>(tr.vote_window.size()) > cfg_.window_size) {
            tr.vote_window.pop_front();
        }
        const int32_t max_misses = (tr.state == TrackState::kLocked)
            ? cfg_.max_locked_misses
            : cfg_.max_tentative_misses;
        if (tr.consecutive_misses > max_misses) {
            tr.state = TrackState::kLost;
        }
    }

    // Prune stale lost tracks so track bank stays bounded
    tracks_.erase(
        std::remove_if(
            tracks_.begin(),
            tracks_.end(),
            [](const InternalTrack& tr) { return tr.state == TrackState::kLost; }),
        tracks_.end());

    const InternalTrack* primary = select_primary_track();
    if (primary != nullptr) {
        fill_track_output(*primary, odom_at_capture, det.R_bg_b, false, out_primary_track);
    }
    return Status::kOk;
}

Status ObstacleTrackBank::update_from_buffer(
    const BridgeDetectionResult& det,
    BridgeTrackState& out_primary_track) noexcept {
    LegOdomState interp{};
    const Status st = interpolate_odom(det.sim_time_s, interp);
    if (st != Status::kOk) {
        return st;
    }
    return update(det, interp, out_primary_track);
}

}  // namespace quad_nav_core
