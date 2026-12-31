#include "quad_nav_core/bridge_fsm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "quad_nav_core/depth_projection.hpp"

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

inline bool finite_pos(double v) noexcept {
    return std::isfinite(v) && v > 0.0;
}

inline bool finite_nonneg(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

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
    const double n = std::sqrt(
        q_in[0] * q_in[0] + q_in[1] * q_in[1] + q_in[2] * q_in[2] + q_in[3] * q_in[3]);
    if (!std::isfinite(n) || n < 1e-9) {
        return false;
    }
    const double w = q_in[0] / n;
    const double x = q_in[1] / n;
    const double y = q_in[2] / n;
    const double z = q_in[3] / n;

    roll_out = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
    pitch_out = std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0));
    yaw_out = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    return std::isfinite(roll_out) && std::isfinite(pitch_out) && std::isfinite(yaw_out);
}

Eigen::Matrix3d quat_wxyz_to_rotmat(const std::array<double, 4>& q_in) noexcept {
    Eigen::Quaterniond q(q_in[0], q_in[1], q_in[2], q_in[3]);
    q.normalize();
    return q.toRotationMatrix();
}

double compute_median(std::vector<double>& vals) noexcept {
    if (vals.empty()) {
        return 0.0;
    }
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    return vals[mid];
}

}  // namespace

const char* fsm_state_to_string(BridgeFsmState state) noexcept {
    switch (state) {
        case BridgeFsmState::kSearch: return "SEARCH";
        case BridgeFsmState::kLock: return "LOCK";
        case BridgeFsmState::kAlign: return "ALIGN";
        case BridgeFsmState::kCross: return "CROSS";
        case BridgeFsmState::kVerify: return "VERIFY";
        case BridgeFsmState::kNext: return "NEXT";
        case BridgeFsmState::kHold: return "HOLD";
        case BridgeFsmState::kReacquire: return "REACQUIRE";
    }
    return "UNKNOWN";
}

const char* hold_reason_to_string(BridgeHoldReason reason) noexcept {
    switch (reason) {
        case BridgeHoldReason::kNone: return "NONE";
        case BridgeHoldReason::kClearanceMarginInsufficient: return "CLEARANCE_MARGIN_INSUFFICIENT";
        case BridgeHoldReason::kOdomLowConfidence: return "ODOM_LOW_CONFIDENCE";
        case BridgeHoldReason::kOdomTimeout: return "ODOM_TIMEOUT";
        case BridgeHoldReason::kOdomCovExceeded: return "ODOM_COV_EXCEEDED";
        case BridgeHoldReason::kUnexpectedEarlyVisionLoss: return "UNEXPECTED_EARLY_VISION_LOSS";
        case BridgeHoldReason::kBlindDistLimitExceeded: return "BLIND_DIST_LIMIT_EXCEEDED";
        case BridgeHoldReason::kBlindTimeLimitExceeded: return "BLIND_TIME_LIMIT_EXCEEDED";
        case BridgeHoldReason::kTiltExceeded: return "TILT_EXCEEDED";
        case BridgeHoldReason::kInvalidInput: return "INVALID_INPUT";
        case BridgeHoldReason::kSupportLengthInsufficient: return "SUPPORT_LENGTH_INSUFFICIENT";
    }
    return "UNKNOWN";
}

Status validate_bridge_fsm_config(const BridgeFsmConfig& cfg) noexcept {
    const Status tr_st = validate_path_tracker_config(cfg.tracker);
    if (tr_st != Status::kOk) {
        return tr_st;
    }
    if (!finite_pos(cfg.search_speed_m_s) ||
        !finite_pos(cfg.search_step_m) ||
        !finite_pos(cfg.search_max_dist_m) ||
        !finite_pos(cfg.approach_offset_a_m) ||
        !finite_pos(cfg.pre_entry_gate_dist_m) ||
        !finite_nonneg(cfg.min_pre_entry_standoff_m) ||
        !finite_pos(cfg.align_lat_tol_m) ||
        !finite_pos(cfg.align_yaw_tol_rad) ||
        !finite_pos(cfg.align_speed_m_s) ||
        !finite_pos(cfg.max_align_time_s) ||
        !finite_pos(cfg.cross_speed_m_s) ||
        !finite_pos(cfg.verify_speed_m_s) ||
        !finite_pos(cfg.exit_clear_target_extra_m) ||
        !finite_pos(cfg.path_ds_m) ||
        !finite_pos(cfg.default_bridge_length_m) ||
        !finite_pos(cfg.default_bridge_width_m) ||
        !finite_nonneg(cfg.foot_radius_m) ||
        !finite_nonneg(cfg.foot_contact_pad_m) ||
        !finite_nonneg(cfg.foot_swing_margin_m) ||
        !finite_nonneg(cfg.tracking_margin_m) ||
        !finite_nonneg(cfg.cov_sigma_mult) ||
        !finite_nonneg(cfg.lock_lat_std_m) ||
        !finite_nonneg(cfg.lock_yaw_std_rad) ||
        !std::isfinite(cfg.min_clearance_margin_m) ||
        !finite_nonneg(cfg.default_blind_dist_m) ||
        !finite_pos(cfg.max_brake_decel_m_s2) ||
        !finite_nonneg(cfg.brake_lead_time_s) ||
        !finite_pos(cfg.min_support_runway_m) ||
        !finite_pos(cfg.reproject_pos_thresh_m) ||
        !finite_pos(cfg.reproject_yaw_thresh_deg) ||
        !finite_pos(cfg.entrance_freeze_dist_m) ||
        !finite_pos(cfg.exit_freeze_dist_m) ||
        !(std::isfinite(cfg.far_edge_alpha_lat) && cfg.far_edge_alpha_lat > 0.0 && cfg.far_edge_alpha_lat <= 1.0) ||
        !(std::isfinite(cfg.far_edge_alpha_yaw) && cfg.far_edge_alpha_yaw > 0.0 && cfg.far_edge_alpha_yaw <= 1.0) ||
        !finite_pos(cfg.far_edge_max_lat_innov_m) ||
        !finite_pos(cfg.far_edge_max_yaw_innov_deg) ||
        !(std::isfinite(cfg.exit_alpha_lon) && cfg.exit_alpha_lon > 0.0 && cfg.exit_alpha_lon <= 1.0) ||
        !finite_pos(cfg.exit_max_lon_innov_m) ||
        cfg.min_exit_obs_votes < 1 ||
        !finite_pos(cfg.blind_window_start_m) ||
        cfg.max_early_vision_loss_frames < 1 ||
        !finite_pos(cfg.early_vision_timeout_s) ||
        cfg.max_reacquire_attempts < 0 ||
        !finite_pos(cfg.max_blind_dist_m) ||
        !finite_pos(cfg.max_blind_time_s) ||
        !finite_pos(cfg.max_blind_pos_std_m) ||
        !finite_pos(cfg.max_blind_yaw_std_rad) ||
        !(std::isfinite(cfg.min_odom_confidence_align) && cfg.min_odom_confidence_align >= 0.0 && cfg.min_odom_confidence_align <= 1.0) ||
        !(std::isfinite(cfg.min_odom_confidence_cross) && cfg.min_odom_confidence_cross >= 0.0 && cfg.min_odom_confidence_cross <= 1.0) ||
        cfg.max_low_conf_cross_ticks < 1 ||
        !finite_pos(cfg.odom_timeout_s) ||
        !finite_pos(cfg.max_tilt_stop_rad) ||
        !finite_nonneg(cfg.rear_foot_clear_margin_m) ||
        !finite_pos(cfg.verify_max_tilt_rad) ||
        !finite_pos(cfg.verify_max_speed_m_s) ||
        !finite_pos(cfg.verify_max_wz_rad_s) ||
        cfg.verify_settle_ticks < 1 ||
        !finite_nonneg(cfg.align_flythrough_ext_m) ||
        !finite_nonneg(cfg.verify_enter_before_exit_m)) {
        return Status::kInvalidArgument;
    }
    if (cfg.min_pre_entry_standoff_m > cfg.pre_entry_gate_dist_m ||
        cfg.align_flythrough_ext_m > 1.50 ||
        cfg.verify_enter_before_exit_m > 0.80 ||
        cfg.search_speed_m_s > 1.0 ||
        cfg.align_speed_m_s > 1.0 ||
        cfg.cross_speed_m_s > 1.0 ||
        cfg.verify_speed_m_s > 1.0) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

Status observe_bridge_deck_ahead(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    double expected_width_m,
    double expected_height_m,
    double expected_yaw_bg_rad,
    double expected_lat_bg_m,
    BridgeDeckAheadObs& out) noexcept {
    out = BridgeDeckAheadObs{};

    if (!std::isfinite(frame.sim_time_s) || frame.sim_time_s <= 0.0) {
        return Status::kNonMonotonicTimestamp;
    }
    if (frame.depth_m == nullptr) {
        return Status::kInvalidDepthBuffer;
    }
    const Status intr_st = validate_intrinsics(frame.intrinsics);
    if (intr_st != Status::kOk) {
        return intr_st;
    }
    const Status tf_st = validate_transform_se3(frame.T_body_optical);
    if (tf_st != Status::kOk) {
        return tf_st;
    }
    if (!finite_pos(expected_width_m) || !finite_pos(expected_height_m) ||
        !std::isfinite(expected_yaw_bg_rad) || !std::isfinite(expected_lat_bg_m)) {
        return Status::kInvalidArgument;
    }

    std::array<double, 9> R_bg_b_arr{};
    const Status rot_st = compute_gravity_alignment_rotation(imu_quat_wxyz, R_bg_b_arr);
    if (rot_st != Status::kOk) {
        return rot_st;
    }

    out.sim_time_s = frame.sim_time_s;

    Eigen::Matrix3d R_bg_b;
    R_bg_b << R_bg_b_arr[0], R_bg_b_arr[1], R_bg_b_arr[2],
              R_bg_b_arr[3], R_bg_b_arr[4], R_bg_b_arr[5],
              R_bg_b_arr[6], R_bg_b_arr[7], R_bg_b_arr[8];

    Eigen::Matrix3d R_bo;
    R_bo << frame.T_body_optical[0], frame.T_body_optical[1], frame.T_body_optical[2],
            frame.T_body_optical[4], frame.T_body_optical[5], frame.T_body_optical[6],
            frame.T_body_optical[8], frame.T_body_optical[9], frame.T_body_optical[10];
    const Eigen::Vector3d t_bo(
        frame.T_body_optical[3], frame.T_body_optical[7], frame.T_body_optical[11]);

    const Eigen::Matrix3d R_bg_opt = R_bg_b * R_bo;
    const Eigen::Vector3d t_bg_opt = R_bg_b * t_bo;

    const int32_t w = frame.intrinsics.width;
    const int32_t h = frame.intrinsics.height;
    const double inv_fx = 1.0 / frame.intrinsics.fx;
    const double inv_fy = 1.0 / frame.intrinsics.fy;
    const double cx = frame.intrinsics.cx;
    const double cy = frame.intrinsics.cy;

    const double ca = std::cos(expected_yaw_bg_rad);
    const double sa = std::sin(expected_yaw_bg_rad);

    struct LocalPt {
        double s;
        double t;
        double z;
    };

    constexpr int32_t kStride = 2;
    constexpr double kMinDepth = 0.28;
    constexpr double kMaxDepth = 3.50;
    constexpr double kSMin = 0.56;
    constexpr double kSMax = 2.85;
    const double half_w_exp = 0.5 * expected_width_m;
    const double t_keep_max = half_w_exp + 0.36;

    std::vector<LocalPt> pts;
    pts.reserve(static_cast<std::size_t>((w / kStride) * (h / kStride) / 3 + 64));
    std::vector<double> deck_z_samples;
    std::vector<std::pair<double, double>> deck_sz_samples;
    deck_z_samples.reserve(1024);
    deck_sz_samples.reserve(1024);

    int64_t sampled_total = 0;
    int64_t valid_total = 0;

    for (int32_t v = 0; v < h; v += kStride) {
        const std::size_t row = static_cast<std::size_t>(v) * static_cast<std::size_t>(w);
        const double yn = (static_cast<double>(v) - cy) * inv_fy;
        for (int32_t u = 0; u < w; u += kStride) {
            ++sampled_total;
            const std::size_t idx = row + static_cast<std::size_t>(u);
            if (frame.valid_mask != nullptr && frame.valid_mask[idx] == 0U) {
                continue;
            }
            const float d_raw = frame.depth_m[idx];
            if (!std::isfinite(d_raw)) {
                continue;
            }
            const double d = static_cast<double>(d_raw);
            if (d < kMinDepth || d > kMaxDepth) {
                continue;
            }
            ++valid_total;

            const double xn = (static_cast<double>(u) - cx) * inv_fx;
            const Eigen::Vector3d p_opt(xn * d, yn * d, d);
            const Eigen::Vector3d p_bg = R_bg_opt * p_opt + t_bg_opt;

            // Project into expected bridge frame anchored at (0, expected_lat_bg_m) along expected_yaw_bg_rad
            const double dx = p_bg.x();
            const double dy = p_bg.y() - expected_lat_bg_m;
            const double s_loc = ca * dx + sa * dy;
            const double t_loc = -sa * dx + ca * dy;

            if (s_loc < kSMin || s_loc > kSMax || std::abs(t_loc) > t_keep_max) {
                continue;
            }
            if (p_bg.z() < -0.58 || p_bg.z() > -0.10) {
                continue;
            }
            pts.push_back(LocalPt{s_loc, t_loc, p_bg.z()});

            // Collect candidate deck height samples in inner corridor directly ahead of robot feet
            if (s_loc >= 0.62 && s_loc <= 1.65 && std::abs(t_loc) <= half_w_exp * 0.72 &&
                p_bg.z() >= -0.370 && p_bg.z() <= -0.220) {
                deck_z_samples.push_back(p_bg.z());
                deck_sz_samples.emplace_back(s_loc, p_bg.z());
            }
        }
    }

    out.valid_depth_ratio = (sampled_total > 0)
        ? (static_cast<double>(valid_total) / static_cast<double>(sampled_total))
        : 0.0;
    if (out.valid_depth_ratio < 0.08) {
        out.valid_frame = false;
        return Status::kOk;
    }
    out.valid_frame = true;

    if (deck_z_samples.size() < 25) {
        return Status::kOk;
    }

    const double z_deck = compute_median(deck_z_samples);
    // Fit clamped linear deck height trend z_deck(s) = z0 + kz * s (|kz| <= tan(2.5 deg) = 0.044)
    // to absorb +/-1.5 deg camera extrinsic pitch bias without faking a mid-bridge exit drop-off!
    double z_deck_0 = z_deck;
    double z_deck_slope = 0.0;
    {
        double sum_s = 0.0, sum_z = 0.0;
        int32_t cnt_in = 0;
        for (const auto& sz : deck_sz_samples) {
            if (std::abs(sz.second - z_deck) <= 0.040) {
                sum_s += sz.first;
                sum_z += sz.second;
                ++cnt_in;
            }
        }
        if (cnt_in >= 25) {
            const double ms = sum_s / static_cast<double>(cnt_in);
            const double mz = sum_z / static_cast<double>(cnt_in);
            double num = 0.0, den = 0.0;
            for (const auto& sz : deck_sz_samples) {
                if (std::abs(sz.second - z_deck) <= 0.040) {
                    const double ds = sz.first - ms;
                    num += ds * (sz.second - mz);
                    den += ds * ds;
                }
            }
            if (den > 0.05) {
                z_deck_slope = std::clamp(num / den, -0.044, 0.044);
                z_deck_0 = mz - z_deck_slope * ms;
            }
        }
    }
    auto eval_z_deck = [&](double s_val) noexcept -> double {
        return z_deck_0 + z_deck_slope * s_val;
    };
    const double drop_thresh_m = std::max(0.045, 0.50 * expected_height_m);

    // Slice longitudinal axis into 4 cm bins to extract left/right deck edges & verify side drop-off
    constexpr double kBinM = 0.04;
    constexpr int32_t kNumBins = static_cast<int32_t>((kSMax - kSMin) / kBinM) + 1;
    struct BinStats {
        int32_t deck_cnt = 0;
        double t_min = std::numeric_limits<double>::infinity();
        double t_max = -std::numeric_limits<double>::infinity();
        int32_t left_low = 0;
        int32_t right_low = 0;
        int32_t left_near_low = 0;
        int32_t right_near_low = 0;
        int32_t left_high = 0;
        int32_t right_high = 0;
    };
    std::vector<BinStats> bins(static_cast<std::size_t>(kNumBins));

    for (const auto& p : pts) {
        const int32_t bi = static_cast<int32_t>(std::floor((p.s - kSMin) / kBinM));
        if (bi < 0 || bi >= kNumBins) {
            continue;
        }
        auto& b = bins[static_cast<std::size_t>(bi)];
        const double dz = p.z - eval_z_deck(p.s);
        if (std::abs(dz) <= 0.032 && std::abs(p.t) <= half_w_exp + 0.14) {
            ++b.deck_cnt;
            b.t_min = std::min(b.t_min, p.t);
            b.t_max = std::max(b.t_max, p.t);
        }
    }

    // Second pass: verify both left and right drop-offs (including immediate 2.5..11 cm band to
    // distinguish genuine intact bridge edges from edges eaten by a single-sided connected hole!)
    for (const auto& p : pts) {
        const int32_t bi = static_cast<int32_t>(std::floor((p.s - kSMin) / kBinM));
        if (bi < 0 || bi >= kNumBins) {
            continue;
        }
        auto& b = bins[static_cast<std::size_t>(bi)];
        if (b.deck_cnt < 4) {
            continue;
        }
        const double dz = p.z - eval_z_deck(p.s);
        if (p.t >= b.t_max + 0.025 && p.t <= b.t_max + 0.28) {
            if (dz <= -drop_thresh_m) {
                if (p.t >= b.t_max + 0.045) ++b.left_low;
                if (p.t <= b.t_max + 0.115) ++b.left_near_low;
            } else if (dz >= -0.025 && p.t >= b.t_max + 0.045) {
                ++b.left_high;
            }
        } else if (p.t <= b.t_min - 0.025 && p.t >= b.t_min - 0.28) {
            if (dz <= -drop_thresh_m) {
                if (p.t <= b.t_min - 0.045) ++b.right_low;
                if (p.t >= b.t_min - 0.115) ++b.right_near_low;
            } else if (dz >= -0.025 && p.t <= b.t_min - 0.045) {
                ++b.right_high;
            }
        }
    }

    std::vector<double> valid_s;
    std::vector<double> valid_tc;
    std::vector<double> valid_w;
    valid_s.reserve(static_cast<std::size_t>(kNumBins));
    valid_tc.reserve(static_cast<std::size_t>(kNumBins));
    valid_w.reserve(static_cast<std::size_t>(kNumBins));

    const double w_full_lo = expected_width_m * 0.85;
    const double w_full_hi = expected_width_m * 1.18;
    const double w_one_side_lo = expected_width_m * 0.42;
    double raw_deck_s_max = 0.0;

    for (int32_t bi = 0; bi < kNumBins; ++bi) {
        const auto& b = bins[static_cast<std::size_t>(bi)];
        if (b.deck_cnt < 4) {
            continue;
        }
        const double w_bin = b.t_max - b.t_min;
        if (w_bin < w_one_side_lo || w_bin > expected_width_m * 1.28) {
            continue;
        }
        if (b.left_high > 1 || b.right_high > 1) {
            continue;
        }
        const double s_mid = kSMin + (static_cast<double>(bi) + 0.5) * kBinM;

        const bool left_intact = (b.left_near_low >= 1 && b.left_low >= 2);
        const bool right_intact = (b.right_near_low >= 1 && b.right_low >= 2);

        if (w_bin >= w_full_lo && w_bin <= w_full_hi && (b.left_low >= 2 || b.right_low >= 2)) {
            raw_deck_s_max = std::max(raw_deck_s_max, s_mid);
            valid_s.push_back(s_mid);
            valid_tc.push_back(0.5 * (b.t_min + b.t_max));
            valid_w.push_back(w_bin);
        } else if (w_bin < w_full_lo && left_intact && !right_intact) {
            // Right edge eaten by connected hole/occlusion -> reconstruct centerline from intact
            // left edge + locked bridge half-width (prevents 5 cm lateral pull toward the hole!).
            const double tc_est = b.t_max - half_w_exp;
            if (std::abs(tc_est) <= 0.12) {
                raw_deck_s_max = std::max(raw_deck_s_max, s_mid);
                valid_s.push_back(s_mid);
                valid_tc.push_back(tc_est);
                valid_w.push_back(expected_width_m);
            }
        } else if (w_bin < w_full_lo && right_intact && !left_intact) {
            // Left edge eaten by connected hole/occlusion -> reconstruct centerline from intact
            // right edge + locked bridge half-width.
            const double tc_est = b.t_min + half_w_exp;
            if (std::abs(tc_est) <= 0.12) {
                raw_deck_s_max = std::max(raw_deck_s_max, s_mid);
                valid_s.push_back(s_mid);
                valid_tc.push_back(tc_est);
                valid_w.push_back(expected_width_m);
            }
        } else if (w_bin >= expected_width_m * 0.72 && w_bin <= expected_width_m * 1.28 &&
                   (b.left_low >= 2 && b.right_low >= 2)) {
            raw_deck_s_max = std::max(raw_deck_s_max, s_mid);
            valid_s.push_back(s_mid);
            valid_tc.push_back(0.5 * (b.t_min + b.t_max));
            valid_w.push_back(w_bin);
        }
    }

    if (valid_s.size() < 4) {
        return Status::kOk;
    }

    // Robust Huber-weighted IRLS linear regression t_center(s) = t0 + slope * s
    // IMPORTANT: copy valid_tc before compute_median so (valid_s[i], valid_tc[i]) pairing is preserved!
    double slope = 0.0;
    std::vector<double> tc_copy = valid_tc;
    double t0 = compute_median(tc_copy);
    constexpr double kHuberLat = 0.012;
    for (int iter = 0; iter < 4; ++iter) {
        double sw = 0.0, sws = 0.0, swt = 0.0;
        for (std::size_t i = 0; i < valid_s.size(); ++i) {
            const double res = std::abs(valid_tc[i] - (t0 + slope * valid_s[i]));
            const double w_i = (iter == 0 || res <= kHuberLat) ? 1.0 : (kHuberLat / res);
            sw += w_i;
            sws += w_i * valid_s[i];
            swt += w_i * valid_tc[i];
        }
        if (sw < 1e-6) break;
        const double mean_s = sws / sw;
        const double mean_t = swt / sw;
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < valid_s.size(); ++i) {
            const double res = std::abs(valid_tc[i] - (t0 + slope * valid_s[i]));
            const double w_i = (iter == 0 || res <= kHuberLat) ? 1.0 : (kHuberLat / res);
            const double ds = valid_s[i] - mean_s;
            num += w_i * ds * (valid_tc[i] - mean_t);
            den += w_i * ds * ds;
        }
        slope = (den > 1e-4) ? std::clamp(num / den, -0.35, 0.35) : 0.0;
        t0 = mean_t - slope * mean_s;
    }
    const double dyaw = std::atan(slope);

    // Refine exact deck s_max robustly using 96th-percentile of far deck points (avoids single-pixel +1cm max bias)
    std::vector<double> far_s_pts;
    far_s_pts.reserve(256);
    double s_min_exact = valid_s.front();
    for (const auto& p : pts) {
        const double tc = t0 + slope * p.s;
        if (std::abs(p.z - eval_z_deck(p.s)) <= 0.028 && std::abs(p.t - tc) <= half_w_exp * 0.85) {
            if (p.s <= raw_deck_s_max + 0.05 && p.s >= valid_s.back() - 0.14) {
                far_s_pts.push_back(p.s);
            }
            s_min_exact = std::min(s_min_exact, p.s);
        }
    }
    double s_max_exact = valid_s.back();
    if (!far_s_pts.empty()) {
        const std::size_t q_idx = std::min(
            far_s_pts.size() - 1,
            static_cast<std::size_t>(0.96 * static_cast<double>(far_s_pts.size() - 1)));
        std::nth_element(
            far_s_pts.begin(),
            far_s_pts.begin() + static_cast<std::ptrdiff_t>(q_idx),
            far_s_pts.end());
        s_max_exact = far_s_pts[q_idx];
    }

    // Convert fitted line back to B_g frame
    const double final_yaw_bg = wrap_angle_rad(expected_yaw_bg_rad + dyaw);
    // Point on centerline at s = 0 in local frame is (0, expected_lat_bg_m) + t0 * (-sa, ca)
    const Eigen::Vector2d p0_bg(-t0 * sa, expected_lat_bg_m + t0 * ca);
    // Signed lateral coordinate of centerline at x_bg = 0 along final_yaw_bg
    const double c_f = std::cos(final_yaw_bg);
    const double s_f = std::sin(final_yaw_bg);
    const double lat_center_bg = -s_f * p0_bg.x() + c_f * p0_bg.y();

    out.deck_visible = true;
    out.lateral_center_bg_m = lat_center_bg;
    out.deck_yaw_bg_rad = final_yaw_bg;
    out.measured_width_m = compute_median(valid_w);
    out.deck_x_min_bg_m = s_min_exact;
    out.deck_x_max_bg_m = s_max_exact;
    out.confidence = std::clamp(static_cast<double>(valid_s.size()) / 12.0, 0.2, 1.0);

    // Strict far exit edge detection: NEVER fabricate from range/FOV truncation!
    if (s_max_exact >= 0.72 && s_max_exact <= 2.48) {
        const double tc_end = t0 + slope * s_max_exact;
        const Eigen::Vector3d exit_bg(
            s_max_exact * ca - tc_end * sa,
            expected_lat_bg_m + s_max_exact * sa + tc_end * ca,
            eval_z_deck(s_max_exact));
        const Eigen::Vector3d beyond_bg(
            (s_max_exact + 0.14) * ca - tc_end * sa,
            expected_lat_bg_m + (s_max_exact + 0.14) * sa + tc_end * ca,
            eval_z_deck(s_max_exact + 0.14));

        // Verify beyond_bg projects well inside camera FOV & depth range
        const Eigen::Vector3d p_opt_bey = R_bg_opt.transpose() * (beyond_bg - t_bg_opt);
        bool fov_ok = false;
        if (p_opt_bey.z() > 0.35 && p_opt_bey.z() < kMaxDepth - 0.25) {
            const double u_b = frame.intrinsics.fx * (p_opt_bey.x() / p_opt_bey.z()) + cx;
            const double v_b = frame.intrinsics.fy * (p_opt_bey.y() / p_opt_bey.z()) + cy;
            fov_ok = (u_b >= 12.0 && u_b <= static_cast<double>(w - 13) &&
                      v_b >= 12.0 && v_b <= static_cast<double>(h - 13));
        }

        if (fov_ok) {
            int32_t exit_low_pts = 0;
            int32_t exit_high_pts = 0;
            int32_t beyond_deck_pts = 0;
            for (const auto& p : pts) {
                if (std::abs(p.t - tc_end) <= half_w_exp * 0.72) {
                    const double dz = p.z - eval_z_deck(p.s);
                    if (p.s >= s_max_exact + 0.04 && p.s <= s_max_exact + 0.34) {
                        if (dz <= -drop_thresh_m) {
                            ++exit_low_pts;
                        } else if (dz >= -0.025) {
                            ++exit_high_pts;
                        }
                    } else if (p.s > s_max_exact + 0.34 && p.s <= kSMax && std::abs(dz) <= 0.035) {
                        ++beyond_deck_pts;
                    }
                }
            }
            // Reject mid-bridge connected holes that still have bridge deck continuing beyond them!
            if (exit_low_pts >= 8 && exit_high_pts <= 2 && beyond_deck_pts < 6) {
                out.exit_edge_visible = true;
                out.exit_pos_bg = {exit_bg.x(), exit_bg.y(), exit_bg.z()};
            }
        }
    }

    return Status::kOk;
}

BridgeSkillFSM::BridgeSkillFSM() noexcept {
    tracker_.configure(cfg_.tracker);
    reset();
}

BridgeSkillFSM::BridgeSkillFSM(const BridgeFsmConfig& cfg) noexcept {
    if (validate_bridge_fsm_config(cfg) == Status::kOk) {
        cfg_ = cfg;
    }
    tracker_.configure(cfg_.tracker);
    reset();
}

Status BridgeSkillFSM::configure(const BridgeFsmConfig& cfg) noexcept {
    const Status st = validate_bridge_fsm_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    tracker_.configure(cfg_.tracker);
    reset();
    return Status::kOk;
}

void BridgeSkillFSM::interrupt_observations() noexcept {
    // SEARCH has no lock. Keep its origin and distance budget intact.
    if (state_ == BridgeFsmState::kSearch || state_ == BridgeFsmState::kNext) return;
    const auto reason = state_ == BridgeFsmState::kHold ? hold_reason_ : BridgeHoldReason::kOdomTimeout;
    reset();
    state_ = BridgeFsmState::kHold;
    hold_reason_ = reason;
}

void BridgeSkillFSM::reset() noexcept {
    tracker_.reset();
    state_ = BridgeFsmState::kSearch;
    hold_reason_ = BridgeHoldReason::kNone;

    has_last_time_ = false;
    last_time_s_ = 0.0;

    has_search_origin_ = false;
    search_origin_x_ = 0.0;
    search_origin_y_ = 0.0;
    search_origin_yaw_ = 0.0;

    has_locked_bridge_ = false;
    p1_odom_ = {0.0, 0.0, 0.0};
    p2_odom_ = {0.0, 0.0, 0.0};
    p4_odom_ = {0.0, 0.0, 0.0};
    bridge_axis_yaw_odom_ = 0.0;
    bridge_width_m_ = cfg_.default_bridge_width_m;
    bridge_height_m_ = 0.10;
    bridge_length_m_ = cfg_.default_bridge_length_m;
    entrance_frozen_ = false;
    exit_locked_ = false;
    exit_frozen_ = false;
    exit_obs_votes_ = 0;
    pending_exit_length_m_ = 0.0;

    has_active_path_ = false;
    active_path_ = Path2D{};
    plan_version_ = 0;

    has_last_valid_vis_time_ = false;
    last_valid_vis_time_s_ = 0.0;
    odom_var_xy_at_vis_ = 0.0;
    odom_var_yaw_at_vis_ = 0.0;
    early_vision_loss_count_ = 0;
    reacquire_attempts_ = 0;

    has_align_start_time_ = false;
    align_start_time_s_ = 0.0;
    blind_mode_active_ = false;
    blind_start_time_s_ = 0.0;
    blind_accum_dist_m_ = 0.0;
    has_prev_odom_xy_ = false;
    prev_odom_x_ = 0.0;
    prev_odom_y_ = 0.0;
    low_conf_align_ticks_ = 0;
    low_conf_cross_ticks_ = 0;
    near_collapsed_cross_ticks_ = 0;

    verify_settled_ticks_ = 0;
    last_clearance_passed_ = false;
}

void BridgeSkillFSM::configure_tracker_for_speed(double cruise_speed, double min_conf) noexcept {
    PathTrackerConfig tcfg = cfg_.tracker;
    tcfg.cruise_speed_m_s = cruise_speed;
    tcfg.min_confidence = min_conf;
    tcfg.odom_timeout_s = cfg_.odom_timeout_s;
    tcfg.max_tilt_stop_rad = cfg_.max_tilt_stop_rad;
    if (tcfg.max_vx_fwd_m_s < cruise_speed + 0.10) {
        tcfg.max_vx_fwd_m_s = std::min(1.0, cruise_speed + 0.12);
    }
    tracker_.configure(tcfg);
}

void BridgeSkillFSM::update_h_frame_anchors() noexcept {
    const double ca = std::cos(bridge_axis_yaw_odom_);
    const double sa = std::sin(bridge_axis_yaw_odom_);
    p1_odom_ = {
        p2_odom_[0] - cfg_.approach_offset_a_m * ca,
        p2_odom_[1] - cfg_.approach_offset_a_m * sa,
        p2_odom_[2],
    };
    p4_odom_ = {
        p2_odom_[0] + bridge_length_m_ * ca,
        p2_odom_[1] + bridge_length_m_ * sa,
        p2_odom_[2],
    };
}

void BridgeSkillFSM::project_robot_into_h(
    double rx,
    double ry,
    double ryaw,
    double& x_h,
    double& y_h,
    double& yaw_h) const noexcept {
    if (!has_locked_bridge_) {
        x_h = 0.0;
        y_h = 0.0;
        yaw_h = 0.0;
        return;
    }
    const double ca = std::cos(bridge_axis_yaw_odom_);
    const double sa = std::sin(bridge_axis_yaw_odom_);
    const double dx = rx - p2_odom_[0];
    const double dy = ry - p2_odom_[1];
    x_h = ca * dx + sa * dy;
    y_h = -sa * dx + ca * dy;
    yaw_h = wrap_angle_rad(ryaw - bridge_axis_yaw_odom_);
}

bool BridgeSkillFSM::compute_four_feet_fk(
    const LegOdomState& odom,
    const std::array<double, kNumJoints>& q_joints,
    BridgeFsmOutput& out) const noexcept {
    for (double v : q_joints) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    const Eigen::Vector3d p_ob(odom.pos_odom[0], odom.pos_odom[1], odom.pos_odom[2]);
    const Eigen::Matrix3d R_ob = quat_wxyz_to_rotmat(odom.quat_odom_body_wxyz);

    const double ca = std::cos(bridge_axis_yaw_odom_);
    const double sa = std::sin(bridge_axis_yaw_odom_);

    double sum_abs_y_body = 0.0;
    double max_abs_y_body = 0.0;
    double min_s_past_exit = std::numeric_limits<double>::infinity();

    for (std::size_t leg = 0; leg < kNumLegs; ++leg) {
        const Eigen::Vector3d q_leg(
            q_joints[leg * 3 + 0], q_joints[leg * 3 + 1], q_joints[leg * 3 + 2]);
        Eigen::Vector3d p_foot_b = Eigen::Vector3d::Zero();
        if (compute_foot_position_body(static_cast<LegId>(leg), q_leg, p_foot_b) != Status::kOk) {
            return false;
        }
        sum_abs_y_body += std::abs(p_foot_b.y());
        max_abs_y_body = std::max(max_abs_y_body, std::abs(p_foot_b.y()));

        const Eigen::Vector3d p_foot_o = p_ob + R_ob * p_foot_b;
        out.foot_pos_odom[leg] = {p_foot_o.x(), p_foot_o.y(), p_foot_o.z()};

        if (has_locked_bridge_) {
            const double dx = p_foot_o.x() - p2_odom_[0];
            const double dy = p_foot_o.y() - p2_odom_[1];
            const double s_f = ca * dx + sa * dy;
            const double t_f = -sa * dx + ca * dy;
            out.foot_s_in_h[leg] = s_f;
            out.foot_t_in_h[leg] = t_f;
            const double s_past = (s_f - cfg_.foot_radius_m) - bridge_length_m_;
            min_s_past_exit = std::min(min_s_past_exit, s_past);
        }
    }

    // Use real-time FK(q) lateral stance envelope (mean outer half-width blended with max) + contact pad + swing margin
    const double mean_abs_y_body = 0.25 * sum_abs_y_body;
    const double stance_half_w = 0.70 * mean_abs_y_body + 0.30 * max_abs_y_body;
    out.measured_foot_half_width_m = stance_half_w + cfg_.foot_contact_pad_m + cfg_.foot_swing_margin_m;

    if (has_locked_bridge_) {
        out.rear_foot_min_s_past_exit_m = min_s_past_exit;
        out.all_feet_cleared_exit = (min_s_past_exit >= cfg_.rear_foot_clear_margin_m);
    } else {
        out.rear_foot_min_s_past_exit_m = -std::numeric_limits<double>::infinity();
        out.all_feet_cleared_exit = false;
    }
    return true;
}

bool BridgeSkillFSM::build_search_path(double rx, double ry, double ryaw) noexcept {
    Path2D path{};
    const Status st = generate_straight_path_from_heading(
        Eigen::Vector2d(rx, ry), ryaw, cfg_.search_step_m, cfg_.path_ds_m, path, true, ryaw);
    if (st != Status::kOk) {
        return false;
    }
    active_path_ = std::move(path);
    has_active_path_ = true;
    ++plan_version_;
    configure_tracker_for_speed(cfg_.search_speed_m_s, cfg_.min_odom_confidence_align);
    tracker_.set_path(active_path_);
    return true;
}

bool BridgeSkillFSM::build_align_path(double rx, double ry, double ryaw, bool preserve_progress) noexcept {
    double x_h = 0.0, y_h = 0.0, yaw_h = 0.0;
    project_robot_into_h(rx, ry, ryaw, x_h, y_h, yaw_h);

    // Target alignment point sits right at the pre-entry gate (-pre_entry_gate_dist_m, 0) in H frame
    const double target_x_h = -cfg_.pre_entry_gate_dist_m;
    const double lon_span = target_x_h - x_h;

    Path2D path{};
    if (lon_span >= 0.18) {
        // Stage 3 quintic polynomial smooth S-curve in H frame (zero 1st & 2nd derivatives at endpoints!)
        QuinticSCurveConfig scfg{};
        scfg.start_x = rx;
        scfg.start_y = ry;
        scfg.longitudinal_length_m = lon_span;
        scfg.lateral_offset_m = -y_h;  // bring y_h -> 0 smoothly
        scfg.frame_yaw_rad = bridge_axis_yaw_odom_;
        scfg.ds_m = cfg_.path_ds_m;
        // Use configured align_speed_m_s (scaling down only when analytical lateral velocity exceeds cap)
        const double vy_cap = std::max(0.24, cfg_.tracker.max_vy_ff_m_s);
        scfg.nominal_vx_m_s = cfg_.align_speed_m_s;
        const double peak_vy = compute_quintic_scurve_peak_vy(lon_span, -y_h, scfg.nominal_vx_m_s);
        if (std::isfinite(peak_vy) && peak_vy > vy_cap) {
            scfg.nominal_vx_m_s = std::max(0.10, scfg.nominal_vx_m_s * ((vy_cap - 0.02) / peak_vy));
        }
        scfg.max_lateral_vel_m_s = std::max(0.35, vy_cap + 0.08);
        scfg.keep_heading_aligned_to_frame = false;
        scfg.start_heading_rad = ryaw;
        scfg.end_heading_rad = bridge_axis_yaw_odom_;

        if (generate_quintic_scurve_path(scfg, path) != Status::kOk) {
            const double ca = std::cos(bridge_axis_yaw_odom_);
            const double sa = std::sin(bridge_axis_yaw_odom_);
            const Eigen::Vector2d goal_o(
                p2_odom_[0] + target_x_h * ca,
                p2_odom_[1] + target_x_h * sa);
            if (generate_straight_path(
                    Eigen::Vector2d(rx, ry), goal_o, cfg_.path_ds_m, path,
                    true, ryaw, bridge_axis_yaw_odom_) != Status::kOk) {
                return false;
            }
        }
        // Optional tangent fly-through extension past the pre-entry gate so PathTracker
        // maintains cruise speed through the gate check instead of braking early to a crawl.
        // Safety gate & min_pre_entry_standoff checks remain strictly enforced in step().
        if (cfg_.align_flythrough_ext_m > 1e-4 && !path.points.empty()) {
            const double ca = std::cos(bridge_axis_yaw_odom_);
            const double sa = std::sin(bridge_axis_yaw_odom_);
            const PathPoint2D tail = path.points.back();
            const int n_ext = std::max(1, static_cast<int>(std::ceil(cfg_.align_flythrough_ext_m / cfg_.path_ds_m)));
            const double step_ext = cfg_.align_flythrough_ext_m / static_cast<double>(n_ext);
            path.points.reserve(path.points.size() + static_cast<std::size_t>(n_ext));
            for (int k = 1; k <= n_ext; ++k) {
                const double d = static_cast<double>(k) * step_ext;
                PathPoint2D ep{};
                ep.s = tail.s + d;
                ep.x = tail.x + d * ca;
                ep.y = tail.y + d * sa;
                ep.tangent_yaw = bridge_axis_yaw_odom_;
                ep.heading_yaw = bridge_axis_yaw_odom_;
                ep.curvature = 0.0;
                path.points.push_back(ep);
            }
            path.total_length = path.points.back().s;
        }
    } else {
        // Already near pre-entry gate: generate short precision straight/lateral alignment to (-min_standoff, 0)
        const double goal_x_h = std::max(x_h + 0.06, -cfg_.min_pre_entry_standoff_m);
        const double ca = std::cos(bridge_axis_yaw_odom_);
        const double sa = std::sin(bridge_axis_yaw_odom_);
        const Eigen::Vector2d goal_o(
            p2_odom_[0] + goal_x_h * ca,
            p2_odom_[1] + goal_x_h * sa);
        if (generate_straight_path(
                Eigen::Vector2d(rx, ry), goal_o, cfg_.path_ds_m, path,
                true, ryaw, bridge_axis_yaw_odom_) != Status::kOk) {
            return false;
        }
    }

    (void)preserve_progress;
    active_path_ = std::move(path);
    has_active_path_ = true;
    ++plan_version_;
    configure_tracker_for_speed(cfg_.align_speed_m_s, cfg_.min_odom_confidence_align);
    tracker_.set_path(active_path_);
    return true;
}

bool BridgeSkillFSM::build_cross_path(
    double rx, double ry, double start_s_h, bool preserve_integrators) noexcept {
    const double ca = std::cos(bridge_axis_yaw_odom_);
    const double sa = std::sin(bridge_axis_yaw_odom_);
    const double s_start = std::min(start_s_h, bridge_length_m_);
    const double s_end = bridge_length_m_ + cfg_.exit_clear_target_extra_m;

    const Eigen::Vector2d p_start(
        p2_odom_[0] + s_start * ca,
        p2_odom_[1] + s_start * sa);
    const Eigen::Vector2d p_end(
        p2_odom_[0] + s_end * ca,
        p2_odom_[1] + s_end * sa);
    (void)rx;
    (void)ry;

    Path2D path{};
    if (generate_straight_path(
            p_start, p_end, cfg_.path_ds_m, path,
            true, bridge_axis_yaw_odom_, bridge_axis_yaw_odom_) != Status::kOk) {
        return false;
    }
    active_path_ = std::move(path);
    has_active_path_ = true;
    ++plan_version_;
    const double spd = (state_ == BridgeFsmState::kVerify) ? cfg_.verify_speed_m_s : cfg_.cross_speed_m_s;
    configure_tracker_for_speed(spd, cfg_.min_odom_confidence_cross);
    if (preserve_integrators) {
        tracker_.update_path_in_place(active_path_);
    } else {
        tracker_.set_path(active_path_);
    }
    return true;
}

void BridgeSkillFSM::evaluate_clearance_gate(
    const LegOdomState& odom,
    double x_h,
    double y_h,
    double yaw_h,
    double foot_half_w,
    BridgeFsmOutput& out) const noexcept {
    const double var_xy = std::max(0.0, odom.pose_cov_6x6[0]) + std::max(0.0, odom.pose_cov_6x6[7]);
    const double var_yaw = std::max(0.0, odom.pose_cov_6x6[35]);
    const double rel_var_xy = std::max(0.0, var_xy - odom_var_xy_at_vis_);
    const double rel_var_yaw = std::max(0.0, var_yaw - odom_var_yaw_at_vis_);

    const double lat_std = std::sqrt(0.5 * rel_var_xy + cfg_.lock_lat_std_m * cfg_.lock_lat_std_m);
    const double yaw_std = std::sqrt(rel_var_yaw + cfg_.lock_yaw_std_rad * cfg_.lock_yaw_std_rad);

    const double lat_bound = cfg_.cov_sigma_mult * lat_std;
    const double yaw_bound = std::min(0.5 * kPi, std::abs(yaw_h) + cfg_.cov_sigma_mult * yaw_std);

    // Remaining entrance blind distance D_blind
    const double d_blind = std::max(cfg_.default_blind_dist_m, std::max(0.0, -x_h));

    const double clearance_req =
        std::abs(y_h) + lat_bound + d_blind * std::sin(yaw_bound) + cfg_.tracking_margin_m;
    const double clearance_avail = 0.5 * bridge_width_m_ - foot_half_w;
    const double clearance_margin = clearance_avail - clearance_req;

    // Longitudinal braking distance vs confirmed support runway
    const double v_fwd = std::max(0.0, std::hypot(odom.vel_body[0], odom.vel_body[1]));
    const double brake_dist =
        (v_fwd * v_fwd) / (2.0 * cfg_.max_brake_decel_m_s2) + v_fwd * cfg_.brake_lead_time_s;
    const double confirmed_runway = std::max(0.0, bridge_length_m_);

    out.clearance_required_m = clearance_req;
    out.clearance_available_m = clearance_avail;
    out.clearance_margin_m = clearance_margin;
    out.brake_dist_m = brake_dist;

    const bool odom_ok =
        odom.initialized &&
        (odom.health != LegOdomHealth::kUninitialized) &&
        (odom.health != LegOdomHealth::kAirborne) &&
        (odom.health != LegOdomHealth::kFault) &&
        (odom.confidence >= cfg_.min_odom_confidence_align) &&
        (std::sqrt(rel_var_xy) <= cfg_.max_blind_pos_std_m) &&
        (std::sqrt(rel_var_yaw) <= cfg_.max_blind_yaw_std_rad);

    const bool runway_ok =
        (confirmed_runway >= cfg_.min_support_runway_m) &&
        (brake_dist <= confirmed_runway);

    out.clearance_gate_passed =
        odom_ok && runway_ok && (clearance_margin > cfg_.min_clearance_margin_m);
}

void BridgeSkillFSM::enter_hold(BridgeHoldReason reason, BridgeFsmOutput& out) noexcept {
    state_ = BridgeFsmState::kHold;
    hold_reason_ = reason;
    tracker_.reset();
    out.state = state_;
    out.hold_reason = hold_reason_;
    out.vx_cmd = 0.0;
    out.vy_cmd = 0.0;
    out.wz_cmd = 0.0;
}

void BridgeSkillFSM::populate_common_output(
    const LegOdomState& odom,
    double x_h,
    double y_h,
    double yaw_h,
    BridgeFsmOutput& out) const noexcept {
    out.state = state_;
    out.hold_reason = hold_reason_;
    out.entrance_frozen = entrance_frozen_;
    out.exit_locked = exit_locked_;
    out.exit_frozen = exit_frozen_;
    out.blind_mode_active = blind_mode_active_;
    out.skill_completed = (state_ == BridgeFsmState::kNext);

    out.plan_version = plan_version_;
    out.exit_obs_votes = exit_obs_votes_;
    out.early_vision_loss_count = early_vision_loss_count_;

    out.bridge_width_m = bridge_width_m_;
    out.bridge_length_m = bridge_length_m_;
    out.bridge_axis_yaw_odom = bridge_axis_yaw_odom_;
    out.p1_odom = p1_odom_;
    out.p2_odom = p2_odom_;
    out.p4_odom = p4_odom_;

    out.robot_x_in_h_m = x_h;
    out.robot_y_in_h_m = y_h;
    out.robot_yaw_in_h_rad = yaw_h;

    out.blind_dist_m = blind_accum_dist_m_;
    out.blind_time_s = blind_mode_active_ ? std::max(0.0, last_time_s_ - blind_start_time_s_) : 0.0;
    out.odom_pos_std_m = std::sqrt(
        std::max(0.0, odom.pose_cov_6x6[0]) + std::max(0.0, odom.pose_cov_6x6[7]));
    out.odom_yaw_std_rad = std::sqrt(std::max(0.0, odom.pose_cov_6x6[35]));
}

Status BridgeSkillFSM::step(
    double sim_time_s,
    const LegOdomState& odom_state,
    double odom_age_s,
    const std::array<double, kNumJoints>& q_joints,
    const BridgeTrackState* track_opt,
    bool has_new_vision_frame,
    bool vision_frame_valid,
    const BridgeDeckAheadObs* deck_obs_opt,
    BridgeFsmOutput& out) noexcept {
    out = BridgeFsmOutput{};

    // 1. Strict timestamp & finiteness validation
    if (!std::isfinite(sim_time_s) || !std::isfinite(odom_age_s)) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kNonFiniteValue;
    }
    if (sim_time_s <= 0.0 || odom_age_s < 0.0) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kInvalidArgument;
    }
    if (has_last_time_ && sim_time_s <= last_time_s_ + 1e-9) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kNonMonotonicTimestamp;
    }

    const double dt = has_last_time_ ? (sim_time_s - last_time_s_) : 0.02;
    has_last_time_ = true;
    last_time_s_ = sim_time_s;

    if (!std::isfinite(odom_state.sim_time_s) || !std::isfinite(odom_state.confidence) ||
        !std::isfinite(odom_state.pos_odom[0]) || !std::isfinite(odom_state.pos_odom[1]) ||
        !std::isfinite(odom_state.pos_odom[2]) ||
        !std::isfinite(odom_state.vel_odom[0]) || !std::isfinite(odom_state.vel_odom[1]) ||
        !std::isfinite(odom_state.vel_odom[2]) ||
        !std::isfinite(odom_state.vel_body[0]) || !std::isfinite(odom_state.vel_body[1]) ||
        !std::isfinite(odom_state.vel_body[2]) ||
        !std::isfinite(odom_state.ang_vel_body[0]) || !std::isfinite(odom_state.ang_vel_body[1]) ||
        !std::isfinite(odom_state.ang_vel_body[2])) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kNonFiniteValue;
    }
    for (double c : odom_state.pose_cov_6x6) {
        if (!std::isfinite(c)) {
            enter_hold(BridgeHoldReason::kInvalidInput, out);
            return Status::kNonFiniteValue;
        }
    }
    for (double c : odom_state.twist_cov_6x6) {
        if (!std::isfinite(c)) {
            enter_hold(BridgeHoldReason::kInvalidInput, out);
            return Status::kNonFiniteValue;
        }
    }
    if (deck_obs_opt != nullptr && deck_obs_opt->valid_frame && deck_obs_opt->deck_visible) {
        if (!std::isfinite(deck_obs_opt->deck_yaw_bg_rad) ||
            !std::isfinite(deck_obs_opt->lateral_center_bg_m) ||
            !std::isfinite(deck_obs_opt->measured_width_m) ||
            (deck_obs_opt->exit_edge_visible &&
             (!std::isfinite(deck_obs_opt->exit_pos_bg[0]) ||
              !std::isfinite(deck_obs_opt->exit_pos_bg[1]) ||
              !std::isfinite(deck_obs_opt->exit_pos_bg[2])))) {
            enter_hold(BridgeHoldReason::kInvalidInput, out);
            return Status::kNonFiniteValue;
        }
    }
    if (odom_state.confidence < 0.0 || odom_state.confidence > 1.0 ||
        odom_state.pose_cov_6x6[0] < 0.0 || odom_state.pose_cov_6x6[7] < 0.0 ||
        odom_state.pose_cov_6x6[35] < 0.0) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kInvalidArgument;
    }

    double roll = 0.0, pitch = 0.0, yaw = 0.0;
    if (!quat_wxyz_to_rpy(odom_state.quat_odom_body_wxyz, roll, pitch, yaw)) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kInvalidQuaternion;
    }

    const double rx = odom_state.pos_odom[0];
    const double ry = odom_state.pos_odom[1];

    // 2. Always compute exact Stage 2 FK(q) 4-foot positions & envelope first
    if (!compute_four_feet_fk(odom_state, q_joints, out)) {
        enter_hold(BridgeHoldReason::kInvalidInput, out);
        return Status::kInvalidJointData;
    }

    double x_h = 0.0, y_h = 0.0, yaw_h = 0.0;
    project_robot_into_h(rx, ry, yaw, x_h, y_h, yaw_h);

    // 3. Global emergency safety monitors (odom timeout, extreme tilt, uninitialized/fault odom)
    if (odom_age_s > cfg_.odom_timeout_s) {
        enter_hold(BridgeHoldReason::kOdomTimeout, out);
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }
    if (!odom_state.initialized ||
        odom_state.health == LegOdomHealth::kUninitialized ||
        odom_state.health == LegOdomHealth::kFault) {
        enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }
    const double max_tilt = std::max(std::abs(roll), std::abs(pitch));
    if (max_tilt > cfg_.max_tilt_stop_rad) {
        enter_hold(BridgeHoldReason::kTiltExceeded, out);
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }

    // Track blind travel distance increment when blind_mode_active_
    if (has_prev_odom_xy_) {
        const double step_d = std::hypot(rx - prev_odom_x_, ry - prev_odom_y_);
        if (blind_mode_active_) {
            blind_accum_dist_m_ += step_d;
        }
    }
    has_prev_odom_xy_ = true;
    prev_odom_x_ = rx;
    prev_odom_y_ = ry;

    // 4. Terminal states: NEXT (completed) or HOLD (safe zero-velocity stop)
    if (state_ == BridgeFsmState::kNext) {
        out.vx_cmd = 0.0;
        out.vy_cmd = 0.0;
        out.wz_cmd = 0.0;
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }

    if (state_ == BridgeFsmState::kHold) {
        // Optional safe REACQUIRE only if configured, before entering bridge, and vision has recovered
        if (cfg_.allow_reacquire &&
            !entrance_frozen_ &&
            hold_reason_ == BridgeHoldReason::kUnexpectedEarlyVisionLoss &&
            reacquire_attempts_ < cfg_.max_reacquire_attempts &&
            has_new_vision_frame && vision_frame_valid &&
            track_opt != nullptr && track_opt->is_locked) {
            ++reacquire_attempts_;
            early_vision_loss_count_ = 0;
            hold_reason_ = BridgeHoldReason::kNone;
            state_ = BridgeFsmState::kReacquire;
        } else {
            out.vx_cmd = 0.0;
            out.vy_cmd = 0.0;
            out.wz_cmd = 0.0;
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }
    }

    // Global true-airborne / collapsed-confidence protection across ALL active states
    // (SEARCH / REACQUIRE / LOCK / ALIGN / CROSS / VERIFY).
    // - True suspension drops confidence to <= 0.052 (exact 0.05 in leg_odom & Carbon repro tests):
    //   ALWAYS triggers immediate 1-tick HOLD.
    // - At high crossing speeds (0.65-0.70 m/s), a normal upright 0.10 m exit step-down
    //   (sqrt(2*0.10/g) = 0.143 s) can briefly bottom at ~0.055 for a single 20 ms tick before
    //   touchdown. During CROSS/VERIFY, require 2 consecutive ticks (40 ms) or abnormal tilt
    //   in the narrow (0.052, 0.060] band; during SEARCH/LOCK/ALIGN, <= 0.10 already holds in 1 tick.
    if (odom_state.confidence <= 0.052) {
        enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }
    if (odom_state.confidence <= 0.060) {
        const bool in_cross_or_verify =
            (state_ == BridgeFsmState::kCross || state_ == BridgeFsmState::kVerify);
        if (!in_cross_or_verify || max_tilt > cfg_.tracker.max_tilt_slow_rad) {
            enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }
        ++near_collapsed_cross_ticks_;
        if (near_collapsed_cross_ticks_ >= 2) {
            enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }
    } else {
        near_collapsed_cross_ticks_ = 0;
    }

    // Helper: check whether Stage 4 track carries a fresh locked bridge pose
    const bool track_locked_valid =
        (track_opt != nullptr) &&
        track_opt->is_locked &&
        std::isfinite(track_opt->entrance_odom[0]) &&
        std::isfinite(track_opt->entrance_odom[1]) &&
        std::isfinite(track_opt->entrance_odom[2]) &&
        std::isfinite(track_opt->axis_yaw_odom) &&
        std::isfinite(track_opt->width_m) && track_opt->width_m > 0.10;

    // 5. State transitions & execution
    if (state_ == BridgeFsmState::kSearch || state_ == BridgeFsmState::kReacquire) {
        // Immediate 1-tick HOLD if confidence collapsed <= 0.10; tolerate brief 1-3 tick trot flight
        // (PathTracker outputs zero velocity on airborne/low-conf ticks), HOLD if sustained >= 4 ticks.
        if (odom_state.confidence <= 0.10) {
            enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }
        if (odom_state.health == LegOdomHealth::kAirborne ||
            odom_state.confidence < cfg_.min_odom_confidence_align) {
            ++low_conf_align_ticks_;
            if (low_conf_align_ticks_ >= 4) {
                enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }
        } else {
            low_conf_align_ticks_ = 0;
        }
        if (!has_search_origin_) {
            has_search_origin_ = true;
            search_origin_x_ = rx;
            search_origin_y_ = ry;
            search_origin_yaw_ = yaw;
            build_search_path(rx, ry, yaw);
        }

        // Unexpected vision loss during SEARCH / REACQUIRE (e.g. sensor completely dead/all-NaN)
        if (has_new_vision_frame) {
            if (!vision_frame_valid) {
                ++early_vision_loss_count_;
                if (early_vision_loss_count_ >= cfg_.max_early_vision_loss_frames) {
                    enter_hold(BridgeHoldReason::kUnexpectedEarlyVisionLoss, out);
                    populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                    return Status::kOk;
                }
            } else {
                early_vision_loss_count_ = 0;
                has_last_valid_vis_time_ = true;
                last_valid_vis_time_s_ = sim_time_s;
            }
        } else if (has_last_valid_vis_time_ &&
                   (sim_time_s - last_valid_vis_time_s_) > cfg_.early_vision_timeout_s) {
            enter_hold(BridgeHoldReason::kUnexpectedEarlyVisionLoss, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }

        if (track_locked_valid && vision_frame_valid) {
            // Transition SEARCH/REACQUIRE -> LOCK!
            state_ = BridgeFsmState::kLock;
            has_locked_bridge_ = true;
            p2_odom_ = track_opt->entrance_odom;
            bridge_axis_yaw_odom_ = wrap_angle_rad(track_opt->axis_yaw_odom);
            bridge_width_m_ = track_opt->width_m;
            bridge_height_m_ = (std::isfinite(track_opt->height_m) && track_opt->height_m > 0.01)
                ? track_opt->height_m : 0.10;
            if (track_opt->length_known && std::isfinite(track_opt->length_m) && track_opt->length_m > 0.30) {
                bridge_length_m_ = track_opt->length_m;
                exit_locked_ = true;
                exit_obs_votes_ = cfg_.min_exit_obs_votes;
            } else {
                bridge_length_m_ = cfg_.default_bridge_length_m;
                exit_locked_ = false;
                exit_obs_votes_ = 0;
            }
            entrance_frozen_ = false;
            exit_frozen_ = false;
            update_h_frame_anchors();
            has_last_valid_vis_time_ = true;
            last_valid_vis_time_s_ = sim_time_s;
            odom_var_xy_at_vis_ = std::max(0.0, odom_state.pose_cov_6x6[0]) +
                                  std::max(0.0, odom_state.pose_cov_6x6[7]);
            odom_var_yaw_at_vis_ = std::max(0.0, odom_state.pose_cov_6x6[35]);
            early_vision_loss_count_ = 0;

            project_robot_into_h(rx, ry, yaw, x_h, y_h, yaw_h);
            build_align_path(rx, ry, yaw, false);
            // Output LOCK state on this transition tick, then smoothly advance to ALIGN on next tick
            TrackerOutput tr_out{};
            tracker_.track(odom_state, dt, tr_out, odom_age_s);
            out.tracker_out = tr_out;
            out.vx_cmd = tr_out.vx_cmd;
            out.vy_cmd = tr_out.vy_cmd;
            out.wz_cmd = tr_out.wz_cmd;
            evaluate_clearance_gate(odom_state, x_h, y_h, yaw_h, out.measured_foot_half_width_m, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }

        // Continue cautious short-segment search advance (bounded by search_max_dist_m)
        const double search_traveled = std::hypot(rx - search_origin_x_, ry - search_origin_y_);
        if (search_traveled >= cfg_.search_max_dist_m) {
            enter_hold(BridgeHoldReason::kSupportLengthInsufficient, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }
        TrackerOutput tr_out{};
        tracker_.track(odom_state, dt, tr_out, odom_age_s);
        if (tr_out.reached && search_traveled < cfg_.search_max_dist_m - 0.10) {
            build_search_path(rx, ry, yaw);
            tracker_.track(odom_state, dt, tr_out, odom_age_s);
        }
        out.tracker_out = tr_out;
        out.vx_cmd = tr_out.vx_cmd;
        out.vy_cmd = tr_out.vy_cmd;
        out.wz_cmd = tr_out.wz_cmd;
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }

    if (state_ == BridgeFsmState::kLock) {
        if (odom_state.confidence <= 0.10) {
            enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }
        state_ = BridgeFsmState::kAlign;
        has_align_start_time_ = true;
        align_start_time_s_ = sim_time_s;
    }

    if (state_ == BridgeFsmState::kAlign) {
        project_robot_into_h(rx, ry, yaw, x_h, y_h, yaw_h);
        const double dist_to_entrance = -x_h;
        if (!has_align_start_time_) {
            has_align_start_time_ = true;
            align_start_time_s_ = sim_time_s;
        }

        // Immediate HOLD on collapsed confidence <= 0.10; tolerate brief 1-3 tick trot flight
        // (while commanding zero velocity on those ticks), HOLD if sustained >= 4 ticks.
        if (odom_state.confidence <= 0.10) {
            enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }
        if (odom_state.confidence < cfg_.min_odom_confidence_align ||
            odom_state.health == LegOdomHealth::kAirborne) {
            ++low_conf_align_ticks_;
            if (low_conf_align_ticks_ >= 4) {
                enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }
        } else {
            low_conf_align_ticks_ = 0;
        }

        // Bounded ALIGN timeout prevents infinite stuck-at-standoff trim loop
        if ((sim_time_s - align_start_time_s_) > cfg_.max_align_time_s) {
            enter_hold(BridgeHoldReason::kClearanceMarginInsufficient, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }

        // Check whether entrance is still outside planned near-blind-zone window
        const bool in_planned_blind_window = (dist_to_entrance <= cfg_.blind_window_start_m);

        // Process vision updates & enforce unexpected early vision loss protection!
        if (has_new_vision_frame) {
            const bool usable_vis =
                vision_frame_valid &&
                (track_locked_valid || (deck_obs_opt != nullptr && deck_obs_opt->deck_visible));

            if (!usable_vis) {
                if (!in_planned_blind_window) {
                    // UNEXPECTED EARLY VISION LOSS before near-blind-zone window -> NEVER blind charge!
                    ++early_vision_loss_count_;
                    if (early_vision_loss_count_ >= cfg_.max_early_vision_loss_frames) {
                        enter_hold(BridgeHoldReason::kUnexpectedEarlyVisionLoss, out);
                        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                        return Status::kOk;
                    }
                } else if (!entrance_frozen_) {
                    // Normal near-blind-zone entrance disappearance -> freeze P2 boundary
                    entrance_frozen_ = true;
                    blind_mode_active_ = true;
                    blind_start_time_s_ = sim_time_s;
                    blind_accum_dist_m_ = 0.0;
                }
            } else {
                early_vision_loss_count_ = 0;
                has_last_valid_vis_time_ = true;
                last_valid_vis_time_s_ = sim_time_s;
                odom_var_xy_at_vis_ = std::max(0.0, odom_state.pose_cov_6x6[0]) +
                                      std::max(0.0, odom_state.pose_cov_6x6[7]);
                odom_var_yaw_at_vis_ = std::max(0.0, odom_state.pose_cov_6x6[35]);

                // Visible-period smooth reprojection when Stage 4 track refines T_OH significantly
                if (!entrance_frozen_ && track_locked_valid && dist_to_entrance > cfg_.entrance_freeze_dist_m) {
                    const double pos_diff = std::hypot(
                        track_opt->entrance_odom[0] - p2_odom_[0],
                        track_opt->entrance_odom[1] - p2_odom_[1]);
                    const double yaw_diff_deg = std::abs(
                        wrap_angle_rad(track_opt->axis_yaw_odom - bridge_axis_yaw_odom_)) * kRadToDeg;

                    p2_odom_ = track_opt->entrance_odom;
                    bridge_axis_yaw_odom_ = wrap_angle_rad(track_opt->axis_yaw_odom);
                    bridge_width_m_ = track_opt->width_m;
                    if (track_opt->length_known && std::isfinite(track_opt->length_m) && track_opt->length_m > 0.30) {
                        bridge_length_m_ = track_opt->length_m;
                        exit_locked_ = true;
                        exit_obs_votes_ = std::max(exit_obs_votes_, cfg_.min_exit_obs_votes);
                    }
                    update_h_frame_anchors();
                    project_robot_into_h(rx, ry, yaw, x_h, y_h, yaw_h);

                    if (pos_diff >= cfg_.reproject_pos_thresh_m || yaw_diff_deg >= cfg_.reproject_yaw_thresh_deg) {
                        build_align_path(rx, ry, yaw, true);
                    }
                }
            }
        } else if (!in_planned_blind_window &&
                   has_last_valid_vis_time_ &&
                   (sim_time_s - last_valid_vis_time_s_) > cfg_.early_vision_timeout_s) {
            enter_hold(BridgeHoldReason::kUnexpectedEarlyVisionLoss, out);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }

        // Freeze entrance boundary once robot reaches entrance_freeze_dist_m
        if (!entrance_frozen_ && dist_to_entrance <= cfg_.entrance_freeze_dist_m) {
            entrance_frozen_ = true;
        }

        // Always evaluate dynamic clearance gate diagnostics
        evaluate_clearance_gate(odom_state, x_h, y_h, yaw_h, out.measured_foot_half_width_m, out);
        last_clearance_passed_ = out.clearance_gate_passed;

        // Check if robot reached the pre-entry gate zone
        const bool at_pre_entry_gate = (dist_to_entrance <= cfg_.pre_entry_gate_dist_m + 0.04);
        const bool aligned_well =
            (std::abs(y_h) <= cfg_.align_lat_tol_m) &&
            (std::abs(yaw_h) <= cfg_.align_yaw_tol_rad);

        if (at_pre_entry_gate) {
            if (out.clearance_gate_passed && aligned_well) {
                // Clearance gate PASSED -> freeze entrance edge & release into CROSS!
                entrance_frozen_ = true;
                state_ = BridgeFsmState::kCross;
                low_conf_cross_ticks_ = 0;
                near_collapsed_cross_ticks_ = 0;
                build_cross_path(rx, ry, x_h, false);
                TrackerOutput tr_out{};
                tracker_.track(odom_state, dt, tr_out, odom_age_s);
                out.tracker_out = tr_out;
                out.vx_cmd = tr_out.vx_cmd;
                out.vy_cmd = tr_out.vy_cmd;
                out.wz_cmd = tr_out.wz_cmd;
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }

            // If clearance is structurally impossible (bridge too narrow or cov too high or runway bad), HOLD now!
            const bool structural_fail =
                (out.clearance_available_m <= cfg_.tracking_margin_m + cfg_.min_clearance_margin_m) ||
                (out.brake_dist_m > bridge_length_m_) ||
                (bridge_length_m_ < cfg_.min_support_runway_m);
            if (structural_fail || (low_conf_align_ticks_ == 0 && dist_to_entrance <= cfg_.min_pre_entry_standoff_m)) {
                // At minimum standoff before P2: if still failing clearance gate, NEVER enter bridge!
                if (!out.clearance_gate_passed) {
                    const BridgeHoldReason r = (out.brake_dist_m > bridge_length_m_ ||
                                                bridge_length_m_ < cfg_.min_support_runway_m)
                        ? BridgeHoldReason::kSupportLengthInsufficient
                        : BridgeHoldReason::kClearanceMarginInsufficient;
                    enter_hold(r, out);
                    populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                    return Status::kOk;
                }
            }

            if (low_conf_align_ticks_ > 0) {
                out.vx_cmd = 0.0;
                out.vy_cmd = 0.0;
                out.wz_cmd = 0.0;
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }

            // Precision lateral & yaw trim right in front of P2 before crossing
            const double ca = std::cos(bridge_axis_yaw_odom_);
            const double sa = std::sin(bridge_axis_yaw_odom_);
            const double ex_h = -cfg_.pre_entry_gate_dist_m - x_h;
            const double ey_h = -y_h;
            const double vx_h = std::clamp(1.2 * ex_h, -0.14, 0.16);
            const double vy_h = std::clamp(2.4 * ey_h, -0.22, 0.22);
            const double wz_h = std::clamp(-3.2 * yaw_h, -0.45, 0.45);
            // Rotate H-frame velocity into current body frame
            const double vx_o = ca * vx_h - sa * vy_h;
            const double vy_o = sa * vx_h + ca * vy_h;
            const double cy = std::cos(yaw);
            const double sy = std::sin(yaw);
            double vx_b = cy * vx_o + sy * vy_o;
            double vy_b = -sy * vx_o + cy * vy_o;
            double wz_b = wz_h;
            // Lift tiny residual trim above policy stand deadzone (0.10) when not yet aligned
            const double nrm = std::sqrt(vx_b * vx_b + vy_b * vy_b + wz_b * wz_b);
            if (nrm > 1e-4 && nrm < cfg_.tracker.min_active_cmd_norm) {
                const double sc = cfg_.tracker.min_active_cmd_norm / nrm;
                vx_b *= sc;
                vy_b *= sc;
                wz_b *= sc;
            }
            out.vx_cmd = std::clamp(vx_b, -0.20, 0.25);
            out.vy_cmd = std::clamp(vy_b, -0.24, 0.24);
            out.wz_cmd = std::clamp(wz_b, -0.45, 0.45);
            populate_common_output(odom_state, x_h, y_h, yaw_h, out);
            return Status::kOk;
        }

        // Track alignment S-curve toward pre-entry gate
        TrackerOutput tr_out{};
        tracker_.track(odom_state, dt, tr_out, odom_age_s);
        out.tracker_out = tr_out;
        out.vx_cmd = tr_out.vx_cmd;
        out.vy_cmd = tr_out.vy_cmd;
        out.wz_cmd = tr_out.wz_cmd;
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }

    if (state_ == BridgeFsmState::kCross || state_ == BridgeFsmState::kVerify) {
        project_robot_into_h(rx, ry, yaw, x_h, y_h, yaw_h);

        // Note: severe airborne/low-confidence (confidence <= 0.052, or (0.052, 0.060] with tilt
        // or persisting >= 2 ticks) already triggered HOLD above. Brief 1-3 tick 0.10 m step-up /
        // step-down flight phases retain higher confidence and remain bounded by max_low_conf_cross_ticks.
        if (odom_state.confidence < cfg_.min_odom_confidence_cross ||
            odom_state.health == LegOdomHealth::kAirborne) {
            ++low_conf_cross_ticks_;
            if (low_conf_cross_ticks_ >= cfg_.max_low_conf_cross_ticks) {
                enter_hold(BridgeHoldReason::kOdomLowConfidence, out);
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }
        } else {
            low_conf_cross_ticks_ = 0;
        }

        // Far-edge lateral/yaw refinement & far-end exit P4 update while crossing on deck
        bool got_useful_cross_vision = false;
        if (state_ == BridgeFsmState::kCross && has_new_vision_frame) {
            // Option A: on-deck depth observer (sees far left/right edges & exit drop-off while walking on bridge!)
            if (vision_frame_valid && deck_obs_opt != nullptr && deck_obs_opt->valid_frame &&
                deck_obs_opt->deck_visible) {
                got_useful_cross_vision = true;

                // Refresh blind-zone anchor since vision is actively observing the deck ahead
                has_align_start_time_ = false;
                align_start_time_s_ = 0.0;
                blind_mode_active_ = false;
                blind_accum_dist_m_ = 0.0;
                has_last_valid_vis_time_ = true;
                last_valid_vis_time_s_ = sim_time_s;
                odom_var_xy_at_vis_ = std::max(0.0, odom_state.pose_cov_6x6[0]) +
                                      std::max(0.0, odom_state.pose_cov_6x6[7]);
                odom_var_yaw_at_vis_ = std::max(0.0, odom_state.pose_cov_6x6[35]);

                // Transform observed deck centerline & yaw from B_g -> odom via T_OB(t)
                const double yaw_obs_odom = wrap_angle_rad(yaw + deck_obs_opt->deck_yaw_bg_rad);
                const double yaw_innov = wrap_angle_rad(yaw_obs_odom - bridge_axis_yaw_odom_);

                // Lateral residual of robot relative to observed deck centerline in B_g:
                // deck_obs_opt->lateral_center_bg_m is centerline y in B_g, so robot y in deck frame is -lateral_center_bg_m
                const double robot_y_in_deck_obs = -deck_obs_opt->lateral_center_bg_m;
                const double lat_innov = robot_y_in_deck_obs - y_h;

                bool geom_updated = false;
                if (std::abs(lat_innov) <= cfg_.far_edge_max_lat_innov_m &&
                    std::abs(yaw_innov) * kRadToDeg <= cfg_.far_edge_max_yaw_innov_deg) {
                    // Shift H-frame laterally (keeping longitudinal frozen entrance P2 fixed along u_H!)
                    // Wait: shifting p2_odom along v_H by -alpha * lat_innov aligns y_h with observed deck center!
                    const double ca = std::cos(bridge_axis_yaw_odom_);
                    const double sa = std::sin(bridge_axis_yaw_odom_);
                    const double shift_v = -cfg_.far_edge_alpha_lat * lat_innov;
                    p2_odom_[0] += (-sa) * shift_v;
                    p2_odom_[1] += (ca) * shift_v;

                    // Pivot subtle yaw refinement around robot's current x_h projection on the centerline
                    // so the centerline directly under the robot does not jump laterally!
                    const double dyaw_step = cfg_.far_edge_alpha_yaw * yaw_innov;
                    if (std::abs(dyaw_step) > 1e-6) {
                        const double pivot_x = p2_odom_[0] + x_h * ca;
                        const double pivot_y = p2_odom_[1] + x_h * sa;
                        const double new_yaw = wrap_angle_rad(bridge_axis_yaw_odom_ + dyaw_step);
                        const double cn = std::cos(new_yaw);
                        const double sn = std::sin(new_yaw);
                        p2_odom_[0] = pivot_x - x_h * cn;
                        p2_odom_[1] = pivot_y - x_h * sn;
                        bridge_axis_yaw_odom_ = new_yaw;
                    }
                    geom_updated = true;
                }

                // Far-end exit P4 update (freeze once exit enters exit_freeze_dist_m!)
                if (!exit_frozen_ && deck_obs_opt->exit_edge_visible) {
                    const double ex_bg = deck_obs_opt->exit_pos_bg[0];
                    const double ey_bg = deck_obs_opt->exit_pos_bg[1];
                    const double cy = std::cos(yaw);
                    const double sy = std::sin(yaw);
                    const double ex_odom = rx + cy * ex_bg - sy * ey_bg;
                    const double ey_odom = ry + sy * ex_bg + cy * ey_bg;

                    const double ca = std::cos(bridge_axis_yaw_odom_);
                    const double sa = std::sin(bridge_axis_yaw_odom_);
                    const double meas_L = (ex_odom - p2_odom_[0]) * ca + (ey_odom - p2_odom_[1]) * sa;

                    if (std::isfinite(meas_L) && meas_L >= 0.70 && meas_L <= 4.20) {
                        // A single far-edge outlier must not shorten the active
                        // path or prevent the following consistent votes locking.
                        if (!exit_locked_) {
                            if (exit_obs_votes_ == 0 ||
                                std::abs(meas_L - pending_exit_length_m_) > cfg_.exit_max_lon_innov_m) {
                                pending_exit_length_m_ = meas_L;
                                exit_obs_votes_ = 1;
                            } else {
                                pending_exit_length_m_ += cfg_.exit_alpha_lon * (meas_L - pending_exit_length_m_);
                                ++exit_obs_votes_;
                            }
                            if (exit_obs_votes_ >= cfg_.min_exit_obs_votes) {
                                bridge_length_m_ = pending_exit_length_m_;
                                exit_locked_ = true;
                                geom_updated = true;
                            }
                        } else if (std::abs(meas_L - bridge_length_m_) <= cfg_.exit_max_lon_innov_m) {
                            bridge_length_m_ += cfg_.exit_alpha_lon * (meas_L - bridge_length_m_);
                            geom_updated = true;
                        }
                        if (ex_bg <= cfg_.exit_freeze_dist_m && exit_locked_ &&
                            std::abs(meas_L - bridge_length_m_) <= cfg_.exit_max_lon_innov_m) {
                            exit_frozen_ = true;
                        }
                    }
                }

                if (geom_updated) {
                    update_h_frame_anchors();
                    project_robot_into_h(rx, ry, yaw, x_h, y_h, yaw_h);
                    // Smoothly refresh straight crossing path in-place (preserving lateral/yaw integrators)
                    build_cross_path(rx, ry, std::max(0.0, x_h - 0.05), true);
                }
            } else if (vision_frame_valid && track_locked_valid && !exit_frozen_ &&
                       track_opt->length_known && std::isfinite(track_opt->length_m) &&
                       track_opt->length_m > 0.30) {
                // Option B: Stage 4 track reports locked exit length (e.g. ROS 2 node without raw depth)
                got_useful_cross_vision = true;
                has_align_start_time_ = false;
                align_start_time_s_ = 0.0;
                blind_mode_active_ = false;
                blind_accum_dist_m_ = 0.0;
                has_last_valid_vis_time_ = true;
                last_valid_vis_time_s_ = sim_time_s;
                if (!exit_locked_ || std::abs(track_opt->length_m - bridge_length_m_) > 0.02) {
                    bridge_length_m_ = track_opt->length_m;
                    exit_locked_ = true;
                    exit_obs_votes_ = std::max(exit_obs_votes_, cfg_.min_exit_obs_votes);
                    update_h_frame_anchors();
                    build_cross_path(rx, ry, std::max(0.0, x_h - 0.05), true);
                }
            }

            // If vision is occluded / exit entered blind zone -> enter pure blind propagation mode!
            if (!got_useful_cross_vision && !blind_mode_active_) {
                blind_mode_active_ = true;
                blind_start_time_s_ = sim_time_s;
                blind_accum_dist_m_ = 0.0;
                if (exit_locked_) {
                    exit_frozen_ = true;
                }
            }
        }

        // Monitor blind-zone distance, time & covariance limits during blind propagation!
        if (blind_mode_active_) {
            const double blind_elapsed = std::max(0.0, sim_time_s - blind_start_time_s_);
            const double var_xy = std::max(0.0, odom_state.pose_cov_6x6[0]) +
                                  std::max(0.0, odom_state.pose_cov_6x6[7]);
            const double var_yaw = std::max(0.0, odom_state.pose_cov_6x6[35]);
            const double rel_pos_std = std::sqrt(std::max(0.0, var_xy - odom_var_xy_at_vis_));
            const double rel_yaw_std = std::sqrt(std::max(0.0, var_yaw - odom_var_yaw_at_vis_));

            if (blind_accum_dist_m_ > cfg_.max_blind_dist_m) {
                enter_hold(BridgeHoldReason::kBlindDistLimitExceeded, out);
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }
            if (blind_elapsed > cfg_.max_blind_time_s) {
                enter_hold(BridgeHoldReason::kBlindTimeLimitExceeded, out);
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }
            if (rel_pos_std > cfg_.max_blind_pos_std_m || rel_yaw_std > cfg_.max_blind_yaw_std_rad) {
                enter_hold(BridgeHoldReason::kOdomCovExceeded, out);
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            }
        }

        // Transition CROSS -> VERIFY at configurable lead distance before exit edge P4
        // so exit step-down occurs at verify_speed_m_s without resetting tracker progress!
        if (state_ == BridgeFsmState::kCross && x_h >= bridge_length_m_ - cfg_.verify_enter_before_exit_m) {
            exit_frozen_ = true;
            state_ = BridgeFsmState::kVerify;
            verify_settled_ticks_ = 0;
            configure_tracker_for_speed(cfg_.verify_speed_m_s, cfg_.min_odom_confidence_cross);
        }

        // Recompute 4-foot FK clearance against latest (possibly updated) bridge_length_m_
        compute_four_feet_fk(odom_state, q_joints, out);

        if (state_ == BridgeFsmState::kVerify) {
            // STRICT FK(q) REAR-FOOT CLEARANCE CHECK (NEVER a fixed crossing timer!)
            if (out.all_feet_cleared_exit) {
                // All 4 feet (including RL/RR minus foot_radius) have cleared P4 + margin!
                // Command zero velocity and confirm attitude + speed stability before NEXT.
                out.vx_cmd = 0.0;
                out.vy_cmd = 0.0;
                out.wz_cmd = 0.0;
                const double speed_xy = std::hypot(odom_state.vel_body[0], odom_state.vel_body[1]);
                const bool stable_now =
                    (max_tilt <= cfg_.verify_max_tilt_rad) &&
                    (speed_xy <= cfg_.verify_max_speed_m_s) &&
                    (std::abs(odom_state.ang_vel_body[2]) <= cfg_.verify_max_wz_rad_s);
                if (stable_now) {
                    ++verify_settled_ticks_;
                } else {
                    verify_settled_ticks_ = 0;
                }
                if (verify_settled_ticks_ >= cfg_.verify_settle_ticks) {
                    state_ = BridgeFsmState::kNext;
                }
                populate_common_output(odom_state, x_h, y_h, yaw_h, out);
                return Status::kOk;
            } else {
                verify_settled_ticks_ = 0;
            }
        }

        // Track crossing / exit-extension path via Stage 3 PathTracker
        TrackerOutput tr_out{};
        tracker_.track(odom_state, dt, tr_out, odom_age_s);
        // If PathTracker reached the nominal target point slightly before rear feet cleared margin,
        // nudge forward gently along exit axis until FK(q) confirms rear-foot clearance!
        if (state_ == BridgeFsmState::kVerify && tr_out.reached && !out.all_feet_cleared_exit) {
            const double ca = std::cos(bridge_axis_yaw_odom_);
            const double sa = std::sin(bridge_axis_yaw_odom_);
            const double vx_h = 0.22;
            const double vy_h = std::clamp(-1.8 * y_h, -0.15, 0.15);
            const double vx_o = ca * vx_h - sa * vy_h;
            const double vy_o = sa * vx_h + ca * vy_h;
            const double cy = std::cos(yaw);
            const double sy = std::sin(yaw);
            out.vx_cmd = std::clamp(cy * vx_o + sy * vy_o, -0.10, 0.26);
            out.vy_cmd = std::clamp(-sy * vx_o + cy * vy_o, -0.18, 0.18);
            out.wz_cmd = std::clamp(-2.8 * yaw_h, -0.35, 0.35);
        } else {
            out.vx_cmd = tr_out.vx_cmd;
            out.vy_cmd = tr_out.vy_cmd;
            out.wz_cmd = tr_out.wz_cmd;
        }
        out.tracker_out = tr_out;
        out.clearance_gate_passed = last_clearance_passed_;
        populate_common_output(odom_state, x_h, y_h, yaw_h, out);
        return Status::kOk;
    }

    populate_common_output(odom_state, x_h, y_h, yaw_h, out);
    return Status::kOk;
}

}  // namespace quad_nav_core
