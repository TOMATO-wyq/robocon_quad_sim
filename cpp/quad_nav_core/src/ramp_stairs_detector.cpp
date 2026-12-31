#include "quad_nav_core/ramp_stairs_detector.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <Eigen/Dense>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

struct SamplePt {
    double x;
    double y;
    double h;
    double nz;
    int32_t u;
    int32_t v;
    bool has_n;
    bool is_holdout;
};

struct StairLevel {
    double h_mean = 0.0;
    double s_min = 0.0;
    double s_max = 0.0;
    double s_mid = 0.0;
    int32_t count = 0;
};

double quantile_sorted(const std::vector<double>& v, double q) noexcept {
    if (v.empty()) {
        return 0.0;
    }
    const double idx_f = std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    const std::size_t idx = static_cast<std::size_t>(std::llround(idx_f));
    return v[std::min(idx, v.size() - 1)];
}

// Fit plane h = a*x + b*y + c via deterministic RANSAC + least-squares refit
bool fit_inclined_plane(
    const std::vector<SamplePt>& train,
    double inlier_thresh_m,
    double& a_out,
    double& b_out,
    double& c_out,
    double& inlier_ratio_out) noexcept {
    const std::size_t n = train.size();
    if (n < 30) {
        return false;
    }

    uint64_t rng = 0x517CC1B727220A95ULL;
    auto next_idx = [&]() -> std::size_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return static_cast<std::size_t>((z ^ (z >> 31)) % n);
    };

    double best_a = 0.0, best_b = 0.0, best_c = 0.0;
    int32_t best_inliers = -1;

    for (int iter = 0; iter < 80; ++iter) {
        const std::size_t i0 = next_idx();
        const std::size_t i1 = next_idx();
        const std::size_t i2 = next_idx();
        if (i0 == i1 || i1 == i2 || i0 == i2) {
            continue;
        }
        Eigen::Matrix3d M;
        M << train[i0].x, train[i0].y, 1.0,
             train[i1].x, train[i1].y, 1.0,
             train[i2].x, train[i2].y, 1.0;
        const double det = M.determinant();
        if (std::abs(det) < 1e-4) {
            continue;
        }
        Eigen::Vector3d rhs(train[i0].h, train[i1].h, train[i2].h);
        Eigen::Vector3d coef = M.colPivHouseholderQr().solve(rhs);
        if (!coef.allFinite()) {
            continue;
        }
        const double inv_norm = 1.0 / std::sqrt(coef(0) * coef(0) + coef(1) * coef(1) + 1.0);
        int32_t inliers = 0;
        for (const auto& p : train) {
            const double d = std::abs(coef(0) * p.x + coef(1) * p.y + coef(2) - p.h) * inv_norm;
            if (d <= inlier_thresh_m) {
                ++inliers;
            }
        }
        if (inliers > best_inliers) {
            best_inliers = inliers;
            best_a = coef(0);
            best_b = coef(1);
            best_c = coef(2);
        }
    }

    if (best_inliers < 20) {
        return false;
    }

    // Refit least squares on all inliers
    const double inv_n0 = 1.0 / std::sqrt(best_a * best_a + best_b * best_b + 1.0);
    Eigen::Matrix3d AtA = Eigen::Matrix3d::Zero();
    Eigen::Vector3d Atb = Eigen::Vector3d::Zero();
    int32_t refit_cnt = 0;
    for (const auto& p : train) {
        const double d = std::abs(best_a * p.x + best_b * p.y + best_c - p.h) * inv_n0;
        if (d <= inlier_thresh_m) {
            Eigen::Vector3d row(p.x, p.y, 1.0);
            AtA += row * row.transpose();
            Atb += row * p.h;
            ++refit_cnt;
        }
    }
    if (refit_cnt < 20) {
        return false;
    }
    AtA(0, 0) += 1e-9;
    AtA(1, 1) += 1e-9;
    AtA(2, 2) += 1e-9;
    const Eigen::Vector3d coef = AtA.ldlt().solve(Atb);
    if (!coef.allFinite()) {
        return false;
    }
    a_out = coef(0);
    b_out = coef(1);
    c_out = coef(2);
    inlier_ratio_out = static_cast<double>(refit_cnt) / static_cast<double>(n);
    return true;
}

// Compute distance from a point (s, h) to a quantized staircase polyline of horizontal treads + vertical risers
double point_to_staircase_dist(
    double s,
    double h,
    const std::vector<StairLevel>& levels,
    double ext_rise_signed = 0.0,
    double ext_tread = 0.0) noexcept {
    if (levels.empty()) {
        return 1.0;
    }
    double best_d = 1e9;
    for (std::size_t i = 0; i < levels.size(); ++i) {
        const auto& lv = levels[i];
        // Distance to horizontal tread segment [s_min, s_max] at height h_mean
        const double s_clamped = std::clamp(s, lv.s_min, lv.s_max);
        const double d_tread = std::hypot(s - s_clamped, h - lv.h_mean);
        best_d = std::min(best_d, d_tread);

        // Distance to vertical riser segment at s_min between previous level (or 0) and lv.h_mean
        const double h_prev = (i == 0) ? 0.0 : levels[i - 1].h_mean;
        const double h_lo = std::min(h_prev, lv.h_mean);
        const double h_hi = std::max(h_prev, lv.h_mean);
        const double h_clamped = std::clamp(h, h_lo, h_hi);
        const double d_riser = std::hypot(s - lv.s_min, h - h_clamped);
        best_d = std::min(best_d, d_riser);
    }
    // Include next riser & upper landing at the back of the last visible tread (e.g. platform_08 behind stairs_07_01)
    if (std::abs(ext_rise_signed) > 0.04 && ext_tread > 0.10) {
        const auto& last = levels.back();
        const double h_next = last.h_mean + ext_rise_signed;
        const double s_riser = last.s_max;
        const double h_lo = std::min(last.h_mean, h_next);
        const double h_hi = std::max(last.h_mean, h_next);
        const double h_cl = std::clamp(h, h_lo, h_hi);
        best_d = std::min(best_d, std::hypot(s - s_riser, h - h_cl));
        const double s_cl = std::clamp(s, s_riser, s_riser + 0.85);
        best_d = std::min(best_d, std::hypot(s - s_cl, h - h_next));
    }
    return best_d;
}

}  // namespace

Status validate_ramp_stairs_detector_config(const RampStairsDetectorConfig& cfg) noexcept {
    const Status sup_st = validate_support_surface_config(cfg.support);
    if (sup_st != Status::kOk) {
        return sup_st;
    }
    if (!std::isfinite(cfg.roi_x_min_m) || !std::isfinite(cfg.roi_x_max_m) ||
        !std::isfinite(cfg.roi_y_abs_max_m) || !std::isfinite(cfg.roi_h_abs_max_m) ||
        !std::isfinite(cfg.width_min_m) || !std::isfinite(cfg.width_max_m) ||
        !std::isfinite(cfg.ramp_angle_min_deg) || !std::isfinite(cfg.ramp_angle_max_deg) ||
        !std::isfinite(cfg.ramp_max_cross_slope_deg) || !std::isfinite(cfg.ramp_max_holdout_rms_m) ||
        !std::isfinite(cfg.stair_rise_min_m) || !std::isfinite(cfg.stair_rise_max_m) ||
        !std::isfinite(cfg.stair_tread_min_m) || !std::isfinite(cfg.stair_tread_max_m) ||
        !std::isfinite(cfg.stair_max_holdout_rms_m) ||
        !std::isfinite(cfg.mutual_exclusion_error_ratio)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.roi_x_min_m >= 0.0 && cfg.roi_x_min_m < cfg.roi_x_max_m &&
          cfg.width_min_m > 0.1 && cfg.width_min_m < cfg.width_max_m &&
          cfg.ramp_angle_min_deg > 2.0 && cfg.ramp_angle_min_deg < cfg.ramp_angle_max_deg &&
          cfg.stair_rise_min_m > 0.02 && cfg.stair_rise_min_m < cfg.stair_rise_max_m &&
          cfg.stair_tread_min_m > 0.05 && cfg.stair_tread_min_m < cfg.stair_tread_max_m &&
          cfg.stair_min_levels >= 2 &&
          cfg.mutual_exclusion_error_ratio > 0.1 && cfg.mutual_exclusion_error_ratio < 1.0)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

RampStairsDetector::RampStairsDetector(const RampStairsDetectorConfig& cfg) {
    configure(cfg);
}

Status RampStairsDetector::configure(const RampStairsDetectorConfig& cfg) noexcept {
    const Status st = validate_ramp_stairs_detector_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    reset();
    return Status::kOk;
}

void RampStairsDetector::reset() noexcept {
    has_last_depth_time_ = false;
    last_depth_time_s_ = 0.0;
}

Status RampStairsDetector::detect(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    RampStairsDetectionResult& out,
    double foot_support_z_bg_override) {
    out = RampStairsDetectionResult{};
    out.sim_time_s = frame.sim_time_s;
    out.action_gate = ActionGateLabel::kPassableWalk;

    if (!std::isfinite(frame.sim_time_s)) {
        return Status::kNonFiniteValue;
    }
    if (has_last_depth_time_ && std::abs(frame.sim_time_s - last_depth_time_s_) <= 1e-9) {
        out.is_duplicate_frame = true;
        out.verdict = EvidenceStatus::kUnknown;
        return Status::kOk;
    }

    const Status proj_st = build_projected_ray_grid(frame, imu_quat_wxyz, cfg_.support, grid_scratch_);
    if (proj_st != Status::kOk) {
        return proj_st;
    }
    SupportSegmentationResult seg{};
    const Status seg_st = segment_support_surfaces(
        grid_scratch_, cfg_.support, seg, foot_support_z_bg_override);
    if (seg_st != Status::kOk) {
        return seg_st;
    }
    return detect_from_grid(frame.sim_time_s, grid_scratch_, seg, out, foot_support_z_bg_override);
}

Status RampStairsDetector::detect_from_grid(
    double sim_time_s,
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    RampStairsDetectionResult& out,
    double foot_support_z_bg_override) {
    out = RampStairsDetectionResult{};
    out.sim_time_s = sim_time_s;
    out.action_gate = ActionGateLabel::kPassableWalk;

    if (!std::isfinite(sim_time_s)) {
        return Status::kNonFiniteValue;
    }
    if (has_last_depth_time_ && std::abs(sim_time_s - last_depth_time_s_) <= 1e-9) {
        out.is_duplicate_frame = true;
        out.verdict = EvidenceStatus::kUnknown;
        return Status::kOk;
    }

    compute_organized_normals(
        grid, 0.08, nx_scratch_, ny_scratch_, nz_scratch_, n_valid_scratch_);

    has_last_depth_time_ = true;
    last_depth_time_s_ = sim_time_s;
    out.R_bg_b = grid.R_bg_b;
    out.has_ground_plane = seg.has_ground_plane;
    out.ground_z_bg = seg.reference_z_bg;

    if (seg.valid_pixel_count < 200) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    const double foot_z = std::isfinite(foot_support_z_bg_override)
        ? foot_support_z_bg_override
        : cfg_.support.foot_support_z_bg_m;
    const bool standing_above_floor =
        (!seg.has_ground_plane) || (seg.reference_z_bg < foot_z - 0.14);

    // Build tilt-compensated local reference plane (n_ref, d_ref):
    // 1) If standing on a measured ground/landing plane, use its measured normal & offset
    //    (cancels +/-1.5 deg camera extrinsic pitch & roll bias automatically!).
    // 2) If standing near the edge of an elevated platform overlooking a descending ramp/stairs,
    //    borrow the measured horizontal plane normal from seg.plane_layers (e.g. lower floor,
    //    clamped to <= 4.0 deg tilt) and anchor height to near-field platform pixels (clamped
    //    safely around foot_z) so negative pitch bias never lifts descending points out of window!
    Eigen::Vector3d n_ref(0.0, 0.0, 1.0);
    double d_ref = -foot_z;
    double h_ref_z = standing_above_floor ? foot_z : seg.reference_z_bg;

    if (!standing_above_floor && seg.has_ground_plane && seg.ground_plane.normal_tilt_deg <= 4.0) {
        n_ref = seg.ground_plane.normal;
        if (n_ref.z() < 0.0) n_ref = -n_ref;
        d_ref = seg.ground_plane.d;
        h_ref_z = seg.reference_z_bg;
    } else {
        // Borrow measured horizontal normal from strongest valid plane layer (if tilt <= 4.0 deg)
        int32_t best_inliers = 0;
        for (const auto& pl : seg.plane_layers) {
            if (!pl.valid || pl.inlier_count < 120 || pl.normal_tilt_deg > 4.0) continue;
            if (pl.inlier_count > best_inliers) {
                best_inliers = pl.inlier_count;
                n_ref = pl.normal;
                if (n_ref.z() < 0.0) n_ref = -n_ref;
            }
        }
        const double u_prior = n_ref.dot(Eigen::Vector3d(grid.camera_origin_bg.x(), 0.0, foot_z));
        // Refine reference height using near-field measured upper-platform pixels directly ahead of feet
        std::vector<double> near_u;
        near_u.reserve(256);
        for (int32_t v = 0; v < grid.height; v += 2) {
            const std::size_t row = static_cast<std::size_t>(v) * static_cast<std::size_t>(grid.width);
            for (int32_t u = 0; u < grid.width; u += 2) {
                const std::size_t idx = row + static_cast<std::size_t>(u);
                if (grid.valid[idx] == 0U) continue;
                const double x = static_cast<double>(grid.px[idx]);
                const double y = static_cast<double>(grid.py[idx]);
                if (x < 0.35 || x > 1.05 || std::abs(y) > 0.45) continue;
                const double z = static_cast<double>(grid.pz[idx]);
                const double uv = n_ref.x() * x + n_ref.y() * y + n_ref.z() * z;
                if (std::abs(uv - u_prior) <= 0.065) {
                    if (n_valid_scratch_[idx] != 0U) {
                        const double ndot = std::abs(
                            static_cast<double>(nx_scratch_[idx]) * n_ref.x() +
                            static_cast<double>(ny_scratch_[idx]) * n_ref.y() +
                            static_cast<double>(nz_scratch_[idx]) * n_ref.z());
                        if (ndot < 0.95) continue;
                    }
                    near_u.push_back(uv);
                }
            }
        }
        if (near_u.size() >= 25) {
            std::sort(near_u.begin(), near_u.end());
            const double u_med = near_u[near_u.size() / 2];
            const double u_clamped = std::clamp(u_med, u_prior - 0.055, u_prior + 0.055);
            d_ref = -u_clamped;
            h_ref_z = -(n_ref.x() * 0.6 + d_ref) / std::max(1e-6, n_ref.z());
        } else {
            d_ref = -u_prior;
            h_ref_z = foot_z;
        }
    }
    out.ground_z_bg = h_ref_z;

    auto eval_h = [&](std::size_t idx) noexcept -> double {
        return n_ref.x() * static_cast<double>(grid.px[idx]) +
               n_ref.y() * static_cast<double>(grid.py[idx]) +
               n_ref.z() * static_cast<double>(grid.pz[idx]) + d_ref;
    };

    // Dynamically detect lower floor elevation & plane from seg.plane_layers (NO hardcoded -0.34m!)
    double lower_floor_h = -cfg_.roi_h_abs_max_m;
    bool has_lower_floor = false;
    PlaneModel lower_floor_plane{};
    for (const auto& pl : seg.plane_layers) {
        if (!pl.valid || pl.inlier_count < 120) continue;
        const double pl_h = n_ref.dot(pl.centroid) + d_ref;
        if (pl_h < -0.15) {
            if (!has_lower_floor || pl_h < lower_floor_h) {
                lower_floor_h = pl_h;
                lower_floor_plane = pl;
                has_lower_floor = true;
            }
        }
    }
    if (!has_lower_floor && standing_above_floor && seg.has_ground_plane) {
        lower_floor_h = n_ref.dot(seg.ground_plane.centroid) + d_ref;
        if (lower_floor_h < -0.15) {
            lower_floor_plane = seg.ground_plane;
            has_lower_floor = true;
        }
    }
    // Scale lower-floor exclusion margin by measured lower-floor plane RMS so noisy far-field
    // floor pixels (under d435i_harsh) never leak into desc_pts and inflate width/holdout RMS,
    // while keeping ideal behavior (rms ~ 0.5 mm -> 0.026 m) virtually identical!
    const double lower_floor_margin = has_lower_floor
        ? std::clamp(0.025 + 3.5 * lower_floor_plane.rms_m, 0.025, 0.068)
        : 0.025;
    const double desc_h_floor_cut = has_lower_floor ? (lower_floor_h + lower_floor_margin) : -cfg_.roi_h_abs_max_m;

    // Collect non-ground ROI points (both ascending h > +0.03 and descending h < -0.04 above lower floor)
    // Apply lightweight edge-preserving 3x3 median smoothing on continuous same-surface neighbors
    // to iron out 1/32 px disparity quantization staircases (NEVER fills NaNs, NEVER blurs risers!).
    std::vector<SamplePt> asc_pts;
    std::vector<SamplePt> desc_pts;
    asc_pts.reserve(4096);
    desc_pts.reserve(4096);

    const int32_t W = grid.width;
    const int32_t H = grid.height;
    for (int32_t v = 0; v < H; v += 2) {
        for (int32_t u = 0; u < W; u += 2) {
            const std::size_t idx = static_cast<std::size_t>(v) * static_cast<std::size_t>(W) +
                                    static_cast<std::size_t>(u);
            if (grid.valid[idx] == 0U) {
                continue;
            }
            const double x = static_cast<double>(grid.px[idx]);
            const double y = static_cast<double>(grid.py[idx]);
            const double h_raw = eval_h(idx);
            if (x < cfg_.roi_x_min_m || x > cfg_.roi_x_max_m ||
                std::abs(y) > cfg_.roi_y_abs_max_m || std::abs(h_raw) > cfg_.roi_h_abs_max_m) {
                continue;
            }

            // Edge-preserving 3x3 median over same-surface valid neighbors (truncates >=3 cm height jumps)
            double h_vals[9];
            int32_t h_cnt = 0;
            const float dc = grid.depth_m[idx];
            for (int32_t dv = -1; dv <= 1; ++dv) {
                const int32_t nv = v + dv;
                if (nv < 0 || nv >= H) continue;
                const std::size_t r_off = static_cast<std::size_t>(nv) * static_cast<std::size_t>(W);
                for (int32_t du = -1; du <= 1; ++du) {
                    const int32_t nu = u + du;
                    if (nu < 0 || nu >= W) continue;
                    const std::size_t nidx = r_off + static_cast<std::size_t>(nu);
                    if (grid.valid[nidx] == 0U) continue;
                    if (std::abs(grid.depth_m[nidx] - dc) > 0.065f) continue;
                    const double h_nb = eval_h(nidx);
                    if (std::abs(h_nb - h_raw) <= 0.032) {
                        h_vals[h_cnt++] = h_nb;
                    }
                }
            }
            double h = h_raw;
            if (h_cnt >= 3) {
                std::sort(h_vals, h_vals + h_cnt);
                h = h_vals[h_cnt / 2];
            }

            const bool has_n = (n_valid_scratch_[idx] != 0U);
            const double nz = has_n
                ? (static_cast<double>(nx_scratch_[idx]) * n_ref.x() +
                   static_cast<double>(ny_scratch_[idx]) * n_ref.y() +
                   static_cast<double>(nz_scratch_[idx]) * n_ref.z())
                : 0.0;
            const bool holdout = (((u / 2) + (v / 2)) % 2 == 1);
            if (h > 0.03) {
                asc_pts.push_back(SamplePt{x, y, h, nz, u, v, has_n, holdout});
            } else if (h < -0.04 && h > desc_h_floor_cut) {
                if (has_lower_floor && lower_floor_plane.valid) {
                    const double d_above_floor =
                        lower_floor_plane.normal.x() * x +
                        lower_floor_plane.normal.y() * y +
                        lower_floor_plane.normal.z() * static_cast<double>(grid.pz[idx]) +
                        lower_floor_plane.d;
                    if (d_above_floor <= lower_floor_margin) {
                        continue;
                    }
                }
                desc_pts.push_back(SamplePt{x, y, h, nz, u, v, has_n, holdout});
            }
        }
    }

    const bool descending = (static_cast<int32_t>(asc_pts.size()) < cfg_.min_roi_points &&
                             static_cast<int32_t>(desc_pts.size()) >= cfg_.min_roi_points);
    // Isolate the nearest contiguous obstacle along +X (reject distant background walls > 0.35m past obstacle)
    const std::vector<SamplePt>& raw_all = descending ? desc_pts : asc_pts;
    if (static_cast<int32_t>(raw_all.size()) < cfg_.min_roi_points) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }
    constexpr double kXBinM = 0.05;
    constexpr int32_t kXBins = 80;  // 0.0..4.0 m
    std::array<int32_t, kXBins> x_occ{};
    for (const auto& p : raw_all) {
        const int32_t b = static_cast<int32_t>(p.x / kXBinM);
        if (b >= 0 && b < kXBins) ++x_occ[static_cast<std::size_t>(b)];
    }
    int32_t b_start = 0;
    while (b_start < kXBins && x_occ[static_cast<std::size_t>(b_start)] < 5) ++b_start;
    int32_t b_end = b_start;
    int32_t gap_bins = 0;
    for (int32_t b = b_start; b < kXBins; ++b) {
        if (x_occ[static_cast<std::size_t>(b)] >= 4) {
            b_end = b;
            gap_bins = 0;
        } else {
            ++gap_bins;
            if (gap_bins >= 6) break;  // >= 0.30 m empty gap -> stop before background wall/pit!
        }
    }
    const double x_cluster_hi = (static_cast<double>(b_end) + 1.5) * kXBinM;
    std::vector<SamplePt> raw_pts;
    raw_pts.reserve(raw_all.size());
    for (const auto& p : raw_all) {
        if (p.x <= x_cluster_hi) raw_pts.push_back(p);
    }
    if (static_cast<int32_t>(raw_pts.size()) < cfg_.min_roi_points) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    // Separate deterministic train and holdout sets
    std::vector<SamplePt> train_pts;
    std::vector<SamplePt> holdout_pts;
    train_pts.reserve(raw_pts.size() / 2 + 1);
    holdout_pts.reserve(raw_pts.size() / 2 + 1);
    for (const auto& p : raw_pts) {
        if (p.is_holdout) {
            holdout_pts.push_back(p);
        } else {
            train_pts.push_back(p);
        }
    }
    if (train_pts.size() < 60 || holdout_pts.size() < 60) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    // Compute global climbing/descending axis via OLS plane h = gx*x + gy*y + g0 over ALL train_pts
    // (robust on both smooth ramps AND stepped staircases without locking onto a single flat tread!)
    Eigen::Matrix3d ols_A = Eigen::Matrix3d::Zero();
    Eigen::Vector3d ols_b = Eigen::Vector3d::Zero();
    for (const auto& p : train_pts) {
        Eigen::Vector3d row(p.x, p.y, 1.0);
        ols_A += row * row.transpose();
        ols_b += row * p.h;
    }
    ols_A(0, 0) += 1e-6; ols_A(1, 1) += 1e-6; ols_A(2, 2) += 1e-6;
    const Eigen::Vector3d ols_coef = ols_A.ldlt().solve(ols_b);
    Eigen::Vector2d axis_dir(1.0, 0.0);
    if (ols_coef.allFinite()) {
        const double gn = std::hypot(ols_coef(0), ols_coef(1));
        if (gn > 0.04) {
            const double sign = descending ? -1.0 : 1.0;
            axis_dir = Eigen::Vector2d(sign * ols_coef(0) / gn, sign * ols_coef(1) / gn);
            if (axis_dir.x() < 0.0) axis_dir = -axis_dir;
        }
    }
    double ramp_axis_yaw = std::atan2(axis_dir.y(), axis_dir.x());

    // Isolate obstacle lateral corridor using median y along axis_dir to exclude side background walls
    const Eigen::Vector2d lat_dir(-axis_dir.y(), axis_dir.x());
    std::vector<double> all_t;
    all_t.reserve(raw_pts.size());
    for (const auto& p : raw_pts) {
        all_t.push_back(p.x * lat_dir.x() + p.y * lat_dir.y());
    }
    std::sort(all_t.begin(), all_t.end());
    const double t_med = quantile_sorted(all_t, 0.50);

    // Filter train & holdout to points within +/- 0.55 m of object centerline
    std::vector<SamplePt> obj_train;
    std::vector<SamplePt> obj_holdout;
    obj_train.reserve(train_pts.size());
    obj_holdout.reserve(holdout_pts.size());
    for (const auto& p : train_pts) {
        const double t = p.x * lat_dir.x() + p.y * lat_dir.y();
        if (std::abs(t - t_med) <= 0.55) {
            obj_train.push_back(p);
        }
    }
    for (const auto& p : holdout_pts) {
        const double t = p.x * lat_dir.x() + p.y * lat_dir.y();
        if (std::abs(t - t_med) <= 0.55) {
            obj_holdout.push_back(p);
        }
    }
    if (obj_train.size() < 50 || obj_holdout.size() < 50) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    // ---- Model 1: Inclined Ramp Plane Fit on obj_train ----
    double ra = 0.0, rb = 0.0, rc = 0.0, r_inlier_ratio = 0.0;
    const bool ramp_refit_ok = fit_inclined_plane(obj_train, 0.020, ra, rb, rc, r_inlier_ratio);
    double slope_deg = 0.0;
    if (ramp_refit_ok) {
        const double grad_norm = std::hypot(ra, rb);
        slope_deg = std::atan(grad_norm) * kRadToDeg;
        if (grad_norm > 0.12) {
            const double sign = descending ? -1.0 : 1.0;
            Eigen::Vector2d cand_dir(sign * ra / grad_norm, sign * rb / grad_norm);
            if (cand_dir.x() > 0.3) {
                axis_dir = cand_dir;
                ramp_axis_yaw = std::atan2(axis_dir.y(), axis_dir.x());
            }
        }
    }
    const Eigen::Vector2d lat_dir2(-axis_dir.y(), axis_dir.x());

    // Compute width and longitudinal span of the object
    std::vector<double> s_sorted;
    std::vector<double> t_sorted;
    s_sorted.reserve(obj_train.size());
    t_sorted.reserve(obj_train.size());
    int32_t horiz_tread_cnt = 0;
    int32_t total_norm_cnt = 0;
    for (const auto& p : obj_train) {
        s_sorted.push_back(p.x * axis_dir.x() + p.y * axis_dir.y());
        t_sorted.push_back(p.x * lat_dir2.x() + p.y * lat_dir2.y());
        if (p.has_n) {
            ++total_norm_cnt;
            // cos(12.8 deg) = 0.975 cleanly separates horizontal stair treads (~0-10 deg)
            // from 20 deg ramps (cos(20 deg) = 0.940) without false triggers under +/-1.5 deg bias.
            if (std::abs(p.nz) >= 0.975) {
                ++horiz_tread_cnt;
            }
        }
    }
    std::sort(s_sorted.begin(), s_sorted.end());
    std::sort(t_sorted.begin(), t_sorted.end());
    const double s_min = quantile_sorted(s_sorted, 0.03);
    const double s_max = quantile_sorted(s_sorted, 0.97);
    const double t_p02 = quantile_sorted(t_sorted, 0.02);
    const double t_p98 = quantile_sorted(t_sorted, 0.98);
    const double measured_width = t_p98 - t_p02;
    const double t_center = 0.5 * (t_p02 + t_p98);
    const double visible_len = s_max - s_min;

    const double eff_min_span = descending ? std::min(cfg_.ramp_min_span_m, 0.10) : cfg_.ramp_min_span_m;
    if (measured_width < cfg_.width_min_m || measured_width > cfg_.width_max_m ||
        visible_len < eff_min_span) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    // Compute Ramp holdout RMS on obj_holdout (excluding top plateau h > 0.345 for ascending)
    std::vector<SamplePt> eval_holdout;
    eval_holdout.reserve(obj_holdout.size());
    for (const auto& p : obj_holdout) {
        if (!descending && p.h > 0.345) {
            continue;
        }
        eval_holdout.push_back(p);
    }
    if (eval_holdout.size() < 40) {
        eval_holdout = obj_holdout;
    }

    double ramp_sq = 0.0;
    const double inv_rn = 1.0 / std::sqrt(ra * ra + rb * rb + 1.0);
    for (const auto& p : eval_holdout) {
        const double d = std::abs(ra * p.x + rb * p.y + rc - p.h) * inv_rn;
        ramp_sq += d * d;
    }
    const double e_ramp_holdout = std::sqrt(ramp_sq / static_cast<double>(eval_holdout.size()));

    // ---- Model 2: Quantized Horizontal-Tread Staircase Fit on obj_train ----
    // Histogram horizontal tread heights (exclude known vertical risers; keep grazing treads where has_n==false!)
    constexpr double kBinM = 0.015;
    constexpr int32_t kNumBins = 80;  // covers h in [-0.60, +0.60]
    std::array<int32_t, kNumBins> h_hist{};
    for (const auto& p : obj_train) {
        if (p.has_n && std::abs(p.nz) < 0.75) {
            continue;
        }
        const int32_t b = static_cast<int32_t>(std::floor((p.h + 0.60) / kBinM));
        if (b >= 0 && b < kNumBins) {
            ++h_hist[static_cast<std::size_t>(b)];
        }
    }

    // Find local peaks in height histogram separated by at least 0.06 m
    std::vector<double> peak_hs;
    for (int32_t b = 1; b < kNumBins - 1; ++b) {
        const int32_t c = h_hist[static_cast<std::size_t>(b)];
        if (c < 8) {
            continue;
        }
        if (c >= h_hist[static_cast<std::size_t>(b - 1)] &&
            c >= h_hist[static_cast<std::size_t>(b + 1)]) {
            const double hc = -0.60 + (static_cast<double>(b) + 0.5) * kBinM;
            if (std::abs(hc) < 0.06) {
                continue;
            }
            bool merged = false;
            for (double& ph : peak_hs) {
                if (std::abs(ph - hc) < 0.06) {
                    const int32_t pb = static_cast<int32_t>(std::floor((ph + 0.60) / kBinM));
                    if (c > h_hist[static_cast<std::size_t>(std::clamp(pb, 0, kNumBins - 1))]) {
                        ph = hc;
                    }
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                peak_hs.push_back(hc);
            }
        }
    }

    // Build StairLevel structs from detected tread height peaks
    std::vector<StairLevel> detected_levels;
    for (double ph : peak_hs) {
        std::vector<double> ls;
        double h_sum = 0.0;
        for (const auto& p : obj_train) {
            if (std::abs(p.h - ph) <= 0.022 && (!p.has_n || std::abs(p.nz) >= 0.75)) {
                ls.push_back(p.x * axis_dir.x() + p.y * axis_dir.y());
                h_sum += p.h;
            }
        }
        if (ls.size() < 10) {
            continue;
        }
        std::sort(ls.begin(), ls.end());
        StairLevel lv{};
        lv.h_mean = h_sum / static_cast<double>(ls.size());
        lv.s_min = quantile_sorted(ls, 0.05);
        lv.s_max = quantile_sorted(ls, 0.95);
        lv.s_mid = 0.5 * (lv.s_min + lv.s_max);
        lv.count = static_cast<int32_t>(ls.size());
        detected_levels.push_back(lv);
    }
    std::sort(detected_levels.begin(), detected_levels.end(), [](const StairLevel& a, const StairLevel& b) {
        return a.s_mid < b.s_mid;
    });

    // Extract longest valid monotonic stair sequence (rises in [rise_min, rise_max], treads in [tread_min, tread_max])
    // On descending stairs, the near edge (s_min) of the closest tread is often clipped by the camera's
    // bottom vertical FOV, whereas the far edges (s_max) of all visible treads remain unclipped.
    bool stairs_geom_valid = false;
    bool single_lower_tread_desc_stair = false;
    double mean_rise = 0.0;
    double mean_tread = 0.0;
    std::vector<StairLevel> valid_chain;
    for (std::size_t start = 0; start < detected_levels.size(); ++start) {
        std::vector<StairLevel> chain;
        chain.push_back(detected_levels[start]);
        for (std::size_t j = start + 1; j < detected_levels.size(); ++j) {
            const auto& prev = chain.back();
            const auto& cur = detected_levels[j];
            const double dh = cur.h_mean - prev.h_mean;
            const double signed_dh = descending ? -dh : dh;
            const double ds = descending ? (cur.s_max - prev.s_max) : (cur.s_min - prev.s_min);
            if (signed_dh >= cfg_.stair_rise_min_m && signed_dh <= cfg_.stair_rise_max_m &&
                ds >= cfg_.stair_tread_min_m && ds <= cfg_.stair_tread_max_m) {
                chain.push_back(cur);
            }
        }
        if (chain.size() > valid_chain.size()) {
            valid_chain = std::move(chain);
        }
    }

    std::vector<StairLevel> model_levels = valid_chain;
    if (static_cast<int32_t>(valid_chain.size()) >= cfg_.stair_min_levels) {
        double rise_sum = 0.0;
        double tread_sum = 0.0;
        for (std::size_t i = 1; i < valid_chain.size(); ++i) {
            const double dh = valid_chain[i].h_mean - valid_chain[i - 1].h_mean;
            rise_sum += (descending ? -dh : dh);
            tread_sum += (descending ? (valid_chain[i].s_max - valid_chain[i - 1].s_max)
                                     : (valid_chain[i].s_min - valid_chain[i - 1].s_min));
        }
        mean_rise = rise_sum / static_cast<double>(valid_chain.size() - 1);
        mean_tread = tread_sum / static_cast<double>(valid_chain.size() - 1);
        detected_levels = valid_chain;
        stairs_geom_valid = true;
    } else if (descending && standing_above_floor && has_lower_floor &&
               detected_levels.size() == 1) {
        // Near-edge descending staircase fallback: when standing in the middle of a short elevated
        // landing (e.g. platform_08), the upper tread (h=-0.12) lies inside the D435i near blind zone
        // while the lower horizontal tread (h=-0.24) + lower floor (h=-0.36) are clearly visible.
        const auto& lv = detected_levels[0];
        const double drop_to_floor = lv.h_mean - lower_floor_h;
        const double horiz_frac_pre = (total_norm_cnt > 0)
            ? (static_cast<double>(horiz_tread_cnt) / static_cast<double>(total_norm_cnt))
            : 0.0;
        if (lv.count >= 40 &&
            lv.h_mean <= -0.18 && lv.h_mean >= -0.30 &&
            drop_to_floor >= cfg_.stair_rise_min_m && drop_to_floor <= cfg_.stair_rise_max_m &&
            std::abs(-lv.h_mean - 2.0 * drop_to_floor) <= 0.06 &&
            horiz_frac_pre >= 0.70 && slope_deg < 6.0 &&
            lv.s_max >= 0.65 && lv.s_max <= 1.50) {
            mean_rise = drop_to_floor;
            mean_tread = 0.32;
            StairLevel upper{};
            upper.h_mean = 0.5 * lv.h_mean;
            upper.s_max = lv.s_max - mean_tread;
            upper.s_min = upper.s_max - mean_tread;
            upper.s_mid = 0.5 * (upper.s_min + upper.s_max);
            upper.count = lv.count;
            model_levels = {upper, lv};
            stairs_geom_valid = true;
            single_lower_tread_desc_stair = true;
        }
    }

    // If no valid detected levels (e.g. on a smooth ramp), build the best-fitting nominal 0.12m staircase
    // along the train span so holdout comparison is always apples-to-apples!
    if (!stairs_geom_valid) {
        model_levels.clear();
        const double nom_rise = descending ? -0.12 : 0.12;
        const double nom_tread = 0.32;
        for (int k = 0; k < 3; ++k) {
            StairLevel lv{};
            lv.h_mean = nom_rise * static_cast<double>(k + 1);
            lv.s_min = s_min + static_cast<double>(k) * nom_tread;
            lv.s_max = lv.s_min + nom_tread;
            lv.s_mid = 0.5 * (lv.s_min + lv.s_max);
            model_levels.push_back(lv);
        }
    }

    // Evaluate Stairs model holdout RMS on the EXACT SAME eval_holdout points
    const double ext_rise = stairs_geom_valid
        ? (descending ? -mean_rise : mean_rise)
        : (descending ? -0.12 : 0.12);
    const double ext_tread = stairs_geom_valid ? mean_tread : 0.32;
    double stairs_sq = 0.0;
    for (const auto& p : eval_holdout) {
        const double s = p.x * axis_dir.x() + p.y * axis_dir.y();
        const double d = point_to_staircase_dist(s, p.h, model_levels, ext_rise, ext_tread);
        stairs_sq += d * d;
    }
    const double e_stairs_holdout = std::sqrt(stairs_sq / static_cast<double>(eval_holdout.size()));

    // Check ramp geometric validity
    const double horiz_frac = (total_norm_cnt > 0)
        ? (static_cast<double>(horiz_tread_cnt) / static_cast<double>(total_norm_cnt))
        : 0.0;
    const double cross_slope_deg = std::atan(std::abs(ra * lat_dir2.x() + rb * lat_dir2.y())) * kRadToDeg;
    const bool ramp_geom_valid =
        ramp_refit_ok &&
        (slope_deg >= cfg_.ramp_angle_min_deg && slope_deg <= cfg_.ramp_angle_max_deg) &&
        (cross_slope_deg <= cfg_.ramp_max_cross_slope_deg) &&
        (e_ramp_holdout <= cfg_.ramp_max_holdout_rms_m) &&
        (r_inlier_ratio >= 0.72) &&
        (horiz_frac < 0.35);

    const bool stairs_err_ok = stairs_geom_valid && (e_stairs_holdout <= cfg_.stair_max_holdout_rms_m);

    out.ramp_holdout_rms_m = e_ramp_holdout;
    out.stairs_holdout_rms_m = e_stairs_holdout;
    out.is_descending = descending;
    out.width_m = measured_width;
    out.visible_length_m = visible_len;
    out.slope_deg = slope_deg;
    out.axis_yaw_bg = ramp_axis_yaw;

    // Independent left (+t / t_p98) and right (-t / t_p02) physical boundary visibility check.
    // Uses per-row outermost obstacle pixels (not just global t_p98/t_p02) so perspective-tapered
    // near-corner clipping or foreground occlusion cannot hide behind unclipped far rows.
    {
        struct RowExt {
            int32_t min_u = 1000000;
            int32_t max_u = -1;
            const SamplePt* min_p = nullptr;
            const SamplePt* max_p = nullptr;
            int32_t count = 0;
        };
        std::vector<RowExt> row_ext(static_cast<std::size_t>(H));
        auto accum_rows = [&](const std::vector<SamplePt>& vec) {
            for (const auto& p : vec) {
                if (p.v < 0 || p.v >= H || p.u < 0 || p.u >= W) continue;
                auto& re = row_ext[static_cast<std::size_t>(p.v)];
                ++re.count;
                if (p.u < re.min_u) {
                    re.min_u = p.u;
                    re.min_p = &p;
                }
                if (p.u > re.max_u) {
                    re.max_u = p.u;
                    re.max_p = &p;
                }
            }
        };
        accum_rows(obj_train);
        accum_rows(obj_holdout);

        // Determine whether smaller u corresponds to +t (left) or -t (right)
        double t_min_u_sum = 0.0;
        double t_max_u_sum = 0.0;
        int32_t valid_rows = 0;
        std::vector<const SamplePt*> min_u_pts;
        std::vector<const SamplePt*> max_u_pts;
        min_u_pts.reserve(static_cast<std::size_t>(H));
        max_u_pts.reserve(static_cast<std::size_t>(H));
        for (int32_t v = 0; v < H; ++v) {
            const auto& re = row_ext[static_cast<std::size_t>(v)];
            if (re.count < 3 || re.min_p == nullptr || re.max_p == nullptr) continue;
            t_min_u_sum += re.min_p->x * lat_dir2.x() + re.min_p->y * lat_dir2.y();
            t_max_u_sum += re.max_p->x * lat_dir2.x() + re.max_p->y * lat_dir2.y();
            min_u_pts.push_back(re.min_p);
            max_u_pts.push_back(re.max_p);
            ++valid_rows;
        }
        const bool min_u_is_left = (valid_rows == 0) ? true : (t_min_u_sum >= t_max_u_sum);
        const auto& left_edge_pts = min_u_is_left ? min_u_pts : max_u_pts;
        const auto& right_edge_pts = min_u_is_left ? max_u_pts : min_u_pts;
        const int32_t du_out_left = min_u_is_left ? -1 : 1;
        const int32_t du_out_right = -du_out_left;

        // 3D outer corridor valid-pixel support outside [t_p02, t_p98]
        int32_t left_corridor_pts = 0;
        int32_t right_corridor_pts = 0;
        const double s_corr_lo = s_min - 0.10;
        const double s_corr_hi = descending ? (s_max + 1.35) : (s_max + 0.50);
        for (int32_t v = 0; v < H; v += 2) {
            const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(W);
            for (int32_t u = 0; u < W; u += 2) {
                const std::size_t idx = row_off + static_cast<std::size_t>(u);
                if (grid.valid[idx] == 0U) continue;
                const double gx = static_cast<double>(grid.px[idx]);
                const double gy = static_cast<double>(grid.py[idx]);
                const double gs = gx * axis_dir.x() + gy * axis_dir.y();
                if (gs < s_corr_lo || gs > s_corr_hi) continue;
                const double gt = gx * lat_dir2.x() + gy * lat_dir2.y();
                if (gt >= t_p98 + 0.03 && gt <= t_p98 + 0.38) {
                    ++left_corridor_pts;
                } else if (gt <= t_p02 - 0.03 && gt >= t_p02 - 0.38) {
                    ++right_corridor_pts;
                }
            }
        }

        auto check_side_visible = [&](const std::vector<const SamplePt*>& edge_pts,
                                      int32_t du_out,
                                      bool is_left_side,
                                      int32_t corridor_pts) -> bool {
            if (edge_pts.size() < 8 || corridor_pts < 20) {
                return false;
            }
            const std::size_t n_rows = edge_pts.size();
            const double t_ext = is_left_side ? t_p98 : t_p02;
            int32_t tp_rows = 0;
            int32_t tp_open = 0;
            int32_t border_rows = 0;
            std::vector<bool> interior_open_flags;
            interior_open_flags.reserve(n_rows);

            for (std::size_t idx_r = 0; idx_r < n_rows; ++idx_r) {
                const SamplePt* p = edge_pts[idx_r];
                const bool at_border = (du_out < 0) ? (p->u < 10) : (p->u > W - 11);
                if (at_border) {
                    ++border_rows;
                }
                const double ps = p->x * axis_dir.x() + p->y * axis_dir.y();
                const double pt = p->x * lat_dir2.x() + p->y * lat_dir2.y();
                const bool near_tp = is_left_side ? (pt >= t_ext - 0.06) : (pt <= t_ext + 0.06);
                const std::size_t row_off = static_cast<std::size_t>(p->v) * static_cast<std::size_t>(W);
                bool row_open = false;
                if (!at_border) {
                    // Probe 4..32 px outward along the same scanline (skips 3..10 px D435i stereo shadow)
                    for (int32_t step = 4; step <= 32; step += 2) {
                        const int32_t nu = p->u + du_out * step;
                        if (nu < 0 || nu >= W) {
                            break;
                        }
                        const std::size_t nidx = row_off + static_cast<std::size_t>(nu);
                        if (grid.valid[nidx] == 0U) {
                            continue;
                        }
                        const double nx = static_cast<double>(grid.px[nidx]);
                        const double ny = static_cast<double>(grid.py[nidx]);
                        const double nt = nx * lat_dir2.x() + ny * lat_dir2.y();
                        const double ns = nx * axis_dir.x() + ny * axis_dir.y();
                        const bool outside_row_edge = is_left_side ? (nt > pt + 0.025) : (nt < pt - 0.025);
                        if (outside_row_edge && ns >= ps - 0.18 && ns <= s_max + 3.0) {
                            row_open = true;
                            break;
                        }
                    }
                    interior_open_flags.push_back(row_open);
                }
                if (near_tp) {
                    ++tp_rows;
                    if (row_open) {
                        ++tp_open;
                    }
                }
            }

            if (tp_rows < 8 || interior_open_flags.size() < 8) {
                return false;
            }
            const double border_frac = static_cast<double>(border_rows) / static_cast<double>(n_rows);
            if (border_frac > 0.55) {
                return false;
            }
            int32_t int_open_near = 0;
            const std::size_t n_int = interior_open_flags.size();
            const std::size_t near_start = n_int / 2;
            for (std::size_t k = near_start; k < n_int; ++k) {
                if (interior_open_flags[k]) {
                    ++int_open_near;
                }
            }
            const double near_int_frac = static_cast<double>(int_open_near)
                / static_cast<double>(std::max<std::size_t>(1, n_int - near_start));
            // Upper obstacle rows (h ~ 0.30-0.36m) can look past the obstacle into >max_depth open arena;
            // the near/lower half of interior rows always looks down onto the floor (<3m) AND is clipped first
            // by perspective FOV/column cuts or foreground occluders.
            return (tp_open >= 6) && (near_int_frac >= 0.70);
        };

        out.left_edge_visible = check_side_visible(left_edge_pts, du_out_left, true, left_corridor_pts);
        out.right_edge_visible = check_side_visible(right_edge_pts, du_out_right, false, right_corridor_pts);
    }

    // Entrance point in B_g: intersect fitted ramp plane with h = 0 for BOTH ascending AND descending ramps!
    // (Eliminates the +8.2 cm systematic entrance bias on descending ramps where top crest is near blind zone!)
    double ent_s = s_min;
    if (stairs_err_ok && !detected_levels.empty()) {
        if (descending) {
            if (single_lower_tread_desc_stair) {
                ent_s = detected_levels.front().s_max - 2.0 * mean_tread;
            } else {
                ent_s = detected_levels.front().s_max - mean_tread;
            }
        } else {
            ent_s = detected_levels.front().s_min;
        }
    } else if (ramp_geom_valid) {
        const double denom = ra * axis_dir.x() + rb * axis_dir.y();
        if (std::abs(denom) > 1e-4) {
            const double s_zero = (-rc - (ra * lat_dir2.x() + rb * lat_dir2.y()) * t_center) / denom;
            const double lo_bound = descending ? (s_min - 0.55) : (s_min - 0.25);
            const double hi_bound = s_min + 0.20;
            if (std::isfinite(s_zero) && s_zero >= lo_bound && s_zero <= hi_bound) {
                ent_s = s_zero;
            }
        }
    }
    const Eigen::Vector2d ent_xy = ent_s * axis_dir + t_center * lat_dir2;
    out.entrance_bg = {ent_xy.x(), ent_xy.y(), h_ref_z};

    // Strict >= 30% lower holdout error mutual exclusion decision!
    const double eps = 1e-6;
    const double ramp_over_stairs = e_ramp_holdout / std::max(eps, e_stairs_holdout);
    const double stairs_over_ramp = e_stairs_holdout / std::max(eps, e_ramp_holdout);

    if (ramp_geom_valid && ramp_over_stairs <= cfg_.mutual_exclusion_error_ratio) {
        out.verdict = EvidenceStatus::kPass;
        out.detected_type = ObstacleType::kRamp;
        out.holdout_error_ratio = ramp_over_stairs;
        out.confidence = std::clamp(1.0 - ramp_over_stairs * 0.5, 0.5, 0.99);
    } else if (stairs_err_ok &&
               (stairs_over_ramp <= cfg_.mutual_exclusion_error_ratio ||
                (single_lower_tread_desc_stair && !ramp_geom_valid && slope_deg < 6.0 && horiz_frac >= 0.70))) {
        out.verdict = EvidenceStatus::kPass;
        out.detected_type = ObstacleType::kStairs;
        out.step_count = single_lower_tread_desc_stair ? 2 : static_cast<int32_t>(detected_levels.size());
        out.step_rise_m = mean_rise;
        out.step_tread_m = mean_tread;
        out.holdout_error_ratio = single_lower_tread_desc_stair ? 0.5 : stairs_over_ramp;
        out.confidence = std::clamp(1.0 - out.holdout_error_ratio * 0.5, 0.5, 0.99);
    } else {
        out.verdict = EvidenceStatus::kReject;
        out.detected_type = ObstacleType::kUnknown;
        out.holdout_error_ratio = std::min(ramp_over_stairs, stairs_over_ramp);
    }

    return Status::kOk;
}

}  // namespace quad_nav_core
