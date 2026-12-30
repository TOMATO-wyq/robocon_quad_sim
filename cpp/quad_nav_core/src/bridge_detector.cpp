#include "quad_nav_core/bridge_detector.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <vector>

#include <Eigen/Dense>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;

struct Line1D {
    bool valid = false;
    double slope = 0.0;      // t = slope * s + intercept
    double intercept = 0.0;
    int32_t inlier_count = 0;
    double rms_m = 0.0;
};

struct SliceEdgeSample {
    double s = 0.0;
    double t_left = 0.0;
    double t_right = 0.0;
    int32_t count = 0;
};

double median_inplace(std::vector<double>& vals) {
    if (vals.empty()) {
        return 0.0;
    }
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    if ((vals.size() & 1U) == 1U) {
        return vals[mid];
    }
    const double hi = vals[mid];
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid - 1), vals.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (vals[mid - 1] + hi);
}

// Deterministic exact pairwise RANSAC + OLS refit for 2D edge line t(s) = slope * s + intercept
Line1D fit_edge_line_ransac(
    const std::vector<double>& s_vals,
    const std::vector<double>& t_vals,
    double inlier_thresh_m,
    double max_abs_slope,
    std::vector<uint8_t>& inlier_mask_out) {
    Line1D out{};
    const std::size_t n = s_vals.size();
    inlier_mask_out.assign(n, 0U);
    if (n < 3 || n != t_vals.size()) {
        return out;
    }

    int32_t best_cnt = -1;
    double best_err = 1e18;
    double best_slope = 0.0;
    double best_intercept = 0.0;

    // Since slice count is typically 10..70, checking deterministic strided pairs is super fast & exact
    const std::size_t step_i = (n > 36) ? 2 : 1;
    for (std::size_t i = 0; i < n; i += step_i) {
        for (std::size_t j = i + 2; j < n; j += step_i) {
            const double ds = s_vals[j] - s_vals[i];
            if (std::abs(ds) < 0.08) {
                continue;
            }
            const double slope = (t_vals[j] - t_vals[i]) / ds;
            if (!std::isfinite(slope) || std::abs(slope) > max_abs_slope) {
                continue;
            }
            const double intercept = t_vals[i] - slope * s_vals[i];
            int32_t cnt = 0;
            double err_sum = 0.0;
            const double inv_norm = 1.0 / std::hypot(1.0, slope);
            for (std::size_t k = 0; k < n; ++k) {
                const double dist = std::abs(t_vals[k] - (slope * s_vals[k] + intercept)) * inv_norm;
                if (dist <= inlier_thresh_m) {
                    ++cnt;
                    err_sum += dist * dist;
                }
            }
            if (cnt > best_cnt || (cnt == best_cnt && err_sum < best_err)) {
                best_cnt = cnt;
                best_err = err_sum;
                best_slope = slope;
                best_intercept = intercept;
            }
        }
    }

    if (best_cnt < 3) {
        return out;
    }

    // Refit via ordinary least squares on inliers
    double sum_s = 0.0, sum_t = 0.0, sum_ss = 0.0, sum_st = 0.0;
    int32_t m = 0;
    const double inv_norm0 = 1.0 / std::hypot(1.0, best_slope);
    for (std::size_t k = 0; k < n; ++k) {
        const double dist = std::abs(t_vals[k] - (best_slope * s_vals[k] + best_intercept)) * inv_norm0;
        if (dist <= inlier_thresh_m) {
            inlier_mask_out[k] = 1U;
            sum_s += s_vals[k];
            sum_t += t_vals[k];
            sum_ss += s_vals[k] * s_vals[k];
            sum_st += s_vals[k] * t_vals[k];
            ++m;
        }
    }
    if (m < 3) {
        return out;
    }
    const double dm = static_cast<double>(m);
    const double denom = dm * sum_ss - sum_s * sum_s;
    if (std::abs(denom) < 1e-9) {
        return out;
    }
    const double slope = (dm * sum_st - sum_s * sum_t) / denom;
    const double intercept = (sum_t - slope * sum_s) / dm;
    if (!std::isfinite(slope) || !std::isfinite(intercept) || std::abs(slope) > max_abs_slope) {
        return out;
    }

    // Final inlier recount & perpendicular RMS
    double sq_err = 0.0;
    int32_t final_cnt = 0;
    const double inv_norm = 1.0 / std::hypot(1.0, slope);
    for (std::size_t k = 0; k < n; ++k) {
        const double dist = std::abs(t_vals[k] - (slope * s_vals[k] + intercept)) * inv_norm;
        if (dist <= inlier_thresh_m) {
            inlier_mask_out[k] = 1U;
            sq_err += dist * dist;
            ++final_cnt;
        } else {
            inlier_mask_out[k] = 0U;
        }
    }
    if (final_cnt < 3) {
        return out;
    }

    out.valid = true;
    out.slope = slope;
    out.intercept = intercept;
    out.inlier_count = final_cnt;
    out.rms_m = std::sqrt(sq_err / static_cast<double>(final_cnt));
    return out;
}

std::vector<SliceEdgeSample> extract_longitudinal_slices(
    const std::vector<Eigen::Vector3d>& pts,
    const Eigen::Vector2d& origin,
    const Eigen::Vector2d& u_axis,
    const Eigen::Vector2d& v_axis,
    double slice_step_m,
    double& s_min_out,
    double& s_max_out) {
    s_min_out = 1e9;
    s_max_out = -1e9;
    if (pts.empty()) {
        return {};
    }

    std::vector<double> ps(pts.size());
    std::vector<double> pt(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const double dx = pts[i].x() - origin.x();
        const double dy = pts[i].y() - origin.y();
        const double s = dx * u_axis.x() + dy * u_axis.y();
        const double t = dx * v_axis.x() + dy * v_axis.y();
        ps[i] = s;
        pt[i] = t;
        if (s < s_min_out) s_min_out = s;
        if (s > s_max_out) s_max_out = s;
    }

    const double span = s_max_out - s_min_out;
    if (span < slice_step_m * 2.0) {
        return {};
    }

    const int32_t num_bins = static_cast<int32_t>(std::ceil(span / slice_step_m)) + 1;
    if (num_bins <= 0 || num_bins > 2000) {
        return {};
    }

    std::vector<std::vector<double>> bin_t(static_cast<std::size_t>(num_bins));
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const int32_t b = static_cast<int32_t>(std::floor((ps[i] - s_min_out) / slice_step_m));
        if (b >= 0 && b < num_bins) {
            bin_t[static_cast<std::size_t>(b)].push_back(pt[i]);
        }
    }

    std::vector<SliceEdgeSample> slices;
    slices.reserve(static_cast<std::size_t>(num_bins));
    for (int32_t b = 0; b < num_bins; ++b) {
        auto& tv = bin_t[static_cast<std::size_t>(b)];
        if (tv.size() < 4) {
            continue;
        }
        std::sort(tv.begin(), tv.end());
        // A single scan line can already contain 24 pixels. Dropping a full
        // pixel at each edge there creates a discontinuous width change as the
        // camera approaches. Trim only when both edges are sampled redundantly.
        const std::size_t trim = (tv.size() >= 24 && tv[1] - tv[0] <= 0.005 &&
                                  tv.back() - tv[tv.size() - 2] <= 0.005) ? 1 : 0;
        SliceEdgeSample samp{};
        samp.s = s_min_out + (static_cast<double>(b) + 0.5) * slice_step_m;
        samp.t_right = tv[trim];
        samp.t_left = tv[tv.size() - 1 - trim];
        samp.count = static_cast<int32_t>(tv.size());
        slices.push_back(samp);
    }
    return slices;
}

}  // namespace

const char* bridge_reject_reason_to_string(BridgeRejectReason reason) noexcept {
    switch (reason) {
        case BridgeRejectReason::kNone:
            return "NONE";
        case BridgeRejectReason::kDuplicateFrame:
            return "DUPLICATE_FRAME";
        case BridgeRejectReason::kInsufficientValidPoints:
            return "INSUFFICIENT_VALID_POINTS";
        case BridgeRejectReason::kNoGroundReference:
            return "NO_GROUND_REFERENCE";
        case BridgeRejectReason::kNoElevatedComponent:
            return "NO_ELEVATED_COMPONENT";
        case BridgeRejectReason::kPlaneQualityFailed:
            return "PLANE_QUALITY_FAILED";
        case BridgeRejectReason::kHeightOutOfRange:
            return "HEIGHT_OUT_OF_RANGE";
        case BridgeRejectReason::kCovisibleLengthTooShort:
            return "COVISIBLE_LENGTH_TOO_SHORT";
        case BridgeRejectReason::kEdgesNotParallel:
            return "EDGES_NOT_PARALLEL";
        case BridgeRejectReason::kWidthOutOfRange:
            return "WIDTH_OUT_OF_RANGE";
        case BridgeRejectReason::kWidthFluctuationTooHigh:
            return "WIDTH_FLUCTUATION_TOO_HIGH";
        case BridgeRejectReason::kLengthOutOfRange:
            return "LENGTH_OUT_OF_RANGE";
        case BridgeRejectReason::kOrientationAmbiguous:
            return "ORIENTATION_AMBIGUOUS";
        case BridgeRejectReason::kBridgeVsPlatformFailed:
            return "BRIDGE_VS_PLATFORM_FAILED";
        case BridgeRejectReason::kBridgeVsPlatformUnknown:
            return "BRIDGE_VS_PLATFORM_UNKNOWN";
        default:
            return "UNKNOWN_REASON";
    }
}

Status validate_bridge_detector_config(const BridgeDetectorConfig& cfg) noexcept {
    const Status st = validate_support_surface_config(cfg.support);
    if (st != Status::kOk) {
        return st;
    }
    const double vals[] = {
        cfg.roi_x_min_m, cfg.roi_x_max_m, cfg.roi_y_abs_max_m, cfg.roi_h_min_m, cfg.roi_h_max_m,
        cfg.nominal_width_m, cfg.width_min_m, cfg.width_max_m,
        cfg.nominal_height_m, cfg.height_min_m, cfg.height_max_m,
        cfg.length_min_m, cfg.length_max_m,
        cfg.min_covisible_length_m, cfg.max_edge_parallel_err_deg, cfg.max_width_fluctuation_m,
        cfg.min_visible_area_m2, cfg.max_plane_tilt_deg, cfg.max_plane_rms_m,
        cfg.min_plane_inlier_ratio, cfg.pixel_normal_max_tilt_deg, cfg.slice_step_m,
        cfg.dropoff_min_height_diff_m, cfg.dropoff_strip_inner_m, cfg.dropoff_strip_outer_m,
        cfg.min_side_dropoff_ratio, cfg.max_side_high_cont_ratio,
        cfg.approach_corridor_min_m, cfg.approach_corridor_max_m, cfg.min_interior_continuity_ratio,
        cfg.exit_range_margin_m, cfg.exit_check_dist_m,
    };
    for (double v : vals) {
        if (!std::isfinite(v)) {
            return Status::kNonFiniteValue;
        }
    }
    if (!(cfg.roi_x_min_m >= 0.0 && cfg.roi_x_min_m < cfg.roi_x_max_m) ||
        !(cfg.roi_y_abs_max_m > 0.1) ||
        !(cfg.roi_h_min_m < cfg.roi_h_max_m) ||
        !(cfg.width_min_m > 0.05 && cfg.width_min_m < cfg.width_max_m) ||
        !(cfg.height_min_m > 0.01 && cfg.height_min_m < cfg.height_max_m) ||
        !(cfg.length_min_m > 0.1 && cfg.length_min_m < cfg.length_max_m) ||
        !(cfg.min_covisible_length_m > 0.1) ||
        !(cfg.max_edge_parallel_err_deg > 0.0 && cfg.max_edge_parallel_err_deg <= 45.0) ||
        !(cfg.max_width_fluctuation_m > 0.0) ||
        cfg.min_component_points < 20 ||
        !(cfg.min_visible_area_m2 > 0.01) ||
        !(cfg.max_plane_tilt_deg > 0.0 && cfg.max_plane_tilt_deg <= 45.0) ||
        !(cfg.max_plane_rms_m > 0.0) ||
        !(cfg.min_plane_inlier_ratio > 0.0 && cfg.min_plane_inlier_ratio <= 1.0) ||
        !(cfg.pixel_normal_max_tilt_deg > 0.0 && cfg.pixel_normal_max_tilt_deg < 85.0) ||
        !(cfg.slice_step_m >= 0.01 && cfg.slice_step_m <= 0.25) ||
        !(cfg.dropoff_min_height_diff_m > 0.01) ||
        !(cfg.dropoff_strip_inner_m >= 0.0 && cfg.dropoff_strip_inner_m < cfg.dropoff_strip_outer_m) ||
        !(cfg.min_side_dropoff_ratio > 0.0 && cfg.min_side_dropoff_ratio <= 1.0) ||
        cfg.min_side_dropoff_slices < 1 ||
        !(cfg.max_side_high_cont_ratio >= 0.0 && cfg.max_side_high_cont_ratio <= 1.0) ||
        !(cfg.approach_corridor_min_m >= 0.0 && cfg.approach_corridor_min_m < cfg.approach_corridor_max_m) ||
        cfg.min_approach_ground_points < 1 ||
        !(cfg.min_interior_continuity_ratio > 0.0 && cfg.min_interior_continuity_ratio <= 1.0) ||
        !(cfg.exit_range_margin_m >= 0.0) ||
        cfg.exit_fov_margin_px < 0 ||
        !(cfg.exit_check_dist_m > 0.05) ||
        cfg.min_exit_ground_points < 1) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

BridgeDetector::BridgeDetector(const BridgeDetectorConfig& cfg) {
    if (validate_bridge_detector_config(cfg) == Status::kOk) {
        cfg_ = cfg;
    }
}

Status BridgeDetector::configure(const BridgeDetectorConfig& cfg) noexcept {
    const Status st = validate_bridge_detector_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    return Status::kOk;
}

void BridgeDetector::reset() noexcept {
    has_last_depth_time_ = false;
    last_depth_time_s_ = 0.0;
}

Status BridgeDetector::detect(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    BridgeDetectionResult& out,
    double foot_support_z_bg_override) {
    out = BridgeDetectionResult{};
    out.sim_time_s = frame.sim_time_s;

    // Step 1: Strict input validation & duplicate/non-new timestamp gate
    if (!std::isfinite(frame.sim_time_s) || frame.sim_time_s <= 0.0) {
        return Status::kNonMonotonicTimestamp;
    }
    if (frame.depth_m == nullptr) {
        return Status::kInvalidDepthBuffer;
    }
    Status st = validate_intrinsics(frame.intrinsics);
    if (st != Status::kOk) {
        return st;
    }
    st = validate_transform_se3(frame.T_body_optical);
    if (st != Status::kOk) {
        return st;
    }
    std::array<double, 9> R_bg_b_check{};
    st = compute_gravity_alignment_rotation(imu_quat_wxyz, R_bg_b_check);
    if (st != Status::kOk) {
        return st;
    }
    out.R_bg_b = R_bg_b_check;

    if (has_last_depth_time_ && frame.sim_time_s <= last_depth_time_s_ + 1e-9) {
        out.is_duplicate_frame = true;
        out.verdict = EvidenceStatus::kUnknown;
        out.reject_reason = BridgeRejectReason::kDuplicateFrame;
        return Status::kDuplicateDepthTimestamp;
    }
    has_last_depth_time_ = true;
    last_depth_time_s_ = frame.sim_time_s;

    // Step 2: Back-projection (0.28..3.50m), self-mask, gravity alignment B -> B_g, preserve rays
    st = build_projected_ray_grid(frame, imu_quat_wxyz, cfg_.support, grid_scratch_);
    if (st != Status::kOk) {
        return st;
    }
    out.R_bg_b = grid_scratch_.R_bg_b;

    if (grid_scratch_.valid_pixel_count < cfg_.min_component_points) {
        out.verdict = EvidenceStatus::kReject;
        out.reject_reason = BridgeRejectReason::kInsufficientValidPoints;
        return Status::kOk;
    }

    // Step 3: Support surface segmentation (foot-support prior + gravity-constrained RANSAC)
    SupportSegmentationResult seg{};
    st = segment_support_surfaces(grid_scratch_, cfg_.support, seg, foot_support_z_bg_override);
    if (st != Status::kOk) {
        return st;
    }
    out.has_ground_plane = seg.has_ground_plane;
    out.ground_z_bg = seg.reference_z_bg;
    out.ground_tilt_deg = seg.has_ground_plane ? seg.ground_plane.normal_tilt_deg : 0.0;
    out.negative_height_points = seg.negative_height_point_count;

    if (!seg.has_ground_plane) {
        out.verdict = EvidenceStatus::kReject;
        out.reject_reason = BridgeRejectReason::kNoGroundReference;
        return Status::kOk;
    }

    // Organized surface normals for separating horizontal bridge top from vertical risers & walls
    compute_organized_normals(
        grid_scratch_,
        0.045,
        nx_scratch_,
        ny_scratch_,
        nz_scratch_,
        n_valid_scratch_);

    // Step 4: Physical ROI crop & image-space (u, v) 8-connected components of horizontal elevated surfaces.
    // Image-space connectivity is strictly invariant to grazing-angle scanline spacing at 2..3.5 m range!
    const int32_t img_w = grid_scratch_.width;
    const int32_t img_h = grid_scratch_.height;
    const std::size_t n_pix = grid_scratch_.valid.size();

    const float cos_pix_tilt = static_cast<float>(std::cos(cfg_.pixel_normal_max_tilt_deg * kDegToRad));
    const double h_cand_lo = std::max(cfg_.roi_h_min_m, cfg_.height_min_m - 0.015);
    const double h_cand_hi = std::min(cfg_.roi_h_max_m, cfg_.height_max_m + 0.015);
    const double h_foot_lo = std::max(cfg_.roi_h_min_m, cfg_.height_min_m - 0.040);
    const double h_foot_hi = std::min(cfg_.roi_h_max_m, cfg_.height_max_m + 0.080);

    // Coarse 6 cm XY grid solely for physical area & footprint vertical-roughness denominator
    constexpr double kFootCellM = 0.06;
    const int32_t gx_n = static_cast<int32_t>(std::ceil((cfg_.roi_x_max_m - cfg_.roi_x_min_m) / kFootCellM)) + 1;
    const int32_t gy_n = static_cast<int32_t>(std::ceil((2.0 * cfg_.roi_y_abs_max_m) / kFootCellM)) + 1;
    const std::size_t num_foot_cells = static_cast<std::size_t>(gx_n) * static_cast<std::size_t>(gy_n);
    std::vector<int32_t> foot_cell_all_pts(num_foot_cells, 0);

    // Pixel mask: 0 = not elevated ROI, 1 = elevated ROI (edge fallback), 2 = elevated ROI + horizontal normal
    std::vector<uint8_t> pix_class(n_pix, 0U);
    std::vector<int32_t> pix_label(n_pix, -1);

    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid_scratch_.valid[i] == 0U) {
            continue;
        }
        const double x = static_cast<double>(grid_scratch_.px[i]);
        const double y = static_cast<double>(grid_scratch_.py[i]);
        const double h = static_cast<double>(grid_scratch_.h_rel[i]);
        if (x < cfg_.roi_x_min_m || x > cfg_.roi_x_max_m ||
            std::abs(y) > cfg_.roi_y_abs_max_m ||
            h < cfg_.roi_h_min_m || h > cfg_.roi_h_max_m) {
            continue;
        }
        const bool horiz_rough = (n_valid_scratch_[i] != 0U) && (nz_scratch_[i] >= 0.75f);
        if (horiz_rough && h >= h_foot_lo && h <= h_foot_hi) {
            const int32_t ix = std::clamp(
                static_cast<int32_t>(std::floor((x - cfg_.roi_x_min_m) / kFootCellM)), 0, gx_n - 1);
            const int32_t iy = std::clamp(
                static_cast<int32_t>(std::floor((y + cfg_.roi_y_abs_max_m) / kFootCellM)), 0, gy_n - 1);
            ++foot_cell_all_pts[static_cast<std::size_t>(ix) * static_cast<std::size_t>(gy_n) + static_cast<std::size_t>(iy)];
        }
        if (h >= h_cand_lo && h <= h_cand_hi) {
            const bool horiz_ok = (n_valid_scratch_[i] != 0U) && (nz_scratch_[i] >= cos_pix_tilt);
            pix_class[i] = horiz_ok ? 2U : 1U;
        }
    }

    // 8-connected BFS in image space (u, v) over horizontal elevated pixels
    struct CompInfo {
        int32_t id = 0;
        std::vector<std::size_t> pixels;
        int32_t footprint_pts = 0;
        double approx_area_m2 = 0.0;
    };
    std::vector<CompInfo> comps;
    std::vector<int32_t> cell_mark(num_foot_cells, -1);
    std::queue<std::size_t> q;

    const int32_t dx8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int32_t dy8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int32_t v = 0; v < img_h; ++v) {
        const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(img_w);
        for (int32_t u = 0; u < img_w; ++u) {
            const std::size_t start = row_off + static_cast<std::size_t>(u);
            if (pix_class[start] != 2U || pix_label[start] >= 0) {
                continue;
            }
            const int32_t cid = static_cast<int32_t>(comps.size());
            CompInfo ci{};
            ci.id = cid;
            pix_label[start] = cid;
            q.push(start);

            int32_t unique_cells = 0;
            while (!q.empty()) {
                const std::size_t cur = q.front();
                q.pop();
                ci.pixels.push_back(cur);

                const double x_cur = static_cast<double>(grid_scratch_.px[cur]);
                const double y_cur = static_cast<double>(grid_scratch_.py[cur]);
                const double h_cur = static_cast<double>(grid_scratch_.h_rel[cur]);

                const int32_t ix = std::clamp(
                    static_cast<int32_t>(std::floor((x_cur - cfg_.roi_x_min_m) / kFootCellM)), 0, gx_n - 1);
                const int32_t iy = std::clamp(
                    static_cast<int32_t>(std::floor((y_cur + cfg_.roi_y_abs_max_m) / kFootCellM)), 0, gy_n - 1);
                const std::size_t fidx = static_cast<std::size_t>(ix) * static_cast<std::size_t>(gy_n) + static_cast<std::size_t>(iy);
                if (cell_mark[fidx] != cid) {
                    cell_mark[fidx] = cid;
                    ++unique_cells;
                    ci.footprint_pts += foot_cell_all_pts[fidx];
                }

                const int32_t cu = static_cast<int32_t>(cur % static_cast<std::size_t>(img_w));
                const int32_t cv = static_cast<int32_t>(cur / static_cast<std::size_t>(img_w));
                for (int k = 0; k < 8; ++k) {
                    const int32_t nu = cu + dx8[k];
                    const int32_t nv = cv + dy8[k];
                    if (nu < 0 || nu >= img_w || nv < 0 || nv >= img_h) {
                        continue;
                    }
                    const std::size_t nidx = static_cast<std::size_t>(nv) * static_cast<std::size_t>(img_w) + static_cast<std::size_t>(nu);
                    if (pix_class[nidx] != 2U || pix_label[nidx] >= 0) {
                        continue;
                    }
                    const double h_nb = static_cast<double>(grid_scratch_.h_rel[nidx]);
                    const double dx_m = static_cast<double>(grid_scratch_.px[nidx]) - x_cur;
                    const double dy_m = static_cast<double>(grid_scratch_.py[nidx]) - y_cur;
                    const double bfs_dh_tol = (x_cur > 1.8) ? 0.030 : 0.025;
                    if (std::abs(h_nb - h_cur) <= bfs_dh_tol && (dx_m * dx_m + dy_m * dy_m) <= 0.09) {
                        pix_label[nidx] = cid;
                        q.push(nidx);
                    }
                }
            }

            ci.approx_area_m2 = static_cast<double>(unique_cells) * kFootCellM * kFootCellM;
            if (static_cast<int32_t>(ci.pixels.size()) >= cfg_.min_component_points / 2 &&
                ci.approx_area_m2 >= cfg_.min_visible_area_m2 * 0.7) {
                comps.push_back(std::move(ci));
            }
        }
    }

    if (comps.empty()) {
        out.verdict = EvidenceStatus::kReject;
        out.reject_reason = BridgeRejectReason::kNoElevatedComponent;
        return Status::kOk;
    }

    // Sort candidate components by descending pixel count (evaluate top 4 candidates)
    std::sort(
        comps.begin(),
        comps.end(),
        [](const CompInfo& a, const CompInfo& b) { return a.pixels.size() > b.pixels.size(); });

    // Pre-collect all valid non-ROI-Y-restricted points for drop-off & approach verification
    // (keep x in [0.20, 3.55], |y| <= 1.85)
    struct ValidPt2 {
        float x;
        float y;
        float h;
    };
    std::vector<ValidPt2> env_pts;
    env_pts.reserve(static_cast<std::size_t>(grid_scratch_.valid_pixel_count) / 2 + 64);
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid_scratch_.valid[i] == 0U) {
            continue;
        }
        const float x = grid_scratch_.px[i];
        const float y = grid_scratch_.py[i];
        if (x >= 0.20f && x <= 3.55f && std::abs(y) <= 1.85f) {
            env_pts.push_back(ValidPt2{x, y, grid_scratch_.h_rel[i]});
        }
    }

    // Evaluate candidate components and select the highest-confidence PASS (or best diagnostic failure)
    bool found_pass = false;
    BridgeDetectionResult best_res = out;
    best_res.verdict = EvidenceStatus::kReject;
    best_res.reject_reason = BridgeRejectReason::kNoElevatedComponent;
    double best_score = -1e9;

    const std::size_t max_eval_comps = std::min<std::size_t>(comps.size(), 4);
    for (std::size_t ci_idx = 0; ci_idx < max_eval_comps; ++ci_idx) {
        const CompInfo& comp = comps[ci_idx];
        BridgeDetectionResult cand = out;
        cand.verdict = EvidenceStatus::kReject;
        cand.bridge_vs_platform_status = EvidenceStatus::kUnknown;

        // Collect all pixels in this component + immediate 1-pixel border in exact height band
        // so outer edge pixels (whose normal fell across the drop-off) are preserved without shrinking width!
        std::vector<Eigen::Vector3d> comp_pts;
        std::vector<double> comp_hs;
        comp_pts.reserve(comp.pixels.size() + 256);
        comp_hs.reserve(comp.pixels.size() + 256);

        for (std::size_t p_idx : comp.pixels) {
            comp_pts.emplace_back(
                static_cast<double>(grid_scratch_.px[p_idx]),
                static_cast<double>(grid_scratch_.py[p_idx]),
                static_cast<double>(grid_scratch_.pz[p_idx]));
            comp_hs.push_back(static_cast<double>(grid_scratch_.h_rel[p_idx]));

            const int32_t cu = static_cast<int32_t>(p_idx % static_cast<std::size_t>(img_w));
            const int32_t cv = static_cast<int32_t>(p_idx / static_cast<std::size_t>(img_w));
            const double h_cur = static_cast<double>(grid_scratch_.h_rel[p_idx]);
            const int32_t d4u[4] = {-1, 1, 0, 0};
            const int32_t d4v[4] = {0, 0, -1, 1};
            for (int k = 0; k < 4; ++k) {
                const int32_t nu = cu + d4u[k];
                const int32_t nv = cv + d4v[k];
                if (nu < 0 || nu >= img_w || nv < 0 || nv >= img_h) continue;
                const std::size_t nidx = static_cast<std::size_t>(nv) * static_cast<std::size_t>(img_w) + static_cast<std::size_t>(nu);
                if (pix_class[nidx] == 1U && pix_label[nidx] < 0) {
                    const double h_nb = static_cast<double>(grid_scratch_.h_rel[nidx]);
                    if (std::abs(h_nb - h_cur) <= 0.015) {
                        pix_label[nidx] = comp.id;
                        comp_pts.emplace_back(
                            static_cast<double>(grid_scratch_.px[nidx]),
                            static_cast<double>(grid_scratch_.py[nidx]),
                            static_cast<double>(grid_scratch_.pz[nidx]));
                        comp_hs.push_back(h_nb);
                    }
                }
            }
        }

        const double visible_area = comp.approx_area_m2;
        cand.visible_area_m2 = visible_area;

        if (static_cast<int32_t>(comp_pts.size()) < cfg_.min_component_points ||
            visible_area < cfg_.min_visible_area_m2) {
            cand.reject_reason = BridgeRejectReason::kNoElevatedComponent;
            if (!found_pass && best_score < -100.0) {
                best_res = cand;
                best_score = -100.0;
            }
            continue;
        }

        // Step 5a: Distance-adaptive top-plane fit + surface quality gate
        // Accounts for grazing z^2/F stereo noise on far bridge decks (>1.25 m) while still
        // strictly crushing rough gravel/wood blocks and wide platforms!
        double comp_dist_sum = 0.0;
        for (const auto& p : comp_pts) {
            comp_dist_sum += std::hypot(p.x(), p.y());
        }
        const double comp_mean_dist = comp_dist_sum / static_cast<double>(std::max<std::size_t>(1, comp_pts.size()));
        const double dist_excess = std::max(0.0, comp_mean_dist - 1.25);
        const double eff_max_rms = std::max(
            cfg_.max_plane_rms_m,
            std::min(0.0145, cfg_.max_plane_rms_m + 0.0045 * dist_excess));
        const double eff_ransac_th = std::max(
            cfg_.max_plane_rms_m * 1.25,
            std::min(0.022, eff_max_rms * 1.55));

        PlaneModel top_plane{};
        std::vector<uint8_t> inlier_mask;
        fit_plane_ransac_gravity_constrained(
            comp_pts,
            eff_ransac_th,
            cfg_.max_plane_tilt_deg,
            90,
            0xB41D6E01ULL + static_cast<uint64_t>(ci_idx) * 37ULL,
            top_plane,
            &inlier_mask);

        if (!top_plane.valid || top_plane.inlier_count < cfg_.min_component_points) {
            cand.reject_reason = BridgeRejectReason::kPlaneQualityFailed;
            if (!found_pass && best_score < -80.0) {
                best_res = cand;
                best_score = -80.0;
            }
            continue;
        }

        // Compute true footprint inlier ratio against ALL valid pixels over the component's cells
        // (including rough peaks/troughs outside the narrow candidate band, e.g., gravel/wood blocks!)
        const int32_t denom_pts = std::max<int32_t>(
            static_cast<int32_t>(comp_pts.size()),
            comp.footprint_pts);
        const double plane_inlier_ratio =
            static_cast<double>(top_plane.inlier_count) / static_cast<double>(std::max(1, denom_pts));

        cand.plane_rms_m = top_plane.rms_m;
        cand.plane_inlier_ratio = plane_inlier_ratio;
        cand.plane_tilt_deg = top_plane.normal_tilt_deg;
        cand.inlier_point_count = top_plane.inlier_count;

        const double eff_min_inlier_ratio = (comp_mean_dist >= 1.20 && top_plane.rms_m >= 0.003)
            ? std::min(cfg_.min_plane_inlier_ratio, 0.76)
            : ((comp_mean_dist > 1.50)
                ? std::min(cfg_.min_plane_inlier_ratio, 0.80)
                : cfg_.min_plane_inlier_ratio);

        if (top_plane.rms_m > eff_max_rms ||
            top_plane.normal_tilt_deg > cfg_.max_plane_tilt_deg ||
            plane_inlier_ratio < eff_min_inlier_ratio) {
            cand.reject_reason = BridgeRejectReason::kPlaneQualityFailed;
            if (!found_pass && best_score < -70.0) {
                best_res = cand;
                best_score = -70.0;
            }
            continue;
        }

        std::vector<Eigen::Vector3d> inlier_pts;
        std::vector<double> inlier_hs;
        inlier_pts.reserve(static_cast<std::size_t>(top_plane.inlier_count));
        inlier_hs.reserve(static_cast<std::size_t>(top_plane.inlier_count));
        for (std::size_t i = 0; i < comp_pts.size(); ++i) {
            if (inlier_mask[i] != 0U) {
                inlier_pts.push_back(comp_pts[i]);
                inlier_hs.push_back(comp_hs[i]);
            }
        }
        const double h_top = median_inplace(inlier_hs);
        cand.height_m = h_top;

        if (h_top < cfg_.height_min_m || h_top > cfg_.height_max_m) {
            cand.reject_reason = BridgeRejectReason::kHeightOutOfRange;
            if (!found_pass && best_score < -60.0) {
                best_res = cand;
                best_score = -60.0;
            }
            continue;
        }

        // Step 5b: Initial rough axis via 2D PCA -> 2-pass longitudinal slicing & parallel edge fitting
        Eigen::Vector2d mean_xy = Eigen::Vector2d::Zero();
        for (const auto& p : inlier_pts) {
            mean_xy.x() += p.x();
            mean_xy.y() += p.y();
        }
        mean_xy /= static_cast<double>(inlier_pts.size());

        Eigen::Matrix2d cov2 = Eigen::Matrix2d::Zero();
        for (const auto& p : inlier_pts) {
            const Eigen::Vector2d d(p.x() - mean_xy.x(), p.y() - mean_xy.y());
            cov2.noalias() += d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig2(cov2);
        if (eig2.info() != Eigen::Success) {
            cand.reject_reason = BridgeRejectReason::kEdgesNotParallel;
            continue;
        }
        Eigen::Vector2d u_axis = eig2.eigenvectors().col(1).normalized();
        // Preliminary rough sign away from robot origin (will be formally resolved via approach->entrance->interior!)
        if (u_axis.dot(mean_xy) < 0.0) {
            u_axis = -u_axis;
        }
        Eigen::Vector2d v_axis(-u_axis.y(), u_axis.x());

        // 2-pass edge refinement (adapt longitudinal slice spacing to range scanline pitch at 2..3.3 m)
        const double mean_dist_m = std::max(0.8, mean_xy.norm());
        const double eff_slice_step = std::max(cfg_.slice_step_m, 0.028 * mean_dist_m);

        Line1D line_left{}, line_right{};
        std::vector<SliceEdgeSample> slices;
        std::vector<uint8_t> mask_l, mask_r;
        double s_min_all = 0.0, s_max_all = 0.0;
        bool edge_fit_ok = false;

        for (int pass = 0; pass < 2; ++pass) {
            slices = extract_longitudinal_slices(
                inlier_pts, mean_xy, u_axis, v_axis, eff_slice_step, s_min_all, s_max_all);
            if (slices.size() < 5) {
                edge_fit_ok = false;
                break;
            }

            // Trim 6 cm from front and back ends during line fit when span allows,
            // preventing slanted entrance / FOV-clipped tail from pulling edge lines
            const double span_all = s_max_all - s_min_all;
            const double trim_m = (span_all > 0.70) ? 0.06 : 0.02;
            std::vector<double> fit_s, fit_tl, fit_tr;
            fit_s.reserve(slices.size());
            fit_tl.reserve(slices.size());
            fit_tr.reserve(slices.size());
            for (const auto& sl : slices) {
                if (sl.s >= s_min_all + trim_m && sl.s <= s_max_all - trim_m) {
                    fit_s.push_back(sl.s);
                    fit_tl.push_back(sl.t_left);
                    fit_tr.push_back(sl.t_right);
                }
            }
            if (fit_s.size() < 4) {
                fit_s.clear();
                fit_tl.clear();
                fit_tr.clear();
                for (const auto& sl : slices) {
                    fit_s.push_back(sl.s);
                    fit_tl.push_back(sl.t_left);
                    fit_tr.push_back(sl.t_right);
                }
            }

            const double max_slope = (pass == 0) ? std::tan(25.0 * kDegToRad) : std::tan(12.0 * kDegToRad);
            line_left = fit_edge_line_ransac(fit_s, fit_tl, 0.018, max_slope, mask_l);
            line_right = fit_edge_line_ransac(fit_s, fit_tr, 0.018, max_slope, mask_r);
            if (!line_left.valid || !line_right.valid) {
                edge_fit_ok = false;
                break;
            }

            const double ang_l = std::atan(line_left.slope);
            const double ang_r = std::atan(line_right.slope);
            const double avg_ang = 0.5 * (ang_l + ang_r);
            if (pass == 0) {
                const double c = std::cos(avg_ang);
                const double s = std::sin(avg_ang);
                const Eigen::Vector2d new_u = (c * u_axis + s * v_axis).normalized();
                u_axis = new_u;
                v_axis = Eigen::Vector2d(-u_axis.y(), u_axis.x());
            } else {
                // Apply tiny residual average angle alignment so u_axis is exact bisector of fitted edges
                const double c = std::cos(avg_ang);
                const double s = std::sin(avg_ang);
                const Eigen::Vector2d new_u = (c * u_axis + s * v_axis).normalized();
                u_axis = new_u;
                v_axis = Eigen::Vector2d(-u_axis.y(), u_axis.x());
                // Re-slice once with final exact bisector axis for cleanest widths/co-visibility
                slices = extract_longitudinal_slices(
                    inlier_pts, mean_xy, u_axis, v_axis, eff_slice_step, s_min_all, s_max_all);
                fit_s.clear();
                fit_tl.clear();
                fit_tr.clear();
                for (const auto& sl : slices) {
                    if (sl.s >= s_min_all + trim_m && sl.s <= s_max_all - trim_m) {
                        fit_s.push_back(sl.s);
                        fit_tl.push_back(sl.t_left);
                        fit_tr.push_back(sl.t_right);
                    }
                }
                if (fit_s.size() < 4) {
                    fit_s.clear();
                    fit_tl.clear();
                    fit_tr.clear();
                    for (const auto& sl : slices) {
                        fit_s.push_back(sl.s);
                        fit_tl.push_back(sl.t_left);
                        fit_tr.push_back(sl.t_right);
                    }
                }
                if (fit_s.size() < 4) {
                    edge_fit_ok = false;
                    break;
                }
                line_left = fit_edge_line_ransac(fit_s, fit_tl, 0.018, std::tan(10.0 * kDegToRad), mask_l);
                line_right = fit_edge_line_ransac(fit_s, fit_tr, 0.018, std::tan(10.0 * kDegToRad), mask_r);
                edge_fit_ok = line_left.valid && line_right.valid;
            }
        }

        if (!edge_fit_ok) {
            cand.reject_reason = BridgeRejectReason::kEdgesNotParallel;
            if (!found_pass && best_score < -50.0) {
                best_res = cand;
                best_score = -50.0;
            }
            continue;
        }

        // Evaluate parallelism, co-visible length, width & width fluctuation
        const double ang_l_deg = std::atan(line_left.slope) * kRadToDeg;
        const double ang_r_deg = std::atan(line_right.slope) * kRadToDeg;
        const double parallel_err_deg = std::abs(ang_l_deg - ang_r_deg);
        cand.edge_parallel_err_deg = parallel_err_deg;

        if (parallel_err_deg > cfg_.max_edge_parallel_err_deg) {
            cand.reject_reason = BridgeRejectReason::kEdgesNotParallel;
            if (!found_pass && best_score < -45.0) {
                best_res = cand;
                best_score = -45.0;
            }
            continue;
        }

        // Compute mutually-inlier co-visible span and per-slice widths
        double s_cov_min = 1e9;
        double s_cov_max = -1e9;
        std::vector<double> cov_widths;
        cov_widths.reserve(slices.size());
        for (const auto& sl : slices) {
            const double tl_pred = line_left.slope * sl.s + line_left.intercept;
            const double tr_pred = line_right.slope * sl.s + line_right.intercept;
            if (std::abs(sl.t_left - tl_pred) <= 0.022 && std::abs(sl.t_right - tr_pred) <= 0.022) {
                if (sl.s < s_cov_min) s_cov_min = sl.s;
                if (sl.s > s_cov_max) s_cov_max = sl.s;
                cov_widths.push_back(sl.t_left - sl.t_right);
            }
        }

        const double cov_len = (cov_widths.size() >= 3) ? (s_cov_max - s_cov_min) : 0.0;
        cand.covisible_length_m = cov_len;
        if (cov_len < cfg_.min_covisible_length_m || cov_widths.size() < 4) {
            cand.reject_reason = BridgeRejectReason::kCovisibleLengthTooShort;
            if (!found_pass && best_score < -40.0) {
                best_res = cand;
                best_score = -40.0;
            }
            continue;
        }

        std::vector<double> widths_sorted = cov_widths;
        std::sort(widths_sorted.begin(), widths_sorted.end());
        const double width_med = widths_sorted[widths_sorted.size() / 2];
        const bool noisy_deck = (top_plane.rms_m > 0.0015 && widths_sorted.size() >= 10);
        const double q_lo = noisy_deck ? 0.10 : 0.05;
        const double q_hi = noisy_deck ? 0.90 : 0.95;
        const std::size_t idx_p05 = static_cast<std::size_t>(std::floor(q_lo * static_cast<double>(widths_sorted.size() - 1)));
        const std::size_t idx_p95 = static_cast<std::size_t>(std::ceil(q_hi * static_cast<double>(widths_sorted.size() - 1)));
        const double width_fluct = widths_sorted[idx_p95] - widths_sorted[idx_p05];

        // Also check observed maximum transverse span across ALL slices (lower bound > width_max rejects wide platforms!)
        // Use 95th percentile of slice widths when >=12 slices so 1 noisy edge pixel cannot mimic a wide platform,
        // while any genuinely wide platform (0.80 m) fails by >35 cm on every slice!
        std::vector<double> all_slice_widths;
        all_slice_widths.reserve(slices.size());
        for (const auto& sl : slices) {
            all_slice_widths.push_back(sl.t_left - sl.t_right);
        }
        std::sort(all_slice_widths.begin(), all_slice_widths.end());
        const double max_slice_width = (all_slice_widths.size() >= 12)
            ? all_slice_widths[static_cast<std::size_t>(0.95 * static_cast<double>(all_slice_widths.size() - 1))]
            : all_slice_widths.back();

        cand.width_m = width_med;
        cand.width_fluctuation_m = width_fluct;

        if (width_med < cfg_.width_min_m || width_med > cfg_.width_max_m ||
            max_slice_width > cfg_.width_max_m + 0.05) {
            cand.reject_reason = BridgeRejectReason::kWidthOutOfRange;
            if (!found_pass && best_score < -35.0) {
                best_res = cand;
                best_score = -35.0;
            }
            continue;
        }
        const double eff_max_width_fluct = std::max(
            cfg_.max_width_fluctuation_m,
            std::min(0.058, cfg_.max_width_fluctuation_m + 4.5 * std::max(0.0, top_plane.rms_m - 0.0015)));
        if (width_fluct > eff_max_width_fluct) {
            cand.reject_reason = BridgeRejectReason::kWidthFluctuationTooHigh;
            if (!found_pass && best_score < -30.0) {
                best_res = cand;
                best_score = -30.0;
            }
            continue;
        }

        const double s_mid = 0.5 * (s_cov_min + s_cov_max);
        const double t_left_mid = line_left.slope * s_mid + line_left.intercept;
        const double t_right_mid = line_right.slope * s_mid + line_right.intercept;
        const double t_center = 0.5 * (t_left_mid + t_right_mid);
        const double half_w = 0.5 * width_med;

        // Step 5c: Resolve 180-deg orientation via explicit "approach -> entrance -> interior" rule
        // (NEVER PCA-only! Explicitly test low approach ground before near edge + continuous support inside)
        auto eval_approach_and_interior = [&](double s_edge_cand, double dir_sign, double& app_ratio_out, int32_t& app_low_out, double& int_cont_out) {
            int32_t app_low = 0;
            int32_t app_high = 0;
            for (const auto& ep : env_pts) {
                const double dx = static_cast<double>(ep.x) - mean_xy.x();
                const double dy = static_cast<double>(ep.y) - mean_xy.y();
                const double s = dx * u_axis.x() + dy * u_axis.y();
                const double t = dx * v_axis.x() + dy * v_axis.y();
                const double s_ahead = (s_edge_cand - s) * dir_sign;
                if (s_ahead >= cfg_.approach_corridor_min_m && s_ahead <= cfg_.approach_corridor_max_m &&
                    std::abs(t - t_center) <= std::max(0.22, half_w + 0.04)) {
                    if (static_cast<double>(ep.h) <= h_top - cfg_.dropoff_min_height_diff_m) {
                        ++app_low;
                    } else if (static_cast<double>(ep.h) >= h_top - 0.03) {
                        ++app_high;
                    }
                }
            }
            app_low_out = app_low;
            app_ratio_out = (app_low + app_high > 0)
                ? static_cast<double>(app_low) / static_cast<double>(app_low + app_high)
                : 0.0;

            // Interior continuous support over first 0.55 m behind entrance
            // Adapt longitudinal bin width to scanline spacing at range (never penalize grazing pixel pitch!)
            const double check_len = std::min(0.55, std::max(0.20, (s_max_all - s_min_all) * 0.85));
            const double int_bin_m = std::max(0.05, 0.036 * mean_dist_m);
            const int32_t n_int_bins = std::max<int32_t>(4, static_cast<int32_t>(std::floor(check_len / int_bin_m)));
            std::vector<int32_t> int_cnt(static_cast<std::size_t>(n_int_bins), 0);
            for (const auto& p : inlier_pts) {
                const double dx = p.x() - mean_xy.x();
                const double dy = p.y() - mean_xy.y();
                const double s = dx * u_axis.x() + dy * u_axis.y();
                const double t = dx * v_axis.x() + dy * v_axis.y();
                const double s_in = (s - s_edge_cand) * dir_sign;
                if (s_in >= 0.02 && s_in <= check_len && std::abs(t - t_center) <= half_w * 0.75) {
                    const int32_t b = static_cast<int32_t>(std::floor((s_in - 0.02) / (check_len / static_cast<double>(n_int_bins))));
                    if (b >= 0 && b < n_int_bins) {
                        ++int_cnt[static_cast<std::size_t>(b)];
                    }
                }
            }
            int32_t occ = 0;
            for (int32_t c : int_cnt) {
                if (c >= 2) ++occ;
            }
            int_cont_out = static_cast<double>(occ) / static_cast<double>(n_int_bins);
        };

        double app_ratio_fwd = 0.0, int_cont_fwd = 0.0;
        int32_t app_low_fwd = 0;
        eval_approach_and_interior(s_min_all, +1.0, app_ratio_fwd, app_low_fwd, int_cont_fwd);

        double app_ratio_rev = 0.0, int_cont_rev = 0.0;
        int32_t app_low_rev = 0;
        eval_approach_and_interior(s_max_all, -1.0, app_ratio_rev, app_low_rev, int_cont_rev);

        // Verify near-robot end is closer to origin than far end AND passes approach->entrance->interior
        const Eigen::Vector2d p_near_xy = mean_xy + s_min_all * u_axis + t_center * v_axis;
        const Eigen::Vector2d p_far_xy = mean_xy + s_max_all * u_axis + t_center * v_axis;
        const bool fwd_closer = (p_near_xy.squaredNorm() < p_far_xy.squaredNorm());

        bool choose_fwd = true;
        if (fwd_closer && app_low_fwd >= cfg_.min_approach_ground_points &&
            app_ratio_fwd >= 0.75 && int_cont_fwd >= cfg_.min_interior_continuity_ratio) {
            choose_fwd = true;
        } else if (!fwd_closer && app_low_rev >= cfg_.min_approach_ground_points &&
                   app_ratio_rev >= 0.75 && int_cont_rev >= cfg_.min_interior_continuity_ratio) {
            choose_fwd = false;
        } else {
            cand.approach_ground_ratio = std::max(app_ratio_fwd, app_ratio_rev);
            cand.interior_continuity_ratio = std::max(int_cont_fwd, int_cont_rev);
            cand.reject_reason = BridgeRejectReason::kOrientationAmbiguous;
            if (!found_pass && best_score < -25.0) {
                best_res = cand;
                best_score = -25.0;
            }
            continue;
        }

        if (!choose_fwd) {
            u_axis = -u_axis;
            v_axis = -v_axis;
            const double old_s_min = s_min_all;
            s_min_all = -s_max_all;
            s_max_all = -old_s_min;
            const double old_cov_min = s_cov_min;
            s_cov_min = -s_cov_max;
            s_cov_max = -old_cov_min;
        }

        cand.approach_ground_ratio = choose_fwd ? app_ratio_fwd : app_ratio_rev;
        cand.interior_continuity_ratio = choose_fwd ? int_cont_fwd : int_cont_rev;

        // Recompute exact signed t_center & edge coordinates in final oriented (u_axis, v_axis)
        double t_center_final = 0.0;
        {
            std::vector<double> t_mids;
            std::vector<SliceEdgeSample> final_slices = extract_longitudinal_slices(
                inlier_pts, mean_xy, u_axis, v_axis, eff_slice_step, s_min_all, s_max_all);
            for (const auto& sl : final_slices) {
                if (std::abs((sl.t_left - sl.t_right) - width_med) <= 0.03) {
                    t_mids.push_back(0.5 * (sl.t_left + sl.t_right));
                }
            }
            t_center_final = t_mids.empty() ? (choose_fwd ? t_center : -t_center) : median_inplace(t_mids);
        }

        // High-precision entrance transverse line fit (top front edge refined by vertical front riser when visible)
        constexpr int32_t kTransBins = 10;
        const double t_lo_in = t_center_final - 0.38 * width_med;
        const double t_hi_in = t_center_final + 0.38 * width_med;
        const double dt_bin = (t_hi_in - t_lo_in) / static_cast<double>(kTransBins);
        std::array<double, kTransBins> bin_s_min{};
        std::array<int32_t, kTransBins> bin_has{};
        bin_s_min.fill(1e9);
        bin_has.fill(0);

        for (const auto& p : inlier_pts) {
            const double dx = p.x() - mean_xy.x();
            const double dy = p.y() - mean_xy.y();
            const double s = dx * u_axis.x() + dy * u_axis.y();
            const double t = dx * v_axis.x() + dy * v_axis.y();
            if (t < t_lo_in || t >= t_hi_in) {
                continue;
            }
            const int32_t b = std::clamp(
                static_cast<int32_t>(std::floor((t - t_lo_in) / dt_bin)),
                0, kTransBins - 1);
            if (s < bin_s_min[static_cast<std::size_t>(b)]) {
                bin_s_min[static_cast<std::size_t>(b)] = s;
                bin_has[static_cast<std::size_t>(b)] = 1;
            }
        }

        // Collect front-riser points (vertical step face right below entrance edge) per transverse bin
        std::array<std::vector<double>, kTransBins> bin_riser_s;
        for (const auto& ep : env_pts) {
            if (static_cast<double>(ep.h) < 0.02 || static_cast<double>(ep.h) > h_top - 0.015) {
                continue;
            }
            const double dx = static_cast<double>(ep.x) - mean_xy.x();
            const double dy = static_cast<double>(ep.y) - mean_xy.y();
            const double s = dx * u_axis.x() + dy * u_axis.y();
            const double t = dx * v_axis.x() + dy * v_axis.y();
            if (t < t_lo_in || t >= t_hi_in) {
                continue;
            }
            const int32_t b = std::clamp(
                static_cast<int32_t>(std::floor((t - t_lo_in) / dt_bin)),
                0, kTransBins - 1);
            if (bin_has[static_cast<std::size_t>(b)] != 0 &&
                s >= bin_s_min[static_cast<std::size_t>(b)] - 0.035 &&
                s <= bin_s_min[static_cast<std::size_t>(b)] + 0.015) {
                bin_riser_s[static_cast<std::size_t>(b)].push_back(s);
            }
        }

        std::vector<double> entry_s_samples;
        entry_s_samples.reserve(kTransBins);
        for (int32_t b = 0; b < kTransBins; ++b) {
            if (bin_has[static_cast<std::size_t>(b)] == 0) {
                continue;
            }
            if (bin_riser_s[static_cast<std::size_t>(b)].size() >= 2) {
                entry_s_samples.push_back(median_inplace(bin_riser_s[static_cast<std::size_t>(b)]));
            } else {
                entry_s_samples.push_back(bin_s_min[static_cast<std::size_t>(b)]);
            }
        }
        if (entry_s_samples.size() < 4) {
            cand.reject_reason = BridgeRejectReason::kOrientationAmbiguous;
            continue;
        }
        const double s_entry = median_inplace(entry_s_samples);
        // Check entrance transverse straightness (reject jagged/diagonal fronts)
        std::vector<double> entry_devs;
        entry_devs.reserve(entry_s_samples.size());
        for (double sv : entry_s_samples) {
            entry_devs.push_back(std::abs(sv - s_entry));
        }
        if (median_inplace(entry_devs) > 0.030) {
            cand.reject_reason = BridgeRejectReason::kOrientationAmbiguous;
            continue;
        }

        // Step 5d: Core Anti-Confusion Positive Evidence (bridge_vs_platform)
        // Both left and right outer edges MUST have real measured low ground OR valid ray piercing
        // through bridge-top extension plane to low ground (NaN NEVER counts as drop-off!).
        const double s_check_start = std::max(s_entry + 0.06, s_cov_min);
        const double s_check_end = std::min(s_max_all - 0.04, s_cov_max);
        const double station_step = 0.05;
        const int32_t n_stations = std::max<int32_t>(
            1,
            static_cast<int32_t>(std::floor((s_check_end - s_check_start) / station_step)) + 1);

        const double t_left_edge = t_center_final + half_w;
        const double t_right_edge = t_center_final - half_w;

        // Pre-project env_pts into (s, t) once for fast O(N) station binning.
        // Strictly separate IMMEDIATE adjacent strip (<= 0.15 m from fitted edge) from outer strip
        // so a NaN occlusion curtain on a wide platform can NEVER be skipped to claim distant ground as drop-off!
        const double near_strip_inner = std::min(cfg_.dropoff_strip_inner_m, 0.03);
        const double near_strip_outer = std::min(cfg_.dropoff_strip_outer_m, 0.15);
        std::vector<int32_t> left_near_low_cnt(static_cast<std::size_t>(n_stations), 0);
        std::vector<int32_t> left_high_cnt(static_cast<std::size_t>(n_stations), 0);
        std::vector<int32_t> right_near_low_cnt(static_cast<std::size_t>(n_stations), 0);
        std::vector<int32_t> right_high_cnt(static_cast<std::size_t>(n_stations), 0);

        const double high_h_margin = std::min(0.028, 0.5 * cfg_.dropoff_min_height_diff_m);
        const double top_h_thresh = h_top - std::min(0.035, 0.5 * cfg_.dropoff_min_height_diff_m);
        for (const auto& ep : env_pts) {
            const double dx = static_cast<double>(ep.x) - mean_xy.x();
            const double dy = static_cast<double>(ep.y) - mean_xy.y();
            const double s = dx * u_axis.x() + dy * u_axis.y();
            if (s < s_check_start - 0.03 || s > s_check_end + 0.03) {
                continue;
            }
            const int32_t st_idx = std::clamp(
                static_cast<int32_t>(std::llround((s - s_check_start) / station_step)),
                0, n_stations - 1);
            const double t = dx * v_axis.x() + dy * v_axis.y();
            const double h = static_cast<double>(ep.h);

            // Left outside strip: high continuation checked over full strip; low drop-off ONLY in immediate band
            const double d_left = t - t_left_edge;
            if (d_left >= near_strip_inner && d_left <= cfg_.dropoff_strip_outer_m) {
                if (h >= h_top - high_h_margin) {
                    ++left_high_cnt[static_cast<std::size_t>(st_idx)];
                } else if (d_left <= near_strip_outer && h <= h_top - cfg_.dropoff_min_height_diff_m) {
                    ++left_near_low_cnt[static_cast<std::size_t>(st_idx)];
                }
            }
            // Right outside strip: high continuation checked over full strip; low drop-off ONLY in immediate band
            const double d_right = t_right_edge - t;
            if (d_right >= near_strip_inner && d_right <= cfg_.dropoff_strip_outer_m) {
                if (h >= h_top - high_h_margin) {
                    ++right_high_cnt[static_cast<std::size_t>(st_idx)];
                } else if (d_right <= near_strip_outer && h <= h_top - cfg_.dropoff_min_height_diff_m) {
                    ++right_near_low_cnt[static_cast<std::size_t>(st_idx)];
                }
            }
        }

        const auto eval_top_z = [&](const Eigen::Vector2d& xy) -> double {
            return -(top_plane.normal.x() * xy.x() + top_plane.normal.y() * xy.y() + top_plane.d) /
                   std::max(1e-6, top_plane.normal.z());
        };

        int32_t left_drop_st = 0, left_high_st = 0;
        int32_t right_drop_st = 0, right_high_st = 0;
        // Immediate adjacent ray-pierce offsets (strictly <= 0.13 m from fitted edge, patch_radius=0 so NaN is never jumped!)
        const double near_probe_offs[3] = {0.045, 0.085, 0.125};
        const double outer_high_offs[2] = {
            std::min(cfg_.dropoff_strip_outer_m, 0.19),
            std::min(cfg_.dropoff_strip_outer_m, 0.25),
        };

        for (int32_t k = 0; k < n_stations; ++k) {
            const double sk = s_check_start + static_cast<double>(k) * station_step;

            // Left side immediate ray-pierce probe through virtual bridge-top extension plane
            int32_t l_near_drop = 0;
            int32_t l_inner_drop = 0;
            bool l_ray_high = false;
            for (int pi = 0; pi < 3; ++pi) {
                const double off = near_probe_offs[pi];
                const Eigen::Vector2d xy_ext = mean_xy + sk * u_axis + (t_left_edge + off) * v_axis;
                const Eigen::Vector3d p_ext(xy_ext.x(), xy_ext.y(), eval_top_z(xy_ext));
                const RayPierceEvidence ev = grid_scratch_.query_ray_pierce_dropoff(
                    p_ext, h_top, cfg_.dropoff_min_height_diff_m, 0.028, 0);
                if (ev == RayPierceEvidence::kHighContinuation) {
                    l_ray_high = true;
                } else if (ev == RayPierceEvidence::kDropOffConfirmed) {
                    ++l_near_drop;
                    if (pi < 2) {
                        ++l_inner_drop;
                    }
                }
            }
            for (double off : outer_high_offs) {
                const Eigen::Vector2d xy_ext = mean_xy + sk * u_axis + (t_left_edge + off) * v_axis;
                const Eigen::Vector3d p_ext(xy_ext.x(), xy_ext.y(), eval_top_z(xy_ext));
                const RayPierceEvidence ev = grid_scratch_.query_ray_pierce_dropoff(
                    p_ext, h_top, cfg_.dropoff_min_height_diff_m, 0.028, 0);
                if (ev == RayPierceEvidence::kHighContinuation) {
                    l_ray_high = true;
                }
            }
            if (left_high_cnt[static_cast<std::size_t>(k)] >= 4 || l_ray_high) {
                ++left_high_st;
            } else if (left_high_cnt[static_cast<std::size_t>(k)] == 0 &&
                       (l_near_drop >= 2 ||
                        (l_inner_drop >= 1 && (l_near_drop >= 1 || left_near_low_cnt[static_cast<std::size_t>(k)] >= 2)))) {
                ++left_drop_st;
            }

            // Right side immediate ray-pierce probe through virtual bridge-top extension plane
            int32_t r_near_drop = 0;
            int32_t r_inner_drop = 0;
            bool r_ray_high = false;
            for (int pi = 0; pi < 3; ++pi) {
                const double off = near_probe_offs[pi];
                const Eigen::Vector2d xy_ext = mean_xy + sk * u_axis + (t_right_edge - off) * v_axis;
                const Eigen::Vector3d p_ext(xy_ext.x(), xy_ext.y(), eval_top_z(xy_ext));
                const RayPierceEvidence ev = grid_scratch_.query_ray_pierce_dropoff(
                    p_ext, h_top, cfg_.dropoff_min_height_diff_m, 0.028, 0);
                if (ev == RayPierceEvidence::kHighContinuation) {
                    r_ray_high = true;
                } else if (ev == RayPierceEvidence::kDropOffConfirmed) {
                    ++r_near_drop;
                    if (pi < 2) {
                        ++r_inner_drop;
                    }
                }
            }
            for (double off : outer_high_offs) {
                const Eigen::Vector2d xy_ext = mean_xy + sk * u_axis + (t_right_edge - off) * v_axis;
                const Eigen::Vector3d p_ext(xy_ext.x(), xy_ext.y(), eval_top_z(xy_ext));
                const RayPierceEvidence ev = grid_scratch_.query_ray_pierce_dropoff(
                    p_ext, h_top, cfg_.dropoff_min_height_diff_m, 0.028, 0);
                if (ev == RayPierceEvidence::kHighContinuation) {
                    r_ray_high = true;
                }
            }
            if (right_high_cnt[static_cast<std::size_t>(k)] >= 4 || r_ray_high) {
                ++right_high_st;
            } else if (right_high_cnt[static_cast<std::size_t>(k)] == 0 &&
                       (r_near_drop >= 2 ||
                        (r_inner_drop >= 1 && (r_near_drop >= 1 || right_near_low_cnt[static_cast<std::size_t>(k)] >= 2)))) {
                ++right_drop_st;
            }
        }

        const double inv_st = 1.0 / static_cast<double>(n_stations);
        cand.left_dropoff_ratio = static_cast<double>(left_drop_st) * inv_st;
        cand.right_dropoff_ratio = static_cast<double>(right_drop_st) * inv_st;
        cand.left_high_cont_ratio = static_cast<double>(left_high_st) * inv_st;
        cand.right_high_cont_ratio = static_cast<double>(right_high_st) * inv_st;

        if (cand.left_high_cont_ratio > cfg_.max_side_high_cont_ratio ||
            cand.right_high_cont_ratio > cfg_.max_side_high_cont_ratio) {
            cand.bridge_vs_platform_status = EvidenceStatus::kReject;
            cand.verdict = EvidenceStatus::kReject;
            cand.reject_reason = BridgeRejectReason::kBridgeVsPlatformFailed;
            if (!found_pass && best_score < -15.0) {
                best_res = cand;
                best_score = -15.0;
            }
            continue;
        }

        const bool left_ok =
            (cand.left_dropoff_ratio >= cfg_.min_side_dropoff_ratio) &&
            (left_drop_st >= cfg_.min_side_dropoff_slices);
        const bool right_ok =
            (cand.right_dropoff_ratio >= cfg_.min_side_dropoff_ratio) &&
            (right_drop_st >= cfg_.min_side_dropoff_slices);

        if (!left_ok || !right_ok) {
            cand.bridge_vs_platform_status = EvidenceStatus::kUnknown;
            cand.verdict = EvidenceStatus::kUnknown;
            cand.reject_reason = BridgeRejectReason::kBridgeVsPlatformUnknown;
            if (!found_pass && best_score < -10.0) {
                best_res = cand;
                best_score = -10.0;
            }
            continue;
        }
        cand.bridge_vs_platform_status = EvidenceStatus::kPass;

        // Step 5e: Strict exit / length visibility check (NEVER fabricate length from NaN/FOV/range truncation!)
        const double obs_len = s_max_all - s_entry;
        if (obs_len > cfg_.length_max_m) {
            // Observed lower bound exceeds upper limit -> falsify!
            cand.verdict = EvidenceStatus::kReject;
            cand.reject_reason = BridgeRejectReason::kLengthOutOfRange;
            continue;
        }

        const Eigen::Vector2d far_center_xy = mean_xy + s_max_all * u_axis + t_center_final * v_axis;
        const Eigen::Vector3d far_center_bg(far_center_xy.x(), far_center_xy.y(), eval_top_z(far_center_xy));
        const Eigen::Vector2d beyond_xy = mean_xy + (s_max_all + 0.14) * u_axis + t_center_final * v_axis;
        const Eigen::Vector3d beyond_bg(beyond_xy.x(), beyond_xy.y(), eval_top_z(beyond_xy));

        double u_far = 0.0, v_far = 0.0, z_far_opt = 0.0;
        double u_bey = 0.0, v_bey = 0.0, z_bey_opt = 0.0;
        const bool far_proj_ok = grid_scratch_.project_bg_to_pixel(far_center_bg, u_far, v_far, z_far_opt);
        const bool bey_proj_ok = grid_scratch_.project_bg_to_pixel(beyond_bg, u_bey, v_bey, z_bey_opt);

        const double margin_px = static_cast<double>(cfg_.exit_fov_margin_px);
        const bool not_range_truncated =
            (far_center_bg.x() < cfg_.roi_x_max_m - cfg_.exit_range_margin_m) &&
            far_proj_ok && (z_far_opt < static_cast<double>(cfg_.support.max_depth_m) - cfg_.exit_range_margin_m);
        const bool not_fov_truncated =
            far_proj_ok && bey_proj_ok &&
            u_far >= margin_px && u_far <= static_cast<double>(grid_scratch_.width - 1) - margin_px &&
            v_far >= margin_px && v_far <= static_cast<double>(grid_scratch_.height - 1) - margin_px &&
            u_bey >= margin_px && u_bey <= static_cast<double>(grid_scratch_.width - 1) - margin_px &&
            v_bey >= margin_px && v_bey <= static_cast<double>(grid_scratch_.height - 1) - margin_px;

        bool exit_dropoff_confirmed = false;
        if (not_range_truncated && not_fov_truncated) {
            // 1. Pixel-space immediate adjacency check right beyond far edge (catches 1-2 row NaN cuts!)
            const double t_fracs[5] = {-0.55, -0.275, 0.0, 0.275, 0.55};
            int32_t exit_adj_drop_cols = 0;
            int32_t exit_adj_nan_cols = 0;
            int32_t exit_adj_high_cols = 0;
            const int32_t gw = grid_scratch_.width;
            const int32_t gh = grid_scratch_.height;

            for (double tf : t_fracs) {
                const Eigen::Vector2d fxy = mean_xy + s_max_all * u_axis + (t_center_final + tf * half_w) * v_axis;
                const Eigen::Vector3d fbg(fxy.x(), fxy.y(), eval_top_z(fxy));
                double uf = 0.0, vf = 0.0, zf = 0.0;
                if (!grid_scratch_.project_bg_to_pixel(fbg, uf, vf, zf)) {
                    ++exit_adj_nan_cols;
                    continue;
                }
                const int32_t uc = static_cast<int32_t>(std::llround(uf));
                const int32_t vc = static_cast<int32_t>(std::llround(vf));
                if (uc < 0 || uc >= gw || vc < 2 || vc >= gh) {
                    ++exit_adj_nan_cols;
                    continue;
                }

                // Locate the topmost valid bridge-top pixel near vc in column uc
                int32_t v_top = -1;
                const int32_t seed_offsets[6] = {0, 1, -1, 2, -2, 3};
                for (int32_t dv : seed_offsets) {
                    const int32_t vv = vc + dv;
                    if (vv < 1 || vv >= gh) {
                        continue;
                    }
                    const std::size_t idx = static_cast<std::size_t>(vv) * static_cast<std::size_t>(gw) + static_cast<std::size_t>(uc);
                    if (grid_scratch_.valid[idx] != 0U &&
                        static_cast<double>(grid_scratch_.h_rel[idx]) >= top_h_thresh) {
                        v_top = vv;
                        break;
                    }
                }
                if (v_top < 1) {
                    ++exit_adj_nan_cols;
                    continue;
                }
                while (v_top > 1) {
                    const std::size_t idx_up =
                        static_cast<std::size_t>(v_top - 1) * static_cast<std::size_t>(gw) + static_cast<std::size_t>(uc);
                    if (grid_scratch_.valid[idx_up] != 0U &&
                        static_cast<double>(grid_scratch_.h_rel[idx_up]) >= top_h_thresh) {
                        --v_top;
                    } else {
                        break;
                    }
                }

                const std::size_t idx_top =
                    static_cast<std::size_t>(v_top) * static_cast<std::size_t>(gw) + static_cast<std::size_t>(uc);
                const double d_top = static_cast<double>(grid_scratch_.depth_m[idx_top]);

                // Immediately adjacent pixel above topmost bridge pixel MUST be valid low ground, NEVER NaN!
                const int32_t v_adj = v_top - 1;
                if (v_adj < 0) {
                    ++exit_adj_nan_cols;
                    continue;
                }
                const std::size_t idx_adj =
                    static_cast<std::size_t>(v_adj) * static_cast<std::size_t>(gw) + static_cast<std::size_t>(uc);
                if (grid_scratch_.valid[idx_adj] == 0U) {
                    ++exit_adj_nan_cols;
                    continue;
                }
                const double h_adj = static_cast<double>(grid_scratch_.h_rel[idx_adj]);
                const double d_adj = static_cast<double>(grid_scratch_.depth_m[idx_adj]);
                if (h_adj <= h_top - cfg_.dropoff_min_height_diff_m && d_adj > d_top + 0.025) {
                    ++exit_adj_drop_cols;
                } else if (h_adj >= h_top - high_h_margin) {
                    ++exit_adj_high_cols;
                } else if (v_adj >= 1) {
                    // Single-pixel mixed transition: require next pixel to be valid low ground (never NaN)
                    const std::size_t idx_adj2 =
                        static_cast<std::size_t>(v_adj - 1) * static_cast<std::size_t>(gw) + static_cast<std::size_t>(uc);
                    if (grid_scratch_.valid[idx_adj2] == 0U) {
                        ++exit_adj_nan_cols;
                    } else if (static_cast<double>(grid_scratch_.h_rel[idx_adj2]) <= h_top - cfg_.dropoff_min_height_diff_m &&
                               static_cast<double>(grid_scratch_.depth_m[idx_adj2]) > d_top + 0.025) {
                        ++exit_adj_drop_cols;
                    } else if (static_cast<double>(grid_scratch_.h_rel[idx_adj2]) >= h_top - high_h_margin) {
                        ++exit_adj_high_cols;
                    }
                }
            }

            // 2. Tight immediate world-space ray-pierce probes (patch_radius=0 so NaN bands cannot be jumped)
            int32_t near_exit_ray_drop = 0;
            int32_t near_exit_ray_nan = 0;
            const double exit_ds[3] = {0.04, 0.08, 0.12};
            const double exit_tf[3] = {-0.40, 0.0, 0.40};
            for (double ds : exit_ds) {
                for (double tf : exit_tf) {
                    const Eigen::Vector2d pxy =
                        mean_xy + (s_max_all + ds) * u_axis + (t_center_final + tf * half_w) * v_axis;
                    const Eigen::Vector3d pbg(pxy.x(), pxy.y(), eval_top_z(pxy));
                    const RayPierceEvidence ev = grid_scratch_.query_ray_pierce_dropoff(
                        pbg, h_top, cfg_.dropoff_min_height_diff_m, high_h_margin, 0);
                    if (ev == RayPierceEvidence::kDropOffConfirmed) {
                        ++near_exit_ray_drop;
                    } else if (ev == RayPierceEvidence::kHighContinuation) {
                        ++exit_adj_high_cols;
                    } else if (ev == RayPierceEvidence::kNoData) {
                        ++near_exit_ray_nan;
                    }
                }
            }

            // 3. Immediate post-exit ground point confirmation (tight corridor)
            int32_t exit_low = 0;
            int32_t exit_high = 0;
            const double exit_win_max = std::min(cfg_.exit_check_dist_m, 0.25);
            for (const auto& ep : env_pts) {
                const double dx = static_cast<double>(ep.x) - mean_xy.x();
                const double dy = static_cast<double>(ep.y) - mean_xy.y();
                const double s = dx * u_axis.x() + dy * u_axis.y();
                const double t = dx * v_axis.x() + dy * v_axis.y();
                if (s >= s_max_all + 0.02 && s <= s_max_all + exit_win_max &&
                    std::abs(t - t_center_final) <= half_w * 0.75) {
                    if (static_cast<double>(ep.h) <= h_top - cfg_.dropoff_min_height_diff_m) {
                        ++exit_low;
                    } else if (static_cast<double>(ep.h) >= h_top - high_h_margin) {
                        ++exit_high;
                    }
                }
            }

            if (exit_adj_nan_cols == 0 &&
                exit_adj_high_cols == 0 &&
                exit_high == 0 &&
                exit_adj_drop_cols >= 3 &&
                near_exit_ray_nan <= 2 &&
                (near_exit_ray_drop >= 3 || exit_low >= cfg_.min_exit_ground_points)) {
                exit_dropoff_confirmed = true;
            }
        }

        if (exit_dropoff_confirmed) {
            if (obs_len < cfg_.length_min_m) {
                // Full object clearly observed including exit, and too short to be a narrow bridge!
                cand.verdict = EvidenceStatus::kReject;
                cand.reject_reason = BridgeRejectReason::kLengthOutOfRange;
                continue;
            }
            cand.length_known = true;
            cand.length_m = obs_len;
        } else {
            // Exit not observed (truncated by range/FOV/occlusion): keep unknown/NaN, never fabricate!
            cand.length_known = false;
            cand.length_m = std::numeric_limits<double>::quiet_NaN();
        }

        // Assemble final passing bridge detection in B_g
        const Eigen::Vector2d entry_center_xy = mean_xy + s_entry * u_axis + t_center_final * v_axis;
        const double entry_z_bg = eval_top_z(entry_center_xy);

        cand.verdict = EvidenceStatus::kPass;
        cand.reject_reason = BridgeRejectReason::kNone;
        cand.entrance_bg = {entry_center_xy.x(), entry_center_xy.y(), entry_z_bg};
        cand.axis_yaw_bg = std::atan2(u_axis.y(), u_axis.x());

        // Edge endpoints in B_g for RViz / 2D overlay
        const Eigen::Vector2d l_start = mean_xy + s_entry * u_axis + t_left_edge * v_axis;
        const Eigen::Vector2d l_end = mean_xy + s_max_all * u_axis + t_left_edge * v_axis;
        const Eigen::Vector2d r_start = mean_xy + s_entry * u_axis + t_right_edge * v_axis;
        const Eigen::Vector2d r_end = mean_xy + s_max_all * u_axis + t_right_edge * v_axis;
        cand.left_edge_start_bg = {l_start.x(), l_start.y()};
        cand.left_edge_end_bg = {l_end.x(), l_end.y()};
        cand.right_edge_start_bg = {r_start.x(), r_start.y()};
        cand.right_edge_end_bg = {r_end.x(), r_end.y()};
        cand.entrance_left_bg = {l_start.x(), l_start.y()};
        cand.entrance_right_bg = {r_start.x(), r_start.y()};

        // Composite quality confidence in [0, 1]
        const double q_plane = std::clamp(1.0 - cand.plane_rms_m / cfg_.max_plane_rms_m, 0.0, 1.0);
        const double q_par = std::clamp(1.0 - cand.edge_parallel_err_deg / cfg_.max_edge_parallel_err_deg, 0.0, 1.0);
        const double q_drop = 0.5 * (cand.left_dropoff_ratio + cand.right_dropoff_ratio);
        const double q_cov = std::clamp(cand.covisible_length_m / 1.5, 0.0, 1.0);
        cand.confidence = std::clamp(0.25 * q_plane + 0.25 * q_par + 0.30 * q_drop + 0.20 * q_cov, 0.0, 1.0);

        const double score = cand.confidence + 0.2 * std::min(1.0, cand.covisible_length_m);
        if (!found_pass || score > best_score) {
            found_pass = true;
            best_score = score;
            best_res = cand;
        }
    }

    out = best_res;
    return Status::kOk;
}

}  // namespace quad_nav_core
