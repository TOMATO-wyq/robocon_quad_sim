#include "quad_nav_core/pole_slalom_detector.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>

#include <Eigen/Dense>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

double wrap_angle(double a) noexcept {
    while (a > kPi) {
        a -= 2.0 * kPi;
    }
    while (a <= -kPi) {
        a += 2.0 * kPi;
    }
    return a;
}

struct PolePoint {
    double x;
    double y;
    double h;
    int32_t u;
    int32_t v;
};

// Fit a 2D circle (cx, cy, r) via Kasa algebraic fit + Huber IRLS Gauss-Newton refinement.
bool fit_circle_2d_robust(
    const std::vector<Eigen::Vector2d>& pts,
    double& cx_out,
    double& cy_out,
    double& r_out,
    double& rms_out) noexcept {
    const std::size_t n = pts.size();
    if (n < 5) {
        return false;
    }
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    for (const auto& p : pts) {
        mean += p;
    }
    mean /= static_cast<double>(n);

    // Kasa algebraic fit in centered coordinates: 2*u*a + 2*v*b + c = u^2 + v^2
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    Eigen::Vector3d b = Eigen::Vector3d::Zero();
    for (const auto& p : pts) {
        const double u = p.x() - mean.x();
        const double v = p.y() - mean.y();
        const double rhs = u * u + v * v;
        Eigen::Vector3d row(2.0 * u, 2.0 * v, 1.0);
        A += row * row.transpose();
        b += row * rhs;
    }
    // Small Tikhonov regularization for numerical safety on short arcs
    A(0, 0) += 1e-8;
    A(1, 1) += 1e-8;
    A(2, 2) += 1e-10;
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(A);
    if (ldlt.info() != Eigen::Success) {
        return false;
    }
    const Eigen::Vector3d sol = ldlt.solve(b);
    if (!sol.allFinite()) {
        return false;
    }
    double cx = mean.x() + sol(0);
    double cy = mean.y() + sol(1);
    const double r2 = sol(0) * sol(0) + sol(1) * sol(1) + sol(2);
    if (!std::isfinite(r2) || r2 <= 1e-8) {
        return false;
    }
    double r = std::sqrt(r2);

    // 4 iterations of Huber-weighted Gauss-Newton geometric circle fit
    constexpr double kHuber = 0.008;
    for (int iter = 0; iter < 4; ++iter) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        for (const auto& p : pts) {
            const double dx = p.x() - cx;
            const double dy = p.y() - cy;
            const double dist = std::hypot(dx, dy);
            if (dist < 1e-6) {
                continue;
            }
            const double res = dist - r;
            const double abs_res = std::abs(res);
            const double w = (abs_res <= kHuber) ? 1.0 : (kHuber / abs_res);
            Eigen::Vector3d J(-dx / dist, -dy / dist, -1.0);
            H += w * (J * J.transpose());
            g += w * J * res;
        }
        H(0, 0) += 1e-6;
        H(1, 1) += 1e-6;
        H(2, 2) += 1e-6;
        const Eigen::Vector3d step = H.ldlt().solve(-g);
        if (!step.allFinite()) {
            break;
        }
        // Clamp per-iteration step
        const double max_step = 0.03;
        const double sn = step.norm();
        const Eigen::Vector3d clamped = (sn > max_step) ? (step * (max_step / sn)) : step;
        cx += clamped(0);
        cy += clamped(1);
        r = std::max(0.005, r + clamped(2));
        if (sn < 1e-5) {
            break;
        }
    }

    double sq_sum = 0.0;
    for (const auto& p : pts) {
        const double err = std::hypot(p.x() - cx, p.y() - cy) - r;
        sq_sum += err * err;
    }
    cx_out = cx;
    cy_out = cy;
    r_out = r;
    rms_out = std::sqrt(sq_sum / static_cast<double>(n));
    return std::isfinite(cx_out) && std::isfinite(cy_out) && std::isfinite(r_out) && std::isfinite(rms_out);
}

// Fixed-radius 2-DoF Huber circle-center fit with leading-edge initialization and
// behind-center downweighting (resists background-mixed flying pixels dragged behind the pole).
bool fit_circle_center_fixed_radius_huber(
    const std::vector<Eigen::Vector2d>& pts,
    double fixed_r,
    const Eigen::Vector2d& view_dir,
    double s_front,
    double lat_center,
    double& cx_out,
    double& cy_out,
    double& rms_out) noexcept {
    if (pts.size() < 4 || !(fixed_r > 0.005)) {
        return false;
    }
    const Eigen::Vector2d perp_dir(-view_dir.y(), view_dir.x());
    // Initialize center at leading-edge front apex + fixed_r along view_dir (unbiased even under trailing outliers)
    Eigen::Vector2d init_c = (s_front + fixed_r) * view_dir + lat_center * perp_dir;
    double cx = init_c.x();
    double cy = init_c.y();

    constexpr double kHuber = 0.008;
    for (int iter = 0; iter < 8; ++iter) {
        Eigen::Matrix2d H = Eigen::Matrix2d::Zero();
        Eigen::Vector2d g = Eigen::Vector2d::Zero();
        for (const auto& p : pts) {
            const double dx = p.x() - cx;
            const double dy = p.y() - cy;
            const double dist = std::hypot(dx, dy);
            if (dist < 1e-6) continue;
            const double res = dist - fixed_r;
            double w = (std::abs(res) <= kHuber) ? 1.0 : (kHuber / std::abs(res));
            // Real visible cylinder wall pixels always lie in front of the cylinder center;
            // strongly downweight trailing pixels behind the center along view_dir.
            const double behind = dx * view_dir.x() + dy * view_dir.y();
            if (behind > 0.005) {
                w *= 0.15;
            }
            Eigen::Vector2d J(-dx / dist, -dy / dist);
            H += w * (J * J.transpose());
            g += w * J * res;
        }
        H(0, 0) += 1e-5;
        H(1, 1) += 1e-5;
        const Eigen::Vector2d step = H.ldlt().solve(-g);
        if (!step.allFinite()) break;
        const double sn = step.norm();
        const Eigen::Vector2d cl = (sn > 0.03) ? (step * (0.03 / sn)) : step;
        cx += cl.x();
        cy += cl.y();
        if (sn < 1e-5) break;
    }
    double sq_sum = 0.0;
    double w_sum = 0.0;
    for (const auto& p : pts) {
        const double dx = p.x() - cx;
        const double dy = p.y() - cy;
        const double err = std::hypot(dx, dy) - fixed_r;
        const double behind = dx * view_dir.x() + dy * view_dir.y();
        const double wt = (behind > 0.005) ? 0.25 : 1.0;
        sq_sum += wt * err * err;
        w_sum += wt;
    }
    cx_out = cx;
    cy_out = cy;
    rms_out = std::sqrt(sq_sum / std::max(1e-6, w_sum));
    return std::isfinite(cx_out) && std::isfinite(cy_out) && std::isfinite(rms_out);
}

// Compute largest covered angular arc span (in degrees) of points around (cx, cy).
// Equals 360 - max_angular_gap_deg.
double compute_arc_span_deg(
    const std::vector<Eigen::Vector2d>& pts,
    double cx,
    double cy) noexcept {
    if (pts.size() < 3) {
        return 0.0;
    }
    std::vector<double> angs;
    angs.reserve(pts.size());
    for (const auto& p : pts) {
        angs.push_back(std::atan2(p.y() - cy, p.x() - cx));
    }
    std::sort(angs.begin(), angs.end());
    double max_gap = 0.0;
    for (std::size_t i = 1; i < angs.size(); ++i) {
        max_gap = std::max(max_gap, angs[i] - angs[i - 1]);
    }
    const double wrap_gap = (angs.front() + 2.0 * kPi) - angs.back();
    max_gap = std::max(max_gap, wrap_gap);
    const double span_rad = std::max(0.0, 2.0 * kPi - max_gap);
    return span_rad * kRadToDeg;
}

}  // namespace

Status validate_pole_slalom_detector_config(const PoleSlalomDetectorConfig& cfg) noexcept {
    const Status sup_st = validate_support_surface_config(cfg.support);
    if (sup_st != Status::kOk) {
        return sup_st;
    }
    if (!std::isfinite(cfg.roi_x_min_m) || !std::isfinite(cfg.roi_x_max_m) ||
        !std::isfinite(cfg.roi_y_abs_max_m) || !std::isfinite(cfg.nominal_radius_m) ||
        !std::isfinite(cfg.radius_min_m) || !std::isfinite(cfg.radius_max_m) ||
        !std::isfinite(cfg.height_min_m) || !std::isfinite(cfg.height_max_m) ||
        !std::isfinite(cfg.slice_h_min_m) || !std::isfinite(cfg.max_cluster_span_m) ||
        !std::isfinite(cfg.max_circle_rms_m) || !std::isfinite(cfg.min_arc_span_deg) ||
        !std::isfinite(cfg.nominal_pitch_m) || !std::isfinite(cfg.pitch_min_m) ||
        !std::isfinite(cfg.pitch_max_m) || !std::isfinite(cfg.required_circle_offset_m) ||
        !std::isfinite(cfg.required_circle_radius_m)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.roi_x_min_m >= 0.0 && cfg.roi_x_min_m < cfg.roi_x_max_m && cfg.roi_y_abs_max_m > 0.2)) {
        return Status::kInvalidArgument;
    }
    if (!(cfg.radius_min_m > 0.0 && cfg.radius_min_m <= cfg.nominal_radius_m &&
          cfg.nominal_radius_m <= cfg.radius_max_m)) {
        return Status::kInvalidArgument;
    }
    if (!(cfg.height_min_m > 0.0 && cfg.height_min_m < cfg.height_max_m &&
          cfg.slice_h_min_m > 0.0 && cfg.slice_h_min_m < cfg.height_min_m)) {
        return Status::kInvalidArgument;
    }
    if (!(cfg.pitch_min_m > 0.2 && cfg.pitch_min_m < cfg.pitch_max_m &&
          cfg.min_pole_points >= 5 && cfg.min_poles_for_pass >= 1 &&
          cfg.long_arm_pole_count >= 2 && cfg.short_arm_pole_count >= 2)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

PoleSlalomDetector::PoleSlalomDetector(const PoleSlalomDetectorConfig& cfg) {
    configure(cfg);
}

Status PoleSlalomDetector::configure(const PoleSlalomDetectorConfig& cfg) noexcept {
    const Status st = validate_pole_slalom_detector_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    reset();
    return Status::kOk;
}

void PoleSlalomDetector::reset() noexcept {
    has_last_depth_time_ = false;
    last_depth_time_s_ = 0.0;
}

Status PoleSlalomDetector::detect(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    PoleSlalomDetectionResult& out,
    double foot_support_z_bg_override) {
    out = PoleSlalomDetectionResult{};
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
    return detect_from_grid(frame.sim_time_s, grid_scratch_, seg, out);
}

Status PoleSlalomDetector::detect_from_grid(
    double sim_time_s,
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    PoleSlalomDetectionResult& out) {
    out = PoleSlalomDetectionResult{};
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

    has_last_depth_time_ = true;
    last_depth_time_s_ = sim_time_s;
    out.R_bg_b = grid.R_bg_b;
    out.has_ground_plane = seg.has_ground_plane;
    out.ground_z_bg = seg.reference_z_bg;

    if (!seg.has_ground_plane || seg.valid_pixel_count < 200) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    // Build 2D occupancy grid (2 cm cells) over ROI for elevated candidate points
    constexpr double kCellM = 0.02;
    const double x_min = cfg_.roi_x_min_m;
    const double x_max = cfg_.roi_x_max_m;
    const double y_min = -cfg_.roi_y_abs_max_m;
    const double y_max = cfg_.roi_y_abs_max_m;
    const int32_t nx = static_cast<int32_t>(std::ceil((x_max - x_min) / kCellM));
    const int32_t ny = static_cast<int32_t>(std::ceil((y_max - y_min) / kCellM));
    if (nx <= 0 || ny <= 0 || nx > 500 || ny > 500) {
        return Status::kInvalidArgument;
    }

    std::vector<std::vector<int32_t>> cell_pts(static_cast<std::size_t>(nx * ny));
    // Track tall uncapped overhead column points (h > height_max + 0.06 m) per 2 cm cell
    // so human legs / referee bodies / tall pillars extending vertically are strictly rejected
    // as slalom poles (Anti-crowd Gate 1: height & top-cap verification).
    std::vector<uint16_t> overhead_cell_cnt(static_cast<std::size_t>(nx * ny), 0U);
    std::vector<PolePoint> elev_pts;
    elev_pts.reserve(4096);

    const int32_t gw = grid.width;
    const int32_t gh = grid.height;
    const auto* g_valid = grid.valid.data();
    const auto* g_depth = grid.depth_m.data();
    const double h_hi_cap = cfg_.height_max_m + 0.08;
    const double h_overhead_min = cfg_.height_max_m + 0.06;

    // Edge-jump flying-pixel detector (never fills NaN or smooths across edges; purely skips
    // foreground-background mixed transition pixels and isolated mid-air spikes).
    auto is_edge_flying_pixel = [&](int32_t u, int32_t v, std::size_t idx) noexcept -> bool {
        const float dc = g_depth[idx];
        const float edge_tol = std::max(0.016f, 0.008f * dc);
        const float jump_th = std::max(0.055f, 0.025f * dc);
        const float far_jump = std::max(0.070f, 0.030f * dc);
        const float pull_tol = 0.030f + 0.010f * dc;

        // 1) Monotonic mid-air bridge pixel strictly between near foreground and far background
        if (u > 0 && u + 1 < gw) {
            const std::size_t il = idx - 1;
            const std::size_t ir = idx + 1;
            if (g_valid[il] != 0U && g_valid[ir] != 0U) {
                const float dl = g_depth[il];
                const float dr = g_depth[ir];
                if (std::abs(dl - dr) > jump_th &&
                    ((dl < dc - edge_tol && dc < dr - edge_tol) ||
                     (dr < dc - edge_tol && dc < dl - edge_tol))) {
                    return true;
                }
            }
        }
        if (v > 0 && v + 1 < gh) {
            const std::size_t iu = idx - static_cast<std::size_t>(gw);
            const std::size_t id = idx + static_cast<std::size_t>(gw);
            if (g_valid[iu] != 0U && g_valid[id] != 0U) {
                const float du = g_depth[iu];
                const float dd = g_depth[id];
                if (std::abs(du - dd) > jump_th &&
                    ((du < dc - edge_tol && dc < dd - edge_tol) ||
                     (dd < dc - edge_tol && dc < du - edge_tol))) {
                    return true;
                }
            }
        }

        // 2) Silhouette pixel adjacent to background/occlusion pulled behind its foreground neighbor
        const bool far_l = (u == 0) || (g_valid[idx - 1] == 0U) || (g_depth[idx - 1] - dc > far_jump);
        const bool far_r = (u + 1 >= gw) || (g_valid[idx + 1] == 0U) || (g_depth[idx + 1] - dc > far_jump);
        if (far_r && u > 0 && g_valid[idx - 1] != 0U && (dc - g_depth[idx - 1] > pull_tol)) {
            return true;
        }
        if (far_l && u + 1 < gw && g_valid[idx + 1] != 0U && (dc - g_depth[idx + 1] > pull_tol)) {
            return true;
        }
        const bool far_u = (v == 0) || (g_valid[idx - static_cast<std::size_t>(gw)] == 0U) ||
                           (g_depth[idx - static_cast<std::size_t>(gw)] - dc > far_jump);
        if (far_u && v + 1 < gh && g_valid[idx + static_cast<std::size_t>(gw)] != 0U &&
            (dc - g_depth[idx + static_cast<std::size_t>(gw)] > pull_tol)) {
            return true;
        }

        // 3) Isolated mid-air flying pixel (< 2 continuous valid 8-neighbors)
        const float cont_tol = std::max(0.035f, 0.022f * dc);
        int32_t cont8 = 0;
        for (int32_t dv = -1; dv <= 1; ++dv) {
            const int32_t nv = v + dv;
            if (nv < 0 || nv >= gh) continue;
            const std::size_t row = static_cast<std::size_t>(nv) * static_cast<std::size_t>(gw);
            for (int32_t du = -1; du <= 1; ++du) {
                if (du == 0 && dv == 0) continue;
                const int32_t nu = u + du;
                if (nu < 0 || nu >= gw) continue;
                const std::size_t nidx = row + static_cast<std::size_t>(nu);
                if (g_valid[nidx] != 0U && std::abs(g_depth[nidx] - dc) <= cont_tol) {
                    if (++cont8 >= 2) return false;
                }
            }
        }
        return cont8 < 2;
    };

    for (int32_t v = 0; v < gh; ++v) {
        const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(gw);
        for (int32_t u = 0; u < gw; ++u) {
            const std::size_t i = row_off + static_cast<std::size_t>(u);
            if (g_valid[i] == 0U) {
                continue;
            }
            const double x = static_cast<double>(grid.px[i]);
            const double y = static_cast<double>(grid.py[i]);
            const double h = static_cast<double>(grid.h_rel[i]);
            if (x < x_min || x > x_max || y < y_min || y > y_max) {
                continue;
            }
            const int32_t ix = static_cast<int32_t>((x - x_min) / kCellM);
            const int32_t iy = static_cast<int32_t>((y - y_min) / kCellM);
            if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) {
                continue;
            }
            if (h > h_overhead_min && h <= 1.80) {
                auto& oc = overhead_cell_cnt[static_cast<std::size_t>(iy * nx + ix)];
                if (oc < 65000U) {
                    ++oc;
                }
            }
            if (h < cfg_.slice_h_min_m || h > h_hi_cap) {
                continue;
            }
            if (is_edge_flying_pixel(u, v, i)) {
                continue;
            }
            const int32_t p_idx = static_cast<int32_t>(elev_pts.size());
            elev_pts.push_back(PolePoint{x, y, h, u, v});
            cell_pts[static_cast<std::size_t>(iy * nx + ix)].push_back(p_idx);
        }
    }

    if (static_cast<int32_t>(elev_pts.size()) < cfg_.min_pole_points_far) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    // Connected components (8-neighbor BFS with radius 1 cell = 2 cm)
    std::vector<uint8_t> visited(static_cast<std::size_t>(nx * ny), 0U);
    std::vector<DetectedPole> candidates;
    candidates.reserve(16);

    for (int32_t iy = 0; iy < ny; ++iy) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            const std::size_t cidx = static_cast<std::size_t>(iy * nx + ix);
            if (visited[cidx] != 0U || cell_pts[cidx].empty()) {
                continue;
            }
            std::queue<std::pair<int32_t, int32_t>> q;
            q.push({ix, iy});
            visited[cidx] = 1U;
            std::vector<int32_t> comp_pts;

            while (!q.empty()) {
                const auto [cx_i, cy_i] = q.front();
                q.pop();
                const auto& bucket = cell_pts[static_cast<std::size_t>(cy_i * nx + cx_i)];
                comp_pts.insert(comp_pts.end(), bucket.begin(), bucket.end());
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t ny_i = cy_i + dy;
                    if (ny_i < 0 || ny_i >= ny) continue;
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t nx_i = cx_i + dx;
                        if (nx_i < 0 || nx_i >= nx) continue;
                        const std::size_t nidx = static_cast<std::size_t>(ny_i * nx + nx_i);
                        if (visited[nidx] == 0U && !cell_pts[nidx].empty()) {
                            visited[nidx] = 1U;
                            q.push({nx_i, ny_i});
                        }
                    }
                }
            }

            if (static_cast<int32_t>(comp_pts.size()) < cfg_.min_pole_points_far) {
                continue;
            }

            // Compute height quantiles and robust XY bounding span
            double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9;
            std::vector<double> hs, xs_all, ys_all;
            hs.reserve(comp_pts.size());
            xs_all.reserve(comp_pts.size());
            ys_all.reserve(comp_pts.size());
            for (int32_t pid : comp_pts) {
                const auto& p = elev_pts[static_cast<std::size_t>(pid)];
                min_x = std::min(min_x, p.x);
                max_x = std::max(max_x, p.x);
                min_y = std::min(min_y, p.y);
                max_y = std::max(max_y, p.y);
                hs.push_back(p.h);
                xs_all.push_back(p.x);
                ys_all.push_back(p.y);
            }
            std::sort(xs_all.begin(), xs_all.end());
            std::sort(ys_all.begin(), ys_all.end());
            const double raw_span_x = max_x - min_x;
            const double raw_span_y = max_y - min_y;
            double span_x = raw_span_x;
            double span_y = raw_span_y;
            if (comp_pts.size() >= 16) {
                const std::size_t q02 = static_cast<std::size_t>(0.02 * static_cast<double>(comp_pts.size() - 1));
                const std::size_t q98 = static_cast<std::size_t>(0.98 * static_cast<double>(comp_pts.size() - 1));
                span_x = xs_all[q98] - xs_all[q02];
                span_y = ys_all[q98] - ys_all[q02];
            }
            if (span_x > cfg_.max_cluster_span_m || span_y > cfg_.max_cluster_span_m ||
                raw_span_x > cfg_.max_cluster_span_m + 0.08 ||
                raw_span_y > cfg_.max_cluster_span_m + 0.08) {
                continue;
            }
            const double approx_x = xs_all[xs_all.size() / 2];
            const double approx_y = ys_all[ys_all.size() / 2];
            const bool is_far_pole = (approx_x > cfg_.far_pole_dist_m);
            const int32_t req_pts = is_far_pole ? cfg_.min_pole_points_far : cfg_.min_pole_points;
            if (static_cast<int32_t>(comp_pts.size()) < req_pts) {
                continue;
            }

            std::sort(hs.begin(), hs.end());
            const double h_p95 = hs[static_cast<std::size_t>(0.95 * static_cast<double>(hs.size() - 1))];
            if (h_p95 < cfg_.height_min_m || h_p95 > cfg_.height_max_m) {
                continue;
            }

            // Reject bottom-FOV-clipped clusters: when the bottom edge of the camera image
            // cuts off the front wall of a very close pole (<0.70 m), fitting the remaining rear
            // top-cap produces a +60..90 mm backward bias that corrupts the tracked pole position!
            bool touches_bottom_fov = false;
            for (int32_t pid : comp_pts) {
                const auto& p = elev_pts[static_cast<std::size_t>(pid)];
                if (p.v >= gh - 2) {
                    touches_bottom_fov = true;
                    break;
                }
            }
            if (touches_bottom_fov) {
                continue;
            }

            const double wall_h_hi = h_p95 - 0.012;
            std::vector<Eigen::Vector2d> wall_xy;
            wall_xy.reserve(comp_pts.size());
            for (int32_t pid : comp_pts) {
                const auto& p = elev_pts[static_cast<std::size_t>(pid)];
                if (p.h >= cfg_.slice_h_min_m && p.h <= wall_h_hi) {
                    wall_xy.emplace_back(p.x, p.y);
                }
            }
            if (wall_xy.size() < 5) {
                // On near poles, a cluster with <5 vertical wall points is a pure flat top-cap disk;
                // fitting a hollow cylinder circle to a filled disk shifts center backward by +50 mm!
                if (!is_far_pole) {
                    continue;
                }
                wall_xy.clear();
                for (int32_t pid : comp_pts) {
                    const auto& p = elev_pts[static_cast<std::size_t>(pid)];
                    wall_xy.emplace_back(p.x, p.y);
                }
            }

            Eigen::Vector2d approx_c(approx_x, approx_y);
            const double view_norm = approx_c.norm();
            if (view_norm < 1e-4) {
                continue;
            }
            const Eigen::Vector2d view_dir = approx_c / view_norm;
            const Eigen::Vector2d perp_dir(-view_dir.y(), view_dir.x());

            // Leading-edge front-arc filtering: genuine cylinder front-wall pixels always lie
            // within [s_front, s_front + R]; reject trailing background-mixed flying pixels!
            std::vector<double> fwds;
            fwds.reserve(wall_xy.size());
            for (const auto& pt : wall_xy) {
                fwds.push_back(pt.dot(view_dir));
            }
            std::sort(fwds.begin(), fwds.end());
            const std::size_t front_q_idx = (fwds.size() >= 10)
                ? static_cast<std::size_t>(0.08 * static_cast<double>(fwds.size() - 1))
                : 0U;
            const double s_front_rob = fwds[front_q_idx];
            const double front_neg_margin = is_far_pole ? 0.025 : 0.015;
            const double front_band = is_far_pole
                ? (cfg_.nominal_radius_m + 0.018 + 0.012 * std::max(0.0, approx_x - cfg_.far_pole_dist_m))
                : (cfg_.nominal_radius_m + 0.012);

            std::vector<Eigen::Vector2d> front_xy;
            front_xy.reserve(wall_xy.size());
            for (const auto& pt : wall_xy) {
                const double sf = pt.dot(view_dir);
                if (sf >= s_front_rob - front_neg_margin && sf <= s_front_rob + front_band) {
                    front_xy.push_back(pt);
                }
            }
            const std::vector<Eigen::Vector2d>& fit_xy =
                (front_xy.size() >= static_cast<std::size_t>(is_far_pole ? 5 : 8)) ? front_xy : wall_xy;

            std::vector<double> lats;
            lats.reserve(fit_xy.size());
            double lat_min = 1e9, lat_max = -1e9;
            for (const auto& pt : fit_xy) {
                const double s_lat = pt.dot(perp_dir);
                lats.push_back(s_lat);
                lat_min = std::min(lat_min, s_lat);
                lat_max = std::max(lat_max, s_lat);
            }
            std::sort(lats.begin(), lats.end());
            const double lat_center = 0.5 * (lat_min + lat_max);
            const double chord_w = lat_max - lat_min;

            double cx = 0.0, cy = 0.0, r_fit = cfg_.nominal_radius_m, rms = 0.0;
            bool fit_ok = false;
            double arc_deg = 0.0;
            const double eff_max_rms = is_far_pole
                ? std::min(0.032, cfg_.max_circle_rms_m + 0.008 * std::max(0.0, approx_x - cfg_.far_pole_dist_m))
                : cfg_.max_circle_rms_m;

            if (is_far_pole) {
                // Far-pole 2-DoF fixed-radius Huber center fit + chord width gate [0.045, 0.14] m
                if (chord_w < cfg_.far_chord_min_m || chord_w > cfg_.far_chord_max_m) {
                    continue;
                }
                fit_ok = fit_circle_center_fixed_radius_huber(
                    fit_xy, cfg_.nominal_radius_m, view_dir, s_front_rob, lat_center, cx, cy, rms);
                r_fit = cfg_.nominal_radius_m;

                // At far range (> 1.80 m) under D435i z^2/F radial noise (rms > 6 mm), 2D circle
                // fitting couples radial noise into large tangential center swings (+/-45 mm!).
                // Decouple tangential (high-precision angular median) from radial (front-surface
                // median + 0.85 * R, exact for a uniformly sampled visible cylinder semicircle).
                if (approx_x > 1.80 && (!fit_ok || rms > 0.006)) {
                    std::vector<double> fit_fwds;
                    fit_fwds.reserve(fit_xy.size());
                    for (const auto& pt : fit_xy) {
                        fit_fwds.push_back(pt.dot(view_dir));
                    }
                    std::sort(fit_fwds.begin(), fit_fwds.end());
                    const double s_med = fit_fwds[fit_fwds.size() / 2];
                    const double t_med = lats[lats.size() / 2];
                    const Eigen::Vector2d c_dec =
                        (s_med + 0.85 * cfg_.nominal_radius_m) * view_dir + t_med * perp_dir;
                    double sq_dec = 0.0;
                    for (const auto& pt : fit_xy) {
                        const double err = (pt - c_dec).norm() - cfg_.nominal_radius_m;
                        sq_dec += err * err;
                    }
                    const double rms_dec = std::sqrt(sq_dec / static_cast<double>(fit_xy.size()));
                    if (std::isfinite(rms_dec) && rms_dec <= eff_max_rms * 1.15) {
                        cx = c_dec.x();
                        cy = c_dec.y();
                        rms = std::min(rms, rms_dec);
                        fit_ok = true;
                    }
                }
                arc_deg = fit_ok ? compute_arc_span_deg(fit_xy, cx, cy) : 0.0;
                if (!fit_ok || rms > eff_max_rms || arc_deg < cfg_.min_arc_span_far_deg) {
                    continue;
                }
            } else {
                if (chord_w < 1.30 * cfg_.radius_min_m || chord_w > 2.60 * cfg_.radius_max_m) {
                    continue;
                }
                // Validate cylindrical radius via 3-DoF fit (rejects flat walls/oversized boxes),
                // then anchor final center with leading-edge fixed-radius Huber to eliminate
                // radius-center coupling bias from residual edge flying pixels!
                double cx3 = 0.0, cy3 = 0.0, r3 = 0.0, rms3 = 0.0;
                const bool fit3_ok = fit_circle_2d_robust(fit_xy, cx3, cy3, r3, rms3);
                const bool r3_valid = fit3_ok && r3 >= cfg_.radius_min_m && r3 <= cfg_.radius_max_m &&
                                      rms3 <= cfg_.max_circle_rms_m;
                const bool r3_clean = r3_valid && rms3 <= 0.003 &&
                                      std::abs(r3 - cfg_.nominal_radius_m) <= 0.004;
                if (r3_clean) {
                    cx = cx3;
                    cy = cy3;
                    r_fit = r3;
                    rms = rms3;
                    fit_ok = true;
                } else {
                    double cx2 = 0.0, cy2 = 0.0, rms2 = 0.0;
                    const bool fit2_ok = fit_circle_center_fixed_radius_huber(
                        fit_xy, cfg_.nominal_radius_m, view_dir, s_front_rob, lat_center, cx2, cy2, rms2);

                    if (fit2_ok && rms2 <= cfg_.max_circle_rms_m &&
                        (r3_valid || (fit3_ok && r3 >= cfg_.radius_min_m * 0.85 && r3 <= cfg_.radius_max_m * 1.20))) {
                        cx = cx2;
                        cy = cy2;
                        r_fit = r3_valid ? r3 : cfg_.nominal_radius_m;
                        rms = rms2;
                        fit_ok = true;
                    } else if (r3_valid) {
                        cx = cx3;
                        cy = cy3;
                        r_fit = r3;
                        rms = rms3;
                        fit_ok = true;
                    }
                }
                arc_deg = fit_ok ? compute_arc_span_deg(fit_xy, cx, cy) : 0.0;
                if (!fit_ok ||
                    r_fit < cfg_.radius_min_m || r_fit > cfg_.radius_max_m ||
                    rms > cfg_.max_circle_rms_m ||
                    arc_deg < cfg_.min_arc_span_deg) {
                    continue;
                }
            }

            // Verify fitted center is consistent with front surface along view ray
            const Eigen::Vector2d c_fit(cx, cy);
            const double c_fwd = c_fit.dot(view_dir);
            if (c_fwd < s_front_rob + 0.35 * cfg_.radius_min_m ||
                c_fwd > s_front_rob + 2.2 * cfg_.radius_max_m) {
                continue;
            }

            // Anti-wall isolation check: ensure no connected elevated wall in radial annulus
            int32_t iso_elev = 0;
            const int32_t r_cells = static_cast<int32_t>(std::ceil(cfg_.isolation_outer_r_m / kCellM));
            const int32_t cx_cell = static_cast<int32_t>((cx - x_min) / kCellM);
            const int32_t cy_cell = static_cast<int32_t>((cy - y_min) / kCellM);
            const double r_in2 = cfg_.isolation_inner_r_m * cfg_.isolation_inner_r_m;
            const double r_out2 = cfg_.isolation_outer_r_m * cfg_.isolation_outer_r_m;
            for (int32_t gy = std::max(0, cy_cell - r_cells);
                 gy <= std::min(ny - 1, cy_cell + r_cells); ++gy) {
                for (int32_t gx = std::max(0, cx_cell - r_cells);
                     gx <= std::min(nx - 1, cx_cell + r_cells); ++gx) {
                    const auto& bkt = cell_pts[static_cast<std::size_t>(gy * nx + gx)];
                    for (int32_t pid : bkt) {
                        const auto& p = elev_pts[static_cast<std::size_t>(pid)];
                        const double d2 = (p.x - cx) * (p.x - cx) + (p.y - cy) * (p.y - cy);
                        if (d2 >= r_in2 && d2 <= r_out2 && p.h >= 0.04) {
                            ++iso_elev;
                        }
                    }
                }
            }
            if (iso_elev > cfg_.max_isolation_elev_points) {
                continue;
            }

            // Anti-crowd Gate 1 (height & top-cap check): a genuine 0.10 m slalom post is capped
            // below height_max_m; reject any cylinder with continuous vertical extension above it
            // (e.g. referee/spectator legs or tall columns > 0.20 m) directly above (cx, cy).
            int32_t overhead_pts = 0;
            const int32_t oh_cells = static_cast<int32_t>(std::ceil((r_fit + 0.06) / kCellM));
            for (int32_t gy = std::max(0, cy_cell - oh_cells);
                 gy <= std::min(ny - 1, cy_cell + oh_cells); ++gy) {
                for (int32_t gx = std::max(0, cx_cell - oh_cells);
                     gx <= std::min(nx - 1, cx_cell + oh_cells); ++gx) {
                    const double cell_cx = x_min + (static_cast<double>(gx) + 0.5) * kCellM;
                    const double cell_cy = y_min + (static_cast<double>(gy) + 0.5) * kCellM;
                    if (std::hypot(cell_cx - cx, cell_cy - cy) <= r_fit + 0.06) {
                        overhead_pts += static_cast<int32_t>(overhead_cell_cnt[static_cast<std::size_t>(gy * nx + gx)]);
                    }
                }
            }
            if (overhead_pts >= 4) {
                continue;
            }

            DetectedPole dp{};
            dp.valid = true;
            dp.center_bg = {cx, cy};
            dp.radius_m = r_fit;
            dp.height_m = h_p95;
            dp.arc_span_deg = arc_deg;
            dp.circle_rms_m = rms;
            dp.point_count = static_cast<int32_t>(comp_pts.size());
            candidates.push_back(dp);
        }
    }

    // Sort candidates nearest first
    std::sort(candidates.begin(), candidates.end(), [](const DetectedPole& a, const DetectedPole& b) {
        return std::hypot(a.center_bg[0], a.center_bg[1]) < std::hypot(b.center_bg[0], b.center_bg[1]);
    });

    const int32_t n_keep = static_cast<int32_t>(std::min(candidates.size(), kMaxDetectedPoles));
    out.num_poles = n_keep;
    for (int32_t i = 0; i < n_keep; ++i) {
        out.poles[static_cast<std::size_t>(i)] = candidates[static_cast<std::size_t>(i)];
    }

    if (n_keep < cfg_.min_poles_for_pass) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    // Build pitch adjacency graph (edge if distance in [pitch_min, pitch_max])
    std::vector<std::vector<int32_t>> adj(static_cast<std::size_t>(n_keep));
    double pitch_sum = 0.0;
    int32_t edge_cnt = 0;
    for (int32_t i = 0; i < n_keep; ++i) {
        for (int32_t j = i + 1; j < n_keep; ++j) {
            const double d = std::hypot(
                out.poles[i].center_bg[0] - out.poles[j].center_bg[0],
                out.poles[i].center_bg[1] - out.poles[j].center_bg[1]);
            if (d >= cfg_.pitch_min_m && d <= cfg_.pitch_max_m) {
                adj[i].push_back(j);
                adj[j].push_back(i);
                pitch_sum += d;
                ++edge_cnt;
            }
        }
    }

    if (edge_cnt == 0) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }
    out.measured_pitch_m = pitch_sum / static_cast<double>(edge_cnt);

    // Search for an L-corner (pole c with two neighbors at ~90 deg)
    int32_t best_corner = -1;
    int32_t best_arm1_nb = -1;
    int32_t best_arm2_nb = -1;
    double best_ortho_err = 1e9;
    for (int32_t c = 0; c < n_keep; ++c) {
        const auto& nbs = adj[c];
        if (nbs.size() < 2) {
            continue;
        }
        const Eigen::Vector2d pc(out.poles[c].center_bg[0], out.poles[c].center_bg[1]);
        for (std::size_t a = 0; a < nbs.size(); ++a) {
            for (std::size_t b = a + 1; b < nbs.size(); ++b) {
                const Eigen::Vector2d va = (Eigen::Vector2d(
                    out.poles[nbs[a]].center_bg[0], out.poles[nbs[a]].center_bg[1]) - pc).normalized();
                const Eigen::Vector2d vb = (Eigen::Vector2d(
                    out.poles[nbs[b]].center_bg[0], out.poles[nbs[b]].center_bg[1]) - pc).normalized();
                const double ang_deg = std::acos(std::clamp(va.dot(vb), -1.0, 1.0)) * kRadToDeg;
                const double err = std::abs(ang_deg - 90.0);
                if (err <= cfg_.corner_angle_tol_deg && err < best_ortho_err) {
                    best_ortho_err = err;
                    best_corner = c;
                    best_arm1_nb = nbs[a];
                    best_arm2_nb = nbs[b];
                }
            }
        }
    }

    auto trace_arm_length = [&](int32_t start, int32_t next) -> int32_t {
        int32_t count = 2;
        int32_t prev = start;
        int32_t cur = next;
        const Eigen::Vector2d p_prev(out.poles[prev].center_bg[0], out.poles[prev].center_bg[1]);
        const Eigen::Vector2d p_cur(out.poles[cur].center_bg[0], out.poles[cur].center_bg[1]);
        Eigen::Vector2d dir = (p_cur - p_prev).normalized();
        while (count < n_keep) {
            int32_t best_n = -1;
            double best_ang = cfg_.collinear_angle_tol_deg;
            const Eigen::Vector2d pc(out.poles[cur].center_bg[0], out.poles[cur].center_bg[1]);
            for (int32_t nb : adj[cur]) {
                if (nb == prev) {
                    continue;
                }
                const Eigen::Vector2d v = (Eigen::Vector2d(
                    out.poles[nb].center_bg[0], out.poles[nb].center_bg[1]) - pc).normalized();
                const double ang = std::acos(std::clamp(dir.dot(v), -1.0, 1.0)) * kRadToDeg;
                if (ang <= best_ang) {
                    best_ang = ang;
                    best_n = nb;
                }
            }
            if (best_n < 0) {
                break;
            }
            prev = cur;
            cur = best_n;
            ++count;
        }
        return count;
    };

    if (best_corner >= 0) {
        out.l_graph_valid = true;
        out.corner_detected = true;
        out.corner_pole_index = best_corner;
        out.l_origin_bg = out.poles[best_corner].center_bg;

        const int32_t len1 = trace_arm_length(best_corner, best_arm1_nb);
        const int32_t len2 = trace_arm_length(best_corner, best_arm2_nb);
        const int32_t long_nb = (len1 >= len2) ? best_arm1_nb : best_arm2_nb;
        const int32_t short_nb = (len1 >= len2) ? best_arm2_nb : best_arm1_nb;

        const Eigen::Vector2d pc(out.poles[best_corner].center_bg[0], out.poles[best_corner].center_bg[1]);
        const Eigen::Vector2d u_long = (Eigen::Vector2d(
            out.poles[long_nb].center_bg[0], out.poles[long_nb].center_bg[1]) - pc).normalized();
        const Eigen::Vector2d u_short = (Eigen::Vector2d(
            out.poles[short_nb].center_bg[0], out.poles[short_nb].center_bg[1]) - pc).normalized();

        out.long_arm_yaw_bg = std::atan2(u_long.y(), u_long.x());
        out.short_arm_yaw_bg = std::atan2(u_short.y(), u_short.x());

        // Derive required circles A, B, C from locked L-array local geometry (source = prior)
        const double pitch = cfg_.nominal_pitch_m;
        const double off = cfg_.required_circle_offset_m;
        const Eigen::Vector2d c_a = pc + ((cfg_.long_arm_pole_count - 1) * pitch + off) * u_long;
        const Eigen::Vector2d c_b = pc + ((cfg_.short_arm_pole_count - 1) * pitch + off) * u_short;
        const Eigen::Vector2d diag_out = -(u_long + u_short).normalized();
        const Eigen::Vector2d c_c = pc + off * diag_out;

        out.circles_source = RequiredCircleSource::kPrior;
        out.circle_a_valid = true;
        out.circle_a_bg = {c_a.x(), c_a.y()};
        out.circle_b_valid = true;
        out.circle_b_bg = {c_b.x(), c_b.y()};
        out.circle_c_valid = true;
        out.circle_c_bg = {c_c.x(), c_c.y()};
    } else {
        // Collinear arm (partial view when approaching from end of long arm before corner is in 3.5m range)
        int32_t best_start = 0;
        int32_t best_next = -1;
        int32_t best_len = 0;
        for (int32_t i = 0; i < n_keep; ++i) {
            for (int32_t nb : adj[i]) {
                const int32_t len = trace_arm_length(i, nb);
                if (len > best_len) {
                    best_len = len;
                    best_start = i;
                    best_next = nb;
                }
            }
        }
        if (best_next >= 0 && best_len >= 2) {
            out.l_graph_valid = (best_len >= 3);
            const Eigen::Vector2d p0(out.poles[best_start].center_bg[0], out.poles[best_start].center_bg[1]);
            const Eigen::Vector2d p1(out.poles[best_next].center_bg[0], out.poles[best_next].center_bg[1]);
            Eigen::Vector2d dir = (p1 - p0).normalized();
            // Orient arm direction away from robot (positive dot with +X)
            if (dir.x() < 0.0) {
                dir = -dir;
                // Find the nearest pole along this collinear arm
                double min_s = 1e9;
                int32_t nearest = best_start;
                for (int32_t i = 0; i < n_keep; ++i) {
                    const double s = Eigen::Vector2d(out.poles[i].center_bg[0], out.poles[i].center_bg[1]).dot(dir);
                    if (s < min_s) {
                        min_s = s;
                        nearest = i;
                    }
                }
                out.l_origin_bg = out.poles[nearest].center_bg;
            } else {
                out.l_origin_bg = out.poles[best_start].center_bg;
            }
            out.long_arm_yaw_bg = std::atan2(dir.y(), dir.x());
            out.short_arm_yaw_bg = wrap_angle(out.long_arm_yaw_bg + 0.5 * kPi);
            // Circle A prior is 0.45 m in front of the nearest end pole along -dir
            const Eigen::Vector2d p_near(out.l_origin_bg[0], out.l_origin_bg[1]);
            const Eigen::Vector2d c_a = p_near - cfg_.required_circle_offset_m * dir;
            out.circles_source = RequiredCircleSource::kPrior;
            out.circle_a_valid = true;
            out.circle_a_bg = {c_a.x(), c_a.y()};

            // Negative-evidence upstream check at P0 - pitch * dir (radius 0.20m):
            // verify real measured ground rays exist and zero pole points exist!
            const Eigen::Vector2d p_up = p_near - cfg_.nominal_pitch_m * dir;
            int32_t up_gnd_rays = 0;
            int32_t up_elev_pts = 0;
            for (int32_t dy = -2; dy <= 2; ++dy) {
                for (int32_t dx = -2; dx <= 2; ++dx) {
                    const Eigen::Vector2d q2 = p_up + Eigen::Vector2d(dx * 0.08, dy * 0.08);
                    if ((q2 - p_up).norm() > 0.20) continue;
                    double uf = 0.0, vf = 0.0, zo = 0.0;
                    if (!grid.project_bg_to_pixel(Eigen::Vector3d(q2.x(), q2.y(), seg.reference_z_bg), uf, vf, zo)) {
                        continue;
                    }
                    const int32_t u = static_cast<int32_t>(std::llround(uf));
                    const int32_t v = static_cast<int32_t>(std::llround(vf));
                    if (u < 0 || u >= grid.width || v < 0 || v >= grid.height) continue;
                    const std::size_t idx = static_cast<std::size_t>(v) * static_cast<std::size_t>(grid.width) +
                                            static_cast<std::size_t>(u);
                    if (grid.valid[idx] == 0U) continue;
                    const double hm = static_cast<double>(grid.h_rel[idx]);
                    if (std::abs(hm) <= 0.03) ++up_gnd_rays;
                    else if (hm >= 0.04 && hm <= cfg_.height_max_m + 0.05) ++up_elev_pts;
                }
            }
            out.upstream_clear_verified = (up_gnd_rays >= 4 && up_elev_pts == 0);
        }
    }

    out.verdict = EvidenceStatus::kPass;
    const double base_conf = out.corner_detected ? 0.95 : (out.l_graph_valid ? 0.88 : 0.78);
    out.confidence = std::clamp(base_conf, 0.0, 1.0);
    return Status::kOk;
}

}  // namespace quad_nav_core
