#include "quad_nav_core/rough_pit_detector.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <Eigen/Dense>

namespace quad_nav_core {

namespace {

double quantile_sorted(const std::vector<double>& v, double q) noexcept {
    if (v.empty()) {
        return 0.0;
    }
    const double idx_f = std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    const std::size_t idx = static_cast<std::size_t>(std::llround(idx_f));
    return v[std::min(idx, v.size() - 1)];
}

}  // namespace

Status validate_rough_pit_detector_config(const RoughPitDetectorConfig& cfg) noexcept {
    const Status sup_st = validate_support_surface_config(cfg.support);
    if (sup_st != Status::kOk) {
        return sup_st;
    }
    if (!std::isfinite(cfg.roi_x_min_m) || !std::isfinite(cfg.roi_x_max_m) ||
        !std::isfinite(cfg.roi_y_abs_max_m) || !std::isfinite(cfg.grid_res_m) ||
        !std::isfinite(cfg.window_size_m) || !std::isfinite(cfg.roughness_min_m) ||
        !std::isfinite(cfg.roughness_max_m) || !std::isfinite(cfg.min_rough_area_m2) ||
        !std::isfinite(cfg.wall_h_min_m) || !std::isfinite(cfg.wall_h_max_m) ||
        !std::isfinite(cfg.inner_width_min_m) || !std::isfinite(cfg.inner_width_max_m)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.roi_x_min_m >= 0.0 && cfg.roi_x_min_m < cfg.roi_x_max_m &&
          cfg.grid_res_m >= 0.01 && cfg.grid_res_m <= 0.05 &&
          cfg.window_size_m >= 0.10 && cfg.window_size_m <= 0.50 &&
          cfg.roughness_min_m > 0.005 && cfg.roughness_min_m < cfg.roughness_max_m &&
          cfg.min_window_cells >= 10 && cfg.min_rough_windows >= 2 &&
          cfg.inner_width_min_m > 0.2 && cfg.inner_width_min_m < cfg.inner_width_max_m)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

RoughPitDetector::RoughPitDetector(const RoughPitDetectorConfig& cfg) {
    configure(cfg);
}

Status RoughPitDetector::configure(const RoughPitDetectorConfig& cfg) noexcept {
    const Status st = validate_rough_pit_detector_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    reset();
    return Status::kOk;
}

void RoughPitDetector::reset() noexcept {
    has_last_depth_time_ = false;
    last_depth_time_s_ = 0.0;
}

Status RoughPitDetector::detect(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    RoughPitDetectionResult& out,
    double foot_support_z_bg_override) {
    out = RoughPitDetectionResult{};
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

Status RoughPitDetector::detect_from_grid(
    double sim_time_s,
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    RoughPitDetectionResult& out) {
    out = RoughPitDetectionResult{};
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

    if (!seg.has_ground_plane || seg.valid_pixel_count < 250) {
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    const double res = cfg_.grid_res_m;
    const double x_min = cfg_.roi_x_min_m;
    const double x_max = cfg_.roi_x_max_m;
    const double y_min = -cfg_.roi_y_abs_max_m;
    const double y_max = cfg_.roi_y_abs_max_m;
    const int32_t nx = static_cast<int32_t>(std::ceil((x_max - x_min) / res));
    const int32_t ny = static_cast<int32_t>(std::ceil((y_max - y_min) / res));
    if (nx <= 0 || ny <= 0 || nx > 400 || ny > 400) {
        return Status::kInvalidArgument;
    }

    const std::size_t n_cells = static_cast<std::size_t>(nx * ny);
    std::vector<double> cell_h_sum(n_cells, 0.0);
    std::vector<double> cell_h_max(n_cells, -1e9);
    std::vector<int32_t> cell_cnt(n_cells, 0);

    std::vector<Eigen::Vector2d> wall_pts;
    wall_pts.reserve(1024);

    const std::size_t n_pix = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U) {
            continue;
        }
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        const double h = static_cast<double>(grid.h_rel[i]);
        if (x < x_min || x > x_max || y < y_min || y > y_max ||
            h < cfg_.roi_h_min_m || h > cfg_.roi_h_max_m) {
            continue;
        }
        const int32_t ix = static_cast<int32_t>((x - x_min) / res);
        const int32_t iy = static_cast<int32_t>((y - y_min) / res);
        if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) {
            continue;
        }
        const std::size_t ci = static_cast<std::size_t>(iy * nx + ix);
        cell_h_sum[ci] += h;
        cell_h_max[ci] = std::max(cell_h_max[ci], h);
        ++cell_cnt[ci];

        // Allow detecting walls both from outside (h~0.15m) and inside pit (wall top ~0.04..0.195m above gravel bed)
        if (h >= cfg_.wall_h_min_m && h <= cfg_.wall_h_max_m) {
            wall_pts.emplace_back(x, y);
        }
    }

    std::vector<double> cell_h(n_cells, 0.0);
    std::vector<uint8_t> cell_valid(n_cells, 0U);
    for (std::size_t ci = 0; ci < n_cells; ++ci) {
        if (cell_cnt[ci] > 0) {
            // Use mean height per 2cm cell (gravel/wood blocks are 5-6cm wide, so each cell sees a block top or gap)
            cell_h[ci] = cell_h_sum[ci] / static_cast<double>(cell_cnt[ci]);
            cell_valid[ci] = 1U;
        }
    }

    // Sliding 0.20 m window local-plane-detrended P90 - P10 roughness
    const int32_t win_cells = std::max(4, static_cast<int32_t>(std::llround(cfg_.window_size_m / res)));
    const int32_t step_cells = std::max(2, win_cells / 3);

    std::vector<double> rough_vals;
    std::vector<Eigen::Vector2d> rough_centers;
    std::vector<double> win_res;
    win_res.reserve(static_cast<std::size_t>(win_cells * win_cells));
    std::vector<Eigen::Vector3d> win_pts;
    win_pts.reserve(static_cast<std::size_t>(win_cells * win_cells));

    for (int32_t y0 = 0; y0 + win_cells <= ny; y0 += step_cells) {
        for (int32_t x0 = 0; x0 + win_cells <= nx; x0 += step_cells) {
            win_pts.clear();
            for (int32_t dy = 0; dy < win_cells; ++dy) {
                const int32_t iy = y0 + dy;
                for (int32_t dx = 0; dx < win_cells; ++dx) {
                    const int32_t ix = x0 + dx;
                    const std::size_t ci = static_cast<std::size_t>(iy * nx + ix);
                    if (cell_valid[ci] == 0U) {
                        continue;
                    }
                    const double h = cell_h[ci];
                    // Exclude tall outer walls from rough-bed interior roughness, but keep flush/inside-pit bed (h in [-0.04, 0.148])!
                    if (h < -0.04 || h > 0.148) {
                        continue;
                    }
                    const double px = x_min + (static_cast<double>(ix) + 0.5) * res;
                    const double py = y_min + (static_cast<double>(iy) + 0.5) * res;
                    win_pts.emplace_back(px, py, h);
                }
            }
            if (static_cast<int32_t>(win_pts.size()) < cfg_.min_window_cells) {
                continue;
            }
            // Note (Carbon P1): do NOT discard windows with h_mean < 0.03 so detection works while standing inside the pit!

            // Fit local plane h = a*u + b*v + c to detrend any slope/step edge
            double cx = 0.0, cy = 0.0;
            for (const auto& p : win_pts) {
                cx += p.x();
                cy += p.y();
            }
            cx /= static_cast<double>(win_pts.size());
            cy /= static_cast<double>(win_pts.size());

            Eigen::Matrix3d AtA = Eigen::Matrix3d::Zero();
            Eigen::Vector3d Atb = Eigen::Vector3d::Zero();
            for (const auto& p : win_pts) {
                const double u = p.x() - cx;
                const double v = p.y() - cy;
                Eigen::Vector3d row(u, v, 1.0);
                AtA += row * row.transpose();
                Atb += row * p.z();
            }
            AtA(0, 0) += 1e-8;
            AtA(1, 1) += 1e-8;
            AtA(2, 2) += 1e-8;
            const Eigen::Vector3d coef = AtA.ldlt().solve(Atb);
            if (!coef.allFinite()) {
                continue;
            }
            // Reject steep step/wall edges (local plane tilt > 18 deg)
            if (std::hypot(coef(0), coef(1)) > 0.33) {
                continue;
            }

            win_res.clear();
            for (const auto& p : win_pts) {
                const double pred = coef(0) * (p.x() - cx) + coef(1) * (p.y() - cy) + coef(2);
                win_res.push_back(p.z() - pred);
            }
            std::sort(win_res.begin(), win_res.end());
            const double p10 = quantile_sorted(win_res, 0.10);
            const double p90 = quantile_sorted(win_res, 0.90);
            const double r_p90_p10 = p90 - p10;

            if (r_p90_p10 >= cfg_.roughness_min_m && r_p90_p10 <= cfg_.roughness_max_m) {
                rough_vals.push_back(r_p90_p10);
                rough_centers.emplace_back(cx, cy);
            }
        }
    }

    const int32_t n_rough = static_cast<int32_t>(rough_centers.size());
    const double step_m = static_cast<double>(step_cells) * res;
    const double rough_area = static_cast<double>(n_rough) * step_m * step_m;

    out.rough_window_count = n_rough;
    out.rough_area_m2 = rough_area;
    out.wall_point_count = static_cast<int32_t>(wall_pts.size());
    out.walls_detected = (out.wall_point_count >= 80);

    // Helper: check whether two parallel side walls terminate together with
    // observed flat floor beyond (rejecting single-side crops or diagonal separators).
    auto check_paired_wall_ends = [&](double yaw_est, double t_mid_est) {
        if (out.separator_detected || wall_pts.size() < 50) {
            return;
        }
        const Eigen::Vector2d u_a(std::cos(yaw_est), std::sin(yaw_est));
        const Eigen::Vector2d u_l(-u_a.y(), u_a.x());
        std::vector<double> sides[2];
        for (const auto& p : wall_pts) {
            const double offset = p.dot(u_l) - t_mid_est;
            if (std::abs(std::abs(offset) - 0.5 * cfg_.nominal_inner_width_m) < 0.11) {
                sides[offset > 0.0].push_back(p.dot(u_a));
            }
        }
        if (sides[0].size() < 25 || sides[1].size() < 25) {
            return;
        }
        for (auto& v : sides) {
            std::sort(v.begin(), v.end());
        }
        const double l_end = quantile_sorted(sides[0], 0.99);
        const double r_end = quantile_sorted(sides[1], 0.99);
        const double end = std::max(l_end, r_end);
        if (std::abs(l_end - r_end) < 0.09 &&
            end < cfg_.roi_x_max_m - 0.35 &&
            (l_end - sides[0].front()) > 0.25 &&
            (r_end - sides[1].front()) > 0.25) {
            int floor_cnt[2] = {0, 0};
            for (std::size_t i = 0; i < n_pix; ++i) {
                if (!grid.valid[i] || std::abs(grid.h_rel[i]) > 0.06) {
                    continue;
                }
                const Eigen::Vector2d p(grid.px[i], grid.py[i]);
                const double along = p.dot(u_a) - end;
                const double lateral = p.dot(u_l) - t_mid_est;
                if (along > 0.12 && along < 0.45 && std::abs(lateral) < 0.38) {
                    ++floor_cnt[lateral > 0.0];
                }
            }
            if (floor_cnt[0] >= 15 && floor_cnt[1] >= 15) {
                out.paired_wall_ends = true;
                const Eigen::Vector2d edge = end * u_a + t_mid_est * u_l;
                out.far_edge_bg = {edge.x(), edge.y()};
            }
        }
    };

    auto pca_dir = [](const std::vector<Eigen::Vector2d>& pts, Eigen::Vector2d& dir_out) -> bool {
        if (pts.size() < 25) {
            return false;
        }
        Eigen::Vector2d m = Eigen::Vector2d::Zero();
        for (const auto& p : pts) {
            m += p;
        }
        m /= static_cast<double>(pts.size());
        Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
        for (const auto& p : pts) {
            const Eigen::Vector2d d = p - m;
            cov += d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(cov);
        if (es.info() != Eigen::Success || es.eigenvalues()(1) < 1e-4) {
            return false;
        }
        Eigen::Vector2d v = es.eigenvectors().col(1);
        if (v.x() < 0.0) {
            v = -v;
        }
        dir_out = v.normalized();
        return true;
    };

    // Unified lateral corridor centerline & heading detector in B_g:
    // Works BOTH during outside approach (elevated pit bed silhouette or raised side walls)
    // AND inside elevated L-pit Arm 1 / Arm 2 (outer cliff drop-offs to flat arena floor).
    // Single O(n_pix) pass into 16 longitudinal slices x 120 lateral 2cm bins -> <0.2 ms.
    auto detect_corridor_centerline = [&]() {
        constexpr int kNSlices = 16;
        constexpr double kSliceX0 = 0.46;
        constexpr double kSliceStep = 0.10;  // covers [0.41, 2.01] m
        constexpr double kSliceHalf = 0.05;
        constexpr int kNYBins = 120;         // [-1.20, +1.20] m at 2 cm resolution
        constexpr double kYMin = -1.20;
        constexpr double kYRes = 0.02;

        std::vector<std::vector<float>> bins(static_cast<std::size_t>(kNSlices * kNYBins));
        for (std::size_t i = 0; i < n_pix; ++i) {
            if (!grid.valid[i]) continue;
            const double px = static_cast<double>(grid.px[i]);
            const double py = static_cast<double>(grid.py[i]);
            const double hr = static_cast<double>(grid.h_rel[i]);
            if (px < kSliceX0 - kSliceHalf || px >= kSliceX0 + (kNSlices - 1) * kSliceStep + kSliceHalf ||
                py < kYMin || py >= -kYMin || hr < -0.24 || hr > 0.24) {
                continue;
            }
            const int s = static_cast<int>(std::floor((px - (kSliceX0 - kSliceHalf)) / kSliceStep));
            const int iy = static_cast<int>(std::floor((py - kYMin) / kYRes));
            if (s >= 0 && s < kNSlices && iy >= 0 && iy < kNYBins) {
                bins[static_cast<std::size_t>(s * kNYBins + iy)].push_back(static_cast<float>(hr));
            }
        }

        struct SliceObs {
            double x = 0.0;
            double y_mid = 0.0;
            double width = 0.0;
        };
        std::vector<SliceObs> dual_sl;
        std::vector<SliceObs> left_sl;
        std::vector<SliceObs> right_sl;
        const double w_nom_outer = cfg_.nominal_inner_width_m + 0.05;

        double hy[kNYBins];
        bool hok[kNYBins];
        std::vector<double> cen_vals;
        cen_vals.reserve(32);

        for (int s = 0; s < kNSlices; ++s) {
            const double xc = kSliceX0 + s * kSliceStep;
            cen_vals.clear();
            int valid_cnt = 0;
            for (int iy = 0; iy < kNYBins; ++iy) {
                auto& b = bins[static_cast<std::size_t>(s * kNYBins + iy)];
                if (b.size() >= 2) {
                    const std::size_t mid = b.size() / 2;
                    std::nth_element(b.begin(), b.begin() + mid, b.end());
                    hy[iy] = static_cast<double>(b[mid]);
                    hok[iy] = true;
                    ++valid_cnt;
                    const double yv = kYMin + (iy + 0.5) * kYRes;
                    if (std::abs(yv) <= 0.22) {
                        cen_vals.push_back(hy[iy]);
                    }
                } else {
                    hy[iy] = 0.0;
                    hok[iy] = false;
                }
            }
            if (valid_cnt < 15 || cen_vals.size() < 4) {
                continue;
            }
            std::sort(cen_vals.begin(), cen_vals.end());
            const double h_cen = quantile_sorted(cen_vals, 0.50);
            if (h_cen < -0.055 || h_cen > 0.19) {
                continue;
            }

            // Elevated bed / silhouette thresholds: works both outside (h_cen ~ +0.12, floor ~ 0.00)
            // and inside elevated pit (h_cen ~ 0.00, floor ~ -0.12).
            const bool outside_elev = (h_cen >= 0.072);
            const double bed_min = outside_elev ? 0.065 : -0.050;
            const double floor_max = outside_elev ? 0.045 : -0.068;

            int cen_hi = 0;
            for (double v : cen_vals) {
                if (v >= bed_min) ++cen_hi;
            }
            const bool cen_elev_ok = (static_cast<double>(cen_hi) >= 0.60 * static_cast<double>(cen_vals.size()));

            const int iy_c = kNYBins / 2;
            bool has_l = false, has_r = false;
            double yl = 0.0, yr = 0.0;

            if (cen_elev_ok) {
                bool seen_hi = false;
                double last_hi_y = 0.0;
                for (int iy = iy_c; iy < kNYBins - 1; ++iy) {
                    if (!hok[iy]) continue;
                    if (hy[iy] >= bed_min) {
                        seen_hi = true;
                        last_hi_y = kYMin + (iy + 0.5) * kYRes;
                    } else if (seen_hi && hy[iy] <= floor_max) {
                        int low_cnt = 0;
                        for (int k = iy; k < std::min(kNYBins, iy + 5); ++k) {
                            if (hok[k] && hy[k] <= floor_max) ++low_cnt;
                        }
                        if (low_cnt >= 2) {
                            has_l = true;
                            yl = last_hi_y;
                            break;
                        }
                    }
                }
                seen_hi = false;
                last_hi_y = 0.0;
                for (int iy = iy_c; iy >= 1; --iy) {
                    if (!hok[iy]) continue;
                    if (hy[iy] >= bed_min) {
                        seen_hi = true;
                        last_hi_y = kYMin + (iy + 0.5) * kYRes;
                    } else if (seen_hi && hy[iy] <= floor_max) {
                        int low_cnt = 0;
                        for (int k = std::max(0, iy - 4); k <= iy; ++k) {
                            if (hok[k] && hy[k] <= floor_max) ++low_cnt;
                        }
                        if (low_cnt >= 2) {
                            has_r = true;
                            yr = last_hi_y;
                            break;
                        }
                    }
                }
            }

            // Fallback Mode 2: raised parallel side walls on flat/recessed pit bed (procedural pits)
            if (!has_l && !has_r && std::abs(h_cen) < 0.065) {
                bool wl = false, wr = false;
                double ywl = 0.0, ywr = 0.0;
                for (int iy = iy_c + 12; iy < kNYBins - 1; ++iy) {
                    if (hok[iy] && hy[iy] >= 0.095 && hy[iy] <= 0.21) {
                        wl = true;
                        ywl = kYMin + (iy + 0.5) * kYRes;
                        break;
                    }
                }
                for (int iy = iy_c - 12; iy >= 1; --iy) {
                    if (hok[iy] && hy[iy] >= 0.095 && hy[iy] <= 0.21) {
                        wr = true;
                        ywr = kYMin + (iy + 0.5) * kYRes;
                        break;
                    }
                }
                if (wl && wr && (ywl - ywr) >= 0.80 && (ywl - ywr) <= 1.18) {
                    dual_sl.push_back({xc, 0.5 * (ywl + ywr), ywl - ywr});
                    continue;
                }
            }

            if (has_l && has_r && (yl - yr) >= 0.82 && (yl - yr) <= 1.18) {
                dual_sl.push_back({xc, 0.5 * (yl + yr), yl - yr});
            } else {
                if (has_l && !has_r && yl >= 0.14 && yl <= 0.86) {
                    left_sl.push_back({xc, yl - 0.5 * w_nom_outer, w_nom_outer});
                }
                if (has_r && !has_l && yr >= -0.86 && yr <= -0.14) {
                    right_sl.push_back({xc, yr + 0.5 * w_nom_outer, w_nom_outer});
                }
            }
        }

        // Robust Theil-Sen + OLS line fit over slice centers
        auto fit_slices = [&](const std::vector<SliceObs>& sl, std::size_t min_cnt, bool dual_flag) -> bool {
            if (sl.size() < min_cnt) return false;
            std::vector<double> slopes;
            slopes.reserve(sl.size() * sl.size() / 2);
            for (std::size_t i = 0; i < sl.size(); ++i) {
                for (std::size_t j = i + 1; j < sl.size(); ++j) {
                    const double dx = sl[j].x - sl[i].x;
                    if (std::abs(dx) >= 0.15) {
                        slopes.push_back((sl[j].y_mid - sl[i].y_mid) / dx);
                    }
                }
            }
            if (slopes.empty()) return false;
            std::sort(slopes.begin(), slopes.end());
            const double slope_med = quantile_sorted(slopes, 0.50);
            if (std::abs(slope_med) > 0.42) return false;

            std::vector<double> intercepts;
            intercepts.reserve(sl.size());
            for (const auto& o : sl) {
                intercepts.push_back(o.y_mid - slope_med * o.x);
            }
            std::vector<double> b_sorted = intercepts;
            std::sort(b_sorted.begin(), b_sorted.end());
            const double b_med = quantile_sorted(b_sorted, 0.50);

            std::vector<SliceObs> inliers;
            inliers.reserve(sl.size());
            for (std::size_t i = 0; i < sl.size(); ++i) {
                if (std::abs(intercepts[i] - b_med) <= 0.055) {
                    inliers.push_back(sl[i]);
                }
            }
            if (inliers.size() < min_cnt) return false;

            double xm = 0.0, ym = 0.0;
            std::vector<double> ws;
            ws.reserve(inliers.size());
            double x_lo = 1e9, x_hi = -1e9;
            for (const auto& o : inliers) {
                xm += o.x;
                ym += o.y_mid;
                ws.push_back(o.width);
                x_lo = std::min(x_lo, o.x);
                x_hi = std::max(x_hi, o.x);
            }
            if (x_hi - x_lo < 0.15) return false;
            xm /= static_cast<double>(inliers.size());
            ym /= static_cast<double>(inliers.size());
            double num = 0.0, den = 0.0;
            for (const auto& o : inliers) {
                num += (o.x - xm) * (o.y_mid - ym);
                den += (o.x - xm) * (o.x - xm);
            }
            const double slope = (den > 1e-6) ? (num / den) : slope_med;
            if (std::abs(slope) > 0.42) return false;

            double sq_err = 0.0;
            for (const auto& o : inliers) {
                const double e = o.y_mid - (ym + slope * (o.x - xm));
                sq_err += e * e;
            }
            const double rms = std::sqrt(sq_err / static_cast<double>(inliers.size()));
            if (rms > 0.040) return false;

            std::sort(ws.begin(), ws.end());
            out.corridor_valid = true;
            out.corridor_dual_sided = dual_flag;
            out.corridor_point_bg = {xm, ym};
            out.corridor_yaw_bg = std::atan(slope);
            out.corridor_width_m = quantile_sorted(ws, 0.50);
            return true;
        };

        if (fit_slices(dual_sl, 3, true)) return;
        if (dual_sl.size() == 2 && fit_slices(dual_sl, 2, true)) return;
        if (left_sl.size() >= 2 && right_sl.size() >= 2) {
            std::vector<SliceObs> both = left_sl;
            both.insert(both.end(), right_sl.begin(), right_sl.end());
            if (fit_slices(both, 3, true)) return;
        }
        if (left_sl.size() >= right_sl.size()) {
            if (fit_slices(left_sl, 3, false)) return;
            fit_slices(right_sl, 3, false);
        } else {
            if (fit_slices(right_sl, 3, false)) return;
            fit_slices(left_sl, 3, false);
        }
    };

    // Complementary elevated-pit exit & far-wall drop-off check (for real Robocon2027 L-pit whose
    // 0.11-0.146 m high blocks sit nearly flush with the 0.15 m walls and drop -0.11..-0.15 m
    // down onto the flat arena floor beyond pit_wall_left / pit_wall_bot):
    // Measures the LAST elevated wall-top bin before the cliff shadow (zero occlusion bias!)
    // and confirms continuous flat low floor on BOTH left & right halves beyond the drop.
    auto check_dropoff_exit_edge = [&]() {
        constexpr double kBin = 0.02;
        constexpr double kX0 = 0.40;
        constexpr int kNBins = 70;  // [0.40, 1.80] m — strictly stops before far ramp_10!
        std::vector<float> bin_h[kNBins];
        for (std::size_t i = 0; i < n_pix; ++i) {
            if (!grid.valid[i]) continue;
            const double px = static_cast<double>(grid.px[i]);
            const double py = static_cast<double>(grid.py[i]);
            const double hr = static_cast<double>(grid.h_rel[i]);
            if (px < kX0 || px >= kX0 + kNBins * kBin || std::abs(py) > 0.32 || hr < -0.22 || hr > 0.10) {
                continue;
            }
            const int b = static_cast<int>((px - kX0) / kBin);
            if (b >= 0 && b < kNBins) {
                bin_h[b].push_back(static_cast<float>(hr));
            }
        }
        double bin_med[kNBins];
        bool bin_ok[kNBins];
        for (int b = 0; b < kNBins; ++b) {
            bin_ok[b] = (bin_h[b].size() >= 6);
            if (bin_ok[b]) {
                const std::size_t mid = bin_h[b].size() / 2;
                std::nth_element(bin_h[b].begin(), bin_h[b].begin() + mid, bin_h[b].end());
                bin_med[b] = static_cast<double>(bin_h[b][mid]);
            } else {
                bin_med[b] = 0.0;
            }
        }
        // Track last elevated bed/wall bin (h >= -0.045) immediately before low arena floor (h <= -0.065)
        int hi_count = 0;
        double last_hi_x = -1.0;
        double near_sum = 0.0;
        int near_cnt = 0;
        for (int b = 0; b < kNBins - 8; ++b) {
            if (!bin_ok[b]) continue;
            if (bin_med[b] >= -0.045) {
                last_hi_x = kX0 + (b + 0.5) * kBin;
                ++hi_count;
                near_sum += bin_med[b];
                ++near_cnt;
                continue;
            }
            if (hi_count < 2 || last_hi_x < 0.0 || bin_med[b] > -0.065) {
                continue;
            }
            const double floor_x = kX0 + b * kBin;
            std::vector<double> low_l, low_r;
            low_l.reserve(128);
            low_r.reserve(128);
            for (std::size_t i = 0; i < n_pix; ++i) {
                if (!grid.valid[i]) continue;
                const double px = static_cast<double>(grid.px[i]);
                const double py = static_cast<double>(grid.py[i]);
                const double hr = static_cast<double>(grid.h_rel[i]);
                if (px >= floor_x && px < floor_x + 0.56 && std::abs(py) <= 0.34 &&
                    hr >= -0.21 && hr <= -0.065) {
                    if (py >= 0.0) low_l.push_back(hr);
                    else low_r.push_back(hr);
                }
            }
            if (low_l.size() < 30 || low_r.size() < 30) continue;
            std::sort(low_l.begin(), low_l.end());
            std::sort(low_r.begin(), low_r.end());
            const double spread_l = quantile_sorted(low_l, 0.90) - quantile_sorted(low_l, 0.10);
            const double spread_r = quantile_sorted(low_r, 0.90) - quantile_sorted(low_r, 0.10);
            const double low_med = 0.5 * (quantile_sorted(low_l, 0.50) + quantile_sorted(low_r, 0.50));
            const double near_med = near_sum / static_cast<double>(std::max(1, near_cnt));
            if (spread_l <= 0.055 && spread_r <= 0.055 && (near_med - low_med) >= 0.075) {
                out.far_dropoff_valid = true;
                out.far_dropoff_bg = {last_hi_x, 0.0};
                if (!out.paired_wall_ends && !out.separator_detected) {
                    out.paired_wall_ends = true;
                    out.axis_yaw_bg = out.corridor_valid ? out.corridor_yaw_bg : 0.0;
                    out.far_edge_bg = {last_hi_x, 0.0};
                }
                return;
            }
        }
    };

    detect_corridor_centerline();

    if (n_rough < cfg_.min_rough_windows || rough_area < cfg_.min_rough_area_m2) {
        // Even near the pit exit where flat ground dominates the FOV (and verdict
        // stays kReject so search never false-locks), still report paired exit walls
        // for an active pit traversal if both parallel side walls are visible.
        if (wall_pts.size() >= 60) {
            double y_lo = 1e9, y_hi = -1e9;
            for (const auto& wp : wall_pts) {
                y_lo = std::min(y_lo, wp.y());
                y_hi = std::max(y_hi, wp.y());
            }
            const double y_mid = 0.5 * (y_lo + y_hi);
            // Isolate side-wall strips near +/-0.5*nominal_inner_width so a perpendicular
            // exit curb/end-wall across the centre does not hijack the side-wall PCA.
            std::vector<Eigen::Vector2d> lw, rw, dw;
            for (const auto& wp : wall_pts) {
                const double dy = wp.y() - y_mid;
                if (dy > 0.34 && dy < 0.62) lw.push_back(wp);
                else if (dy < -0.34 && dy > -0.62) rw.push_back(wp);
                else if (std::abs(dy) <= 0.30) dw.push_back(wp);
            }
            Eigen::Vector2d dl(1.0, 0.0), dr(1.0, 0.0), dd(1.0, 0.0);
            const bool okl = pca_dir(lw, dl) && std::abs(dl.x()) > 0.70;
            const bool okr = pca_dir(rw, dr) && std::abs(dr.x()) > 0.70;
            if (okl && okr && std::abs(dl.dot(dr)) > 0.90) {
                const Eigen::Vector2d avg = (dl + dr).normalized();
                const double yaw_w = std::atan2(avg.y(), avg.x());
                if (pca_dir(dw, dd)) {
                    const double ang_deg = std::acos(std::clamp(std::abs(dd.dot(avg)), 0.0, 1.0)) *
                                           (180.0 / 3.14159265358979323846);
                    if (ang_deg >= 28.0 && ang_deg <= 62.0) {
                        out.separator_detected = true;
                    }
                }
                const Eigen::Vector2d u_l(-avg.y(), avg.x());
                double ml = 0.0, mr = 0.0;
                for (const auto& p : lw) ml += p.dot(u_l);
                for (const auto& p : rw) mr += p.dot(u_l);
                ml /= static_cast<double>(lw.size());
                mr /= static_cast<double>(rw.size());
                out.axis_yaw_bg = yaw_w;
                check_paired_wall_ends(yaw_w, 0.5 * (ml + mr));
            }
        }
        check_dropoff_exit_edge();
        out.verdict = EvidenceStatus::kReject;
        return Status::kOk;
    }

    std::sort(rough_vals.begin(), rough_vals.end());
    out.roughness_p90_p10_median_m = quantile_sorted(rough_vals, 0.50);
    out.roughness_p90_p10_p90_m = quantile_sorted(rough_vals, 0.90);

    // Compute rough-zone centroid, principal axis, entrance, and inner width
    Eigen::Vector2d mean_c = Eigen::Vector2d::Zero();
    for (const auto& c : rough_centers) {
        mean_c += c;
    }
    mean_c /= static_cast<double>(n_rough);
    out.rough_center_bg = {mean_c.x(), mean_c.y()};

    // Estimate pit axis from lateral walls (if present) or rough zone bounding box
    double axis_yaw = 0.0;
    if (wall_pts.size() >= 80) {
        // Fit line to side walls on left/right strips, avoiding any perpendicular end wall
        std::vector<Eigen::Vector2d> left_w;
        std::vector<Eigen::Vector2d> right_w;
        std::vector<Eigen::Vector2d> diag_w;
        for (const auto& wp : wall_pts) {
            const double dy = wp.y() - mean_c.y();
            if (dy > 0.34 && dy < 0.64) {
                left_w.push_back(wp);
            } else if (dy < -0.34 && dy > -0.64) {
                right_w.push_back(wp);
            } else if (wp.x() > mean_c.x() + 0.15 && std::abs(dy) <= 0.30) {
                diag_w.push_back(wp);
            }
        }

        Eigen::Vector2d d_left(1.0, 0.0), d_right(1.0, 0.0);
        const bool ok_l = pca_dir(left_w, d_left) && std::abs(d_left.x()) > 0.70;
        const bool ok_r = pca_dir(right_w, d_right) && std::abs(d_right.x()) > 0.70;
        if (ok_l && ok_r && std::abs(d_left.dot(d_right)) > 0.90) {
            Eigen::Vector2d avg = (d_left + d_right).normalized();
            axis_yaw = std::atan2(avg.y(), avg.x());
        } else if (ok_l) {
            axis_yaw = std::atan2(d_left.y(), d_left.x());
        } else if (ok_r) {
            axis_yaw = std::atan2(d_right.y(), d_right.x());
        }

        // Check for ~45 deg diagonal separator inside pit interior
        Eigen::Vector2d d_diag(1.0, 0.0);
        if (pca_dir(diag_w, d_diag)) {
            const Eigen::Vector2d axis_v(std::cos(axis_yaw), std::sin(axis_yaw));
            const double ang_deg = std::acos(std::clamp(std::abs(d_diag.dot(axis_v)), 0.0, 1.0)) *
                                   (180.0 / 3.14159265358979323846);
            if (ang_deg >= 28.0 && ang_deg <= 62.0) {
                out.separator_detected = true;
            }
        }
    }

    const Eigen::Vector2d u_ax(std::cos(axis_yaw), std::sin(axis_yaw));
    const Eigen::Vector2d u_lat(-u_ax.y(), u_ax.x());
    std::vector<double> rs_vals;
    std::vector<double> rt_vals;
    rs_vals.reserve(rough_centers.size());
    rt_vals.reserve(rough_centers.size());
    for (const auto& c : rough_centers) {
        rs_vals.push_back(c.dot(u_ax));
        rt_vals.push_back(c.dot(u_lat));
    }
    std::sort(rs_vals.begin(), rs_vals.end());
    std::sort(rt_vals.begin(), rt_vals.end());
    const double s_ent = quantile_sorted(rs_vals, 0.05) - 0.10;
    const double t_lo = quantile_sorted(rt_vals, 0.05) - 0.10;
    const double t_hi = quantile_sorted(rt_vals, 0.95) + 0.10;
    const double t_mid = 0.5 * (t_lo + t_hi);
    const double est_width = t_hi - t_lo;

    check_paired_wall_ends(axis_yaw, t_mid);
    check_dropoff_exit_edge();

    out.axis_yaw_bg = axis_yaw;
    out.inner_width_m = std::clamp(est_width, 0.40, 1.60);
    Eigen::Vector2d ent_xy = s_ent * u_ax + t_mid * u_lat;

    // When dual-sided parallel walls/silhouette clearly frame the pit corridor,
    // refine axis_yaw_bg, inner_width_m, and entrance lateral center (eliminates L-corner
    // rough-window skew during eastern approach!).
    if (out.corridor_valid && out.corridor_dual_sided) {
        const double cyaw = out.corridor_yaw_bg;
        out.axis_yaw_bg = cyaw;
        out.inner_width_m = std::clamp(out.corridor_width_m - 0.05, 0.40, 1.60);

        // Locate exact elevated entrance curb face when approaching from flat floor
        double x_ent = ent_xy.x();
        constexpr double kFX0 = 0.35;
        constexpr double kFBin = 0.02;
        constexpr int kFNBins = 90;  // [0.35, 2.15] m
        std::vector<float> fbins[kFNBins];
        const double slope = std::tan(cyaw);
        for (std::size_t i = 0; i < n_pix; ++i) {
            if (!grid.valid[i]) continue;
            const double px = static_cast<double>(grid.px[i]);
            const double py = static_cast<double>(grid.py[i]);
            const double hr = static_cast<double>(grid.h_rel[i]);
            if (px < kFX0 || px >= kFX0 + kFNBins * kFBin || hr < -0.05 || hr > 0.22) continue;
            const double y_cor = out.corridor_point_bg[1] + slope * (px - out.corridor_point_bg[0]);
            if (std::abs(py - y_cor) > 0.30) continue;
            const int b = static_cast<int>((px - kFX0) / kFBin);
            if (b >= 0 && b < kFNBins) {
                fbins[b].push_back(static_cast<float>(hr));
            }
        }
        int low_bins = 0;
        for (int b = 0; b < kFNBins; ++b) {
            if (fbins[b].size() < 6) continue;
            const std::size_t mid = fbins[b].size() / 2;
            std::nth_element(fbins[b].begin(), fbins[b].begin() + mid, fbins[b].end());
            const double hm = static_cast<double>(fbins[b][mid]);
            if (hm <= 0.045) {
                ++low_bins;
            } else if (low_bins >= 3 && hm >= 0.075) {
                x_ent = kFX0 + (b + 0.5) * kFBin;
                out.entrance_front_edge_valid = true;
                break;
            }
        }
        const double y_ent = out.corridor_point_bg[1] + slope * (x_ent - out.corridor_point_bg[0]);
        ent_xy = Eigen::Vector2d(x_ent, y_ent);
    }

    out.entrance_bg = {ent_xy.x(), ent_xy.y(), seg.reference_z_bg};

    if (out.inner_width_m < cfg_.inner_width_min_m || out.inner_width_m > cfg_.inner_width_max_m) {
        // Still allow if rough area and walls are very clear (partial FOV near entry)
        // or when standing inside an L-pit corner where the perpendicular arm widens t_hi - t_lo!
        const bool clear_with_walls = (out.walls_detected && rough_area >= 0.35 && out.inner_width_m >= 0.45);
        const bool inside_l_pit_bed = (rough_area >= 0.45 && n_rough >= 40 && out.inner_width_m >= 0.45 && out.inner_width_m <= 1.75);
        if (!clear_with_walls && !inside_l_pit_bed) {
            out.verdict = EvidenceStatus::kReject;
            return Status::kOk;
        }
    }

    out.verdict = EvidenceStatus::kPass;
    out.confidence = std::clamp(
        0.55 + 0.20 * std::min(1.0, rough_area / 0.50) + (out.walls_detected ? 0.18 : 0.0),
        0.0, 0.98);
    return Status::kOk;
}

}  // namespace quad_nav_core
