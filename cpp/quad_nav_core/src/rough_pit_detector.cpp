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

    out.axis_yaw_bg = axis_yaw;
    out.inner_width_m = std::clamp(est_width, 0.40, 1.60);
    const Eigen::Vector2d ent_xy = s_ent * u_ax + t_mid * u_lat;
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
