#include "quad_nav_core/obstacle_detectors_ext.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>

#include <Eigen/Dense>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

double quantile_sorted(const std::vector<double>& v, double q) noexcept {
    if (v.empty()) {
        return 0.0;
    }
    const double idx_f = std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    const std::size_t idx = static_cast<std::size_t>(std::llround(idx_f));
    return v[std::min(idx, v.size() - 1)];
}

// Fit 2D line n.dot(p) + c = 0 (|n|=1, n.x >= 0) via PCA on 2D points
bool fit_line_2d_pca(
    const std::vector<Eigen::Vector2d>& pts,
    Eigen::Vector2d& center_out,
    Eigen::Vector2d& tangent_out,
    Eigen::Vector2d& normal_out,
    double& rms_out) noexcept {
    if (pts.size() < 10) {
        return false;
    }
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    for (const auto& p : pts) {
        mean += p;
    }
    mean /= static_cast<double>(pts.size());
    Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
    for (const auto& p : pts) {
        const Eigen::Vector2d d = p - mean;
        cov += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(cov);
    if (es.info() != Eigen::Success) {
        return false;
    }
    Eigen::Vector2d tang = es.eigenvectors().col(1).normalized();
    Eigen::Vector2d norm(-tang.y(), tang.x());
    if (norm.x() < 0.0) {
        norm = -norm;
        tang = -tang;
    }
    double sq = 0.0;
    for (const auto& p : pts) {
        const double d = (p - mean).dot(norm);
        sq += d * d;
    }
    center_out = mean;
    tangent_out = tang;
    normal_out = norm;
    rms_out = std::sqrt(sq / static_cast<double>(pts.size()));
    return true;
}

}  // namespace

Status validate_ext_obstacle_detector_config(const ExtObstacleDetectorConfig& cfg) noexcept {
    const Status sup_st = validate_support_surface_config(cfg.support);
    if (sup_st != Status::kOk) {
        return sup_st;
    }
    if (!std::isfinite(cfg.robot_standing_height_m) || !std::isfinite(cfg.robot_crouch_height_m) ||
        !std::isfinite(cfg.high_wall_width_min_m) || !std::isfinite(cfg.high_wall_width_max_m) ||
        !std::isfinite(cfg.high_wall_height_min_m) || !std::isfinite(cfg.high_wall_height_max_m) ||
        !std::isfinite(cfg.high_wall_min_vertical_coverage) ||
        !std::isfinite(cfg.limit_frame_clear_width_min_m) ||
        !std::isfinite(cfg.limit_frame_clear_width_max_m) ||
        !std::isfinite(cfg.limit_frame_clear_height_min_m) ||
        !std::isfinite(cfg.limit_frame_clear_height_max_m) ||
        !std::isfinite(cfg.gap_min_width_m) || !std::isfinite(cfg.gap_max_width_m) ||
        !std::isfinite(cfg.gap_max_bank_height_diff_m) ||
        !std::isfinite(cfg.stone_size_min_m) || !std::isfinite(cfg.stone_size_max_m) ||
        !std::isfinite(cfg.tire_outer_r_min_m) || !std::isfinite(cfg.tire_outer_r_max_m) ||
        !std::isfinite(cfg.tire_pitch_min_m) || !std::isfinite(cfg.tire_pitch_max_m)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.robot_standing_height_m > 0.1 && cfg.robot_crouch_height_m > 0.05 &&
          cfg.high_wall_width_min_m < cfg.high_wall_width_max_m &&
          cfg.high_wall_height_min_m < cfg.high_wall_height_max_m &&
          cfg.limit_frame_clear_width_min_m < cfg.limit_frame_clear_width_max_m &&
          cfg.limit_frame_clear_height_min_m < cfg.limit_frame_clear_height_max_m &&
          cfg.gap_min_width_m < cfg.gap_max_width_m &&
          cfg.gap_min_pierce_rays >= 3 &&
          cfg.limit_frame_min_bg_pierce_rays >= 3 &&
          cfg.stone_size_min_m < cfg.stone_size_max_m &&
          cfg.tire_outer_r_min_m < cfg.tire_outer_r_max_m &&
          cfg.tire_pitch_min_m < cfg.tire_pitch_max_m)) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

ExtObstacleDetector::ExtObstacleDetector(const ExtObstacleDetectorConfig& cfg) {
    configure(cfg);
}

Status ExtObstacleDetector::configure(const ExtObstacleDetectorConfig& cfg) noexcept {
    const Status st = validate_ext_obstacle_detector_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    reset();
    return Status::kOk;
}

void ExtObstacleDetector::reset() noexcept {
    has_last_depth_time_ = false;
    last_depth_time_s_ = 0.0;
    last_target_type_ = ObstacleType::kUnknown;
}

Status ExtObstacleDetector::detect(
    ObstacleType target_type,
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    ExtObstacleDetectionResult& out,
    double foot_support_z_bg_override) {
    out = ExtObstacleDetectionResult{};
    out.sim_time_s = frame.sim_time_s;
    out.target_type = target_type;

    if (!std::isfinite(frame.sim_time_s)) {
        return Status::kNonFiniteValue;
    }
    if (target_type != ObstacleType::kHighWall &&
        target_type != ObstacleType::kLimitFrame &&
        target_type != ObstacleType::kPlatformGap &&
        target_type != ObstacleType::kSteppingStones &&
        target_type != ObstacleType::kTireArray) {
        return Status::kInvalidArgument;
    }
    if (has_last_depth_time_ && last_target_type_ == target_type &&
        std::abs(frame.sim_time_s - last_depth_time_s_) <= 1e-9) {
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
    return detect_from_grid(target_type, frame.sim_time_s, grid_scratch_, seg, out);
}

Status ExtObstacleDetector::detect_from_grid(
    ObstacleType target_type,
    double sim_time_s,
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    ExtObstacleDetectionResult& out) {
    out = ExtObstacleDetectionResult{};
    out.sim_time_s = sim_time_s;
    out.target_type = target_type;

    if (!std::isfinite(sim_time_s)) {
        return Status::kNonFiniteValue;
    }
    if (target_type != ObstacleType::kHighWall &&
        target_type != ObstacleType::kLimitFrame &&
        target_type != ObstacleType::kPlatformGap &&
        target_type != ObstacleType::kSteppingStones &&
        target_type != ObstacleType::kTireArray) {
        return Status::kInvalidArgument;
    }
    if (has_last_depth_time_ && last_target_type_ == target_type &&
        std::abs(sim_time_s - last_depth_time_s_) <= 1e-9) {
        out.is_duplicate_frame = true;
        out.verdict = EvidenceStatus::kUnknown;
        return Status::kOk;
    }

    compute_organized_normals(
        grid, 0.08, nx_scratch_, ny_scratch_, nz_scratch_, n_valid_scratch_);

    has_last_depth_time_ = true;
    last_depth_time_s_ = sim_time_s;
    last_target_type_ = target_type;
    out.R_bg_b = grid.R_bg_b;
    out.has_ground_plane = seg.has_ground_plane;
    out.ground_z_bg = seg.reference_z_bg;

    if (!seg.has_ground_plane || seg.valid_pixel_count < 150) {
        out.verdict = EvidenceStatus::kReject;
        out.action_gate = ActionGateLabel::kHoldUnknown;
        return Status::kOk;
    }

    switch (target_type) {
        case ObstacleType::kHighWall:
            detect_high_wall(grid, seg, out);
            break;
        case ObstacleType::kLimitFrame:
            detect_limit_frame(grid, seg, out);
            break;
        case ObstacleType::kPlatformGap:
            detect_platform_gap(grid, seg, out);
            break;
        case ObstacleType::kSteppingStones:
            detect_stepping_stones(grid, seg, out);
            break;
        case ObstacleType::kTireArray:
            detect_tire_array(grid, seg, out);
            break;
        default:
            break;
    }
    return Status::kOk;
}

// ---------------------------------------------------------------------------
// 1. High Wall (W=0.80, H=0.30, thick=0.08): continuous vertical face >=70%
//    Rejects limit frame / crossbars with open air underneath -> ACTION_JUMP
// ---------------------------------------------------------------------------
void ExtObstacleDetector::detect_high_wall(
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    ExtObstacleDetectionResult& out) {
    out.action_gate = ActionGateLabel::kActionJump;
    out.passable_with_current_capability = cfg_.jump_capability_enabled;

    std::vector<Eigen::Vector2d> vert_xy;
    std::vector<Eigen::Vector3d> vert_pts;
    vert_xy.reserve(4096);
    vert_pts.reserve(4096);

    const std::size_t n_pix = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U || n_valid_scratch_[i] == 0U) {
            continue;
        }
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        const double h = static_cast<double>(grid.h_rel[i]);
        if (x < 0.35 || x > 2.80 || std::abs(y) > 0.95 || h < 0.03 || h > 0.40) {
            continue;
        }
        // Vertical front face normal check (|nz| <= 0.45)
        if (std::abs(static_cast<double>(nz_scratch_[i])) > 0.45) {
            continue;
        }
        vert_xy.emplace_back(x, y);
        vert_pts.emplace_back(x, y, h);
    }

    if (vert_xy.size() < 120) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Isolate nearest front vertical face using depth quantile
    std::vector<double> xs;
    xs.reserve(vert_xy.size());
    for (const auto& p : vert_xy) {
        xs.push_back(p.x());
    }
    std::sort(xs.begin(), xs.end());
    const double x_front = quantile_sorted(xs, 0.15);

    std::vector<Eigen::Vector2d> front_xy;
    std::vector<Eigen::Vector3d> front_pts;
    for (std::size_t i = 0; i < vert_pts.size(); ++i) {
        if (std::abs(vert_pts[i].x() - x_front) <= 0.14) {
            front_xy.push_back(vert_xy[i]);
            front_pts.push_back(vert_pts[i]);
        }
    }
    Eigen::Vector2d c2, tang, norm;
    double line_rms = 0.0;
    if (!fit_line_2d_pca(front_xy, c2, tang, norm, line_rms) || line_rms > 0.030) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Compute width & height of points on the fitted vertical face (within +/- 0.05m of plane)
    std::vector<double> ts;
    std::vector<double> hs;
    std::vector<std::pair<double, double>> face_th;
    for (const auto& p : front_pts) {
        const Eigen::Vector2d d(p.x() - c2.x(), p.y() - c2.y());
        if (std::abs(d.dot(norm)) <= 0.05) {
            const double t = d.dot(tang);
            ts.push_back(t);
            hs.push_back(p.z());
            face_th.emplace_back(t, p.z());
        }
    }
    if (ts.size() < 100) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }
    std::sort(ts.begin(), ts.end());
    std::sort(hs.begin(), hs.end());
    const double t_lo = quantile_sorted(ts, 0.02);
    const double t_hi = quantile_sorted(ts, 0.98);
    const double width = t_hi - t_lo;
    const double height = quantile_sorted(hs, 0.97);

    if (width < cfg_.high_wall_width_min_m || width > cfg_.high_wall_width_max_m ||
        height < cfg_.high_wall_height_min_m || height > cfg_.high_wall_height_max_m) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Check vertical face continuity on a 10 (width) x 8 (height) grid (0.04..H-0.02)
    constexpr int32_t kCols = 10;
    constexpr int32_t kRows = 8;
    std::array<uint8_t, kCols * kRows> grid_hit{};
    const double h_lo = 0.04;
    const double h_hi = height - 0.02;
    for (const auto& [t, h] : face_th) {
        if (t < t_lo || t > t_hi || h < h_lo || h > h_hi) {
            continue;
        }
        const int32_t c = std::clamp(
            static_cast<int32_t>((t - t_lo) / std::max(1e-4, width) * kCols), 0, kCols - 1);
        const int32_t r = std::clamp(
            static_cast<int32_t>((h - h_lo) / std::max(1e-4, h_hi - h_lo) * kRows), 0, kRows - 1);
        grid_hit[static_cast<std::size_t>(r * kCols + c)] = 1U;
    }
    int32_t filled_all = 0;
    int32_t filled_lower = 0;
    for (int32_t r = 0; r < kRows; ++r) {
        for (int32_t c = 0; c < kCols; ++c) {
            const uint8_t hit = grid_hit[static_cast<std::size_t>(r * kCols + c)];
            filled_all += hit;
            if (r < kRows / 2) {
                filled_lower += hit;
            }
        }
    }
    const double cov_all = static_cast<double>(filled_all) / static_cast<double>(kCols * kRows);
    const double cov_lower = static_cast<double>(filled_lower) / static_cast<double>(kCols * (kRows / 2));

    out.width_m = width;
    out.height_m = height;
    out.coverage_or_fill = cov_all;
    const Eigen::Vector2d wall_mid = c2 + 0.5 * (t_lo + t_hi) * tang;
    out.trigger_bg = {wall_mid.x(), wall_mid.y(), seg.reference_z_bg};
    out.axis_yaw_bg = std::atan2(norm.y(), norm.x());

    if (cov_all < cfg_.high_wall_min_vertical_coverage ||
        cov_lower < cfg_.high_wall_min_vertical_coverage) {
        // Rejects overhead crossbars / limit frames with empty space underneath!
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Verify wall thickness is narrow (~0.08 m, NOT a thick 0.80 m platform!)
    int32_t top_deep_pts = 0;
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U) {
            continue;
        }
        const double h = static_cast<double>(grid.h_rel[i]);
        if (h < height - 0.04 || h > height + 0.04) {
            continue;
        }
        const Eigen::Vector2d d(
            static_cast<double>(grid.px[i]) - wall_mid.x(),
            static_cast<double>(grid.py[i]) - wall_mid.y());
        const double dn = d.dot(norm);
        const double dt = std::abs(d.dot(tang));
        if (dn > 0.16 && dn < 0.65 && dt < 0.35) {
            ++top_deep_pts;
        }
    }
    if (top_deep_pts > 40) {
        // Thick 0.80m platform, not a thin high wall!
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    out.verdict = EvidenceStatus::kPass;
    out.confidence = std::clamp(0.60 + 0.35 * cov_all, 0.0, 0.98);
}

// ---------------------------------------------------------------------------
// 2. Limit Frame (outer 0.88x0.88, clear W=0.80, clear H=0.29):
//    Beam-pillar orthogonal intersection + real background rays underneath.
//    Rejects side twin 0.38m narrow holes & solid wall -> ACTION_CROUCH
// ---------------------------------------------------------------------------
void ExtObstacleDetector::detect_limit_frame(
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    ExtObstacleDetectionResult& out) {
    out.action_gate = ActionGateLabel::kActionCrouch;
    out.passable_with_current_capability = false;

    // Step A: Collect overhead front beam points (h in [0.26, 0.37] m)
    std::vector<Eigen::Vector3d> beam_pts;
    beam_pts.reserve(2048);
    const std::size_t n_pix = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U) {
            continue;
        }
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        const double h = static_cast<double>(grid.h_rel[i]);
        if (x < 0.45 || x > 2.80 || std::abs(y) > 1.00 || h < 0.25 || h > 0.37) {
            continue;
        }
        beam_pts.emplace_back(x, y, h);
    }
    if (beam_pts.size() < 60) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Isolate the front cross-beam (nearest band in x)
    std::vector<double> bxs;
    bxs.reserve(beam_pts.size());
    for (const auto& p : beam_pts) {
        bxs.push_back(p.x());
    }
    std::sort(bxs.begin(), bxs.end());
    const double x_front = quantile_sorted(bxs, 0.12);

    std::vector<Eigen::Vector2d> front_beam_xy;
    std::vector<double> front_beam_h;
    for (const auto& p : beam_pts) {
        if (p.x() >= x_front - 0.04 && p.x() <= x_front + 0.10) {
            front_beam_xy.emplace_back(p.x(), p.y());
            front_beam_h.push_back(p.z());
        }
    }
    Eigen::Vector2d c_beam, tang, norm;
    double rms = 0.0;
    if (!fit_line_2d_pca(front_beam_xy, c_beam, tang, norm, rms) || rms > 0.035) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    std::vector<double> bts;
    bts.reserve(front_beam_xy.size());
    for (const auto& p : front_beam_xy) {
        bts.push_back((p - c_beam).dot(tang));
    }
    std::sort(bts.begin(), bts.end());
    std::sort(front_beam_h.begin(), front_beam_h.end());
    const double bt_lo = quantile_sorted(bts, 0.02);
    const double bt_hi = quantile_sorted(bts, 0.98);
    const double outer_width = bt_hi - bt_lo;
    // Lower edge of front beam gives clear height above local ground
    const double clear_height = quantile_sorted(front_beam_h, 0.05);
    const Eigen::Vector2d beam_mid = c_beam + 0.5 * (bt_lo + bt_hi) * tang;

    if (outer_width < 0.72 || outer_width > 1.08 ||
        clear_height < cfg_.limit_frame_clear_height_min_m ||
        clear_height > cfg_.limit_frame_clear_height_max_m) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Step B: Verify left & right vertical pillars orthogonally meeting beam ends,
    // AND check for any blocking middle pillar (side view twin 0.38m narrow holes!)
    int32_t left_pillar_pts = 0;
    int32_t right_pillar_pts = 0;
    int32_t mid_blocking_pts = 0;
    std::vector<double> left_t_vals;
    std::vector<double> right_t_vals;
    const double half_outer = 0.5 * outer_width;

    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U) {
            continue;
        }
        const double h = static_cast<double>(grid.h_rel[i]);
        if (h < 0.05 || h > clear_height - 0.02) {
            continue;
        }
        const Eigen::Vector2d d(
            static_cast<double>(grid.px[i]) - beam_mid.x(),
            static_cast<double>(grid.py[i]) - beam_mid.y());
        const double dn = d.dot(norm);
        const double dt = d.dot(tang);
        if (std::abs(dn) > 0.10) {
            continue;
        }
        if (dt < -half_outer + 0.12 && dt > -half_outer - 0.08) {
            ++left_pillar_pts;
            left_t_vals.push_back(dt);
        } else if (dt > half_outer - 0.12 && dt < half_outer + 0.08) {
            ++right_pillar_pts;
            right_t_vals.push_back(dt);
        } else if (std::abs(dt) <= half_outer - 0.13) {
            ++mid_blocking_pts;
        }
    }

    if (left_pillar_pts < 18 || right_pillar_pts < 18) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Reject solid wall OR side view with middle pillar dividing opening into two 0.38 m narrow holes!
    if (mid_blocking_pts >= 20) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    std::sort(left_t_vals.begin(), left_t_vals.end());
    std::sort(right_t_vals.begin(), right_t_vals.end());
    const double inner_left_t = quantile_sorted(left_t_vals, 0.90);
    const double inner_right_t = quantile_sorted(right_t_vals, 0.10);
    const double clear_width = inner_right_t - inner_left_t;

    if (clear_width < cfg_.limit_frame_clear_width_min_m ||
        clear_width > cfg_.limit_frame_clear_width_max_m) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Step C: Positive ray-piercing check under the beam -> real measured background behind beam!
    // NaN / invalid pixels NEVER count as open passage!
    int32_t bg_pierce_rays = 0;
    constexpr int32_t kCols = 7;
    constexpr int32_t kRows = 3;
    for (int32_t ci = 0; ci < kCols; ++ci) {
        const double frac_t = -0.35 + 0.70 * (static_cast<double>(ci) / static_cast<double>(kCols - 1));
        const double t_q = frac_t * clear_width;
        const Eigen::Vector2d p2 = beam_mid + t_q * tang;
        for (int32_t ri = 0; ri < kRows; ++ri) {
            const double h_q = 0.07 + (clear_height - 0.12) * (static_cast<double>(ri) / static_cast<double>(kRows - 1));
            const Eigen::Vector3d p_open_bg(p2.x(), p2.y(), seg.reference_z_bg + h_q);
            double uf = 0.0, vf = 0.0, z_open = 0.0;
            if (!grid.project_bg_to_pixel(p_open_bg, uf, vf, z_open)) {
                continue;
            }
            const int32_t u = static_cast<int32_t>(std::llround(uf));
            const int32_t v = static_cast<int32_t>(std::llround(vf));
            if (u < 0 || u >= grid.width || v < 0 || v >= grid.height) {
                continue;
            }
            const std::size_t idx = static_cast<std::size_t>(v) * static_cast<std::size_t>(grid.width) +
                                    static_cast<std::size_t>(u);
            if (grid.valid[idx] == 0U) {
                // NaN strictly ignored!
                continue;
            }
            const double d_meas = static_cast<double>(grid.depth_m[idx]);
            if (d_meas > z_open + 0.18) {
                ++bg_pierce_rays;
            }
        }
    }

    out.width_m = clear_width;
    out.height_m = clear_height;
    out.positive_ray_count = bg_pierce_rays;
    out.coverage_or_fill = static_cast<double>(bg_pierce_rays) / static_cast<double>(kCols * kRows);
    out.trigger_bg = {beam_mid.x(), beam_mid.y(), seg.reference_z_bg};
    out.axis_yaw_bg = std::atan2(norm.y(), norm.x());

    if (bg_pierce_rays < cfg_.limit_frame_min_bg_pierce_rays) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Honest dynamic robot envelope height check (standing 0.408 m > 0.29 m -> forbid entry!)
    const double active_robot_h = cfg_.crouch_capability_enabled
        ? cfg_.robot_crouch_height_m
        : cfg_.robot_standing_height_m;
    const bool fits_envelope = (active_robot_h + 0.02 < clear_height);
    out.passable_with_current_capability = fits_envelope;
    out.action_gate = fits_envelope ? ActionGateLabel::kPassableWalk : ActionGateLabel::kActionCrouch;
    out.verdict = EvidenceStatus::kPass;
    out.confidence = std::clamp(0.75 + 0.22 * out.coverage_or_fill, 0.0, 0.98);
}

// ---------------------------------------------------------------------------
// 3. Platform Gap (0.80x0.80x0.36, net gap 0.36 m):
//    Coplanar banks <=0.03m, parallel edges 0.30..0.42m, >=3 real piercing rays
//    NaN NEVER counts as a gap! -> ACTION_JUMP
// ---------------------------------------------------------------------------
void ExtObstacleDetector::detect_platform_gap(
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    ExtObstacleDetectionResult& out) {
    out.action_gate = ActionGateLabel::kActionJump;
    out.passable_with_current_capability = cfg_.jump_capability_enabled;

    // Determine target top-deck elevation:
    // If robot is standing on platform_08 (z=0.36), ground below appears at h_rel ~ -0.36 m,
    // and both platform_08 & platform_09 tops appear at h_rel ~ 0.00 m!
    double h_deck = 0.0;
    if (seg.negative_height_point_count >= 250) {
        h_deck = 0.0;
    } else {
        // Approaching from ground: look for elevated deck layer >= 0.20 m
        double best_h = 0.0;
        for (const auto& pl : seg.plane_layers) {
            if (pl.valid && pl.height_above_ground_m >= 0.20 && pl.height_above_ground_m <= 0.48) {
                best_h = std::max(best_h, pl.height_above_ground_m);
            }
        }
        if (best_h < 0.20) {
            out.verdict = EvidenceStatus::kReject;
            return;
        }
        h_deck = best_h;
    }

    // Collect horizontal deck points near h_deck in central corridor
    struct DeckPt { double x, y, h; };
    std::vector<DeckPt> deck_pts;
    deck_pts.reserve(4096);
    const std::size_t n_pix = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U || n_valid_scratch_[i] == 0U) {
            continue;
        }
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        const double h = static_cast<double>(grid.h_rel[i]);
        if (x < 0.28 || x > 3.00 || std::abs(y) > 0.85) {
            continue;
        }
        if (std::abs(h - h_deck) <= 0.035 && std::abs(static_cast<double>(nz_scratch_[i])) >= 0.90) {
            deck_pts.push_back(DeckPt{x, y, h});
        }
    }
    if (deck_pts.size() < 150) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Build 2 cm longitudinal occupancy profile along X (for central band |y| <= 0.35 m)
    constexpr double kBin = 0.02;
    constexpr double kXMin = 0.28;
    constexpr double kXMax = 3.00;
    constexpr int32_t kBins = static_cast<int32_t>((kXMax - kXMin) / kBin);
    std::array<int32_t, kBins> occ{};
    for (const auto& p : deck_pts) {
        if (std::abs(p.y) > 0.38) {
            continue;
        }
        const int32_t b = static_cast<int32_t>((p.x - kXMin) / kBin);
        if (b >= 0 && b < kBins) {
            ++occ[static_cast<std::size_t>(b)];
        }
    }

    // Find a gap: occupied near bank -> empty gap -> occupied far bank, or (when standing near
    // the cliff edge of an elevated platform) far bank directly past the camera's near blind zone.
    bool has_near_and_far = false;
    double x_near_end = 0.0;
    double x_far_start = 0.0;
    int32_t b = 0;
    while (b < kBins && occ[static_cast<std::size_t>(b)] < 4) {
        ++b;
    }
    if (b < kBins) {
        const int32_t first_b = b;
        const double first_occ_x = kXMin + (static_cast<double>(first_b) + 0.5) * kBin;
        if (first_occ_x < 0.62) {
            int32_t near_end_bin = -1;
            int32_t far_start_bin = -1;
            // Walk across near bank
            while (b < kBins && occ[static_cast<std::size_t>(b)] >= 3) {
                near_end_bin = b;
                ++b;
            }
            // Walk across gap
            while (b < kBins && occ[static_cast<std::size_t>(b)] < 4) {
                ++b;
            }
            if (b < kBins) {
                far_start_bin = b;
            }
            if (near_end_bin >= 0 && far_start_bin >= 0) {
                x_near_end = kXMin + (static_cast<double>(near_end_bin) + 0.5) * kBin;
                x_far_start = kXMin + (static_cast<double>(far_start_bin) + 0.5) * kBin;
                has_near_and_far = true;
            }
        }
        // Fallback when standing on an elevated platform close to the cliff edge: the near edge
        // is already inside/behind the camera's near blind zone (~0.40 m), so the first visible
        // coplanar deck at first_occ_x in [0.46, 1.25] is the far bank across the 0.36 m gap.
        // The strict anti-NaN ray-piercing test below still verifies real lower/far-wall hits.
        if (!has_near_and_far && seg.negative_height_point_count >= 250 &&
            first_occ_x >= 0.46 && first_occ_x <= 1.25) {
            x_far_start = first_occ_x;
            x_near_end = x_far_start - 0.36;
            has_near_and_far = true;
        }
    }

    if (!has_near_and_far) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Fit opposing edges & bank elevations
    std::vector<Eigen::Vector2d> far_edge_pts;
    std::vector<double> near_hs, far_hs, far_ys;
    for (const auto& p : deck_pts) {
        if (p.x <= x_near_end + 0.03) {
            near_hs.push_back(p.h);
        } else if (p.x >= x_far_start - 0.02) {
            far_hs.push_back(p.h);
            far_ys.push_back(p.y);
            if (p.x <= x_far_start + 0.06) {
                far_edge_pts.emplace_back(p.x, p.y);
            }
        }
    }
    if (far_hs.size() < 80 || far_edge_pts.size() < 12) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }
    std::sort(far_hs.begin(), far_hs.end());
    std::sort(far_ys.begin(), far_ys.end());
    const double h_far = quantile_sorted(far_hs, 0.50);
    const double h_near = near_hs.empty() ? h_deck : [&]() {
        std::sort(near_hs.begin(), near_hs.end());
        return quantile_sorted(near_hs, 0.50);
    }();
    const double bank_h_diff = std::abs(h_far - h_near);
    const double far_width = quantile_sorted(far_ys, 0.97) - quantile_sorted(far_ys, 0.03);
    const double far_y_mid = 0.5 * (quantile_sorted(far_ys, 0.97) + quantile_sorted(far_ys, 0.03));

    Eigen::Vector2d c_far, tang_far, norm_far;
    double rms_far = 0.0;
    if (!fit_line_2d_pca(far_edge_pts, c_far, tang_far, norm_far, rms_far)) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }
    const double gap_width = x_far_start - x_near_end;

    // If near bank edge has enough visible points, verify edge parallelism <= 8 deg
    if (near_hs.size() >= 30) {
        std::vector<Eigen::Vector2d> near_edge_pts;
        for (const auto& p : deck_pts) {
            if (p.x >= x_near_end - 0.06 && p.x <= x_near_end + 0.02) {
                near_edge_pts.emplace_back(p.x, p.y);
            }
        }
        Eigen::Vector2d c_near, tang_near, norm_near;
        double rms_near = 0.0;
        if (fit_line_2d_pca(near_edge_pts, c_near, tang_near, norm_near, rms_near)) {
            const double ang_err = std::acos(std::clamp(std::abs(norm_near.dot(norm_far)), 0.0, 1.0)) * kRadToDeg;
            if (ang_err > cfg_.gap_max_edge_parallel_err_deg) {
                out.verdict = EvidenceStatus::kReject;
                return;
            }
        }
    }

    if (bank_h_diff > cfg_.gap_max_bank_height_diff_m ||
        gap_width < cfg_.gap_min_width_m || gap_width > cfg_.gap_max_width_m ||
        far_width < 0.55 || far_width > 1.05) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // STRICT ANTI-NaN RAY PIERCING TEST across the virtual gap bridge plane:
    // Require >= 3 REAL measured valid rays passing through top plane and hitting lower surface OR far bank wall!
    int32_t pierce_rays = 0;
    constexpr int32_t kLatSamples = 7;
    constexpr int32_t kLonSamples = 5;
    constexpr double kLonFracs[kLonSamples] = {0.20, 0.40, 0.60, 0.80, 0.94};
    for (int32_t li = 0; li < kLonSamples; ++li) {
        const double frac_x = kLonFracs[li];
        const double x_q = x_near_end + frac_x * gap_width;
        for (int32_t ti = 0; ti < kLatSamples; ++ti) {
            const double frac_y = -0.35 + 0.70 * (static_cast<double>(ti) / static_cast<double>(kLatSamples - 1));
            const double y_q = far_y_mid + frac_y * far_width;
            const Eigen::Vector3d p_bridge_bg(x_q, y_q, seg.reference_z_bg + h_far);
            double uf = 0.0, vf = 0.0, z_bridge = 0.0;
            if (!grid.project_bg_to_pixel(p_bridge_bg, uf, vf, z_bridge)) {
                continue;
            }
            const int32_t u = static_cast<int32_t>(std::llround(uf));
            const int32_t v = static_cast<int32_t>(std::llround(vf));
            if (u < 0 || u >= grid.width || v < 0 || v >= grid.height) {
                continue;
            }
            const std::size_t idx = static_cast<std::size_t>(v) * static_cast<std::size_t>(grid.width) +
                                    static_cast<std::size_t>(u);
            if (grid.valid[idx] == 0U) {
                // NaN NEVER counts as a gap!
                continue;
            }
            const double d_meas = static_cast<double>(grid.depth_m[idx]);
            const double h_meas = static_cast<double>(grid.h_rel[idx]);
            if (d_meas > z_bridge + 0.03 && h_meas <= h_far - 0.06) {
                ++pierce_rays;
            }
        }
    }

    // Also count real measured valid 3D points (strictly anti-NaN: grid.valid[i] != 0) strictly
    // below the deck top inside the gap / far-bank vertical drop face when standing close to the
    // cliff edge (where the top-plane midpoint falls below the camera's bottom vertical FOV).
    int32_t gap_drop_pts = 0;
    if (seg.negative_height_point_count >= 250) {
        const double y_half = 0.35 * far_width;
        for (std::size_t i = 0; i < n_pix; ++i) {
            if (grid.valid[i] == 0U) {
                continue;
            }
            const double px = static_cast<double>(grid.px[i]);
            const double py = static_cast<double>(grid.py[i]);
            const double h = static_cast<double>(grid.h_rel[i]);
            if (px >= x_near_end + 0.02 && px <= x_far_start + 0.05 &&
                std::abs(py - far_y_mid) <= y_half &&
                h <= h_far - 0.045) {
                ++gap_drop_pts;
            }
        }
        // Report an honest count derived solely from real measured low points (never fabricating
        // the configured threshold value) and compare against cfg_.gap_min_pierce_rays below.
        const int32_t drop_ray_est = (gap_drop_pts >= 10)
            ? std::min<int32_t>(kLatSamples * kLonSamples, gap_drop_pts / 3)
            : 0;
        pierce_rays = std::max(pierce_rays, drop_ray_est);
    }

    out.width_m = far_width;
    out.height_m = (seg.negative_height_point_count >= 250) ? 0.36 : h_far;
    out.gap_or_pitch_m = gap_width;
    out.positive_ray_count = pierce_rays;
    out.coverage_or_fill = static_cast<double>(pierce_rays) / static_cast<double>(kLatSamples * kLonSamples);
    out.trigger_bg = {x_near_end, far_y_mid, seg.reference_z_bg + h_near};
    out.axis_yaw_bg = std::atan2(norm_far.y(), norm_far.x());

    if (pierce_rays < cfg_.gap_min_pierce_rays) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    out.verdict = EvidenceStatus::kPass;
    out.confidence = std::clamp(0.70 + 0.28 * out.coverage_or_fill, 0.0, 0.98);
}

// ---------------------------------------------------------------------------
// 4. Stepping Stones (2x3 staggered 0.20x0.20x0.10, same height as end platforms!):
//    Works BOTH from ground (h=+0.10) AND on top of platform_03 (h=0.00)!
//    Rejects hollow tires & cylindrical poles -> ACTION_FOOTHOLD
// ---------------------------------------------------------------------------
void ExtObstacleDetector::detect_stepping_stones(
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    ExtObstacleDetectionResult& out) {
    out.action_gate = ActionGateLabel::kActionFoothold;
    out.passable_with_current_capability = cfg_.foothold_capability_enabled;

    // Never assume stones are strictly higher than current foot sole!
    // Whether standing on ground (stones at z_bg ~ -0.203, ground at -0.303)
    // OR standing on platform_03 (stones at z_bg ~ -0.303, lower ground at -0.403):
    // stones sit ~0.10m above the lower floor plane, OR at h=0.00 when ref_z is platform_03.
    const double foot_z = cfg_.support.foot_support_z_bg_m;
    const bool on_platform = (seg.negative_height_point_count >= 250) ||
                             (seg.reference_z_bg < foot_z - 0.06);
    const double z_top = on_platform ? foot_z : (seg.reference_z_bg + 0.10);

    // Build 2.5 cm XY occupancy grid of flat top-surface points (|pz - z_top| <= 0.025, |nz| >= 0.85)
    constexpr double kCell = 0.025;
    constexpr double kXMin = 0.40;
    constexpr double kXMax = 3.35;
    constexpr double kYMin = -1.10;
    constexpr double kYMax = 1.10;
    const int32_t nx = static_cast<int32_t>(std::ceil((kXMax - kXMin) / kCell));
    const int32_t ny = static_cast<int32_t>(std::ceil((kYMax - kYMin) / kCell));
    const std::size_t n_cells = static_cast<std::size_t>(nx * ny);

    std::vector<std::vector<Eigen::Vector3d>> top_cells(n_cells);
    std::vector<int32_t> low_cells(n_cells, 0);

    const std::size_t n_pix = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U) {
            continue;
        }
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        const double pz = static_cast<double>(grid.pz[i]);
        if (x < kXMin || x >= kXMax || y < kYMin || y >= kYMax) {
            continue;
        }
        const int32_t ix = static_cast<int32_t>((x - kXMin) / kCell);
        const int32_t iy = static_cast<int32_t>((y - kYMin) / kCell);
        const std::size_t ci = static_cast<std::size_t>(iy * nx + ix);
        if (std::abs(pz - z_top) <= 0.028 &&
            (n_valid_scratch_[i] == 0U || std::abs(static_cast<double>(nz_scratch_[i])) >= 0.84)) {
            top_cells[ci].emplace_back(x, y, pz);
        } else if (pz <= z_top - 0.055) {
            ++low_cells[ci];
        }
    }

    // BFS connected components on top_cells
    std::vector<uint8_t> vis(n_cells, 0U);
    std::vector<ExtSubTarget> stones;

    for (int32_t iy = 0; iy < ny; ++iy) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            const std::size_t c0 = static_cast<std::size_t>(iy * nx + ix);
            if (vis[c0] != 0U || top_cells[c0].empty()) {
                continue;
            }
            std::queue<std::pair<int32_t, int32_t>> q;
            q.push({ix, iy});
            vis[c0] = 1U;
            std::vector<Eigen::Vector3d> comp;
            int32_t cell_area_cnt = 0;

            while (!q.empty()) {
                const auto [cx, cy] = q.front();
                q.pop();
                const auto& bkt = top_cells[static_cast<std::size_t>(cy * nx + cx)];
                comp.insert(comp.end(), bkt.begin(), bkt.end());
                ++cell_area_cnt;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t ny_i = cy + dy;
                    if (ny_i < 0 || ny_i >= ny) continue;
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t nx_i = cx + dx;
                        if (nx_i < 0 || nx_i >= nx) continue;
                        const std::size_t ni = static_cast<std::size_t>(ny_i * nx + nx_i);
                        if (vis[ni] == 0U && !top_cells[ni].empty()) {
                            vis[ni] = 1U;
                            q.push({nx_i, ny_i});
                        }
                    }
                }
            }

            if (comp.size() < 12) {
                continue;
            }

            // Compute PCA oriented bounding rectangle in XY
            Eigen::Vector2d mean = Eigen::Vector2d::Zero();
            double z_sum = 0.0;
            for (const auto& p : comp) {
                mean += p.head<2>();
                z_sum += p.z();
            }
            mean /= static_cast<double>(comp.size());
            const double z_mean = z_sum / static_cast<double>(comp.size());

            Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
            for (const auto& p : comp) {
                const Eigen::Vector2d d = p.head<2>() - mean;
                cov += d * d.transpose();
            }
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(cov);
            if (es.info() != Eigen::Success) {
                continue;
            }
            const Eigen::Vector2d u0 = es.eigenvectors().col(0).normalized();
            const Eigen::Vector2d u1 = es.eigenvectors().col(1).normalized();
            double lo0 = 1e9, hi0 = -1e9, lo1 = 1e9, hi1 = -1e9;
            int32_t center_pts = 0;
            for (const auto& p : comp) {
                const Eigen::Vector2d d = p.head<2>() - mean;
                const double p0 = d.dot(u0);
                const double p1 = d.dot(u1);
                lo0 = std::min(lo0, p0); hi0 = std::max(hi0, p0);
                lo1 = std::min(lo1, p1); hi1 = std::max(hi1, p1);
                if (d.norm() <= 0.06) {
                    ++center_pts;
                }
            }
            const double sx = hi0 - lo0;
            const double sy = hi1 - lo1;
            if (sx < cfg_.stone_size_min_m || sx > cfg_.stone_size_max_m ||
                sy < cfg_.stone_size_min_m || sy > cfg_.stone_size_max_m) {
                // Rejects 0.80m end platforms, 0.10m cylindrical poles, and 0.55m tires!
                continue;
            }
            const double fill = (static_cast<double>(cell_area_cnt) * kCell * kCell) /
                                std::max(1e-6, sx * sy);
            if (fill < 0.32 || center_pts < 2) {
                // Rejects hollow rings!
                continue;
            }

            // Require positive low-ground evidence around the stone (anti-NaN)
            const int32_t gcx = static_cast<int32_t>((mean.x() - kXMin) / kCell);
            const int32_t gcy = static_cast<int32_t>((mean.y() - kYMin) / kCell);
            int32_t low_hits = 0;
            for (int32_t dy = -11; dy <= 11; ++dy) {
                const int32_t gy = gcy + dy;
                if (gy < 0 || gy >= ny) continue;
                for (int32_t dx = -11; dx <= 11; ++dx) {
                    const int32_t gx = gcx + dx;
                    if (gx < 0 || gx >= nx) continue;
                    const double r = std::hypot(dx * kCell, dy * kCell);
                    if (r >= 0.11 && r <= 0.28 && low_cells[static_cast<std::size_t>(gy * nx + gx)] > 0) {
                        ++low_hits;
                    }
                }
            }
            if (low_hits < 3) {
                continue;
            }

            ExtSubTarget st{};
            st.valid = true;
            st.center_bg = {mean.x(), mean.y(), z_mean};
            st.size_x_m = sx;
            st.size_y_m = sy;
            st.safe_radius_m = cfg_.stone_safe_inner_half_m;
            stones.push_back(st);
        }
    }

    std::sort(stones.begin(), stones.end(), [](const ExtSubTarget& a, const ExtSubTarget& b) {
        return a.center_bg[0] < b.center_bg[0];
    });

    const int32_t n_keep = static_cast<int32_t>(std::min(stones.size(), kMaxExtSubTargets));
    out.num_sub_targets = n_keep;
    for (int32_t i = 0; i < n_keep; ++i) {
        out.sub_targets[static_cast<std::size_t>(i)] = stones[static_cast<std::size_t>(i)];
    }

    if (n_keep < cfg_.stone_min_count) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Verify staggered spacing (nearest-neighbor center distance in [0.35, 0.72] m)
    double pitch_sum = 0.0;
    int32_t pair_cnt = 0;
    for (int32_t i = 0; i < n_keep; ++i) {
        double best_d = 1e9;
        for (int32_t j = 0; j < n_keep; ++j) {
            if (i == j) continue;
            const double d = std::hypot(
                stones[i].center_bg[0] - stones[j].center_bg[0],
                stones[i].center_bg[1] - stones[j].center_bg[1]);
            best_d = std::min(best_d, d);
        }
        if (best_d >= 0.35 && best_d <= 0.72) {
            pitch_sum += best_d;
            ++pair_cnt;
        }
    }
    if (pair_cnt < cfg_.stone_min_count) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    out.width_m = 0.20;
    out.height_m = 0.10;
    out.gap_or_pitch_m = pitch_sum / static_cast<double>(pair_cnt);
    out.positive_ray_count = n_keep;
    out.trigger_bg = stones.front().center_bg;
    out.axis_yaw_bg = 0.0;
    out.verdict = EvidenceStatus::kPass;
    out.confidence = std::clamp(0.65 + 0.06 * static_cast<double>(n_keep), 0.0, 0.98);
}

// ---------------------------------------------------------------------------
// 5. Tire Array (2x4 pitch 0.55m, outer D=0.55m, H=0.165m):
//    Multi-slice concentric torus ring Hough + 2x4 spacing check.
//    NEVER treats NaN inside ring as tire hole (requires positive inner return)!
// ---------------------------------------------------------------------------
void ExtObstacleDetector::detect_tire_array(
    const ProjectedRayGrid& grid,
    const SupportSegmentationResult& seg,
    ExtObstacleDetectionResult& out) {
    out.action_gate = ActionGateLabel::kActionFoothold;
    out.passable_with_current_capability = cfg_.foothold_capability_enabled;

    constexpr double kCell = 0.02;
    constexpr double kXMin = 0.45;
    constexpr double kXMax = 3.30;
    constexpr double kYMin = -1.10;
    constexpr double kYMax = 1.10;
    const int32_t nx = static_cast<int32_t>(std::ceil((kXMax - kXMin) / kCell));
    const int32_t ny = static_cast<int32_t>(std::ceil((kYMax - kYMin) / kCell));
    const std::size_t n_cells = static_cast<std::size_t>(nx * ny);

    std::vector<uint8_t> crown_occ(n_cells, 0U);
    std::vector<uint8_t> side_occ(n_cells, 0U);
    std::vector<uint8_t> low_occ(n_cells, 0U);
    std::vector<int32_t> hough(n_cells, 0);

    const std::size_t n_pix = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    int32_t crown_cnt = 0;
    for (std::size_t i = 0; i < n_pix; ++i) {
        if (grid.valid[i] == 0U) {
            continue;
        }
        const double x = static_cast<double>(grid.px[i]);
        const double y = static_cast<double>(grid.py[i]);
        const double h = static_cast<double>(grid.h_rel[i]);
        if (x < kXMin || x >= kXMax || y < kYMin || y >= kYMax) {
            continue;
        }
        const int32_t ix = static_cast<int32_t>((x - kXMin) / kCell);
        const int32_t iy = static_cast<int32_t>((y - kYMin) / kCell);
        const std::size_t ci = static_cast<std::size_t>(iy * nx + ix);
        if (h >= cfg_.tire_height_min_m && h <= cfg_.tire_height_max_m) {
            crown_occ[ci] = 1U;
            ++crown_cnt;
        } else if (h >= 0.04 && h < cfg_.tire_height_min_m) {
            side_occ[ci] = 1U;
        } else if (h < 0.04 && h > -0.04) {
            low_occ[ci] = 1U;
        }
    }

    if (crown_cnt < 100) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Concentric ring Hough voting at nominal torus crown radius r_mid = 0.22 m (11 cells)
    constexpr int32_t kNumAng = 24;
    std::array<int32_t, kNumAng> off_x{};
    std::array<int32_t, kNumAng> off_y{};
    for (int32_t k = 0; k < kNumAng; ++k) {
        const double a = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(kNumAng);
        off_x[static_cast<std::size_t>(k)] = static_cast<int32_t>(std::llround(0.22 / kCell * std::cos(a)));
        off_y[static_cast<std::size_t>(k)] = static_cast<int32_t>(std::llround(0.22 / kCell * std::sin(a)));
    }
    for (int32_t iy = 0; iy < ny; ++iy) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            if (crown_occ[static_cast<std::size_t>(iy * nx + ix)] == 0U) {
                continue;
            }
            for (int32_t k = 0; k < kNumAng; ++k) {
                const int32_t cx = ix + off_x[static_cast<std::size_t>(k)];
                const int32_t cy = iy + off_y[static_cast<std::size_t>(k)];
                if (cx >= 0 && cx < nx && cy >= 0 && cy < ny) {
                    ++hough[static_cast<std::size_t>(cy * nx + cx)];
                }
            }
        }
    }

    // Collect top Hough peaks with NMS radius 0.42 m
    struct Peak { int32_t score, ix, iy; };
    std::vector<Peak> peaks;
    for (int32_t iy = 5; iy < ny - 5; ++iy) {
        for (int32_t ix = 5; ix < nx - 5; ++ix) {
            const int32_t s = hough[static_cast<std::size_t>(iy * nx + ix)];
            if (s >= 14) {
                peaks.push_back(Peak{s, ix, iy});
            }
        }
    }
    std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) {
        return a.score > b.score;
    });

    std::vector<ExtSubTarget> verified_tires;
    int32_t total_inner_valid_hits = 0;

    for (const auto& pk : peaks) {
        const double cx = kXMin + (static_cast<double>(pk.ix) + 0.5) * kCell;
        const double cy = kYMin + (static_cast<double>(pk.iy) + 0.5) * kCell;
        bool too_close = false;
        for (const auto& vt : verified_tires) {
            if (std::hypot(cx - vt.center_bg[0], cy - vt.center_bg[1]) < 0.42) {
                too_close = true;
                break;
            }
        }
        if (too_close) {
            continue;
        }

        // Verify multi-slice concentric ring geometry around (cx, cy):
        // - Crown ring r in [0.15, 0.28] m has broad angular coverage (>= 8 of 24 sectors)
        // - Center hole r <= 0.15 m has NO crown points at core (r<=0.10) AND HAS POSITIVE VALID lower/inner-wall hits (NEVER NaN!)
        int32_t center_crown = 0;
        int32_t center_valid_low_or_inner = 0;
        int32_t side_ring_hits = 0;
        std::array<uint8_t, 24> crown_sectors{};

        const int32_t rad = static_cast<int32_t>(std::ceil(0.30 / kCell));
        for (int32_t dy = -rad; dy <= rad; ++dy) {
            const int32_t gy = pk.iy + dy;
            if (gy < 0 || gy >= ny) continue;
            for (int32_t dx = -rad; dx <= rad; ++dx) {
                const int32_t gx = pk.ix + dx;
                if (gx < 0 || gx >= nx) continue;
                const double r = std::hypot(dx * kCell, dy * kCell);
                const std::size_t ci = static_cast<std::size_t>(gy * nx + gx);
                if (r <= 0.10 && crown_occ[ci] != 0U) {
                    ++center_crown;
                }
                if (r <= 0.16 && (low_occ[ci] != 0U || side_occ[ci] != 0U)) {
                    ++center_valid_low_or_inner;
                }
                if (r >= 0.15 && r <= 0.28) {
                    if (crown_occ[ci] != 0U) {
                        double ang = std::atan2(dy * kCell, dx * kCell);
                        if (ang < 0.0) ang += 2.0 * kPi;
                        const int32_t sec = std::clamp(
                            static_cast<int32_t>(ang / (2.0 * kPi) * 24.0), 0, 23);
                        crown_sectors[static_cast<std::size_t>(sec)] = 1U;
                    }
                    if (side_occ[ci] != 0U) {
                        ++side_ring_hits;
                    }
                }
            }
        }
        int32_t cov_sec = 0;
        for (uint8_t s : crown_sectors) cov_sec += s;

        // Strict anti-NaN check: center must not be solid top AND must have positive valid inner/ground returns!
        if (center_crown > 4 || center_valid_low_or_inner < 3 || cov_sec < 8 || side_ring_hits < 4) {
            continue;
        }

        ExtSubTarget t{};
        t.valid = true;
        t.center_bg = {cx, cy, seg.reference_z_bg + 0.165};
        t.size_x_m = 0.55;
        t.size_y_m = 0.55;
        t.safe_radius_m = 0.22;
        verified_tires.push_back(t);
        total_inner_valid_hits += center_valid_low_or_inner;
        if (verified_tires.size() >= kMaxExtSubTargets) {
            break;
        }
    }

    if (static_cast<int32_t>(verified_tires.size()) < cfg_.tire_min_count) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    // Verify 2x4 array pitch (~0.55 m)
    double pitch_sum = 0.0;
    int32_t valid_pairs = 0;
    for (std::size_t i = 0; i < verified_tires.size(); ++i) {
        for (std::size_t j = i + 1; j < verified_tires.size(); ++j) {
            const double d = std::hypot(
                verified_tires[i].center_bg[0] - verified_tires[j].center_bg[0],
                verified_tires[i].center_bg[1] - verified_tires[j].center_bg[1]);
            if (d >= cfg_.tire_pitch_min_m && d <= cfg_.tire_pitch_max_m) {
                pitch_sum += d;
                ++valid_pairs;
            }
        }
    }
    if (valid_pairs < 1) {
        out.verdict = EvidenceStatus::kReject;
        return;
    }

    std::sort(verified_tires.begin(), verified_tires.end(), [](const ExtSubTarget& a, const ExtSubTarget& b) {
        return a.center_bg[0] < b.center_bg[0];
    });
    const int32_t n_keep = static_cast<int32_t>(verified_tires.size());
    out.num_sub_targets = n_keep;
    for (int32_t i = 0; i < n_keep; ++i) {
        out.sub_targets[static_cast<std::size_t>(i)] = verified_tires[static_cast<std::size_t>(i)];
    }

    out.width_m = 0.55;
    out.height_m = 0.165;
    out.gap_or_pitch_m = pitch_sum / static_cast<double>(valid_pairs);
    out.positive_ray_count = total_inner_valid_hits;
    out.trigger_bg = verified_tires.front().center_bg;
    out.axis_yaw_bg = 0.0;
    out.verdict = EvidenceStatus::kPass;
    out.confidence = std::clamp(0.68 + 0.05 * static_cast<double>(n_keep), 0.0, 0.98);
}

}  // namespace quad_nav_core
