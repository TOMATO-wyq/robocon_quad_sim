#include "quad_nav_core/geometry_verifier.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <Eigen/Dense>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;

inline bool inside_aabb(
    double x, double y, double z,
    const std::array<float, 3>& lo,
    const std::array<float, 3>& hi) noexcept {
    return (x >= static_cast<double>(lo[0]) && x <= static_cast<double>(hi[0]) &&
            y >= static_cast<double>(lo[1]) && y <= static_cast<double>(hi[1]) &&
            z >= static_cast<double>(lo[2]) && z <= static_cast<double>(hi[2]));
}

// Deterministic SplitMix64 PRNG for repeatable, thread-safe RANSAC
struct DeterministicRng {
    uint64_t state;
    explicit DeterministicRng(uint64_t seed) noexcept : state(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    std::size_t next_index(std::size_t bound) noexcept {
        return static_cast<std::size_t>(next_u64() % bound);
    }
};

}  // namespace

const char* evidence_status_to_string(EvidenceStatus status) noexcept {
    switch (status) {
        case EvidenceStatus::kUnknown:
            return "UNKNOWN";
        case EvidenceStatus::kPass:
            return "PASS";
        case EvidenceStatus::kReject:
            return "REJECT";
        default:
            return "UNKNOWN";
    }
}

const char* obstacle_type_to_string(ObstacleType type) noexcept {
    switch (type) {
        case ObstacleType::kUnknown:
            return "unknown";
        case ObstacleType::kNarrowBridge:
            return "narrow_bridge";
        case ObstacleType::kPoleSlalom:
            return "l_piles_slalom";
        case ObstacleType::kRamp:
            return "ramp";
        case ObstacleType::kStairs:
            return "stairs";
        case ObstacleType::kRoughPit:
            return "rough_pit";
        case ObstacleType::kHighWall:
            return "high_wall";
        case ObstacleType::kLimitFrame:
            return "limit_frame";
        case ObstacleType::kPlatformGap:
            return "platform_gap";
        case ObstacleType::kSteppingStones:
            return "stepping_stones";
        case ObstacleType::kTireArray:
            return "tire_array";
        default:
            return "unknown";
    }
}

const char* action_gate_label_to_string(ActionGateLabel label) noexcept {
    switch (label) {
        case ActionGateLabel::kPassableWalk:
            return "PASSABLE_WALK";
        case ActionGateLabel::kActionCrouch:
            return "ACTION_CROUCH";
        case ActionGateLabel::kActionJump:
            return "ACTION_JUMP";
        case ActionGateLabel::kActionFoothold:
            return "ACTION_FOOTHOLD";
        case ActionGateLabel::kHoldUnknown:
            return "HOLD_UNKNOWN";
        default:
            return "HOLD_UNKNOWN";
    }
}

Status validate_support_surface_config(const SupportSurfaceConfig& cfg) noexcept {
    if (!std::isfinite(cfg.min_depth_m) || !std::isfinite(cfg.max_depth_m) ||
        !std::isfinite(cfg.foot_support_z_bg_m) || !std::isfinite(cfg.foot_support_window_m) ||
        !std::isfinite(cfg.max_ground_tilt_deg) || !std::isfinite(cfg.ground_ransac_thresh_m)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.min_depth_m > 0.0f && cfg.min_depth_m < cfg.max_depth_m)) {
        return Status::kInvalidArgument;
    }
    if (cfg.enable_self_mask) {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(cfg.self_mask_min[i]) || !std::isfinite(cfg.self_mask_max[i])) {
                return Status::kNonFiniteValue;
            }
            if (!(cfg.self_mask_min[i] < cfg.self_mask_max[i])) {
                return Status::kInvalidArgument;
            }
        }
    }
    if (cfg.foot_support_window_m <= 0.0 ||
        cfg.max_ground_tilt_deg <= 0.0 || cfg.max_ground_tilt_deg > 45.0 ||
        cfg.ground_ransac_thresh_m <= 0.0 ||
        cfg.ground_ransac_iters < 10 ||
        cfg.min_ground_inliers < 10 ||
        cfg.max_plane_layers < 1 || cfg.max_plane_layers > 16) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

bool ProjectedRayGrid::project_bg_to_pixel(
    const Eigen::Vector3d& p_bg,
    double& u_out,
    double& v_out,
    double& z_opt_out) const noexcept {
    if (width <= 0 || height <= 0 || intrinsics.fx <= 0.0 || intrinsics.fy <= 0.0) {
        return false;
    }
    const Eigen::Vector3d p_opt = R_opt_bg * (p_bg - camera_origin_bg);
    if (!std::isfinite(p_opt.x()) || !std::isfinite(p_opt.y()) || !std::isfinite(p_opt.z())) {
        return false;
    }
    if (p_opt.z() <= 1e-4) {
        return false;
    }
    const double inv_z = 1.0 / p_opt.z();
    u_out = intrinsics.fx * p_opt.x() * inv_z + intrinsics.cx;
    v_out = intrinsics.fy * p_opt.y() * inv_z + intrinsics.cy;
    z_opt_out = p_opt.z();
    return std::isfinite(u_out) && std::isfinite(v_out);
}

RayPierceEvidence ProjectedRayGrid::query_ray_pierce_dropoff(
    const Eigen::Vector3d& p_ext_bg,
    double h_top_m,
    double drop_min_m,
    double high_margin_m,
    int32_t patch_radius) const noexcept {
    double u_f = 0.0, v_f = 0.0, z_ext = 0.0;
    if (!project_bg_to_pixel(p_ext_bg, u_f, v_f, z_ext)) {
        return RayPierceEvidence::kNoData;
    }
    const int32_t uc = static_cast<int32_t>(std::llround(u_f));
    const int32_t vc = static_cast<int32_t>(std::llround(v_f));
    if (uc < 0 || uc >= width || vc < 0 || vc >= height) {
        return RayPierceEvidence::kNoData;
    }

    const int32_t rad = std::max<int32_t>(0, std::min<int32_t>(patch_radius, 3));
    int32_t valid_cnt = 0;
    int32_t drop_cnt = 0;
    int32_t high_cnt = 0;
    int32_t near_occ_cnt = 0;

    for (int32_t dv = -rad; dv <= rad; ++dv) {
        const int32_t v = vc + dv;
        if (v < 0 || v >= height) {
            continue;
        }
        const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(width);
        for (int32_t du = -rad; du <= rad; ++du) {
            const int32_t u = uc + du;
            if (u < 0 || u >= width) {
                continue;
            }
            const std::size_t idx = row_off + static_cast<std::size_t>(u);
            if (valid[idx] == 0U) {
                // NaN / invalid pixel strictly ignored (NEVER treated as drop-off!)
                continue;
            }
            ++valid_cnt;
            const double d_meas = static_cast<double>(depth_m[idx]);
            const double h_meas = static_cast<double>(h_rel[idx]);

            if (h_meas >= h_top_m - high_margin_m && std::abs(d_meas - z_ext) <= 0.07) {
                ++high_cnt;
            } else if (d_meas > z_ext + 0.025 && h_meas <= h_top_m - drop_min_m) {
                ++drop_cnt;
            } else if (d_meas < z_ext - 0.04) {
                ++near_occ_cnt;
            }
        }
    }

    if (valid_cnt == 0) {
        return RayPierceEvidence::kNoData;
    }
    if (high_cnt > 0 && high_cnt * 2 >= valid_cnt) {
        return RayPierceEvidence::kHighContinuation;
    }
    if (drop_cnt > 0 && high_cnt == 0 && drop_cnt * 2 >= valid_cnt) {
        return RayPierceEvidence::kDropOffConfirmed;
    }
    if (near_occ_cnt * 2 >= valid_cnt) {
        return RayPierceEvidence::kOccludedNear;
    }
    return RayPierceEvidence::kNoData;
}

Status build_projected_ray_grid(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    const SupportSurfaceConfig& cfg,
    ProjectedRayGrid& grid_out) {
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
    st = validate_support_surface_config(cfg);
    if (st != Status::kOk) {
        return st;
    }

    std::array<double, 9> R_bg_b{};
    double roll_rad = 0.0;
    double pitch_rad = 0.0;
    st = compute_gravity_alignment_rotation(imu_quat_wxyz, R_bg_b, &roll_rad, &pitch_rad);
    if (st != Status::kOk) {
        return st;
    }

    const int32_t w = frame.intrinsics.width;
    const int32_t h = frame.intrinsics.height;
    const std::size_t n_pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);

    grid_out.width = w;
    grid_out.height = h;
    grid_out.intrinsics = frame.intrinsics;
    grid_out.R_bg_b = R_bg_b;
    grid_out.roll_rad = roll_rad;
    grid_out.pitch_rad = pitch_rad;

    const auto& T = frame.T_body_optical;
    Eigen::Matrix3d R_bc;
    R_bc << T[0], T[1], T[2],
            T[4], T[5], T[6],
            T[8], T[9], T[10];
    const Eigen::Vector3d t_bc(T[3], T[7], T[11]);

    Eigen::Matrix3d R_bg;
    R_bg << R_bg_b[0], R_bg_b[1], R_bg_b[2],
            R_bg_b[3], R_bg_b[4], R_bg_b[5],
            R_bg_b[6], R_bg_b[7], R_bg_b[8];

    grid_out.R_bg_opt = R_bg * R_bc;
    grid_out.R_opt_bg = grid_out.R_bg_opt.transpose();
    grid_out.camera_origin_bg = R_bg * t_bc;

    grid_out.valid.assign(n_pixels, 0U);
    grid_out.px.assign(n_pixels, std::numeric_limits<float>::quiet_NaN());
    grid_out.py.assign(n_pixels, std::numeric_limits<float>::quiet_NaN());
    grid_out.pz.assign(n_pixels, std::numeric_limits<float>::quiet_NaN());
    grid_out.depth_m.assign(n_pixels, std::numeric_limits<float>::quiet_NaN());
    grid_out.h_rel.assign(n_pixels, std::numeric_limits<float>::quiet_NaN());

    const double inv_fx = 1.0 / frame.intrinsics.fx;
    const double inv_fy = 1.0 / frame.intrinsics.fy;
    const double cx = frame.intrinsics.cx;
    const double cy = frame.intrinsics.cy;
    const float min_d = cfg.min_depth_m;
    const float max_d = cfg.max_depth_m;
    const bool use_self_mask = cfg.enable_self_mask;

    const double r00 = T[0], r01 = T[1], r02 = T[2], tx = T[3];
    const double r10 = T[4], r11 = T[5], r12 = T[6], ty = T[7];
    const double r20 = T[8], r21 = T[9], r22 = T[10], tz = T[11];

    const double g00 = R_bg_b[0], g01 = R_bg_b[1], g02 = R_bg_b[2];
    const double g10 = R_bg_b[3], g11 = R_bg_b[4], g12 = R_bg_b[5];
    const double g20 = R_bg_b[6], g21 = R_bg_b[7], g22 = R_bg_b[8];

    int32_t valid_count = 0;
    int32_t self_masked_count = 0;

    for (int32_t v = 0; v < h; ++v) {
        const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(w);
        const float* depth_row = frame.depth_m + row_off;
        const uint8_t* mask_row = frame.valid_mask != nullptr ? (frame.valid_mask + row_off) : nullptr;
        const double yn = (static_cast<double>(v) - cy) * inv_fy;
        const double y_term_bx = r01 * yn + r02;
        const double y_term_by = r11 * yn + r12;
        const double y_term_bz = r21 * yn + r22;

        for (int32_t u = 0; u < w; ++u) {
            if (mask_row != nullptr && mask_row[u] == 0U) {
                continue;
            }
            const float zf = depth_row[u];
            if (!std::isfinite(zf) || zf < min_d || zf > max_d) {
                continue;
            }
            const double z = static_cast<double>(zf);
            const double xn = (static_cast<double>(u) - cx) * inv_fx;

            const double xb = (r00 * xn + y_term_bx) * z + tx;
            const double yb = (r10 * xn + y_term_by) * z + ty;
            const double zb = (r20 * xn + y_term_bz) * z + tz;

            if (use_self_mask && inside_aabb(xb, yb, zb, cfg.self_mask_min, cfg.self_mask_max)) {
                ++self_masked_count;
                continue;
            }

            const double x_bg = g00 * xb + g01 * yb + g02 * zb;
            const double y_bg = g10 * xb + g11 * yb + g12 * zb;
            const double z_bg = g20 * xb + g21 * yb + g22 * zb;

            const std::size_t idx = row_off + static_cast<std::size_t>(u);
            grid_out.valid[idx] = 1U;
            grid_out.px[idx] = static_cast<float>(x_bg);
            grid_out.py[idx] = static_cast<float>(y_bg);
            grid_out.pz[idx] = static_cast<float>(z_bg);
            grid_out.depth_m[idx] = zf;
            ++valid_count;
        }
    }

    grid_out.valid_pixel_count = valid_count;
    grid_out.filtered_self_mask_count = self_masked_count;
    return Status::kOk;
}

Status fit_plane_ransac_gravity_constrained(
    const std::vector<Eigen::Vector3d>& points,
    double inlier_thresh_m,
    double max_tilt_deg,
    int32_t max_iters,
    uint64_t seed,
    PlaneModel& plane_out,
    std::vector<uint8_t>* inlier_mask_out) {
    plane_out = PlaneModel{};
    if (inlier_mask_out != nullptr) {
        inlier_mask_out->assign(points.size(), 0U);
    }
    if (!std::isfinite(inlier_thresh_m) || !std::isfinite(max_tilt_deg) ||
        inlier_thresh_m <= 0.0 || max_tilt_deg <= 0.0 || max_iters < 1) {
        return Status::kInvalidArgument;
    }
    const std::size_t n = points.size();
    if (n < 3) {
        return Status::kOk;
    }

    const double cos_max_tilt = std::cos(max_tilt_deg * kDegToRad);
    DeterministicRng rng(seed);

    // Subsample scoring pool if point cloud is very large to keep RANSAC sub-millisecond
    std::vector<std::size_t> eval_indices;
    constexpr std::size_t kMaxEvalPts = 1200;
    if (n <= kMaxEvalPts) {
        eval_indices.resize(n);
        std::iota(eval_indices.begin(), eval_indices.end(), 0);
    } else {
        eval_indices.reserve(kMaxEvalPts);
        const std::size_t step = n / kMaxEvalPts;
        for (std::size_t i = 0; i < n && eval_indices.size() < kMaxEvalPts; i += std::max<std::size_t>(1, step)) {
            eval_indices.push_back(i);
        }
    }

    int32_t best_eval_inliers = -1;
    Eigen::Vector3d best_n(0.0, 0.0, 1.0);
    double best_d = 0.0;

    // Seed hypothesis 0: purely horizontal plane through median z of eval points
    {
        std::vector<double> zs;
        zs.reserve(eval_indices.size());
        for (std::size_t idx : eval_indices) {
            zs.push_back(points[idx].z());
        }
        const std::size_t mid = zs.size() / 2;
        std::nth_element(zs.begin(), zs.begin() + static_cast<std::ptrdiff_t>(mid), zs.end());
        const double z_med = zs[mid];
        int32_t cnt = 0;
        for (std::size_t idx : eval_indices) {
            if (std::abs(points[idx].z() - z_med) <= inlier_thresh_m) {
                ++cnt;
            }
        }
        best_eval_inliers = cnt;
        best_n = Eigen::Vector3d(0.0, 0.0, 1.0);
        best_d = -z_med;
    }

    for (int32_t it = 0; it < max_iters; ++it) {
        const std::size_t i0 = rng.next_index(n);
        const std::size_t i1 = rng.next_index(n);
        const std::size_t i2 = rng.next_index(n);
        if (i0 == i1 || i1 == i2 || i0 == i2) {
            continue;
        }
        const Eigen::Vector3d& p0 = points[i0];
        const Eigen::Vector3d& p1 = points[i1];
        const Eigen::Vector3d& p2 = points[i2];
        Eigen::Vector3d normal = (p1 - p0).cross(p2 - p0);
        const double norm = normal.norm();
        if (norm < 1e-6) {
            continue;
        }
        normal /= norm;
        if (normal.z() < 0.0) {
            normal = -normal;
        }
        if (normal.z() < cos_max_tilt) {
            continue;
        }
        const double d = -normal.dot(p0);
        int32_t cnt = 0;
        for (std::size_t idx : eval_indices) {
            if (std::abs(normal.dot(points[idx]) + d) <= inlier_thresh_m) {
                ++cnt;
            }
        }
        if (cnt > best_eval_inliers) {
            best_eval_inliers = cnt;
            best_n = normal;
            best_d = d;
        }
    }

    if (best_eval_inliers < 3) {
        return Status::kOk;
    }

    // Refine on ALL inliers via Eigen covariance / eigendecomposition
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    int32_t inlier_cnt = 0;
    std::vector<uint8_t> mask(n, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        if (std::abs(best_n.dot(points[i]) + best_d) <= inlier_thresh_m) {
            mask[i] = 1U;
            sum += points[i];
            ++inlier_cnt;
        }
    }
    if (inlier_cnt < 3) {
        return Status::kOk;
    }

    const Eigen::Vector3d centroid = sum / static_cast<double>(inlier_cnt);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (std::size_t i = 0; i < n; ++i) {
        if (mask[i] != 0U) {
            const Eigen::Vector3d diff = points[i] - centroid;
            cov.noalias() += diff * diff.transpose();
        }
    }

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    if (eig.info() != Eigen::Success) {
        return Status::kOk;
    }
    Eigen::Vector3d ref_n = eig.eigenvectors().col(0);
    if (ref_n.z() < 0.0) {
        ref_n = -ref_n;
    }
    const double ref_norm = ref_n.norm();
    if (!std::isfinite(ref_norm) || ref_norm < 1e-9) {
        return Status::kOk;
    }
    ref_n /= ref_norm;

    const double tilt_deg = std::acos(std::clamp(ref_n.z(), -1.0, 1.0)) * kRadToDeg;
    if (tilt_deg > max_tilt_deg) {
        return Status::kOk;
    }

    const double ref_d = -ref_n.dot(centroid);
    // Final inlier recount & RMS
    double sq_err = 0.0;
    int32_t final_cnt = 0;
    Eigen::Vector3d final_sum = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < n; ++i) {
        const double dist = ref_n.dot(points[i]) + ref_d;
        if (std::abs(dist) <= inlier_thresh_m) {
            mask[i] = 1U;
            sq_err += dist * dist;
            final_sum += points[i];
            ++final_cnt;
        } else {
            mask[i] = 0U;
        }
    }
    if (final_cnt < 3) {
        return Status::kOk;
    }

    plane_out.valid = true;
    plane_out.normal = ref_n;
    plane_out.centroid = final_sum / static_cast<double>(final_cnt);
    plane_out.d = -ref_n.dot(plane_out.centroid);
    plane_out.rms_m = std::sqrt(sq_err / static_cast<double>(final_cnt));
    plane_out.normal_tilt_deg = tilt_deg;
    plane_out.inlier_count = final_cnt;

    if (inlier_mask_out != nullptr) {
        inlier_mask_out->swap(mask);
    }
    return Status::kOk;
}

Status segment_support_surfaces(
    ProjectedRayGrid& grid,
    const SupportSurfaceConfig& cfg,
    SupportSegmentationResult& seg_out,
    double foot_support_z_bg_override) {
    seg_out = SupportSegmentationResult{};
    seg_out.valid_pixel_count = grid.valid_pixel_count;
    seg_out.roll_rad = grid.roll_rad;
    seg_out.pitch_rad = grid.pitch_rad;

    const Status st = validate_support_surface_config(cfg);
    if (st != Status::kOk) {
        return st;
    }

    const double foot_z_prior = std::isfinite(foot_support_z_bg_override)
        ? foot_support_z_bg_override
        : cfg.foot_support_z_bg_m;
    seg_out.reference_z_bg = foot_z_prior;

    const std::size_t n_pixels = grid.valid.size();
    if (n_pixels == 0 || grid.valid_pixel_count < 3) {
        return Status::kOk;
    }

    // Collect candidate points for multi-layer horizontal plane extraction (stride 2 for speed)
    // Cover x in [0.30, 3.45], |y| <= 1.80, z in [-0.70, 0.45]
    std::vector<Eigen::Vector3d> cand_pts;
    cand_pts.reserve(static_cast<std::size_t>(grid.valid_pixel_count) / 3 + 64);

    constexpr int32_t kSegStride = 2;
    for (int32_t v = 0; v < grid.height; v += kSegStride) {
        const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(grid.width);
        for (int32_t u = 0; u < grid.width; u += kSegStride) {
            const std::size_t idx = row_off + static_cast<std::size_t>(u);
            if (grid.valid[idx] == 0U) {
                continue;
            }
            const double x = static_cast<double>(grid.px[idx]);
            const double y = static_cast<double>(grid.py[idx]);
            const double z = static_cast<double>(grid.pz[idx]);
            if (x >= 0.30 && x <= 3.45 && std::abs(y) <= 1.80 && z >= -0.70 && z <= 0.45) {
                cand_pts.emplace_back(x, y, z);
            }
        }
    }

    // Multi-layer extraction via fine 1 cm Z-histogram peak seeding + gravity-constrained RANSAC
    // so both ground AND elevated platforms/bridges are preserved as distinct plane layers.
    constexpr double kZMin = -0.70;
    constexpr double kZMax = 0.45;
    constexpr double kBinSize = 0.01;
    constexpr int32_t kNumBins = static_cast<int32_t>((kZMax - kZMin) / kBinSize) + 1;

    std::vector<uint8_t> remaining(cand_pts.size(), 1U);
    const int32_t min_layer_pts_subsampled = std::max<int32_t>(30, cfg.min_ground_inliers / (kSegStride * kSegStride));

    for (int32_t layer = 0; layer < cfg.max_plane_layers; ++layer) {
        std::array<int32_t, kNumBins> hist{};
        int32_t rem_cnt = 0;
        for (std::size_t i = 0; i < cand_pts.size(); ++i) {
            if (remaining[i] == 0U) {
                continue;
            }
            ++rem_cnt;
            const int32_t bin = static_cast<int32_t>(std::floor((cand_pts[i].z() - kZMin) / kBinSize));
            if (bin >= 0 && bin < kNumBins) {
                ++hist[static_cast<std::size_t>(bin)];
            }
        }
        if (rem_cnt < min_layer_pts_subsampled) {
            break;
        }

        // Find strongest 3-bin smoothed peak in Z histogram
        int32_t best_bin = -1;
        int32_t best_score = 0;
        for (int32_t b = 1; b < kNumBins - 1; ++b) {
            const int32_t s = hist[static_cast<std::size_t>(b - 1)] +
                              hist[static_cast<std::size_t>(b)] +
                              hist[static_cast<std::size_t>(b + 1)];
            if (s > best_score) {
                best_score = s;
                best_bin = b;
            }
        }
        if (best_bin < 0 || best_score < min_layer_pts_subsampled) {
            break;
        }

        const double z_peak = kZMin + (static_cast<double>(best_bin) + 0.5) * kBinSize;
        std::vector<Eigen::Vector3d> slab_pts;
        std::vector<std::size_t> slab_map;
        slab_pts.reserve(static_cast<std::size_t>(best_score) * 2);
        slab_map.reserve(static_cast<std::size_t>(best_score) * 2);
        for (std::size_t i = 0; i < cand_pts.size(); ++i) {
            if (remaining[i] != 0U && std::abs(cand_pts[i].z() - z_peak) <= 0.035) {
                slab_pts.push_back(cand_pts[i]);
                slab_map.push_back(i);
            }
        }

        PlaneModel pm{};
        std::vector<uint8_t> slab_mask;
        const Status fit_st = fit_plane_ransac_gravity_constrained(
            slab_pts,
            cfg.ground_ransac_thresh_m,
            cfg.max_ground_tilt_deg,
            cfg.ground_ransac_iters,
            0x51A40001ULL + static_cast<uint64_t>(layer) * 131ULL,
            pm,
            &slab_mask);

        if (fit_st != Status::kOk || !pm.valid || pm.inlier_count < min_layer_pts_subsampled) {
            // Remove slab points around failed peak so we don't stall on the same noisy band
            for (std::size_t idx : slab_map) {
                remaining[idx] = 0U;
            }
            continue;
        }

        // Remove all points close to this plane from remaining pool
        int32_t full_sub_inliers = 0;
        for (std::size_t i = 0; i < cand_pts.size(); ++i) {
            if (remaining[i] == 0U) {
                continue;
            }
            if (std::abs(pm.normal.dot(cand_pts[i]) + pm.d) <= cfg.ground_ransac_thresh_m * 1.35) {
                remaining[i] = 0U;
                ++full_sub_inliers;
            }
        }
        pm.inlier_count = full_sub_inliers * (kSegStride * kSegStride);
        seg_out.plane_layers.push_back(pm);
    }

    // Sort extracted layers by ascending Z at x=1.0, y=0.0
    std::sort(
        seg_out.plane_layers.begin(),
        seg_out.plane_layers.end(),
        [](const PlaneModel& a, const PlaneModel& b) {
            const double za = -(a.normal.x() * 1.0 + a.d) / std::max(1e-6, a.normal.z());
            const double zb = -(b.normal.x() * 1.0 + b.d) / std::max(1e-6, b.normal.z());
            return za < zb;
        });

    // Reference ground selection:
    // NEVER blindly pick the largest plane! Use foot-underneath support prior + near-field support.
    int32_t best_ground_idx = -1;
    double best_ground_score = -1e18;

    for (std::size_t li = 0; li < seg_out.plane_layers.size(); ++li) {
        const PlaneModel& pm = seg_out.plane_layers[li];
        if (!pm.valid || pm.normal_tilt_deg > cfg.max_ground_tilt_deg) {
            continue;
        }
        // Evaluate plane Z directly ahead of the robot feet (x = 0.6 m, y = 0.0 m)
        const double z_near = -(pm.normal.x() * 0.6 + pm.d) / std::max(1e-6, pm.normal.z());
        const double dz_foot = std::abs(z_near - foot_z_prior);
        if (dz_foot > cfg.foot_support_window_m) {
            continue;
        }

        // Count near-field points (x in [0.35, 1.50]) supporting this plane
        int32_t near_inliers = 0;
        for (const auto& p : cand_pts) {
            if (p.x() <= 1.50 && std::abs(pm.normal.dot(p) + pm.d) <= cfg.ground_ransac_thresh_m) {
                ++near_inliers;
            }
        }
        // Score strongly favors proximity to foot support height + near-field ground presence,
        // NOT merely total global point count.
        const double score =
            -40.0 * dz_foot +
            0.015 * static_cast<double>(std::min(near_inliers, 400)) +
            0.0005 * static_cast<double>(std::min(pm.inlier_count, 10000)) -
            0.2 * pm.normal_tilt_deg;

        if (score > best_ground_score) {
            best_ground_score = score;
            best_ground_idx = static_cast<int32_t>(li);
        }
    }

    if (best_ground_idx >= 0) {
        seg_out.has_ground_plane = true;
        seg_out.ground_plane = seg_out.plane_layers[static_cast<std::size_t>(best_ground_idx)];
        seg_out.reference_z_bg =
            -(seg_out.ground_plane.normal.x() * 0.6 + seg_out.ground_plane.d) /
            std::max(1e-6, seg_out.ground_plane.normal.z());
    } else {
        seg_out.has_ground_plane = false;
        seg_out.reference_z_bg = foot_z_prior;
    }

    // Populate height above reference ground for every valid pixel & preserve negative height evidence
    int32_t neg_count = 0;
    if (seg_out.has_ground_plane) {
        const Eigen::Vector3d& ng = seg_out.ground_plane.normal;
        const double dg = seg_out.ground_plane.d;
        for (auto& pm : seg_out.plane_layers) {
            pm.height_above_ground_m = ng.dot(pm.centroid) + dg;
        }
        for (std::size_t i = 0; i < n_pixels; ++i) {
            if (grid.valid[i] == 0U) {
                continue;
            }
            const double h_val = ng.x() * static_cast<double>(grid.px[i]) +
                                 ng.y() * static_cast<double>(grid.py[i]) +
                                 ng.z() * static_cast<double>(grid.pz[i]) + dg;
            grid.h_rel[i] = static_cast<float>(h_val);
            if (h_val < -0.025) {
                ++neg_count;
            }
        }
    } else {
        for (auto& pm : seg_out.plane_layers) {
            pm.height_above_ground_m = pm.centroid.z() - foot_z_prior;
        }
        for (std::size_t i = 0; i < n_pixels; ++i) {
            if (grid.valid[i] == 0U) {
                continue;
            }
            const double h_val = static_cast<double>(grid.pz[i]) - foot_z_prior;
            grid.h_rel[i] = static_cast<float>(h_val);
            if (h_val < -0.025) {
                ++neg_count;
            }
        }
    }
    seg_out.negative_height_point_count = neg_count;
    return Status::kOk;
}

void compute_organized_normals(
    const ProjectedRayGrid& grid,
    double max_neighbor_jump_m,
    std::vector<float>& nx_out,
    std::vector<float>& ny_out,
    std::vector<float>& nz_out,
    std::vector<uint8_t>& n_valid_out) {
    const int32_t w = grid.width;
    const int32_t h = grid.height;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    nx_out.assign(n, 0.0f);
    ny_out.assign(n, 0.0f);
    nz_out.assign(n, 0.0f);
    n_valid_out.assign(n, 0U);
    if (w < 3 || h < 3) {
        return;
    }

    const float jump_max = static_cast<float>(max_neighbor_jump_m);
    const auto* valid = grid.valid.data();
    const auto* px = grid.px.data();
    const auto* py = grid.py.data();
    const auto* pz = grid.pz.data();
    const auto* depth = grid.depth_m.data();
    const auto* h_rel = grid.h_rel.data();

    auto is_continuous = [&](std::size_t nb, float dc, float hc) noexcept -> bool {
        if (valid[nb] == 0U) {
            return false;
        }
        const float dd = std::abs(depth[nb] - dc);
        const float dh = std::abs(h_rel[nb] - hc);
        // Continuous on vertical faces (small depth jump) OR grazing horizontal planes (small height jump)
        return (dd <= jump_max) || (dh <= 0.035f && dd <= 0.35f);
    };

    for (int32_t v = 1; v < h - 1; ++v) {
        const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(w);
        for (int32_t u = 1; u < w - 1; ++u) {
            const std::size_t idx = row_off + static_cast<std::size_t>(u);
            if (valid[idx] == 0U) {
                continue;
            }
            const float dc = depth[idx];
            const float hc = h_rel[idx];
            const float pcx = px[idx];
            const float pcy = py[idx];
            const float pcz = pz[idx];

            // Edge-preserving local neighborhood tangent estimator:
            // averages continuous same-surface neighbors in a +/-2 x +/-1 (u) and +/-1 x +/-2 (v)
            // stencil, strictly truncating across depth/height jumps (never blurs edges or fills NaNs)
            // and falling back to one-sided differences cleanly at boundaries.
            float lx = 0.0f, ly = 0.0f, lz = 0.0f;
            float rx = 0.0f, ry = 0.0f, rz = 0.0f;
            int32_t cnt_l = 0, cnt_r = 0;

            const int32_t u_min_l = std::max(0, u - 2);
            const int32_t u_max_r = std::min(w - 1, u + 2);
            for (int32_t dv = -1; dv <= 1; ++dv) {
                const std::size_t r_off = static_cast<std::size_t>(v + dv) * static_cast<std::size_t>(w);
                for (int32_t nu = u_min_l; nu < u; ++nu) {
                    const std::size_t nidx = r_off + static_cast<std::size_t>(nu);
                    if (is_continuous(nidx, dc, hc)) {
                        lx += px[nidx];
                        ly += py[nidx];
                        lz += pz[nidx];
                        ++cnt_l;
                    }
                }
                for (int32_t nu = u + 1; nu <= u_max_r; ++nu) {
                    const std::size_t nidx = r_off + static_cast<std::size_t>(nu);
                    if (is_continuous(nidx, dc, hc)) {
                        rx += px[nidx];
                        ry += py[nidx];
                        rz += pz[nidx];
                        ++cnt_r;
                    }
                }
            }
            if (cnt_l == 0 && cnt_r == 0) {
                continue;
            }

            float ux = 0.0f, uy = 0.0f, uz = 0.0f;
            float dx_sum = 0.0f, dy_sum = 0.0f, dz_sum = 0.0f;
            int32_t cnt_u = 0, cnt_d = 0;

            const int32_t v_min_u = std::max(0, v - 2);
            const int32_t v_max_d = std::min(h - 1, v + 2);
            for (int32_t nv = v_min_u; nv < v; ++nv) {
                const std::size_t r_off = static_cast<std::size_t>(nv) * static_cast<std::size_t>(w);
                for (int32_t du = -1; du <= 1; ++du) {
                    const std::size_t nidx = r_off + static_cast<std::size_t>(u + du);
                    if (is_continuous(nidx, dc, hc)) {
                        ux += px[nidx];
                        uy += py[nidx];
                        uz += pz[nidx];
                        ++cnt_u;
                    }
                }
            }
            for (int32_t nv = v + 1; nv <= v_max_d; ++nv) {
                const std::size_t r_off = static_cast<std::size_t>(nv) * static_cast<std::size_t>(w);
                for (int32_t du = -1; du <= 1; ++du) {
                    const std::size_t nidx = r_off + static_cast<std::size_t>(u + du);
                    if (is_continuous(nidx, dc, hc)) {
                        dx_sum += px[nidx];
                        dy_sum += py[nidx];
                        dz_sum += pz[nidx];
                        ++cnt_d;
                    }
                }
            }
            if (cnt_u == 0 && cnt_d == 0) {
                continue;
            }

            float dux = 0.0f, duy = 0.0f, duz = 0.0f;
            if (cnt_l > 0 && cnt_r > 0) {
                const float inv_l = 1.0f / static_cast<float>(cnt_l);
                const float inv_r = 1.0f / static_cast<float>(cnt_r);
                dux = rx * inv_r - lx * inv_l;
                duy = ry * inv_r - ly * inv_l;
                duz = rz * inv_r - lz * inv_l;
            } else if (cnt_r > 0) {
                const float inv_r = 1.0f / static_cast<float>(cnt_r);
                dux = rx * inv_r - pcx;
                duy = ry * inv_r - pcy;
                duz = rz * inv_r - pcz;
            } else {
                const float inv_l = 1.0f / static_cast<float>(cnt_l);
                dux = pcx - lx * inv_l;
                duy = pcy - ly * inv_l;
                duz = pcz - lz * inv_l;
            }

            float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
            if (cnt_u > 0 && cnt_d > 0) {
                const float inv_u = 1.0f / static_cast<float>(cnt_u);
                const float inv_d = 1.0f / static_cast<float>(cnt_d);
                dvx = dx_sum * inv_d - ux * inv_u;
                dvy = dy_sum * inv_d - uy * inv_u;
                dvz = dz_sum * inv_d - uz * inv_u;
            } else if (cnt_d > 0) {
                const float inv_d = 1.0f / static_cast<float>(cnt_d);
                dvx = dx_sum * inv_d - pcx;
                dvy = dy_sum * inv_d - pcy;
                dvz = dz_sum * inv_d - pcz;
            } else {
                const float inv_u = 1.0f / static_cast<float>(cnt_u);
                dvx = pcx - ux * inv_u;
                dvy = pcy - uy * inv_u;
                dvz = pcz - uz * inv_u;
            }

            // Cross product dv x du gives upward normal for horizontal floor/bridge surfaces
            float nx = dvy * duz - dvz * duy;
            float ny = dvz * dux - dvx * duz;
            float nz = dvx * duy - dvy * dux;
            const float norm = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!std::isfinite(norm) || norm < 1e-8f) {
                continue;
            }
            const float inv = (nz < 0.0f ? -1.0f : 1.0f) / norm;
            nx_out[idx] = nx * inv;
            ny_out[idx] = ny * inv;
            nz_out[idx] = nz * inv;
            n_valid_out[idx] = 1U;
        }
    }
}

}  // namespace quad_nav_core
