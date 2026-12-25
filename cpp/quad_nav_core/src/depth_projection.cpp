#include "quad_nav_core/depth_projection.hpp"

#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace quad_nav_core {

namespace {

struct VoxelAccum {
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    uint32_t count = 0;
};

constexpr int64_t kVoxelBias = 1LL << 20;  // supports [-1,048,576, +1,048,575] voxels per axis
constexpr int64_t kVoxelMask = (1LL << 21) - 1;

inline bool pack_voxel_key(int64_t ix, int64_t iy, int64_t iz, uint64_t& key_out) noexcept {
    const int64_t bx = ix + kVoxelBias;
    const int64_t by = iy + kVoxelBias;
    const int64_t bz = iz + kVoxelBias;
    if ((bx & ~kVoxelMask) != 0 || (by & ~kVoxelMask) != 0 || (bz & ~kVoxelMask) != 0) {
        return false;
    }
    key_out = (static_cast<uint64_t>(bx) << 42) |
              (static_cast<uint64_t>(by) << 21) |
              static_cast<uint64_t>(bz);
    return true;
}

inline bool inside_aabb(
    double x, double y, double z,
    const std::array<float, 3>& lo,
    const std::array<float, 3>& hi) noexcept {
    return (x >= static_cast<double>(lo[0]) && x <= static_cast<double>(hi[0]) &&
            y >= static_cast<double>(lo[1]) && y <= static_cast<double>(hi[1]) &&
            z >= static_cast<double>(lo[2]) && z <= static_cast<double>(hi[2]));
}

}  // namespace

Status voxel_downsample_points(
    const std::vector<Point3f>& input,
    double voxel_size_m,
    std::vector<Point3f>& output) {
    if (!std::isfinite(voxel_size_m) || voxel_size_m < kMinVoxelSizeM) {
        return Status::kInvalidArgument;
    }
    output.clear();
    if (input.empty()) {
        return Status::kOk;
    }

    constexpr double kMinIdx = static_cast<double>(-kVoxelBias);
    constexpr double kMaxIdx = static_cast<double>(kVoxelBias - 1);

    std::unordered_map<uint64_t, VoxelAccum> grid;
    grid.reserve(input.size() / 2 + 64);

    // Keep deterministic insertion order via key vector
    std::vector<uint64_t> order;
    order.reserve(input.size() / 2 + 64);

    for (const Point3f& pt : input) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
            continue;
        }
        // Use double division (matching Python/NumPy reference exactly) and range-check
        // BEFORE int64_t cast to guarantee zero float-cast-overflow under UBSan.
        const double fx = std::floor(static_cast<double>(pt.x) / voxel_size_m);
        const double fy = std::floor(static_cast<double>(pt.y) / voxel_size_m);
        const double fz = std::floor(static_cast<double>(pt.z) / voxel_size_m);
        if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) ||
            fx < kMinIdx || fx > kMaxIdx ||
            fy < kMinIdx || fy > kMaxIdx ||
            fz < kMinIdx || fz > kMaxIdx) {
            continue;
        }
        const int64_t ix = static_cast<int64_t>(fx);
        const int64_t iy = static_cast<int64_t>(fy);
        const int64_t iz = static_cast<int64_t>(fz);
        uint64_t key = 0;
        if (!pack_voxel_key(ix, iy, iz, key)) {
            continue;
        }
        auto [it, inserted] = grid.emplace(key, VoxelAccum{});
        if (inserted) {
            order.push_back(key);
        }
        VoxelAccum& acc = it->second;
        acc.sx += static_cast<double>(pt.x);
        acc.sy += static_cast<double>(pt.y);
        acc.sz += static_cast<double>(pt.z);
        ++acc.count;
    }

    output.reserve(order.size());
    for (uint64_t key : order) {
        const VoxelAccum& acc = grid[key];
        const double inv_n = 1.0 / static_cast<double>(acc.count);
        output.push_back(Point3f{
            static_cast<float>(acc.sx * inv_n),
            static_cast<float>(acc.sy * inv_n),
            static_cast<float>(acc.sz * inv_n),
        });
    }
    return Status::kOk;
}

Status project_depth_to_optical(
    const DepthFrameView& frame,
    const PointCloudConfig& cfg,
    std::vector<Point3f>& out_points) {
    out_points.clear();
    if (frame.depth_m == nullptr) {
        return Status::kInvalidDepthBuffer;
    }
    Status st = validate_intrinsics(frame.intrinsics);
    if (st != Status::kOk) {
        return st;
    }
    st = validate_pointcloud_config(cfg);
    if (st != Status::kOk) {
        return st;
    }

    const int32_t w = frame.intrinsics.width;
    const int32_t h = frame.intrinsics.height;
    const int32_t step = cfg.stride;
    const double inv_fx = 1.0 / frame.intrinsics.fx;
    const double inv_fy = 1.0 / frame.intrinsics.fy;
    const double cx = frame.intrinsics.cx;
    const double cy = frame.intrinsics.cy;
    const float min_d = cfg.min_depth_m;
    const float max_d = cfg.max_depth_m;

    const std::size_t max_pts =
        static_cast<std::size_t>((h + step - 1) / step) *
        static_cast<std::size_t>((w + step - 1) / step);
    out_points.reserve(max_pts);

    for (int32_t v = 0; v < h; v += step) {
        const float* depth_row = frame.depth_m + static_cast<std::size_t>(v) * w;
        const uint8_t* mask_row =
            frame.valid_mask != nullptr ? (frame.valid_mask + static_cast<std::size_t>(v) * w) : nullptr;
        const double yn = (static_cast<double>(v) - cy) * inv_fy;

        for (int32_t u = 0; u < w; u += step) {
            if (mask_row != nullptr && mask_row[u] == 0) {
                continue;
            }
            const float zf = depth_row[u];
            if (!std::isfinite(zf) || zf < min_d || zf > max_d) {
                continue;
            }
            const double z = static_cast<double>(zf);
            const double x = (static_cast<double>(u) - cx) * inv_fx * z;
            const double y = yn * z;
            out_points.push_back(Point3f{
                static_cast<float>(x),
                static_cast<float>(y),
                static_cast<float>(z),
            });
        }
    }

    if (cfg.enable_voxel_downsample && !out_points.empty()) {
        std::vector<Point3f> ds;
        st = voxel_downsample_points(out_points, cfg.voxel_size_m, ds);
        if (st != Status::kOk) {
            return st;
        }
        out_points.swap(ds);
    }

    return Status::kOk;
}

Status project_depth_to_pointclouds(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    const PointCloudConfig& cfg,
    bool compute_base_link,
    bool compute_base_gravity,
    ProjectionOutput& out) {
    out.points_base_link.clear();
    out.points_base_gravity.clear();
    out.valid_pixel_count = 0;
    out.filtered_self_mask_count = 0;
    out.filtered_roi_count = 0;
    out.roll_rad = 0.0;
    out.pitch_rad = 0.0;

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
    st = validate_pointcloud_config(cfg);
    if (st != Status::kOk) {
        return st;
    }

    std::array<double, 9> R_bg_b = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    if (compute_base_gravity) {
        st = compute_gravity_alignment_rotation(
            imu_quat_wxyz, R_bg_b, &out.roll_rad, &out.pitch_rad);
        if (st != Status::kOk) {
            return st;
        }
    } else {
        // Still validate quaternion when provided
        st = compute_gravity_alignment_rotation(
            imu_quat_wxyz, R_bg_b, &out.roll_rad, &out.pitch_rad);
        if (st != Status::kOk) {
            return st;
        }
    }

    const int32_t w = frame.intrinsics.width;
    const int32_t h = frame.intrinsics.height;
    const int32_t step = cfg.stride;
    const double inv_fx = 1.0 / frame.intrinsics.fx;
    const double inv_fy = 1.0 / frame.intrinsics.fy;
    const double cx = frame.intrinsics.cx;
    const double cy = frame.intrinsics.cy;
    const float min_d = cfg.min_depth_m;
    const float max_d = cfg.max_depth_m;

    const auto& T = frame.T_body_optical;
    const double r00 = T[0], r01 = T[1], r02 = T[2], tx = T[3];
    const double r10 = T[4], r11 = T[5], r12 = T[6], ty = T[7];
    const double r20 = T[8], r21 = T[9], r22 = T[10], tz = T[11];

    const double g00 = R_bg_b[0], g01 = R_bg_b[1], g02 = R_bg_b[2];
    const double g10 = R_bg_b[3], g11 = R_bg_b[4], g12 = R_bg_b[5];
    const double g20 = R_bg_b[6], g21 = R_bg_b[7], g22 = R_bg_b[8];

    const std::size_t max_pts =
        static_cast<std::size_t>((h + step - 1) / step) *
        static_cast<std::size_t>((w + step - 1) / step);
    if (compute_base_link) {
        out.points_base_link.reserve(max_pts);
    }
    if (compute_base_gravity) {
        out.points_base_gravity.reserve(max_pts);
    }

    const bool use_self_mask = cfg.enable_self_mask;
    const bool use_roi = cfg.enable_roi_crop;
    const bool fused_bg_only = (!compute_base_link && compute_base_gravity && !use_self_mask);

    // Pre-fuse M = R_bg_b * R_bc, t_bg = R_bg_b * t_bc for fast base_gravity-only path
    const double m00 = g00 * r00 + g01 * r10 + g02 * r20;
    const double m01 = g00 * r01 + g01 * r11 + g02 * r21;
    const double m02 = g00 * r02 + g01 * r12 + g02 * r22;
    const double m10 = g10 * r00 + g11 * r10 + g12 * r20;
    const double m11 = g10 * r01 + g11 * r11 + g12 * r21;
    const double m12 = g10 * r02 + g11 * r12 + g12 * r22;
    const double m20 = g20 * r00 + g21 * r10 + g22 * r20;
    const double m21 = g20 * r01 + g21 * r11 + g22 * r21;
    const double m22 = g20 * r02 + g21 * r12 + g22 * r22;
    const double tbx = g00 * tx + g01 * ty + g02 * tz;
    const double tby = g10 * tx + g11 * ty + g12 * tz;
    const double tbz = g20 * tx + g21 * ty + g22 * tz;

    std::size_t valid_count = 0;
    std::size_t self_masked = 0;
    std::size_t roi_filtered = 0;

    if (fused_bg_only) {
        for (int32_t v = 0; v < h; v += step) {
            const float* depth_row = frame.depth_m + static_cast<std::size_t>(v) * w;
            const uint8_t* mask_row =
                frame.valid_mask != nullptr ? (frame.valid_mask + static_cast<std::size_t>(v) * w) : nullptr;
            const double yn = (static_cast<double>(v) - cy) * inv_fy;
            const double y_term_x = m01 * yn + m02;
            const double y_term_y = m11 * yn + m12;
            const double y_term_z = m21 * yn + m22;

            for (int32_t u = 0; u < w; u += step) {
                if (mask_row != nullptr && mask_row[u] == 0) {
                    continue;
                }
                const float zf = depth_row[u];
                if (!std::isfinite(zf) || zf < min_d || zf > max_d) {
                    continue;
                }
                ++valid_count;
                const double z = static_cast<double>(zf);
                const double xn = (static_cast<double>(u) - cx) * inv_fx;
                const double x_bg = (m00 * xn + y_term_x) * z + tbx;
                const double y_bg = (m10 * xn + y_term_y) * z + tby;
                const double z_bg = (m20 * xn + y_term_z) * z + tbz;

                if (use_roi && !inside_aabb(x_bg, y_bg, z_bg, cfg.roi_min, cfg.roi_max)) {
                    ++roi_filtered;
                    continue;
                }
                out.points_base_gravity.push_back(Point3f{
                    static_cast<float>(x_bg),
                    static_cast<float>(y_bg),
                    static_cast<float>(z_bg),
                });
            }
        }
    } else {
        for (int32_t v = 0; v < h; v += step) {
            const float* depth_row = frame.depth_m + static_cast<std::size_t>(v) * w;
            const uint8_t* mask_row =
                frame.valid_mask != nullptr ? (frame.valid_mask + static_cast<std::size_t>(v) * w) : nullptr;
            const double yn = (static_cast<double>(v) - cy) * inv_fy;
            const double y_term_bx = r01 * yn + r02;
            const double y_term_by = r11 * yn + r12;
            const double y_term_bz = r21 * yn + r22;

            for (int32_t u = 0; u < w; u += step) {
                if (mask_row != nullptr && mask_row[u] == 0) {
                    continue;
                }
                const float zf = depth_row[u];
                if (!std::isfinite(zf) || zf < min_d || zf > max_d) {
                    continue;
                }
                ++valid_count;
                const double z = static_cast<double>(zf);
                const double xn = (static_cast<double>(u) - cx) * inv_fx;

                const double xb = (r00 * xn + y_term_bx) * z + tx;
                const double yb = (r10 * xn + y_term_by) * z + ty;
                const double zb = (r20 * xn + y_term_bz) * z + tz;

                if (use_self_mask && inside_aabb(xb, yb, zb, cfg.self_mask_min, cfg.self_mask_max)) {
                    ++self_masked;
                    continue;
                }

                if (compute_base_gravity) {
                    const double x_bg = g00 * xb + g01 * yb + g02 * zb;
                    const double y_bg = g10 * xb + g11 * yb + g12 * zb;
                    const double z_bg = g20 * xb + g21 * yb + g22 * zb;

                    if (use_roi && !inside_aabb(x_bg, y_bg, z_bg, cfg.roi_min, cfg.roi_max)) {
                        ++roi_filtered;
                        continue;
                    }
                    out.points_base_gravity.push_back(Point3f{
                        static_cast<float>(x_bg),
                        static_cast<float>(y_bg),
                        static_cast<float>(z_bg),
                    });
                    if (compute_base_link) {
                        out.points_base_link.push_back(Point3f{
                            static_cast<float>(xb),
                            static_cast<float>(yb),
                            static_cast<float>(zb),
                        });
                    }
                } else if (compute_base_link) {
                    if (use_roi && !inside_aabb(xb, yb, zb, cfg.roi_min, cfg.roi_max)) {
                        ++roi_filtered;
                        continue;
                    }
                    out.points_base_link.push_back(Point3f{
                        static_cast<float>(xb),
                        static_cast<float>(yb),
                        static_cast<float>(zb),
                    });
                }
            }
        }
    }

    out.valid_pixel_count = valid_count;
    out.filtered_self_mask_count = self_masked;
    out.filtered_roi_count = roi_filtered;

    if (cfg.enable_voxel_downsample) {
        if (compute_base_link && !out.points_base_link.empty()) {
            std::vector<Point3f> ds;
            st = voxel_downsample_points(out.points_base_link, cfg.voxel_size_m, ds);
            if (st != Status::kOk) {
                return st;
            }
            out.points_base_link.swap(ds);
        }
        if (compute_base_gravity && !out.points_base_gravity.empty()) {
            std::vector<Point3f> ds;
            st = voxel_downsample_points(out.points_base_gravity, cfg.voxel_size_m, ds);
            if (st != Status::kOk) {
                return st;
            }
            out.points_base_gravity.swap(ds);
        }
    }

    return Status::kOk;
}

}  // namespace quad_nav_core
