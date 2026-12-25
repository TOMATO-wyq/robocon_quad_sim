#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

struct ProjectionOutput {
    std::vector<Point3f> points_base_link;
    std::vector<Point3f> points_base_gravity;
    std::size_t valid_pixel_count = 0;
    std::size_t filtered_self_mask_count = 0;
    std::size_t filtered_roi_count = 0;
    double roll_rad = 0.0;
    double pitch_rad = 0.0;
};

// Back-project depth image into camera optical frame (+X right, +Y down, +Z forward)
Status project_depth_to_optical(
    const DepthFrameView& frame,
    const PointCloudConfig& cfg,
    std::vector<Point3f>& out_points);

// Full Stage 1 pipeline:
//   depth_m (+ valid_mask) -> P_C -> P_B (base_link) -> self-mask -> P_Bg (gravity aligned, yaw=0) -> ROI -> voxel
Status project_depth_to_pointclouds(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    const PointCloudConfig& cfg,
    bool compute_base_link,
    bool compute_base_gravity,
    ProjectionOutput& out);

// Fast O(N) 3D voxel-grid centroid downsampling (requires voxel_size_m >= kMinVoxelSizeM)
Status voxel_downsample_points(
    const std::vector<Point3f>& input,
    double voxel_size_m,
    std::vector<Point3f>& output);

}  // namespace quad_nav_core
