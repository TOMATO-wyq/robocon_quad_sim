#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Core>

#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

enum class EvidenceStatus : int32_t {
    kUnknown = 0,
    kPass = 1,
    kReject = 2,
};

enum class ObstacleType : int32_t {
    kUnknown = 0,
    kNarrowBridge = 1,
    kPoleSlalom = 2,
    kRamp = 3,
    kStairs = 4,
    kRoughPit = 5,
    kHighWall = 6,
    kLimitFrame = 7,
    kPlatformGap = 8,
    kSteppingStones = 9,
    kTireArray = 10,
};

enum class ActionGateLabel : int32_t {
    kPassableWalk = 0,
    kActionCrouch = 1,
    kActionJump = 2,
    kActionFoothold = 3,
    kHoldUnknown = 4,
};

enum class RayPierceEvidence : int32_t {
    kNoData = 0,            // Outside FOV or invalid/NaN pixel (NEVER counts as drop-off!)
    kDropOffConfirmed = 1,  // Real measured ray passed through extension plane and hit lower surface
    kHighContinuation = 2,  // Real measured ray hit surface at/above extension height (platform/wall)
    kOccludedNear = 3,      // Real measured ray hit an object closer than the extension point
};

const char* evidence_status_to_string(EvidenceStatus status) noexcept;
const char* obstacle_type_to_string(ObstacleType type) noexcept;
const char* action_gate_label_to_string(ActionGateLabel label) noexcept;

struct PlaneModel {
    bool valid = false;
    Eigen::Vector3d normal = Eigen::Vector3d(0.0, 0.0, 1.0);
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    double d = 0.0;  // normal.dot(p) + d = 0
    double rms_m = 0.0;
    double normal_tilt_deg = 0.0;
    int32_t inlier_count = 0;
    double height_above_ground_m = 0.0;
};

struct SupportSurfaceConfig {
    float min_depth_m = 0.28f;
    float max_depth_m = 3.50f;

    bool enable_self_mask = true;
    std::array<float, 3> self_mask_min = {-0.30f, -0.22f, -0.35f};
    std::array<float, 3> self_mask_max = {0.26f, 0.22f, 0.14f};

    // Prior ground Z in gravity-aligned body frame (XZ2 nominal standing height ~0.303 m)
    double foot_support_z_bg_m = -0.303;
    double foot_support_window_m = 0.10;

    // Gravity-constrained horizontal plane segmentation parameters
    double max_ground_tilt_deg = 6.0;
    double ground_ransac_thresh_m = 0.015;
    int32_t ground_ransac_iters = 80;
    int32_t min_ground_inliers = 120;
    int32_t max_plane_layers = 4;
};

struct ProjectedRayGrid {
    int32_t width = 0;
    int32_t height = 0;
    CameraIntrinsics intrinsics{};

    std::array<double, 9> R_bg_b = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    Eigen::Matrix3d R_bg_opt = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d R_opt_bg = Eigen::Matrix3d::Identity();
    Eigen::Vector3d camera_origin_bg = Eigen::Vector3d::Zero();
    double roll_rad = 0.0;
    double pitch_rad = 0.0;

    // Row-major [height * width]; valid == 0 means NaN/out-of-range/self-masked (NEVER fabricated)
    std::vector<uint8_t> valid;
    std::vector<float> px;       // B_g x (m)
    std::vector<float> py;       // B_g y (m)
    std::vector<float> pz;       // B_g z (m)
    std::vector<float> depth_m;  // optical z (m)
    std::vector<float> h_rel;    // signed height above reference ground plane (m), preserves negative drop-offs

    int32_t valid_pixel_count = 0;
    int32_t filtered_self_mask_count = 0;

    bool project_bg_to_pixel(
        const Eigen::Vector3d& p_bg,
        double& u_out,
        double& v_out,
        double& z_opt_out) const noexcept;

    // Positive ray-piercing test through a virtual top-plane extension point in B_g.
    // NaN / invalid / out-of-FOV pixels strictly return kNoData and NEVER count as a drop-off.
    RayPierceEvidence query_ray_pierce_dropoff(
        const Eigen::Vector3d& p_ext_bg,
        double h_top_m,
        double drop_min_m,
        double high_margin_m,
        int32_t patch_radius = 1) const noexcept;
};

struct SupportSegmentationResult {
    bool has_ground_plane = false;
    PlaneModel ground_plane{};
    std::vector<PlaneModel> plane_layers;
    double reference_z_bg = -0.303;
    int32_t valid_pixel_count = 0;
    int32_t negative_height_point_count = 0;
    double roll_rad = 0.0;
    double pitch_rad = 0.0;
};

Status validate_support_surface_config(const SupportSurfaceConfig& cfg) noexcept;

// Step 2: Reuses Stage 1 projection math (0.28..3.50m), self-mask, and B->B_g gravity alignment
// while preserving full organized ray geometry and strict NaN semantics.
Status build_projected_ray_grid(
    const DepthFrameView& frame,
    const std::array<double, 4>& imu_quat_wxyz,
    const SupportSurfaceConfig& cfg,
    ProjectedRayGrid& grid_out);

// Deterministic gravity-constrained plane RANSAC + Eigen SVD refit.
Status fit_plane_ransac_gravity_constrained(
    const std::vector<Eigen::Vector3d>& points,
    double inlier_thresh_m,
    double max_tilt_deg,
    int32_t max_iters,
    uint64_t seed,
    PlaneModel& plane_out,
    std::vector<uint8_t>* inlier_mask_out = nullptr);

// Step 3: Multi-layer horizontal plane segmentation using foot-support prior + gravity-constrained RANSAC.
// Never blindly treats the largest plane as absolute z=0; preserves multi-layer planes & negative heights.
Status segment_support_surfaces(
    ProjectedRayGrid& grid,
    const SupportSurfaceConfig& cfg,
    SupportSegmentationResult& seg_out,
    double foot_support_z_bg_override = std::numeric_limits<double>::quiet_NaN());

// Fast organized-grid surface normal estimation with one-sided edge-preserving fallback.
void compute_organized_normals(
    const ProjectedRayGrid& grid,
    double max_neighbor_jump_m,
    std::vector<float>& nx_out,
    std::vector<float>& ny_out,
    std::vector<float>& nz_out,
    std::vector<uint8_t>& n_valid_out);

}  // namespace quad_nav_core
