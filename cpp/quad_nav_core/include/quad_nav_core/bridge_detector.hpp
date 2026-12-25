#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

enum class BridgeRejectReason : int32_t {
    kNone = 0,
    kDuplicateFrame = 1,
    kInsufficientValidPoints = 2,
    kNoGroundReference = 3,
    kNoElevatedComponent = 4,
    kPlaneQualityFailed = 5,
    kHeightOutOfRange = 6,
    kCovisibleLengthTooShort = 7,
    kEdgesNotParallel = 8,
    kWidthOutOfRange = 9,
    kWidthFluctuationTooHigh = 10,
    kLengthOutOfRange = 11,
    kOrientationAmbiguous = 12,
    kBridgeVsPlatformFailed = 13,
    kBridgeVsPlatformUnknown = 14,
};

const char* bridge_reject_reason_to_string(BridgeRejectReason reason) noexcept;

struct BridgeDetectorConfig {
    SupportSurfaceConfig support{};

    // Step 4: Physical ROI in B_g (default narrow bridge ROI, configurable)
    double roi_x_min_m = 0.45;
    double roi_x_max_m = 3.35;
    double roi_y_abs_max_m = 0.95;
    double roi_h_min_m = -0.20;
    double roi_h_max_m = 0.22;

    // Target narrow bridge dimensions (default Robocon2027 platform_04: W=0.40m, H=0.10m, L=3.00m)
    double nominal_width_m = 0.40;
    double width_min_m = 0.35;
    double width_max_m = 0.45;

    double nominal_height_m = 0.10;
    double height_min_m = 0.07;
    double height_max_m = 0.13;

    double length_min_m = 0.80;
    double length_max_m = 3.60;

    // Edge & surface quality gates
    double min_covisible_length_m = 0.50;
    double max_edge_parallel_err_deg = 5.0;
    double max_width_fluctuation_m = 0.04;

    int32_t min_component_points = 120;
    double min_visible_area_m2 = 0.14;
    double max_plane_tilt_deg = 5.0;
    double max_plane_rms_m = 0.008;
    double min_plane_inlier_ratio = 0.85;
    double pixel_normal_max_tilt_deg = 16.0;
    double slice_step_m = 0.04;

    // Anti-confusion (bridge_vs_platform) & approach->entrance->interior orientation gates
    double dropoff_min_height_diff_m = 0.05;
    double dropoff_strip_inner_m = 0.05;
    double dropoff_strip_outer_m = 0.30;
    double min_side_dropoff_ratio = 0.55;
    int32_t min_side_dropoff_slices = 4;
    double max_side_high_cont_ratio = 0.12;

    double approach_corridor_min_m = 0.05;
    double approach_corridor_max_m = 0.40;
    int32_t min_approach_ground_points = 15;
    double min_interior_continuity_ratio = 0.78;

    // Strict exit visibility gates (never fabricate length from truncated cloud)
    double exit_range_margin_m = 0.22;
    int32_t exit_fov_margin_px = 10;
    double exit_check_dist_m = 0.28;
    int32_t min_exit_ground_points = 15;
};

struct BridgeDetectionResult {
    double sim_time_s = 0.0;
    bool is_duplicate_frame = false;

    EvidenceStatus verdict = EvidenceStatus::kReject;
    EvidenceStatus bridge_vs_platform_status = EvidenceStatus::kUnknown;
    BridgeRejectReason reject_reason = BridgeRejectReason::kNone;

    // Pose in gravity-aligned body frame B_g
    std::array<double, 3> entrance_bg = {0.0, 0.0, 0.0};
    double axis_yaw_bg = 0.0;
    std::array<double, 9> R_bg_b = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };

    // Measured geometry (length_m is NaN when length_known == false)
    double width_m = 0.0;
    double height_m = 0.0;
    bool length_known = false;
    double length_m = std::numeric_limits<double>::quiet_NaN();
    double covisible_length_m = 0.0;

    // Quality & anti-confusion diagnostics
    double plane_rms_m = 0.0;
    double plane_inlier_ratio = 0.0;
    double plane_tilt_deg = 0.0;
    double edge_parallel_err_deg = 0.0;
    double width_fluctuation_m = 0.0;
    double visible_area_m2 = 0.0;
    int32_t inlier_point_count = 0;

    double left_dropoff_ratio = 0.0;
    double right_dropoff_ratio = 0.0;
    double left_high_cont_ratio = 0.0;
    double right_high_cont_ratio = 0.0;
    double approach_ground_ratio = 0.0;
    double interior_continuity_ratio = 0.0;
    double confidence = 0.0;

    bool has_ground_plane = false;
    double ground_z_bg = -0.303;
    double ground_tilt_deg = 0.0;
    int32_t negative_height_points = 0;

    // Fitted 2D edge segments in B_g (for RViz / first-person overlay visualization)
    std::array<double, 2> left_edge_start_bg = {0.0, 0.0};
    std::array<double, 2> left_edge_end_bg = {0.0, 0.0};
    std::array<double, 2> right_edge_start_bg = {0.0, 0.0};
    std::array<double, 2> right_edge_end_bg = {0.0, 0.0};
    std::array<double, 2> entrance_left_bg = {0.0, 0.0};
    std::array<double, 2> entrance_right_bg = {0.0, 0.0};
};

Status validate_bridge_detector_config(const BridgeDetectorConfig& cfg) noexcept;

class BridgeDetector {
public:
    BridgeDetector() = default;
    explicit BridgeDetector(const BridgeDetectorConfig& cfg);

    Status configure(const BridgeDetectorConfig& cfg) noexcept;
    const BridgeDetectorConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;

    // Execute Steps 1-5 of the unified geometric verification framework for Narrow Bridge.
    // Strictly consumes whitelisted DepthFrameView + tilt-only imu_quat_wxyz (zero ground truth).
    Status detect(
        const DepthFrameView& frame,
        const std::array<double, 4>& imu_quat_wxyz,
        BridgeDetectionResult& out,
        double foot_support_z_bg_override = std::numeric_limits<double>::quiet_NaN());

    // Access last frame's projected grid for debug/overlay (optional)
    const ProjectedRayGrid& last_grid() const noexcept { return grid_scratch_; }

private:
    BridgeDetectorConfig cfg_{};
    bool has_last_depth_time_ = false;
    double last_depth_time_s_ = 0.0;

    // Reusable scratch buffers (zero per-frame heap churn in steady state)
    ProjectedRayGrid grid_scratch_{};
    std::vector<float> nx_scratch_;
    std::vector<float> ny_scratch_;
    std::vector<float> nz_scratch_;
    std::vector<uint8_t> n_valid_scratch_;
};

}  // namespace quad_nav_core
