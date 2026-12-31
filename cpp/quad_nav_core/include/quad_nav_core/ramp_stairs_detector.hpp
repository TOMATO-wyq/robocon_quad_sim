#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

struct RampStairsDetectorConfig {
    SupportSurfaceConfig support{};

    // Physical ROI in B_g
    double roi_x_min_m = 0.40;
    double roi_x_max_m = 3.25;
    double roi_y_abs_max_m = 0.95;
    double roi_h_abs_max_m = 0.55;

    // Shared width bounds (Robocon2027 ramp_10 & stairs_07 are both 0.80 m wide)
    double nominal_width_m = 0.80;
    double width_min_m = 0.62;
    double width_max_m = 0.98;

    // Ramp geometric gates (Robocon2027 ramp_10: 20 deg, L=0.989 m, H=0.36 m)
    double ramp_angle_min_deg = 8.0;
    double ramp_angle_max_deg = 32.0;
    double ramp_max_cross_slope_deg = 6.0;
    double ramp_max_holdout_rms_m = 0.016;
    double ramp_min_span_m = 0.40;

    // Stairs geometric gates (Robocon2027 stairs_07: rise=0.12 m, tread=0.32 m, W=0.80 m)
    double stair_rise_min_m = 0.08;
    double stair_rise_max_m = 0.16;
    double stair_tread_min_m = 0.20;
    double stair_tread_max_m = 0.45;
    int32_t stair_min_levels = 2;
    double stair_max_holdout_rms_m = 0.018;

    // Strict mutual-exclusion competitive rule:
    // winning model holdout error must be at least 30% lower than competitor (ratio <= 0.70)
    double mutual_exclusion_error_ratio = 0.70;
    int32_t min_roi_points = 180;
};

struct RampStairsDetectionResult {
    double sim_time_s = 0.0;
    bool is_duplicate_frame = false;

    EvidenceStatus verdict = EvidenceStatus::kReject;
    ObstacleType detected_type = ObstacleType::kUnknown;  // kRamp or kStairs
    ActionGateLabel action_gate = ActionGateLabel::kPassableWalk;
    bool is_descending = false;

    std::array<double, 3> entrance_bg = {0.0, 0.0, 0.0};
    double axis_yaw_bg = 0.0;
    double width_m = 0.0;
    double slope_deg = 0.0;
    double visible_length_m = 0.0;

    // Stairs-specific fitted parameters
    int32_t step_count = 0;
    double step_rise_m = 0.0;
    double step_tread_m = 0.0;

    // Joint competitive holdout diagnostics (strict >=30% error margin)
    double ramp_holdout_rms_m = 0.0;
    double stairs_holdout_rms_m = 0.0;
    double holdout_error_ratio = 1.0;

    std::array<double, 9> R_bg_b = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    bool has_ground_plane = false;
    double ground_z_bg = -0.303;
    double confidence = 0.0;
    // Independent physical visibility of left (+t) and right (-t) lateral edges
    // (false if clipped by FOV border, masked/NaN, or occluded by foreground object)
    bool left_edge_visible = false;
    bool right_edge_visible = false;
};

Status validate_ramp_stairs_detector_config(const RampStairsDetectorConfig& cfg) noexcept;

class RampStairsDetector {
public:
    RampStairsDetector() = default;
    explicit RampStairsDetector(const RampStairsDetectorConfig& cfg);

    Status configure(const RampStairsDetectorConfig& cfg) noexcept;
    const RampStairsDetectorConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;

    Status detect(
        const DepthFrameView& frame,
        const std::array<double, 4>& imu_quat_wxyz,
        RampStairsDetectionResult& out,
        double foot_support_z_bg_override = std::numeric_limits<double>::quiet_NaN());

    Status detect_from_grid(
        double sim_time_s,
        const ProjectedRayGrid& grid,
        const SupportSegmentationResult& seg,
        RampStairsDetectionResult& out,
        double foot_support_z_bg_override = std::numeric_limits<double>::quiet_NaN());

    const ProjectedRayGrid& last_grid() const noexcept { return grid_scratch_; }

private:
    RampStairsDetectorConfig cfg_{};
    bool has_last_depth_time_ = false;
    double last_depth_time_s_ = 0.0;
    ProjectedRayGrid grid_scratch_{};
    std::vector<float> nx_scratch_;
    std::vector<float> ny_scratch_;
    std::vector<float> nz_scratch_;
    std::vector<uint8_t> n_valid_scratch_;
};

}  // namespace quad_nav_core
