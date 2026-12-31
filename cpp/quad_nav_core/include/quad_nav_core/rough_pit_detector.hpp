#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

struct RoughPitDetectorConfig {
    SupportSurfaceConfig support{};

    // Physical ROI in B_g
    double roi_x_min_m = 0.40;
    double roi_x_max_m = 3.20;
    double roi_y_abs_max_m = 1.25;
    double roi_h_min_m = -0.05;
    double roi_h_max_m = 0.24;

    // 2 cm grid + 0.20 m window local-plane-detrended P90-P10 roughness
    double grid_res_m = 0.02;
    double window_size_m = 0.20;
    int32_t min_window_cells = 22;
    double roughness_min_m = 0.015;
    double roughness_max_m = 0.065;
    double min_rough_area_m2 = 0.20;
    int32_t min_rough_windows = 8;

    // Pit walls (0.15 m tall) & inner corridor width (0.95 m)
    double wall_h_min_m = 0.125;
    double wall_h_max_m = 0.195;
    double inner_width_min_m = 0.65;
    double inner_width_max_m = 1.30;
    double nominal_inner_width_m = 0.95;
};

struct RoughPitDetectionResult {
    double sim_time_s = 0.0;
    bool is_duplicate_frame = false;

    EvidenceStatus verdict = EvidenceStatus::kReject;
    ActionGateLabel action_gate = ActionGateLabel::kPassableWalk;

    std::array<double, 3> entrance_bg = {0.0, 0.0, 0.0};
    std::array<double, 2> rough_center_bg = {0.0, 0.0};
    double axis_yaw_bg = 0.0;
    double inner_width_m = 0.0;

    // Detrended roughness diagnostics
    double roughness_p90_p10_median_m = 0.0;
    double roughness_p90_p10_p90_m = 0.0;
    double rough_area_m2 = 0.0;
    int32_t rough_window_count = 0;

    // Pit structure flags
    bool walls_detected = false;
    bool paired_wall_ends = false;
    std::array<double, 2> far_edge_bg = {0.0, 0.0};
    bool separator_detected = false;
    int32_t wall_point_count = 0;

    // Live lateral corridor centerline & heading in B_g (C++-only; c_api ABI unchanged).
    // Works both during outside approach (elevated pit silhouette or raised side walls)
    // and inside elevated Arm-1 / Arm-2 corridors (outer cliff drop-offs).
    bool corridor_valid = false;
    bool corridor_dual_sided = false;
    std::array<double, 2> corridor_point_bg = {0.0, 0.0};
    double corridor_yaw_bg = 0.0;
    double corridor_width_m = 0.0;

    // Exact outer edge of elevated far wall before cliff drop-off onto flat arena floor
    // (used for Arm-1 L-corner anchoring and Arm-2 exit verification).
    bool far_dropoff_valid = false;
    std::array<double, 2> far_dropoff_bg = {0.0, 0.0};

    // True ONLY when an actual flat-floor -> elevated-pit front entrance step was directly
    // observed in front of the robot (never true when cropped by the near-FOV boundary).
    bool entrance_front_edge_valid = false;

    std::array<double, 9> R_bg_b = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    bool has_ground_plane = false;
    double ground_z_bg = -0.303;
    double confidence = 0.0;
};

Status validate_rough_pit_detector_config(const RoughPitDetectorConfig& cfg) noexcept;

class RoughPitDetector {
public:
    RoughPitDetector() = default;
    explicit RoughPitDetector(const RoughPitDetectorConfig& cfg);

    Status configure(const RoughPitDetectorConfig& cfg) noexcept;
    const RoughPitDetectorConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;

    Status detect(
        const DepthFrameView& frame,
        const std::array<double, 4>& imu_quat_wxyz,
        RoughPitDetectionResult& out,
        double foot_support_z_bg_override = std::numeric_limits<double>::quiet_NaN());

    Status detect_from_grid(
        double sim_time_s,
        const ProjectedRayGrid& grid,
        const SupportSegmentationResult& seg,
        RoughPitDetectionResult& out);

    const ProjectedRayGrid& last_grid() const noexcept { return grid_scratch_; }

private:
    RoughPitDetectorConfig cfg_{};
    bool has_last_depth_time_ = false;
    double last_depth_time_s_ = 0.0;
    ProjectedRayGrid grid_scratch_{};
};

}  // namespace quad_nav_core
