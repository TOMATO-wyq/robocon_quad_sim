#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

constexpr std::size_t kMaxExtSubTargets = 12;

struct ExtObstacleDetectorConfig {
    SupportSurfaceConfig support{};

    // Robot dynamic height envelope (XZ2 standing camera top ~0.408 m)
    double robot_standing_height_m = 0.408;
    double robot_crouch_height_m = 0.24;
    bool crouch_capability_enabled = false;
    bool jump_capability_enabled = false;
    bool foothold_capability_enabled = false;

    // 1. High wall (Robocon2027 high_wall_00: W=0.80, H=0.30, thick=0.08)
    double high_wall_width_min_m = 0.62;
    double high_wall_width_max_m = 0.98;
    double high_wall_height_min_m = 0.24;
    double high_wall_height_max_m = 0.38;
    double high_wall_min_vertical_coverage = 0.70;

    // 2. Limit frame (outer 0.88x0.88, clear W=0.80, clear H=0.29; rejects side 0.38m holes & solid wall)
    double limit_frame_clear_width_min_m = 0.65;
    double limit_frame_clear_width_max_m = 0.96;
    double limit_frame_clear_height_min_m = 0.22;
    double limit_frame_clear_height_max_m = 0.36;
    int32_t limit_frame_min_bg_pierce_rays = 5;

    // 3. Platform gap (0.80x0.80x0.36, net gap 0.36m; NaN NEVER counts as gap!)
    double gap_min_width_m = 0.30;
    double gap_max_width_m = 0.42;
    double gap_max_bank_height_diff_m = 0.03;
    double gap_max_edge_parallel_err_deg = 8.0;
    int32_t gap_min_pierce_rays = 3;

    // 4. Stepping stones (2x3 staggered 0.20x0.20x0.10, same top height as end platforms!)
    double stone_size_min_m = 0.14;
    double stone_size_max_m = 0.26;
    double stone_safe_inner_half_m = 0.06;
    int32_t stone_min_count = 2;

    // 5. Tire array (2x4 pitch 0.55, outer D=0.55, H=0.165; NaN NEVER counts as tire hole!)
    double tire_outer_r_min_m = 0.22;
    double tire_outer_r_max_m = 0.32;
    double tire_pitch_min_m = 0.45;
    double tire_pitch_max_m = 0.65;
    double tire_height_min_m = 0.12;
    double tire_height_max_m = 0.21;
    int32_t tire_min_count = 2;
};

struct ExtSubTarget {
    bool valid = false;
    std::array<double, 3> center_bg = {0.0, 0.0, 0.0};
    double size_x_m = 0.0;
    double size_y_m = 0.0;
    double safe_radius_m = 0.0;
};

struct ExtObstacleDetectionResult {
    double sim_time_s = 0.0;
    bool is_duplicate_frame = false;

    ObstacleType target_type = ObstacleType::kUnknown;
    EvidenceStatus verdict = EvidenceStatus::kReject;
    ActionGateLabel action_gate = ActionGateLabel::kHoldUnknown;
    bool passable_with_current_capability = false;

    // Trigger line / anchor pose in B_g
    std::array<double, 3> trigger_bg = {0.0, 0.0, 0.0};
    double axis_yaw_bg = 0.0;

    // Primary measured geometric quantities
    double width_m = 0.0;
    double height_m = 0.0;        // wall height, frame clear height, tire height, etc.
    double gap_or_pitch_m = 0.0;  // platform gap width, stone/tire pitch
    double coverage_or_fill = 0.0;
    int32_t positive_ray_count = 0;  // verified rays under frame / through gap / inside tire (NEVER NaN!)

    // Detected sub-targets (stepping stones safe footholds / tire centers)
    int32_t num_sub_targets = 0;
    std::array<ExtSubTarget, kMaxExtSubTargets> sub_targets{};

    std::array<double, 9> R_bg_b = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    bool has_ground_plane = false;
    double ground_z_bg = -0.303;
    double confidence = 0.0;
};

Status validate_ext_obstacle_detector_config(const ExtObstacleDetectorConfig& cfg) noexcept;

class ExtObstacleDetector {
public:
    ExtObstacleDetector() = default;
    explicit ExtObstacleDetector(const ExtObstacleDetectorConfig& cfg);

    Status configure(const ExtObstacleDetectorConfig& cfg) noexcept;
    const ExtObstacleDetectorConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;

    // Detect and verify one specific extended obstacle type:
    // kHighWall, kLimitFrame, kPlatformGap, kSteppingStones, or kTireArray.
    Status detect(
        ObstacleType target_type,
        const DepthFrameView& frame,
        const std::array<double, 4>& imu_quat_wxyz,
        ExtObstacleDetectionResult& out,
        double foot_support_z_bg_override = std::numeric_limits<double>::quiet_NaN());

    Status detect_from_grid(
        ObstacleType target_type,
        double sim_time_s,
        const ProjectedRayGrid& grid,
        const SupportSegmentationResult& seg,
        ExtObstacleDetectionResult& out);

    const ProjectedRayGrid& last_grid() const noexcept { return grid_scratch_; }

private:
    void detect_high_wall(const ProjectedRayGrid& grid, const SupportSegmentationResult& seg, ExtObstacleDetectionResult& out);
    void detect_limit_frame(const ProjectedRayGrid& grid, const SupportSegmentationResult& seg, ExtObstacleDetectionResult& out);
    void detect_platform_gap(const ProjectedRayGrid& grid, const SupportSegmentationResult& seg, ExtObstacleDetectionResult& out);
    void detect_stepping_stones(const ProjectedRayGrid& grid, const SupportSegmentationResult& seg, ExtObstacleDetectionResult& out);
    void detect_tire_array(const ProjectedRayGrid& grid, const SupportSegmentationResult& seg, ExtObstacleDetectionResult& out);

    ExtObstacleDetectorConfig cfg_{};
    bool has_last_depth_time_ = false;
    double last_depth_time_s_ = 0.0;
    ObstacleType last_target_type_ = ObstacleType::kUnknown;
    ProjectedRayGrid grid_scratch_{};
    std::vector<float> nx_scratch_;
    std::vector<float> ny_scratch_;
    std::vector<float> nz_scratch_;
    std::vector<uint8_t> n_valid_scratch_;
};

}  // namespace quad_nav_core
