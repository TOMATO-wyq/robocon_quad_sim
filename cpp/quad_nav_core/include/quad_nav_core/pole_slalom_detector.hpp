#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

constexpr std::size_t kMaxDetectedPoles = 12;

enum class RequiredCircleSource : int32_t {
    kNone = 0,
    kPrior = 1,
    kObserved = 2,
};

struct PoleSlalomDetectorConfig {
    SupportSurfaceConfig support{};

    // Physical ROI in B_g
    double roi_x_min_m = 0.40;
    double roi_x_max_m = 3.42;
    double roi_y_abs_max_m = 2.20;

    // Pole geometric bounds (default Robocon2027 short piles: d=0.10m, h=0.10m, pitch=0.90m;
    // increase height_max_m e.g. to 1.20m for real tall slalom poles)
    double nominal_radius_m = 0.05;
    double radius_min_m = 0.035;
    double radius_max_m = 0.065;

    double height_min_m = 0.07;
    double height_max_m = 0.13;
    double slice_h_min_m = 0.022;

    double max_cluster_span_m = 0.18;
    double max_circle_rms_m = 0.018;
    double min_arc_span_deg = 70.0;
    int32_t min_pole_points = 10;

    // Far-pole 2-DoF fixed-radius Huber center fit (prevents 3-DoF degeneracy at x > 1.6m)
    double far_pole_dist_m = 1.60;
    int32_t min_pole_points_far = 6;
    double min_arc_span_far_deg = 42.0;
    double far_chord_min_m = 0.045;
    double far_chord_max_m = 0.140;

    // Anti-wall isolation ring around pole center
    double isolation_inner_r_m = 0.13;
    double isolation_outer_r_m = 0.28;
    int32_t max_isolation_elev_points = 18;

    // L-array pitch & graph parameters
    double nominal_pitch_m = 0.90;
    double pitch_min_m = 0.78;
    double pitch_max_m = 1.02;
    double corner_angle_tol_deg = 16.0;
    double collinear_angle_tol_deg = 14.0;
    int32_t min_poles_for_pass = 2;

    // Required circle prior offset past arm ends / corner (Robocon2027: 0.45 m, diameter 0.30 m)
    double required_circle_offset_m = 0.45;
    double required_circle_radius_m = 0.15;
    int32_t long_arm_pole_count = 4;
    int32_t short_arm_pole_count = 3;
};

struct DetectedPole {
    bool valid = false;
    std::array<double, 2> center_bg = {0.0, 0.0};
    double radius_m = 0.0;
    double height_m = 0.0;
    double arc_span_deg = 0.0;
    double circle_rms_m = 0.0;
    int32_t point_count = 0;
};

struct PoleSlalomDetectionResult {
    double sim_time_s = 0.0;
    bool is_duplicate_frame = false;

    EvidenceStatus verdict = EvidenceStatus::kReject;
    ActionGateLabel action_gate = ActionGateLabel::kPassableWalk;

    int32_t num_poles = 0;
    std::array<DetectedPole, kMaxDetectedPoles> poles{};

    bool l_graph_valid = false;
    bool corner_detected = false;
    int32_t corner_pole_index = -1;
    bool upstream_clear_verified = false;
    std::array<double, 2> l_origin_bg = {0.0, 0.0};
    double long_arm_yaw_bg = 0.0;
    double short_arm_yaw_bg = 0.0;
    double measured_pitch_m = 0.0;

    // Derived required circles A (long arm end), B (short arm end), C (corner outside)
    RequiredCircleSource circles_source = RequiredCircleSource::kNone;
    bool circle_a_valid = false;
    std::array<double, 2> circle_a_bg = {0.0, 0.0};
    bool circle_b_valid = false;
    std::array<double, 2> circle_b_bg = {0.0, 0.0};
    bool circle_c_valid = false;
    std::array<double, 2> circle_c_bg = {0.0, 0.0};

    std::array<double, 9> R_bg_b = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    bool has_ground_plane = false;
    double ground_z_bg = -0.303;
    double confidence = 0.0;
};

Status validate_pole_slalom_detector_config(const PoleSlalomDetectorConfig& cfg) noexcept;

class PoleSlalomDetector {
public:
    PoleSlalomDetector() = default;
    explicit PoleSlalomDetector(const PoleSlalomDetectorConfig& cfg);

    Status configure(const PoleSlalomDetectorConfig& cfg) noexcept;
    const PoleSlalomDetectorConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;

    Status detect(
        const DepthFrameView& frame,
        const std::array<double, 4>& imu_quat_wxyz,
        PoleSlalomDetectionResult& out,
        double foot_support_z_bg_override = std::numeric_limits<double>::quiet_NaN());

    // Shared-preprocessing overload (avoids redundant depth projection & ground RANSAC per frame)
    Status detect_from_grid(
        double sim_time_s,
        const ProjectedRayGrid& grid,
        const SupportSegmentationResult& seg,
        PoleSlalomDetectionResult& out);

    const ProjectedRayGrid& last_grid() const noexcept { return grid_scratch_; }

private:
    PoleSlalomDetectorConfig cfg_{};
    bool has_last_depth_time_ = false;
    double last_depth_time_s_ = 0.0;
    ProjectedRayGrid grid_scratch_{};
};

}  // namespace quad_nav_core
