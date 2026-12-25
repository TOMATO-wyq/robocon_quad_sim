#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

#include "quad_nav_core/bridge_detector.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

enum class TrackState : int32_t {
    kNone = 0,
    kTentative = 1,
    kLocked = 2,
    kLost = 3,
};

const char* track_state_to_string(TrackState state) noexcept;

struct ObstacleTrackConfig {
    int32_t window_size = 6;              // Sliding window over recent new depth frames
    int32_t min_consistent_votes = 4;     // Require >= 4 of 6 consistent frames to lock

    double max_pos_innov_m = 0.05;        // Entrance XY innovation gate (<= 0.05 m)
    double max_z_innov_m = 0.06;          // Entrance Z innovation gate
    double max_yaw_innov_deg = 5.0;       // Axis yaw innovation gate (<= 5 deg)
    double max_width_innov_m = 0.05;      // Width consistency gate
    double max_height_innov_m = 0.04;     // Height consistency gate

    double max_odom_pos_var_m2 = 0.09;    // Pose covariance gate (x, y variance)
    double max_odom_yaw_var_rad2 = 0.09;  // Yaw covariance gate
    double min_odom_confidence = 0.30;    // LegOdom confidence gate
    double max_odom_age_s = 0.10;         // Max timestamp mismatch for odom lookup

    // Small-gain smooth fusion (shortest-arc angle update)
    double smooth_alpha_pos = 0.25;
    double smooth_alpha_yaw = 0.25;
    double smooth_alpha_dim = 0.20;

    // H-frame anchor P1 = (-a, 0), P2 = (0, 0), P3 = (L/2, 0), P4 = (L, 0)
    double approach_offset_a_m = 0.45;
    int32_t min_length_votes = 2;

    int32_t max_tentative_misses = 4;
    int32_t max_locked_misses = 25;
    int32_t odom_buffer_capacity = 256;
};

struct BridgeAnchorSet {
    bool p1_valid = false;
    std::array<double, 3> p1_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> p1_bg = {0.0, 0.0, 0.0};

    bool p2_valid = false;
    std::array<double, 3> p2_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> p2_bg = {0.0, 0.0, 0.0};

    bool p3_valid = false;  // Valid ONLY when length_known == true
    std::array<double, 3> p3_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> p3_bg = {0.0, 0.0, 0.0};

    bool p4_valid = false;  // Valid ONLY when length_known == true
    std::array<double, 3> p4_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> p4_bg = {0.0, 0.0, 0.0};
};

struct BridgeTrackState {
    int32_t track_id = 0;
    TrackState state = TrackState::kNone;
    bool is_locked = false;
    bool is_duplicate_frame = false;
    double last_update_time_s = 0.0;

    // Locked/filtered pose in odom frame O
    std::array<double, 3> entrance_odom = {0.0, 0.0, 0.0};
    double axis_yaw_odom = 0.0;

    // Predicted/projected pose in current gravity-aligned body frame B_g
    std::array<double, 3> entrance_bg_pred = {0.0, 0.0, 0.0};
    double axis_yaw_bg_pred = 0.0;

    // Filtered dimensions (length_m stays NaN unless length_known == true)
    double width_m = 0.0;
    double height_m = 0.0;
    bool length_known = false;
    double length_m = std::numeric_limits<double>::quiet_NaN();

    int32_t consistent_votes = 0;
    int32_t window_count = 0;
    int32_t total_hits = 0;
    int32_t consecutive_misses = 0;

    double last_pos_innov_m = 0.0;
    double last_yaw_innov_deg = 0.0;
    double confidence = 0.0;

    BridgeAnchorSet anchors{};
};

Status validate_obstacle_track_config(const ObstacleTrackConfig& cfg) noexcept;

class ObstacleTrackBank {
public:
    ObstacleTrackBank() = default;
    explicit ObstacleTrackBank(const ObstacleTrackConfig& cfg);

    Status configure(const ObstacleTrackConfig& cfg) noexcept;
    const ObstacleTrackConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;

    // Push whitelisted LegOdomState into time-ordered buffer for exact T_OB(t_capture) interpolation
    Status push_odom(const LegOdomState& odom_state) noexcept;

    // Interpolate T_OB(t_capture) from odom ring buffer (linear pos + SLERP quat)
    Status interpolate_odom(double t_capture_s, LegOdomState& out_state) const noexcept;

    // Step 6: Update multi-frame odom tracks with an explicit synchronized odom state at t_capture.
    // Duplicate depth frames NEVER vote (only return current predicted projection in B_g).
    Status update(
        const BridgeDetectionResult& det,
        const LegOdomState& odom_at_capture,
        BridgeTrackState& out_primary_track) noexcept;

    // Step 6 using buffered odom history interpolated at det.sim_time_s
    Status update_from_buffer(
        const BridgeDetectionResult& det,
        BridgeTrackState& out_primary_track) noexcept;

    // Project active/locked track into current B_g without voting (for non-depth control ticks)
    Status predict_for_odom(
        const LegOdomState& current_odom,
        const std::array<double, 9>* R_bg_b_opt,
        BridgeTrackState& out_primary_track) const noexcept;

    bool has_locked_track() const noexcept;
    int32_t active_track_count() const noexcept { return static_cast<int32_t>(tracks_.size()); }

private:
    struct InternalTrack {
        int32_t track_id = 0;
        TrackState state = TrackState::kTentative;
        double last_update_time_s = 0.0;

        std::array<double, 3> entrance_odom = {0.0, 0.0, 0.0};
        double axis_yaw_odom = 0.0;
        double width_m = 0.0;
        double height_m = 0.0;

        bool length_known = false;
        double length_m = std::numeric_limits<double>::quiet_NaN();
        int32_t length_votes = 0;

        std::deque<uint8_t> vote_window;  // 1 = consistent hit, 0 = miss
        int32_t total_hits = 0;
        int32_t consecutive_misses = 0;
        double last_pos_innov_m = 0.0;
        double last_yaw_innov_deg = 0.0;
        double confidence = 0.0;
    };

    bool validate_odom_state(const LegOdomState& odom, bool check_cov_gate) const noexcept;
    void fill_track_output(
        const InternalTrack& tr,
        const LegOdomState& odom,
        const std::array<double, 9>& R_bg_b,
        bool is_duplicate,
        BridgeTrackState& out) const noexcept;
    const InternalTrack* select_primary_track() const noexcept;

    ObstacleTrackConfig cfg_{};
    std::deque<LegOdomState> odom_buffer_;
    std::vector<InternalTrack> tracks_;
    int32_t next_track_id_ = 1;
    bool has_last_depth_time_ = false;
    double last_depth_time_s_ = 0.0;
};

}  // namespace quad_nav_core
