#pragma once

#include <array>
#include <cstdint>
#include <deque>

#include "quad_nav_core/bridge_detector.hpp"
#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/obstacle_detectors_ext.hpp"
#include "quad_nav_core/obstacle_track.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/path_tracker.hpp"
#include "quad_nav_core/pole_slalom_detector.hpp"
#include "quad_nav_core/pole_slalom_fsm.hpp"
#include "quad_nav_core/ramp_stairs_detector.hpp"
#include "quad_nav_core/ramp_stairs_fsm.hpp"
#include "quad_nav_core/rough_pit_detector.hpp"
#include "quad_nav_core/rough_pit_fsm.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

constexpr std::size_t kMaxMissionStages = 16;
constexpr std::size_t kMaxTombstones = 3;

enum class MissionState : int32_t {
    kIdle = 0,
    kRunningStage = 1,
    kStageTransition = 2,
    kMissionComplete = 3,
    kCapabilityHold = 4,
    kSafetyHold = 5,
    kFailed = 6,
    kPreStageAlign = 7,
    kTransitionSearch = 8,
};

enum class MissionFailureAttribution : int32_t {
    kNone = 0,
    kVisionFail = 1,
    kOdomDrift = 2,
    kTrackerSat = 3,
    kCapabilityGate = 4,  // gait_capability_gap (crouch/jump/foothold required)
    kGaitFail = 5,
    kTimeout = 6,
};

const char* mission_state_to_string(MissionState state) noexcept;
const char* mission_failure_attribution_to_string(MissionFailureAttribution attr) noexcept;

// Relative topological transition hint (strictly ZERO world coordinates / ground truth!)
struct TransitionHint {
    double transit_fwd_m = 0.0;
    double transit_lat_m = 0.0;
    double transit_turn_deg = 0.0;
    double search_yaw_half_deg = 22.0;
    double expect_lock_dist_min_m = 0.45;
    double expect_lock_dist_max_m = 3.20;
    double max_safe_advance_m = 2.00;  // e.g., 0.15 m on high platforms (platform_08/09) to prevent cliff falls!
};

struct MissionStageSpec {
    ObstacleType obstacle_type = ObstacleType::kNarrowBridge;
    double nominal_length_m = 3.00;
    double nominal_width_m = 0.40;
    double arm2_length_m = 0.0;
    double l_turn_deg = 90.0;
    bool expect_descending = false;
    bool capability_enabled = true;
    double timeout_s = 45.0;
    double post_stage_turn_deg = 0.0;
    TransitionHint transition_hint{};
};

struct ActionRequest {
    bool valid = false;
    bool trigger_ready = false;
    int32_t stage_index = 0;
    ObstacleType obstacle_type = ObstacleType::kUnknown;
    ActionGateLabel action_gate = ActionGateLabel::kHoldUnknown;
    std::array<double, 3> trigger_odom = {0.0, 0.0, 0.0};
    double axis_yaw_odom = 0.0;
    double standoff_m = 0.45;
    double width_m = 0.0;
    double height_m = 0.0;
    double gap_or_pitch_m = 0.0;
    std::array<double, 3> exit_odom = {0.0, 0.0, 0.0};
    int32_t num_footholds = 0;
    std::array<std::array<double, 3>, kMaxExtSubTargets> foothold_targets_odom{};
};

struct ActionFeedback {
    bool active = false;
    bool completed = false;
    bool failed = false;
    bool suppress_airborne_estop = false;
};

// Only the controller holding this stage's ready jump may own flight.
inline bool executing_jump(MissionState state, int stage, const ActionRequest& r,
                           const ActionFeedback& f) noexcept {
    return state == MissionState::kCapabilityHold && r.valid && r.trigger_ready &&
           r.stage_index == stage && r.action_gate == ActionGateLabel::kActionJump &&
           f.active && f.suppress_airborne_estop && !f.completed && !f.failed;
}

struct MissionCourseConfig {
    int32_t num_stages = 0;
    std::array<MissionStageSpec, kMaxMissionStages> stages{};

    BridgeDetectorConfig bridge_detector{};
    ObstacleTrackConfig bridge_track{};
    BridgeFsmConfig bridge_fsm{};

    PoleSlalomDetectorConfig pole_detector{};
    PoleSlalomFsmConfig pole_fsm{};

    RampStairsDetectorConfig ramp_stairs_detector{};
    RampStairsFsmConfig ramp_fsm{};
    RampStairsFsmConfig stairs_fsm{};

    RoughPitDetectorConfig rough_pit_detector{};
    RoughPitFsmConfig rough_pit_fsm{};

    ExtObstacleDetectorConfig ext_detector{};

    double min_odom_confidence = 0.04;
    double odom_timeout_s = 0.15;
    double max_tilt_stop_rad = 0.68;
    double transition_turn_speed_rad_s = 0.65;
};

struct MissionStageLog {
    int32_t stage_index = 0;
    ObstacleType obstacle_type = ObstacleType::kUnknown;
    bool entered = false;
    bool locked = false;
    bool completed = false;
    double enter_time_s = 0.0;
    double first_lock_time_s = -1.0;
    double first_lock_dist_m = -1.0;
    double clear_time_s = -1.0;
    ActionGateLabel action_gate = ActionGateLabel::kPassableWalk;
    MissionFailureAttribution failure_attribution = MissionFailureAttribution::kNone;
};

struct MissionOutput {
    MissionState mission_state = MissionState::kIdle;
    BridgeFsmState active_skill_state = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason = BridgeHoldReason::kNone;
    ActionGateLabel action_gate = ActionGateLabel::kPassableWalk;
    MissionFailureAttribution failure_attribution = MissionFailureAttribution::kNone;

    int32_t active_stage_index = 0;
    int32_t num_stages = 0;
    int32_t completed_stages = 0;
    ObstacleType active_obstacle_type = ObstacleType::kUnknown;
    bool mission_completed = false;

    double vx_cmd = 0.0;
    double vy_cmd = 0.0;
    double wz_cmd = 0.0;

    bool active_target_locked = false;
    std::array<double, 3> active_anchor_odom = {0.0, 0.0, 0.0};
    double active_axis_yaw_odom = 0.0;
    double active_stage_elapsed_s = 0.0;

    // REP-105 relative odom covariance increment since current stage lock
    double rel_odom_pos_std_m = 0.0;
    double rel_odom_yaw_std_rad = 0.0;
    bool trigger_ready = false;
    bool cliff_guard_active = false;
};

Status validate_mission_course_config(const MissionCourseConfig& cfg) noexcept;

class MissionManager {
public:
    MissionManager() noexcept;
    explicit MissionManager(const MissionCourseConfig& cfg) noexcept;

    Status configure(const MissionCourseConfig& cfg) noexcept;
    void reset() noexcept;
    // Invalidate a broken odometry segment without restarting completed stages.
    void interrupt_observations() noexcept;

    const MissionCourseConfig& config() const noexcept { return cfg_; }
    MissionState mission_state() const noexcept { return mission_state_; }
    int32_t active_stage_index() const noexcept { return stage_index_; }
    const Path2D& active_path() const noexcept;
    bool has_active_path() const noexcept;
    const BridgeFsmOutput& bridge_evidence() const noexcept { return bridge_evidence_; }
    const MissionStageLog& stage_log(int32_t index) const noexcept;
    const PoleSlalomFsmOutput& last_pole_slalom_output() const noexcept { return last_pole_fsm_out_; }
    const ActionRequest& active_action_request() const noexcept { return action_request_; }
    void set_action_feedback(const ActionFeedback& fb) noexcept;

    // Advance MissionManager by one 50 Hz control tick using strictly whitelisted sensors.
    Status step(
        double sim_time_s,
        const LegOdomState& odom_state,
        double odom_age_s,
        const std::array<double, kNumJoints>& q_joints,
        const DepthFrameView* depth_frame_opt,
        const std::array<double, 4>* imu_quat_wxyz_opt,
        MissionOutput& out) noexcept;

private:
    struct CompletedStageTombstone {
        bool valid = false;
        std::array<double, 2> entrance_odom = {0.0, 0.0};
        std::array<double, 2> exit_odom = {0.0, 0.0};
        double axis_yaw_odom = 0.0;
        double length_m = 1.0;
        double inflated_half_width_m = 0.50;
    };

    struct ExtLockVote {
        bool valid = false;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        double yaw = 0.0;
    };

    void activate_current_stage(double sim_time_s, const LegOdomState& odom) noexcept;
    void finish_current_stage(double sim_time_s, const LegOdomState& odom) noexcept;
    void record_stage_tombstone(const LegOdomState& odom) noexcept;
    bool is_in_tombstone_or_behind_exit(double ox, double oy) const noexcept;
    bool has_foreground_corridor_hazard(
        const ProjectedRayGrid& grid, double dist_m, double lat_y_m) const noexcept;
    bool is_cliff_safe_ahead(const ProjectedRayGrid& grid) const noexcept;
    void snapshot_odom_cov_at_lock(const LegOdomState& odom) noexcept;
    LegOdomState make_relative_cov_odom(const LegOdomState& odom) const noexcept;
    bool build_ext_pre_stage_align_path(const LegOdomState& odom) noexcept;
    void enter_safety_hold(
        BridgeHoldReason reason,
        MissionFailureAttribution attr,
        MissionOutput& out) noexcept;
    void populate_output(double sim_time_s, const LegOdomState& odom, MissionOutput& out) const noexcept;

    MissionCourseConfig cfg_{};
    MissionState mission_state_ = MissionState::kIdle;
    BridgeFsmState active_skill_state_ = BridgeFsmState::kSearch;
    BridgeHoldReason hold_reason_ = BridgeHoldReason::kNone;
    ActionGateLabel action_gate_ = ActionGateLabel::kPassableWalk;
    MissionFailureAttribution failure_attr_ = MissionFailureAttribution::kNone;

    int32_t stage_index_ = 0;
    int32_t completed_stages_ = 0;
    std::array<MissionStageLog, kMaxMissionStages> stage_logs_{};

    // Completed-stage spatial tombstones (last 3 stages) + last exit frame for turn anchoring
    std::deque<CompletedStageTombstone> tombstones_;
    bool has_prev_exit_anchor_ = false;
    std::array<double, 2> prev_exit_odom_ = {0.0, 0.0};
    double prev_exit_axis_yaw_odom_ = 0.0;

    // Shared 25Hz preprocessing buffers (built ONCE per new depth frame!)
    ProjectedRayGrid shared_grid_{};
    SupportSegmentationResult shared_seg_{};
    bool has_shared_grid_ = false;
    double stage_start_stamp_s_ = 0.0;
    double last_shared_depth_time_s_ = -1.0;

    // Single-source C++17 detectors and skill FSMs
    BridgeDetector bridge_det_{};
    ObstacleTrackBank bridge_track_{};  // Also serves as 256-entry OdomHistoryBuffer for ALL detectors!
    BridgeSkillFSM bridge_fsm_{};
    BridgeFsmOutput bridge_evidence_{};

    PoleSlalomDetector pole_det_{};
    PoleSlalomSkillFSM pole_fsm_{};
    PoleSlalomFsmOutput last_pole_fsm_out_{};

    RampStairsDetector ramp_stairs_det_{};
    RampStairsSkillFSM ramp_stairs_fsm_{};

    RoughPitDetector rough_pit_det_{};
    RoughPitSkillFSM rough_pit_fsm_{};

    ExtObstacleDetector ext_det_{};
    std::deque<ExtLockVote> ext_vote_window_;
    PathTracker ext_align_tracker_{};
    Path2D ext_align_path_{};
    bool has_ext_align_path_ = false;
    int32_t ext_align_settle_ticks_ = 0;
    double last_settle_stamp_s_ = -1.0;
    ActionRequest action_request_{};
    ActionFeedback action_feedback_{};

    // Three-phase cliff-safe TRANSITION_SEARCH state
    double transition_target_yaw_ = 0.0;
    int32_t transition_settle_ticks_ = 0;
    int32_t search_scan_phase_ = 0;  // 0: 0->+yaw, 1: +yaw->-yaw, 2: -yaw->0, 3: cliff-safe advance
    double search_base_yaw_ = 0.0;
    double search_origin_x_ = 0.0;
    double search_origin_y_ = 0.0;
    bool cliff_guard_active_ = false;

    // REP-105 relative covariance baseline snapshot at each stage lock
    bool has_cov_snapshot_ = false;
    double odom_var_xy_at_lock_ = 0.0;
    double odom_var_yaw_at_lock_ = 0.0;

    bool active_target_locked_ = false;
    std::array<double, 3> active_anchor_odom_ = {0.0, 0.0, 0.0};
    double active_axis_yaw_odom_ = 0.0;
    double active_stage_width_m_ = 0.80;
    double active_stage_length_m_ = 1.50;
    int32_t tracker_sat_ticks_ = 0;
    int32_t airborne_ticks_ = 0;
    Path2D empty_path_{};
};

}  // namespace quad_nav_core
