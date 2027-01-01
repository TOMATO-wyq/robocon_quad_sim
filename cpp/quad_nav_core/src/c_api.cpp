#include "quad_nav_core/c_api.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include "quad_nav_core/relay.hpp"

#include "quad_nav_core/bridge_detector.hpp"
#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/depth_projection.hpp"
#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/mission_fsm.hpp"
#include "quad_nav_core/obstacle_detectors_ext.hpp"
#include "quad_nav_core/obstacle_reloc.hpp"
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

struct qnc_validator_t {
    quad_nav_core::SensorStreamValidator impl;
};

struct qnc_leg_odom_t {
    quad_nav_core::LegOdomEstimator impl;
};

struct qnc_path_tracker_t {
    quad_nav_core::PathTracker impl;
};

struct qnc_bridge_detector_t {
    quad_nav_core::BridgeDetector impl;
};

struct qnc_obstacle_track_bank_t {
    quad_nav_core::ObstacleTrackBank impl;
};

struct qnc_obstacle_relocalizer_t {
    quad_nav_core::ObstacleRelocalizer impl;
};

struct qnc_bridge_fsm_t {
    quad_nav_core::BridgeSkillFSM impl;
};

struct qnc_pole_slalom_detector_t {
    quad_nav_core::PoleSlalomDetector impl;
};

struct qnc_pole_slalom_fsm_t {
    quad_nav_core::PoleSlalomSkillFSM impl;
};

struct qnc_ramp_stairs_detector_t {
    quad_nav_core::RampStairsDetector impl;
};

struct qnc_ramp_stairs_fsm_t {
    quad_nav_core::RampStairsSkillFSM impl;
};

struct qnc_rough_pit_detector_t {
    quad_nav_core::RoughPitDetector impl;
    quad_nav_core::RoughPitDetectionResult last{};
};

struct qnc_rough_pit_fsm_t {
    quad_nav_core::RoughPitSkillFSM impl;
};

struct qnc_ext_obstacle_detector_t {
    quad_nav_core::ExtObstacleDetector impl;
};

struct qnc_mission_manager_t {
    quad_nav_core::MissionManager impl;
    std::unique_ptr<quad_nav_core::relay::Manager> relay;
};

namespace {

quad_nav_core::PointCloudConfig from_c_config(const qnc_pointcloud_config_t& c) noexcept {
    quad_nav_core::PointCloudConfig cfg{};
    cfg.min_depth_m = c.min_depth_m;
    cfg.max_depth_m = c.max_depth_m;
    cfg.stride = c.stride;
    cfg.enable_roi_crop = (c.enable_roi_crop != 0);
    cfg.roi_min = {c.roi_min[0], c.roi_min[1], c.roi_min[2]};
    cfg.roi_max = {c.roi_max[0], c.roi_max[1], c.roi_max[2]};
    cfg.enable_self_mask = (c.enable_self_mask != 0);
    cfg.self_mask_min = {c.self_mask_min[0], c.self_mask_min[1], c.self_mask_min[2]};
    cfg.self_mask_max = {c.self_mask_max[0], c.self_mask_max[1], c.self_mask_max[2]};
    cfg.enable_voxel_downsample = (c.enable_voxel_downsample != 0);
    cfg.voxel_size_m = c.voxel_size_m;
    return cfg;
}

quad_nav_core::LegOdomConfig from_c_leg_odom_config(const qnc_leg_odom_config_t& c) noexcept {
    quad_nav_core::LegOdomConfig cfg{};
    cfg.gravity_m_s2 = c.gravity_m_s2;
    cfg.foot_radius_m = c.foot_radius_m;
    cfg.max_dt_s = c.max_dt_s;
    cfg.gyro_noise_rad_s = c.gyro_noise_rad_s;
    cfg.acc_noise_m_s2 = c.acc_noise_m_s2;
    cfg.gyro_bias_rw_rad_s2 = c.gyro_bias_rw_rad_s2;
    cfg.acc_bias_rw_m_s3 = c.acc_bias_rw_m_s3;
    cfg.leg_vel_noise_xy_m_s = c.leg_vel_noise_xy_m_s;
    cfg.leg_vel_noise_z_m_s = c.leg_vel_noise_z_m_s;
    cfg.gravity_dir_noise = c.gravity_dir_noise;
    cfg.gravity_acc_gate_m_s2 = c.gravity_acc_gate_m_s2;
    cfg.stance_height_sigma_m = c.stance_height_sigma_m;
    cfg.stance_vz_sigma_m_s = c.stance_vz_sigma_m_s;
    cfg.stance_innov_sigma_m_s = c.stance_innov_sigma_m_s;
    cfg.stance_prob_min_update = c.stance_prob_min_update;
    cfg.stance_alpha_up = c.stance_alpha_up;
    cfg.stance_alpha_down = c.stance_alpha_down;
    cfg.leg_min_z_grav_m = c.leg_min_z_grav_m;
    cfg.freefall_acc_min_m_s2 = c.freefall_acc_min_m_s2;
    cfg.freefall_acc_max_m_s2 = c.freefall_acc_max_m_s2;
    cfg.huber_threshold_sigma = c.huber_threshold_sigma;
    cfg.reject_threshold_sigma = c.reject_threshold_sigma;
    cfg.zupt_dq_max_rad_s = c.zupt_dq_max_rad_s;
    cfg.zupt_gyro_max_rad_s = c.zupt_gyro_max_rad_s;
    cfg.zupt_acc_dev_m_s2 = c.zupt_acc_dev_m_s2;
    cfg.zupt_vel_noise_m_s = c.zupt_vel_noise_m_s;
    cfg.zupt_gyro_bias_noise_rad_s = c.zupt_gyro_bias_noise_rad_s;
    cfg.zupt_min_steps = c.zupt_min_steps;
    cfg.foot_z_anchor_noise_m = c.foot_z_anchor_noise_m;
    cfg.foot_z_anchor_prob_thresh = c.foot_z_anchor_prob_thresh;
    cfg.no_support_vel_noise_scale = c.no_support_vel_noise_scale;
    cfg.no_support_pos_noise_m_s = c.no_support_pos_noise_m_s;
    return cfg;
}

void to_c_leg_odom_state(
    const quad_nav_core::LegOdomState& s,
    qnc_leg_odom_state_t& out) noexcept {
    out.struct_size = static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t));
    out.sim_time_s = s.sim_time_s;
    out.initialized = s.initialized ? 1 : 0;
    out.health = static_cast<int32_t>(s.health);
    out.confidence = s.confidence;
    std::memcpy(out.pos_odom, s.pos_odom.data(), sizeof(double) * 3);
    std::memcpy(out.quat_odom_body_wxyz, s.quat_odom_body_wxyz.data(), sizeof(double) * 4);
    std::memcpy(out.vel_odom, s.vel_odom.data(), sizeof(double) * 3);
    std::memcpy(out.vel_body, s.vel_body.data(), sizeof(double) * 3);
    std::memcpy(out.ang_vel_body, s.ang_vel_body.data(), sizeof(double) * 3);
    std::memcpy(out.gyro_bias, s.gyro_bias.data(), sizeof(double) * 3);
    std::memcpy(out.acc_bias, s.acc_bias.data(), sizeof(double) * 3);
    std::memcpy(out.pose_cov_6x6, s.pose_cov_6x6.data(), sizeof(double) * 36);
    std::memcpy(out.twist_cov_6x6, s.twist_cov_6x6.data(), sizeof(double) * 36);
    std::memcpy(out.stance_prob, s.stance_prob.data(), sizeof(double) * 4);
    out.active_stance_legs = s.active_stance_legs;
    out.zupt_active = s.zupt_active ? 1 : 0;
}

quad_nav_core::LegOdomState from_c_leg_odom_state(const qnc_leg_odom_state_t& c) noexcept {
    quad_nav_core::LegOdomState s{};
    s.sim_time_s = c.sim_time_s;
    s.initialized = (c.initialized != 0);
    s.health = static_cast<quad_nav_core::LegOdomHealth>(c.health);
    s.confidence = c.confidence;
    std::memcpy(s.pos_odom.data(), c.pos_odom, sizeof(double) * 3);
    std::memcpy(s.quat_odom_body_wxyz.data(), c.quat_odom_body_wxyz, sizeof(double) * 4);
    std::memcpy(s.vel_odom.data(), c.vel_odom, sizeof(double) * 3);
    std::memcpy(s.vel_body.data(), c.vel_body, sizeof(double) * 3);
    std::memcpy(s.ang_vel_body.data(), c.ang_vel_body, sizeof(double) * 3);
    std::memcpy(s.gyro_bias.data(), c.gyro_bias, sizeof(double) * 3);
    std::memcpy(s.acc_bias.data(), c.acc_bias, sizeof(double) * 3);
    std::memcpy(s.pose_cov_6x6.data(), c.pose_cov_6x6, sizeof(double) * 36);
    std::memcpy(s.twist_cov_6x6.data(), c.twist_cov_6x6, sizeof(double) * 36);
    std::memcpy(s.stance_prob.data(), c.stance_prob, sizeof(double) * 4);
    s.active_stance_legs = c.active_stance_legs;
    s.zupt_active = (c.zupt_active != 0);
    return s;
}

quad_nav_core::QuinticSCurveConfig from_c_quintic_config(
    const qnc_quintic_scurve_config_t& c) noexcept {
    quad_nav_core::QuinticSCurveConfig cfg{};
    cfg.start_x = c.start_x;
    cfg.start_y = c.start_y;
    cfg.longitudinal_length_m = c.longitudinal_length_m;
    cfg.lateral_offset_m = c.lateral_offset_m;
    cfg.frame_yaw_rad = c.frame_yaw_rad;
    cfg.ds_m = c.ds_m;
    cfg.nominal_vx_m_s = c.nominal_vx_m_s;
    cfg.max_lateral_vel_m_s = c.max_lateral_vel_m_s;
    cfg.keep_heading_aligned_to_frame = (c.keep_heading_aligned_to_frame != 0);
    cfg.start_heading_rad = c.start_heading_rad;
    cfg.end_heading_rad = c.end_heading_rad;
    return cfg;
}

quad_nav_core::PathTrackerConfig from_c_tracker_config(
    const qnc_path_tracker_config_t& c) noexcept {
    quad_nav_core::PathTrackerConfig cfg{};
    cfg.cruise_speed_m_s = c.cruise_speed_m_s;
    cfg.min_approach_speed_m_s = c.min_approach_speed_m_s;
    cfg.decel_m_s2 = c.decel_m_s2;
    cfg.max_lat_accel_m_s2 = c.max_lat_accel_m_s2;
    cfg.max_vy_ff_m_s = c.max_vy_ff_m_s;
    cfg.lookahead_min_m = c.lookahead_min_m;
    cfg.lookahead_max_m = c.lookahead_max_m;
    cfg.lookahead_vel_gain_s = c.lookahead_vel_gain_s;
    cfg.proj_search_window_m = c.proj_search_window_m;
    cfg.kp_xy = c.kp_xy;
    cfg.kd_xy = c.kd_xy;
    cfg.ki_xy = c.ki_xy;
    cfg.max_int_xy_m_s = c.max_int_xy_m_s;
    cfg.kp_yaw = c.kp_yaw;
    cfg.kd_yaw = c.kd_yaw;
    cfg.ki_yaw = c.ki_yaw;
    cfg.max_int_yaw_rad_s = c.max_int_yaw_rad_s;
    cfg.vx_bias_comp_m_s = c.vx_bias_comp_m_s;
    cfg.vy_bias_comp_m_s = c.vy_bias_comp_m_s;
    cfg.wz_bias_comp_rad_s = c.wz_bias_comp_rad_s;
    cfg.min_active_cmd_norm = c.min_active_cmd_norm;
    cfg.max_vx_fwd_m_s = c.max_vx_fwd_m_s;
    cfg.max_vx_bwd_m_s = c.max_vx_bwd_m_s;
    cfg.max_vy_m_s = c.max_vy_m_s;
    cfg.max_wz_rad_s = c.max_wz_rad_s;
    cfg.max_ax_m_s2 = c.max_ax_m_s2;
    cfg.max_ay_m_s2 = c.max_ay_m_s2;
    cfg.max_awz_rad_s2 = c.max_awz_rad_s2;
    cfg.goal_pos_tol_m = c.goal_pos_tol_m;
    cfg.goal_yaw_tol_rad = c.goal_yaw_tol_rad;
    cfg.brake_lead_time_s = c.brake_lead_time_s;
    cfg.min_confidence = c.min_confidence;
    cfg.odom_timeout_s = c.odom_timeout_s;
    cfg.max_dt_s = c.max_dt_s;
    cfg.max_tilt_slow_rad = c.max_tilt_slow_rad;
    cfg.max_tilt_stop_rad = c.max_tilt_stop_rad;
    cfg.brief_flight_max_ticks = c.brief_flight_max_ticks;
    cfg.brief_flight_min_speed_m_s = c.brief_flight_min_speed_m_s;
    return cfg;
}

void to_c_tracker_output(
    const quad_nav_core::TrackerOutput& s,
    qnc_tracker_output_t& out) noexcept {
    out.struct_size = static_cast<uint32_t>(sizeof(qnc_tracker_output_t));
    out.vx_cmd = s.vx_cmd;
    out.vy_cmd = s.vy_cmd;
    out.wz_cmd = s.wz_cmd;
    out.reached = s.reached ? 1 : 0;
    out.saturated = s.saturated ? 1 : 0;
    out.tracker_status = static_cast<int32_t>(s.tracker_status);
    out.s_proj = s.s_proj;
    out.s_remaining = s.s_remaining;
    out.cross_track_error_m = s.cross_track_error_m;
    out.heading_error_rad = s.heading_error_rad;
    out.dist_to_goal_m = s.dist_to_goal_m;
    out.ref_x = s.ref_x;
    out.ref_y = s.ref_y;
    out.ref_heading_rad = s.ref_heading_rad;
    out.ref_speed_m_s = s.ref_speed_m_s;
}

int32_t copy_path_to_c_buffer(
    const quad_nav_core::Path2D& path,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length) noexcept {
    const uint64_t n = static_cast<uint64_t>(path.points.size());
    if (out_pts == nullptr) {
        if (out_count != nullptr) {
            *out_count = n;
        }
        if (out_total_length != nullptr) {
            *out_total_length = path.total_length;
        }
        return static_cast<int32_t>(quad_nav_core::Status::kOk);
    }
    for (uint64_t i = 0; i < capacity; ++i) {
        if (out_pts[i].struct_size != static_cast<uint32_t>(sizeof(qnc_path_point_2d_t))) {
            return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
        }
    }
    if (capacity < n) {
        if (out_count != nullptr) {
            *out_count = n;
        }
        if (out_total_length != nullptr) {
            *out_total_length = path.total_length;
        }
        return static_cast<int32_t>(quad_nav_core::Status::kOutputBufferTooSmall);
    }
    if (out_count != nullptr) {
        *out_count = n;
    }
    if (out_total_length != nullptr) {
        *out_total_length = path.total_length;
    }
    for (std::size_t i = 0; i < path.points.size(); ++i) {
        out_pts[i].struct_size = static_cast<uint32_t>(sizeof(qnc_path_point_2d_t));
        out_pts[i].x = path.points[i].x;
        out_pts[i].y = path.points[i].y;
        out_pts[i].s = path.points[i].s;
        out_pts[i].tangent_yaw = path.points[i].tangent_yaw;
        out_pts[i].heading_yaw = path.points[i].heading_yaw;
        out_pts[i].curvature = path.points[i].curvature;
    }
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

}  // namespace

extern "C" {

const char* qnc_status_to_string(int32_t status) {
    return quad_nav_core::status_to_string(static_cast<quad_nav_core::Status>(status));
}

const char* qnc_tracker_status_to_string(int32_t tracker_status) {
    return quad_nav_core::tracker_status_to_string(
        static_cast<quad_nav_core::TrackerStatus>(tracker_status));
}

const char* qnc_evidence_status_to_string(int32_t evidence_status) {
    return quad_nav_core::evidence_status_to_string(
        static_cast<quad_nav_core::EvidenceStatus>(evidence_status));
}

const char* qnc_bridge_reject_reason_to_string(int32_t reject_reason) {
    return quad_nav_core::bridge_reject_reason_to_string(
        static_cast<quad_nav_core::BridgeRejectReason>(reject_reason));
}

const char* qnc_track_state_to_string(int32_t track_state) {
    return quad_nav_core::track_state_to_string(
        static_cast<quad_nav_core::TrackState>(track_state));
}

const char* qnc_fsm_state_to_string(int32_t fsm_state) {
    return quad_nav_core::fsm_state_to_string(
        static_cast<quad_nav_core::BridgeFsmState>(fsm_state));
}

const char* qnc_hold_reason_to_string(int32_t hold_reason) {
    return quad_nav_core::hold_reason_to_string(
        static_cast<quad_nav_core::BridgeHoldReason>(hold_reason));
}

const char* qnc_obstacle_type_to_string(int32_t obstacle_type) {
    return quad_nav_core::obstacle_type_to_string(
        static_cast<quad_nav_core::ObstacleType>(obstacle_type));
}

const char* qnc_action_gate_label_to_string(int32_t action_gate) {
    return quad_nav_core::action_gate_label_to_string(
        static_cast<quad_nav_core::ActionGateLabel>(action_gate));
}

const char* qnc_mission_state_to_string(int32_t mission_state) {
    return quad_nav_core::mission_state_to_string(
        static_cast<quad_nav_core::MissionState>(mission_state));
}

const char* qnc_mission_failure_attribution_to_string(int32_t attr) {
    return quad_nav_core::mission_failure_attribution_to_string(
        static_cast<quad_nav_core::MissionFailureAttribution>(attr));
}

uint32_t quad_nav_abi_version(void) {
    return QUAD_NAV_CORE_ABI_VERSION;
}

size_t quad_nav_projection_config_size(void) {
    return sizeof(qnc_pointcloud_config_t);
}

size_t quad_nav_projection_stats_size(void) {
    return sizeof(qnc_projection_stats_t);
}

size_t quad_nav_proprio_packet_size(void) {
    return sizeof(qnc_proprio_packet_t);
}

size_t quad_nav_leg_odom_config_size(void) {
    return sizeof(qnc_leg_odom_config_t);
}

size_t quad_nav_leg_odom_state_size(void) {
    return sizeof(qnc_leg_odom_state_t);
}

size_t quad_nav_path_point_2d_size(void) {
    return sizeof(qnc_path_point_2d_t);
}

size_t quad_nav_quintic_scurve_config_size(void) {
    return sizeof(qnc_quintic_scurve_config_t);
}

size_t quad_nav_path_tracker_config_size(void) {
    return sizeof(qnc_path_tracker_config_t);
}

size_t quad_nav_tracker_output_size(void) {
    return sizeof(qnc_tracker_output_t);
}

size_t quad_nav_bridge_detector_config_size(void) {
    return sizeof(qnc_bridge_detector_config_t);
}

size_t quad_nav_bridge_detection_size(void) {
    return sizeof(qnc_bridge_detection_t);
}

size_t quad_nav_obstacle_track_config_size(void) {
    return sizeof(qnc_obstacle_track_config_t);
}

size_t quad_nav_bridge_track_state_size(void) {
    return sizeof(qnc_bridge_track_state_t);
}

size_t quad_nav_bridge_fsm_config_size(void) {
    return sizeof(qnc_bridge_fsm_config_t);
}

size_t quad_nav_bridge_deck_obs_size(void) {
    return sizeof(qnc_bridge_deck_obs_t);
}

size_t quad_nav_bridge_fsm_output_size(void) {
    return sizeof(qnc_bridge_fsm_output_t);
}

size_t quad_nav_pole_slalom_detector_config_size(void) {
    return sizeof(qnc_pole_slalom_detector_config_t);
}

size_t quad_nav_pole_slalom_detection_size(void) {
    return sizeof(qnc_pole_slalom_detection_t);
}

size_t quad_nav_pole_slalom_fsm_config_size(void) {
    return sizeof(qnc_pole_slalom_fsm_config_t);
}

size_t quad_nav_pole_slalom_fsm_output_size(void) {
    return sizeof(qnc_pole_slalom_fsm_output_t);
}

size_t quad_nav_ramp_stairs_detector_config_size(void) {
    return sizeof(qnc_ramp_stairs_detector_config_t);
}

size_t quad_nav_ramp_stairs_detection_size(void) {
    return sizeof(qnc_ramp_stairs_detection_t);
}

size_t quad_nav_ramp_stairs_fsm_config_size(void) {
    return sizeof(qnc_ramp_stairs_fsm_config_t);
}

size_t quad_nav_ramp_stairs_fsm_output_size(void) {
    return sizeof(qnc_ramp_stairs_fsm_output_t);
}

size_t quad_nav_rough_pit_detector_config_size(void) {
    return sizeof(qnc_rough_pit_detector_config_t);
}

size_t quad_nav_rough_pit_detection_size(void) {
    return sizeof(qnc_rough_pit_detection_t);
}

size_t quad_nav_rough_pit_fsm_config_size(void) {
    return sizeof(qnc_rough_pit_fsm_config_t);
}

size_t quad_nav_rough_pit_fsm_output_size(void) {
    return sizeof(qnc_rough_pit_fsm_output_t);
}

size_t quad_nav_ext_obstacle_detector_config_size(void) {
    return sizeof(qnc_ext_obstacle_detector_config_t);
}

size_t quad_nav_ext_obstacle_detection_size(void) {
    return sizeof(qnc_ext_obstacle_detection_t);
}

size_t quad_nav_mission_stage_spec_size(void) {
    return sizeof(qnc_mission_stage_spec_t);
}

size_t quad_nav_mission_course_config_size(void) {
    return sizeof(qnc_mission_course_config_t);
}

size_t quad_nav_mission_stage_log_size(void) {
    return sizeof(qnc_mission_stage_log_t);
}

size_t quad_nav_mission_output_size(void) {
    return sizeof(qnc_mission_output_t);
}

size_t quad_nav_action_request_size(void) {
    return sizeof(qnc_action_request_t);
}

size_t quad_nav_action_feedback_size(void) {
    return sizeof(qnc_action_feedback_t);
}

void qnc_default_pointcloud_config(qnc_pointcloud_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    const quad_nav_core::PointCloudConfig def{};
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_pointcloud_config_t));
    out_cfg->min_depth_m = def.min_depth_m;
    out_cfg->max_depth_m = def.max_depth_m;
    out_cfg->stride = def.stride;
    out_cfg->enable_roi_crop = def.enable_roi_crop ? 1 : 0;
    for (int i = 0; i < 3; ++i) {
        out_cfg->roi_min[i] = def.roi_min[i];
        out_cfg->roi_max[i] = def.roi_max[i];
        out_cfg->self_mask_min[i] = def.self_mask_min[i];
        out_cfg->self_mask_max[i] = def.self_mask_max[i];
    }
    out_cfg->enable_self_mask = def.enable_self_mask ? 1 : 0;
    out_cfg->enable_voxel_downsample = def.enable_voxel_downsample ? 1 : 0;
    out_cfg->voxel_size_m = def.voxel_size_m;
}

int32_t qnc_strip_yaw_from_quat_wxyz(
    const double quat_wxyz[4],
    double out_tilt_quat_wxyz[4]) {
    if (quat_wxyz == nullptr || out_tilt_quat_wxyz == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::array<double, 4> q_in{quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]};
    std::array<double, 4> q_out{};
    const auto st = quad_nav_core::strip_yaw_from_quat_wxyz(q_in, q_out);
    if (st == quad_nav_core::Status::kOk) {
        std::memcpy(out_tilt_quat_wxyz, q_out.data(), sizeof(double) * 4);
    }
    return static_cast<int32_t>(st);
}

int32_t qnc_compute_gravity_alignment_rotation(
    const double quat_wxyz[4],
    double out_R_bg_b[9],
    double* out_roll_rad,
    double* out_pitch_rad) {
    if (quat_wxyz == nullptr || out_R_bg_b == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::array<double, 4> q_in{quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]};
    std::array<double, 9> R_out{};
    const auto st = quad_nav_core::compute_gravity_alignment_rotation(
        q_in, R_out, out_roll_rad, out_pitch_rad);
    if (st == quad_nav_core::Status::kOk) {
        std::memcpy(out_R_bg_b, R_out.data(), sizeof(double) * 9);
    }
    return static_cast<int32_t>(st);
}

int32_t qnc_project_depth_to_pointclouds(
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    const qnc_pointcloud_config_t* cfg,
    float* out_points_base_link,
    uint64_t capacity_base_link,
    float* out_points_base_gravity,
    uint64_t capacity_base_gravity,
    qnc_projection_stats_t* out_stats) {
    if (depth_m == nullptr || K_row_major == nullptr ||
        T_body_optical_row_major == nullptr || imu_quat_wxyz == nullptr ||
        cfg == nullptr || out_stats == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_pointcloud_config_t)) ||
        out_stats->struct_size != static_cast<uint32_t>(sizeof(qnc_projection_stats_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }

    quad_nav_core::DepthFrameView view{};
    view.depth_m = depth_m;
    view.valid_mask = valid_mask;
    const auto intr_st = quad_nav_core::validate_intrinsics_matrix_3x3(
        K_row_major, width, height, view.intrinsics);
    if (intr_st != quad_nav_core::Status::kOk) {
        return static_cast<int32_t>(intr_st);
    }
    std::memcpy(view.T_body_optical.data(), T_body_optical_row_major, sizeof(double) * 16);

    const std::array<double, 4> q_in{
        imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3]};
    const quad_nav_core::PointCloudConfig cpp_cfg = from_c_config(*cfg);

    const bool want_bl = (out_points_base_link != nullptr);
    const bool want_bg = (out_points_base_gravity != nullptr);

    thread_local quad_nav_core::ProjectionOutput scratch;
    const auto st = quad_nav_core::project_depth_to_pointclouds(
        view, q_in, cpp_cfg, want_bl, want_bg, scratch);
    if (st != quad_nav_core::Status::kOk) {
        return static_cast<int32_t>(st);
    }

    out_stats->struct_size = static_cast<uint32_t>(sizeof(qnc_projection_stats_t));
    out_stats->valid_pixel_count = static_cast<uint64_t>(scratch.valid_pixel_count);
    out_stats->filtered_self_mask_count = static_cast<uint64_t>(scratch.filtered_self_mask_count);
    out_stats->filtered_roi_count = static_cast<uint64_t>(scratch.filtered_roi_count);
    out_stats->num_points_base_link = static_cast<uint64_t>(scratch.points_base_link.size());
    out_stats->num_points_base_gravity = static_cast<uint64_t>(scratch.points_base_gravity.size());
    out_stats->roll_rad = scratch.roll_rad;
    out_stats->pitch_rad = scratch.pitch_rad;

    if (want_bl) {
        if (scratch.points_base_link.size() > capacity_base_link) {
            return static_cast<int32_t>(quad_nav_core::Status::kOutputBufferTooSmall);
        }
        if (!scratch.points_base_link.empty()) {
            std::memcpy(
                out_points_base_link,
                scratch.points_base_link.data(),
                scratch.points_base_link.size() * sizeof(quad_nav_core::Point3f));
        }
    }
    if (want_bg) {
        if (scratch.points_base_gravity.size() > capacity_base_gravity) {
            return static_cast<int32_t>(quad_nav_core::Status::kOutputBufferTooSmall);
        }
        if (!scratch.points_base_gravity.empty()) {
            std::memcpy(
                out_points_base_gravity,
                scratch.points_base_gravity.data(),
                scratch.points_base_gravity.size() * sizeof(quad_nav_core::Point3f));
        }
    }
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

qnc_validator_t* qnc_validator_create(void) {
    return new qnc_validator_t();
}

void qnc_validator_destroy(qnc_validator_t* validator) {
    delete validator;
}

void qnc_validator_reset(qnc_validator_t* validator) {
    if (validator != nullptr) {
        validator->impl.reset();
    }
}

int32_t qnc_validator_validate_step(
    qnc_validator_t* validator,
    double packet_time_s,
    int64_t control_step,
    double imu_time_s,
    int64_t imu_step_index,
    const double ang_vel_body[3],
    const double lin_acc_body[3],
    const double quat_wxyz[4],
    const double projected_gravity_body[3],
    double joint_time_s,
    int64_t joint_step_index,
    const double q[12],
    const double dq[12],
    int32_t has_depth,
    double depth_time_s,
    int64_t depth_step_index) {
    if (validator == nullptr || ang_vel_body == nullptr || lin_acc_body == nullptr ||
        quat_wxyz == nullptr || projected_gravity_body == nullptr ||
        q == nullptr || dq == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }

    quad_nav_core::ImuData imu{};
    imu.sim_time_s = imu_time_s;
    imu.step_index = imu_step_index;
    std::memcpy(imu.ang_vel_body.data(), ang_vel_body, sizeof(double) * 3);
    std::memcpy(imu.lin_acc_body.data(), lin_acc_body, sizeof(double) * 3);
    std::memcpy(imu.quat_wxyz.data(), quat_wxyz, sizeof(double) * 4);
    std::memcpy(imu.projected_gravity_body.data(), projected_gravity_body, sizeof(double) * 3);

    quad_nav_core::JointStateData joints{};
    joints.sim_time_s = joint_time_s;
    joints.step_index = joint_step_index;
    std::memcpy(joints.q.data(), q, sizeof(double) * 12);
    std::memcpy(joints.dq.data(), dq, sizeof(double) * 12);

    const auto st = validator->impl.validate_step(
        packet_time_s,
        control_step,
        imu,
        joints,
        has_depth != 0,
        depth_time_s,
        depth_step_index);
    return static_cast<int32_t>(st);
}

void qnc_default_leg_odom_config(qnc_leg_odom_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    const quad_nav_core::LegOdomConfig def{};
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_leg_odom_config_t));
    out_cfg->gravity_m_s2 = def.gravity_m_s2;
    out_cfg->foot_radius_m = def.foot_radius_m;
    out_cfg->max_dt_s = def.max_dt_s;
    out_cfg->gyro_noise_rad_s = def.gyro_noise_rad_s;
    out_cfg->acc_noise_m_s2 = def.acc_noise_m_s2;
    out_cfg->gyro_bias_rw_rad_s2 = def.gyro_bias_rw_rad_s2;
    out_cfg->acc_bias_rw_m_s3 = def.acc_bias_rw_m_s3;
    out_cfg->leg_vel_noise_xy_m_s = def.leg_vel_noise_xy_m_s;
    out_cfg->leg_vel_noise_z_m_s = def.leg_vel_noise_z_m_s;
    out_cfg->gravity_dir_noise = def.gravity_dir_noise;
    out_cfg->gravity_acc_gate_m_s2 = def.gravity_acc_gate_m_s2;
    out_cfg->stance_height_sigma_m = def.stance_height_sigma_m;
    out_cfg->stance_vz_sigma_m_s = def.stance_vz_sigma_m_s;
    out_cfg->stance_innov_sigma_m_s = def.stance_innov_sigma_m_s;
    out_cfg->stance_prob_min_update = def.stance_prob_min_update;
    out_cfg->stance_alpha_up = def.stance_alpha_up;
    out_cfg->stance_alpha_down = def.stance_alpha_down;
    out_cfg->leg_min_z_grav_m = def.leg_min_z_grav_m;
    out_cfg->freefall_acc_min_m_s2 = def.freefall_acc_min_m_s2;
    out_cfg->freefall_acc_max_m_s2 = def.freefall_acc_max_m_s2;
    out_cfg->huber_threshold_sigma = def.huber_threshold_sigma;
    out_cfg->reject_threshold_sigma = def.reject_threshold_sigma;
    out_cfg->zupt_dq_max_rad_s = def.zupt_dq_max_rad_s;
    out_cfg->zupt_gyro_max_rad_s = def.zupt_gyro_max_rad_s;
    out_cfg->zupt_acc_dev_m_s2 = def.zupt_acc_dev_m_s2;
    out_cfg->zupt_vel_noise_m_s = def.zupt_vel_noise_m_s;
    out_cfg->zupt_gyro_bias_noise_rad_s = def.zupt_gyro_bias_noise_rad_s;
    out_cfg->zupt_min_steps = def.zupt_min_steps;
    out_cfg->foot_z_anchor_noise_m = def.foot_z_anchor_noise_m;
    out_cfg->foot_z_anchor_prob_thresh = def.foot_z_anchor_prob_thresh;
    out_cfg->no_support_vel_noise_scale = def.no_support_vel_noise_scale;
    out_cfg->no_support_pos_noise_m_s = def.no_support_pos_noise_m_s;
}

int32_t qnc_compute_foot_position_body(
    int32_t leg_id,
    const double q_leg[3],
    double out_foot_pos_body[3]) {
    if (q_leg == nullptr || out_foot_pos_body == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    const auto st = quad_nav_core::compute_foot_position_body(
        static_cast<quad_nav_core::LegId>(leg_id),
        Eigen::Vector3d(q_leg[0], q_leg[1], q_leg[2]),
        pos);
    if (st == quad_nav_core::Status::kOk) {
        out_foot_pos_body[0] = pos.x();
        out_foot_pos_body[1] = pos.y();
        out_foot_pos_body[2] = pos.z();
    }
    return static_cast<int32_t>(st);
}

int32_t qnc_compute_foot_jacobian_body(
    int32_t leg_id,
    const double q_leg[3],
    double out_J_row_major[9]) {
    if (q_leg == nullptr || out_J_row_major == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    const auto st = quad_nav_core::compute_foot_jacobian_body(
        static_cast<quad_nav_core::LegId>(leg_id),
        Eigen::Vector3d(q_leg[0], q_leg[1], q_leg[2]),
        J);
    if (st == quad_nav_core::Status::kOk) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                out_J_row_major[r * 3 + c] = J(r, c);
            }
        }
    }
    return static_cast<int32_t>(st);
}

int32_t qnc_compute_base_velocity_from_leg(
    int32_t leg_id,
    const double q_leg[3],
    const double dq_leg[3],
    const double omega_body[3],
    double out_vel_body[3]) {
    if (q_leg == nullptr || dq_leg == nullptr || omega_body == nullptr || out_vel_body == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
    const auto st = quad_nav_core::compute_base_velocity_from_leg(
        static_cast<quad_nav_core::LegId>(leg_id),
        Eigen::Vector3d(q_leg[0], q_leg[1], q_leg[2]),
        Eigen::Vector3d(dq_leg[0], dq_leg[1], dq_leg[2]),
        Eigen::Vector3d(omega_body[0], omega_body[1], omega_body[2]),
        vel);
    if (st == quad_nav_core::Status::kOk) {
        out_vel_body[0] = vel.x();
        out_vel_body[1] = vel.y();
        out_vel_body[2] = vel.z();
    }
    return static_cast<int32_t>(st);
}

qnc_leg_odom_t* qnc_leg_odom_create(const qnc_leg_odom_config_t* cfg) {
    if (cfg == nullptr) {
        return new qnc_leg_odom_t();
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_config_t))) {
        return nullptr;
    }
    const auto cpp_cfg = from_c_leg_odom_config(*cfg);
    if (quad_nav_core::validate_leg_odom_config(cpp_cfg) != quad_nav_core::Status::kOk) {
        return nullptr;
    }
    auto* handle = new qnc_leg_odom_t();
    handle->impl.configure(cpp_cfg);
    return handle;
}

void qnc_leg_odom_destroy(qnc_leg_odom_t* odom) {
    delete odom;
}

void qnc_leg_odom_reset(qnc_leg_odom_t* odom) {
    if (odom != nullptr) {
        odom->impl.reset();
    }
}

int32_t qnc_leg_odom_configure(qnc_leg_odom_t* odom, const qnc_leg_odom_config_t* cfg) {
    if (odom == nullptr || cfg == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    return static_cast<int32_t>(odom->impl.configure(from_c_leg_odom_config(*cfg)));
}

int32_t qnc_leg_odom_update(
    qnc_leg_odom_t* odom,
    const qnc_proprio_packet_t* pkt,
    qnc_leg_odom_state_t* out_state) {
    if (odom == nullptr || pkt == nullptr || out_state == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (pkt->struct_size != static_cast<uint32_t>(sizeof(qnc_proprio_packet_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }

    quad_nav_core::ProprioPacket cpp_pkt{};
    cpp_pkt.sim_time_s = pkt->sim_time_s;
    std::memcpy(cpp_pkt.gyro_body.data(), pkt->gyro_body, sizeof(double) * 3);
    std::memcpy(cpp_pkt.acc_body.data(), pkt->acc_body, sizeof(double) * 3);
    std::memcpy(cpp_pkt.q.data(), pkt->q, sizeof(double) * 12);
    std::memcpy(cpp_pkt.dq.data(), pkt->dq, sizeof(double) * 12);

    quad_nav_core::LegOdomState cpp_state{};
    const auto st = odom->impl.update(cpp_pkt, cpp_state);
    if (st == quad_nav_core::Status::kOk) {
        to_c_leg_odom_state(cpp_state, *out_state);
    }
    return static_cast<int32_t>(st);
}

int32_t qnc_leg_odom_get_state(
    const qnc_leg_odom_t* odom,
    qnc_leg_odom_state_t* out_state) {
    if (odom == nullptr || out_state == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    to_c_leg_odom_state(odom->impl.state(), *out_state);
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

void qnc_default_quintic_scurve_config(qnc_quintic_scurve_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    const quad_nav_core::QuinticSCurveConfig def{};
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_quintic_scurve_config_t));
    out_cfg->start_x = def.start_x;
    out_cfg->start_y = def.start_y;
    out_cfg->longitudinal_length_m = def.longitudinal_length_m;
    out_cfg->lateral_offset_m = def.lateral_offset_m;
    out_cfg->frame_yaw_rad = def.frame_yaw_rad;
    out_cfg->ds_m = def.ds_m;
    out_cfg->nominal_vx_m_s = def.nominal_vx_m_s;
    out_cfg->max_lateral_vel_m_s = def.max_lateral_vel_m_s;
    out_cfg->keep_heading_aligned_to_frame = def.keep_heading_aligned_to_frame ? 1 : 0;
    out_cfg->start_heading_rad = def.start_heading_rad;
    out_cfg->end_heading_rad = def.end_heading_rad;
}

double qnc_compute_quintic_scurve_peak_vy(
    double longitudinal_length_m,
    double lateral_offset_m,
    double nominal_vx_m_s) {
    return quad_nav_core::compute_quintic_scurve_peak_vy(
        longitudinal_length_m, lateral_offset_m, nominal_vx_m_s);
}

int32_t qnc_generate_straight_path(
    double x0,
    double y0,
    double x1,
    double y1,
    double ds_m,
    int32_t use_custom_heading,
    double start_heading_rad,
    double end_heading_rad,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length) {
    if (out_count == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::Path2D path{};
    const auto st = quad_nav_core::generate_straight_path(
        Eigen::Vector2d(x0, y0),
        Eigen::Vector2d(x1, y1),
        ds_m,
        path,
        use_custom_heading != 0,
        start_heading_rad,
        end_heading_rad);
    if (st != quad_nav_core::Status::kOk) {
        return static_cast<int32_t>(st);
    }
    return copy_path_to_c_buffer(path, out_pts, capacity, out_count, out_total_length);
}

int32_t qnc_generate_quintic_scurve_path(
    const qnc_quintic_scurve_config_t* cfg,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length) {
    if (cfg == nullptr || out_count == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_quintic_scurve_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::Path2D path{};
    const auto st = quad_nav_core::generate_quintic_scurve_path(
        from_c_quintic_config(*cfg), path);
    if (st != quad_nav_core::Status::kOk) {
        return static_cast<int32_t>(st);
    }
    return copy_path_to_c_buffer(path, out_pts, capacity, out_count, out_total_length);
}

int32_t qnc_generate_catmull_rom_path(
    const double* waypoints_xy,
    uint64_t num_waypoints,
    double ds_m,
    int32_t heading_follow_tangent,
    double fixed_heading_rad,
    double alpha,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length) {
    if (waypoints_xy == nullptr || out_count == nullptr || num_waypoints < 2 || num_waypoints > 100000ULL) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::vector<Eigen::Vector2d> wps;
    wps.reserve(static_cast<std::size_t>(num_waypoints));
    for (uint64_t i = 0; i < num_waypoints; ++i) {
        wps.emplace_back(waypoints_xy[2 * i], waypoints_xy[2 * i + 1]);
    }
    quad_nav_core::Path2D path{};
    const auto st = quad_nav_core::generate_catmull_rom_path(
        wps, ds_m, path, heading_follow_tangent != 0, fixed_heading_rad, alpha);
    if (st != quad_nav_core::Status::kOk) {
        return static_cast<int32_t>(st);
    }
    return copy_path_to_c_buffer(path, out_pts, capacity, out_count, out_total_length);
}

void qnc_default_path_tracker_config(qnc_path_tracker_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    if (out_cfg->struct_size != 0U &&
        out_cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
        return;
    }
    const quad_nav_core::PathTrackerConfig def{};
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t));
    out_cfg->cruise_speed_m_s = def.cruise_speed_m_s;
    out_cfg->min_approach_speed_m_s = def.min_approach_speed_m_s;
    out_cfg->decel_m_s2 = def.decel_m_s2;
    out_cfg->max_lat_accel_m_s2 = def.max_lat_accel_m_s2;
    out_cfg->max_vy_ff_m_s = def.max_vy_ff_m_s;
    out_cfg->lookahead_min_m = def.lookahead_min_m;
    out_cfg->lookahead_max_m = def.lookahead_max_m;
    out_cfg->lookahead_vel_gain_s = def.lookahead_vel_gain_s;
    out_cfg->proj_search_window_m = def.proj_search_window_m;
    out_cfg->kp_xy = def.kp_xy;
    out_cfg->kd_xy = def.kd_xy;
    out_cfg->ki_xy = def.ki_xy;
    out_cfg->max_int_xy_m_s = def.max_int_xy_m_s;
    out_cfg->kp_yaw = def.kp_yaw;
    out_cfg->kd_yaw = def.kd_yaw;
    out_cfg->ki_yaw = def.ki_yaw;
    out_cfg->max_int_yaw_rad_s = def.max_int_yaw_rad_s;
    out_cfg->vx_bias_comp_m_s = def.vx_bias_comp_m_s;
    out_cfg->vy_bias_comp_m_s = def.vy_bias_comp_m_s;
    out_cfg->wz_bias_comp_rad_s = def.wz_bias_comp_rad_s;
    out_cfg->min_active_cmd_norm = def.min_active_cmd_norm;
    out_cfg->max_vx_fwd_m_s = def.max_vx_fwd_m_s;
    out_cfg->max_vx_bwd_m_s = def.max_vx_bwd_m_s;
    out_cfg->max_vy_m_s = def.max_vy_m_s;
    out_cfg->max_wz_rad_s = def.max_wz_rad_s;
    out_cfg->max_ax_m_s2 = def.max_ax_m_s2;
    out_cfg->max_ay_m_s2 = def.max_ay_m_s2;
    out_cfg->max_awz_rad_s2 = def.max_awz_rad_s2;
    out_cfg->goal_pos_tol_m = def.goal_pos_tol_m;
    out_cfg->goal_yaw_tol_rad = def.goal_yaw_tol_rad;
    out_cfg->brake_lead_time_s = def.brake_lead_time_s;
    out_cfg->min_confidence = def.min_confidence;
    out_cfg->odom_timeout_s = def.odom_timeout_s;
    out_cfg->max_dt_s = def.max_dt_s;
    out_cfg->max_tilt_slow_rad = def.max_tilt_slow_rad;
    out_cfg->max_tilt_stop_rad = def.max_tilt_stop_rad;
    out_cfg->brief_flight_max_ticks = def.brief_flight_max_ticks;
    out_cfg->brief_flight_min_speed_m_s = def.brief_flight_min_speed_m_s;
}

int32_t qnc_default_path_tracker_config_checked(qnc_path_tracker_config_t* out_cfg, uint32_t out_size) {
    if (out_cfg == nullptr || out_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    out_cfg->struct_size = 0U;
    qnc_default_path_tracker_config(out_cfg);
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

qnc_path_tracker_t* qnc_path_tracker_create(const qnc_path_tracker_config_t* cfg) {
    if (cfg == nullptr) {
        return new qnc_path_tracker_t();
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
        return nullptr;
    }
    const auto cpp_cfg = from_c_tracker_config(*cfg);
    if (quad_nav_core::validate_path_tracker_config(cpp_cfg) != quad_nav_core::Status::kOk) {
        return nullptr;
    }
    auto* handle = new qnc_path_tracker_t();
    handle->impl.configure(cpp_cfg);
    return handle;
}

void qnc_path_tracker_destroy(qnc_path_tracker_t* tracker) {
    delete tracker;
}

void qnc_path_tracker_reset(qnc_path_tracker_t* tracker) {
    if (tracker != nullptr) {
        tracker->impl.reset();
    }
}

int32_t qnc_path_tracker_configure(
    qnc_path_tracker_t* tracker,
    const qnc_path_tracker_config_t* cfg) {
    if (tracker == nullptr || cfg == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    return static_cast<int32_t>(tracker->impl.configure(from_c_tracker_config(*cfg)));
}

int32_t qnc_path_tracker_set_path(
    qnc_path_tracker_t* tracker,
    const qnc_path_point_2d_t* pts,
    uint64_t count) {
    if (tracker == nullptr || pts == nullptr || count < 2 || count > 200000ULL) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::Path2D path{};
    path.points.reserve(static_cast<std::size_t>(count));
    double max_k = 0.0;
    for (uint64_t i = 0; i < count; ++i) {
        if (pts[i].struct_size != static_cast<uint32_t>(sizeof(qnc_path_point_2d_t))) {
            return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
        }
        quad_nav_core::PathPoint2D p{};
        p.x = pts[i].x;
        p.y = pts[i].y;
        p.s = pts[i].s;
        p.tangent_yaw = pts[i].tangent_yaw;
        p.heading_yaw = pts[i].heading_yaw;
        p.curvature = pts[i].curvature;
        max_k = std::max(max_k, std::abs(p.curvature));
        path.points.push_back(p);
    }
    path.total_length = path.points.back().s;
    path.max_abs_curvature = max_k;
    return static_cast<int32_t>(tracker->impl.set_path(path));
}

int32_t qnc_path_tracker_track(
    qnc_path_tracker_t* tracker,
    const qnc_leg_odom_state_t* odom_state,
    double dt,
    double odom_age_s,
    qnc_tracker_output_t* out_cmd) {
    if (!out_cmd || out_cmd->struct_size != sizeof(*out_cmd))
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    if (!tracker || !odom_state || odom_state->struct_size != sizeof(*odom_state)) {
        quad_nav_core::TrackerOutput stop{};
        stop.tracker_status = quad_nav_core::TrackerStatus::kSafetyStopInvalidInput;
        to_c_tracker_output(stop, *out_cmd);
        if (tracker) tracker->impl.reset();
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::TrackerOutput cpp_out{};
    const auto st = tracker->impl.track(
        from_c_leg_odom_state(*odom_state), dt, cpp_out, odom_age_s);
    to_c_tracker_output(cpp_out, *out_cmd);
    return static_cast<int32_t>(st);
}

namespace {

quad_nav_core::BridgeDetectorConfig from_c_bridge_cfg(const qnc_bridge_detector_config_t& c) noexcept {
    quad_nav_core::BridgeDetectorConfig cfg{};
    cfg.support.min_depth_m = c.min_depth_m;
    cfg.support.max_depth_m = c.max_depth_m;
    cfg.support.enable_self_mask = (c.enable_self_mask != 0);
    cfg.support.self_mask_min = {c.self_mask_min[0], c.self_mask_min[1], c.self_mask_min[2]};
    cfg.support.self_mask_max = {c.self_mask_max[0], c.self_mask_max[1], c.self_mask_max[2]};
    cfg.support.foot_support_z_bg_m = c.foot_support_z_bg_m;
    cfg.support.foot_support_window_m = c.foot_support_window_m;
    cfg.support.max_ground_tilt_deg = c.max_ground_tilt_deg;
    cfg.support.ground_ransac_thresh_m = c.ground_ransac_thresh_m;
    cfg.support.ground_ransac_iters = c.ground_ransac_iters;
    cfg.support.min_ground_inliers = c.min_ground_inliers;
    cfg.support.max_plane_layers = c.max_plane_layers;
    cfg.roi_x_min_m = c.roi_x_min_m;
    cfg.roi_x_max_m = c.roi_x_max_m;
    cfg.roi_y_abs_max_m = c.roi_y_abs_max_m;
    cfg.roi_h_min_m = c.roi_h_min_m;
    cfg.roi_h_max_m = c.roi_h_max_m;
    cfg.nominal_width_m = c.nominal_width_m;
    cfg.width_min_m = c.width_min_m;
    cfg.width_max_m = c.width_max_m;
    cfg.nominal_height_m = c.nominal_height_m;
    cfg.height_min_m = c.height_min_m;
    cfg.height_max_m = c.height_max_m;
    cfg.length_min_m = c.length_min_m;
    cfg.length_max_m = c.length_max_m;
    cfg.min_covisible_length_m = c.min_covisible_length_m;
    cfg.max_edge_parallel_err_deg = c.max_edge_parallel_err_deg;
    cfg.max_width_fluctuation_m = c.max_width_fluctuation_m;
    cfg.min_component_points = c.min_component_points;
    cfg.min_visible_area_m2 = c.min_visible_area_m2;
    cfg.max_plane_tilt_deg = c.max_plane_tilt_deg;
    cfg.max_plane_rms_m = c.max_plane_rms_m;
    cfg.min_plane_inlier_ratio = c.min_plane_inlier_ratio;
    cfg.pixel_normal_max_tilt_deg = c.pixel_normal_max_tilt_deg;
    cfg.slice_step_m = c.slice_step_m;
    cfg.dropoff_min_height_diff_m = c.dropoff_min_height_diff_m;
    cfg.dropoff_strip_inner_m = c.dropoff_strip_inner_m;
    cfg.dropoff_strip_outer_m = c.dropoff_strip_outer_m;
    cfg.min_side_dropoff_ratio = c.min_side_dropoff_ratio;
    cfg.min_side_dropoff_slices = c.min_side_dropoff_slices;
    cfg.max_side_high_cont_ratio = c.max_side_high_cont_ratio;
    cfg.approach_corridor_min_m = c.approach_corridor_min_m;
    cfg.approach_corridor_max_m = c.approach_corridor_max_m;
    cfg.min_approach_ground_points = c.min_approach_ground_points;
    cfg.min_interior_continuity_ratio = c.min_interior_continuity_ratio;
    cfg.exit_range_margin_m = c.exit_range_margin_m;
    cfg.exit_fov_margin_px = c.exit_fov_margin_px;
    cfg.exit_check_dist_m = c.exit_check_dist_m;
    cfg.min_exit_ground_points = c.min_exit_ground_points;
    return cfg;
}

void to_c_bridge_detection(
    const quad_nav_core::BridgeDetectionResult& src,
    qnc_bridge_detection_t& dst) noexcept {
    dst.struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_detection_t));
    dst.sim_time_s = src.sim_time_s;
    dst.is_duplicate_frame = src.is_duplicate_frame ? 1 : 0;
    dst.verdict = static_cast<int32_t>(src.verdict);
    dst.bridge_vs_platform_status = static_cast<int32_t>(src.bridge_vs_platform_status);
    dst.reject_reason = static_cast<int32_t>(src.reject_reason);
    std::memcpy(dst.entrance_bg, src.entrance_bg.data(), sizeof(double) * 3);
    dst.axis_yaw_bg = src.axis_yaw_bg;
    std::memcpy(dst.R_bg_b, src.R_bg_b.data(), sizeof(double) * 9);
    dst.width_m = src.width_m;
    dst.height_m = src.height_m;
    dst.length_known = src.length_known ? 1 : 0;
    dst.length_m = src.length_m;
    dst.covisible_length_m = src.covisible_length_m;
    dst.plane_rms_m = src.plane_rms_m;
    dst.plane_inlier_ratio = src.plane_inlier_ratio;
    dst.plane_tilt_deg = src.plane_tilt_deg;
    dst.edge_parallel_err_deg = src.edge_parallel_err_deg;
    dst.width_fluctuation_m = src.width_fluctuation_m;
    dst.visible_area_m2 = src.visible_area_m2;
    dst.inlier_point_count = src.inlier_point_count;
    dst.left_dropoff_ratio = src.left_dropoff_ratio;
    dst.right_dropoff_ratio = src.right_dropoff_ratio;
    dst.left_high_cont_ratio = src.left_high_cont_ratio;
    dst.right_high_cont_ratio = src.right_high_cont_ratio;
    dst.approach_ground_ratio = src.approach_ground_ratio;
    dst.interior_continuity_ratio = src.interior_continuity_ratio;
    dst.confidence = src.confidence;
    dst.has_ground_plane = src.has_ground_plane ? 1 : 0;
    dst.ground_z_bg = src.ground_z_bg;
    dst.ground_tilt_deg = src.ground_tilt_deg;
    dst.negative_height_points = src.negative_height_points;
    std::memcpy(dst.left_edge_start_bg, src.left_edge_start_bg.data(), sizeof(double) * 2);
    std::memcpy(dst.left_edge_end_bg, src.left_edge_end_bg.data(), sizeof(double) * 2);
    std::memcpy(dst.right_edge_start_bg, src.right_edge_start_bg.data(), sizeof(double) * 2);
    std::memcpy(dst.right_edge_end_bg, src.right_edge_end_bg.data(), sizeof(double) * 2);
    std::memcpy(dst.entrance_left_bg, src.entrance_left_bg.data(), sizeof(double) * 2);
    std::memcpy(dst.entrance_right_bg, src.entrance_right_bg.data(), sizeof(double) * 2);
}

quad_nav_core::BridgeDetectionResult from_c_bridge_detection(
    const qnc_bridge_detection_t& src) noexcept {
    quad_nav_core::BridgeDetectionResult dst{};
    dst.sim_time_s = src.sim_time_s;
    dst.is_duplicate_frame = (src.is_duplicate_frame != 0);
    dst.verdict = static_cast<quad_nav_core::EvidenceStatus>(src.verdict);
    dst.bridge_vs_platform_status = static_cast<quad_nav_core::EvidenceStatus>(src.bridge_vs_platform_status);
    dst.reject_reason = static_cast<quad_nav_core::BridgeRejectReason>(src.reject_reason);
    std::memcpy(dst.entrance_bg.data(), src.entrance_bg, sizeof(double) * 3);
    dst.axis_yaw_bg = src.axis_yaw_bg;
    std::memcpy(dst.R_bg_b.data(), src.R_bg_b, sizeof(double) * 9);
    dst.width_m = src.width_m;
    dst.height_m = src.height_m;
    dst.length_known = (src.length_known != 0);
    dst.length_m = src.length_m;
    dst.covisible_length_m = src.covisible_length_m;
    dst.plane_rms_m = src.plane_rms_m;
    dst.plane_inlier_ratio = src.plane_inlier_ratio;
    dst.plane_tilt_deg = src.plane_tilt_deg;
    dst.edge_parallel_err_deg = src.edge_parallel_err_deg;
    dst.width_fluctuation_m = src.width_fluctuation_m;
    dst.visible_area_m2 = src.visible_area_m2;
    dst.inlier_point_count = src.inlier_point_count;
    dst.left_dropoff_ratio = src.left_dropoff_ratio;
    dst.right_dropoff_ratio = src.right_dropoff_ratio;
    dst.left_high_cont_ratio = src.left_high_cont_ratio;
    dst.right_high_cont_ratio = src.right_high_cont_ratio;
    dst.approach_ground_ratio = src.approach_ground_ratio;
    dst.interior_continuity_ratio = src.interior_continuity_ratio;
    dst.confidence = src.confidence;
    dst.has_ground_plane = (src.has_ground_plane != 0);
    dst.ground_z_bg = src.ground_z_bg;
    dst.ground_tilt_deg = src.ground_tilt_deg;
    dst.negative_height_points = src.negative_height_points;
    std::memcpy(dst.left_edge_start_bg.data(), src.left_edge_start_bg, sizeof(double) * 2);
    std::memcpy(dst.left_edge_end_bg.data(), src.left_edge_end_bg, sizeof(double) * 2);
    std::memcpy(dst.right_edge_start_bg.data(), src.right_edge_start_bg, sizeof(double) * 2);
    std::memcpy(dst.right_edge_end_bg.data(), src.right_edge_end_bg, sizeof(double) * 2);
    std::memcpy(dst.entrance_left_bg.data(), src.entrance_left_bg, sizeof(double) * 2);
    std::memcpy(dst.entrance_right_bg.data(), src.entrance_right_bg, sizeof(double) * 2);
    return dst;
}

quad_nav_core::ObstacleTrackConfig from_c_track_cfg(const qnc_obstacle_track_config_t& c) noexcept {
    quad_nav_core::ObstacleTrackConfig cfg{};
    cfg.window_size = c.window_size;
    cfg.min_consistent_votes = c.min_consistent_votes;
    cfg.max_pos_innov_m = c.max_pos_innov_m;
    cfg.max_z_innov_m = c.max_z_innov_m;
    cfg.max_yaw_innov_deg = c.max_yaw_innov_deg;
    cfg.max_width_innov_m = c.max_width_innov_m;
    cfg.max_height_innov_m = c.max_height_innov_m;
    cfg.max_odom_pos_var_m2 = c.max_odom_pos_var_m2;
    cfg.max_odom_yaw_var_rad2 = c.max_odom_yaw_var_rad2;
    cfg.min_odom_confidence = c.min_odom_confidence;
    cfg.max_odom_age_s = c.max_odom_age_s;
    cfg.smooth_alpha_pos = c.smooth_alpha_pos;
    cfg.smooth_alpha_yaw = c.smooth_alpha_yaw;
    cfg.smooth_alpha_dim = c.smooth_alpha_dim;
    cfg.approach_offset_a_m = c.approach_offset_a_m;
    cfg.min_length_votes = c.min_length_votes;
    cfg.max_tentative_misses = c.max_tentative_misses;
    cfg.max_locked_misses = c.max_locked_misses;
    cfg.odom_buffer_capacity = c.odom_buffer_capacity;
    return cfg;
}

void to_c_track_state(
    const quad_nav_core::BridgeTrackState& src,
    qnc_bridge_track_state_t& dst) noexcept {
    dst.struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_track_state_t));
    dst.track_id = src.track_id;
    dst.state = static_cast<int32_t>(src.state);
    dst.is_locked = src.is_locked ? 1 : 0;
    dst.is_duplicate_frame = src.is_duplicate_frame ? 1 : 0;
    dst.last_update_time_s = src.last_update_time_s;
    std::memcpy(dst.entrance_odom, src.entrance_odom.data(), sizeof(double) * 3);
    dst.axis_yaw_odom = src.axis_yaw_odom;
    std::memcpy(dst.entrance_bg_pred, src.entrance_bg_pred.data(), sizeof(double) * 3);
    dst.axis_yaw_bg_pred = src.axis_yaw_bg_pred;
    dst.width_m = src.width_m;
    dst.height_m = src.height_m;
    dst.length_known = src.length_known ? 1 : 0;
    dst.length_m = src.length_m;
    dst.consistent_votes = src.consistent_votes;
    dst.window_count = src.window_count;
    dst.total_hits = src.total_hits;
    dst.consecutive_misses = src.consecutive_misses;
    dst.last_pos_innov_m = src.last_pos_innov_m;
    dst.last_yaw_innov_deg = src.last_yaw_innov_deg;
    dst.confidence = src.confidence;
    dst.p1_valid = src.anchors.p1_valid ? 1 : 0;
    std::memcpy(dst.p1_odom, src.anchors.p1_odom.data(), sizeof(double) * 3);
    std::memcpy(dst.p1_bg, src.anchors.p1_bg.data(), sizeof(double) * 3);
    dst.p2_valid = src.anchors.p2_valid ? 1 : 0;
    std::memcpy(dst.p2_odom, src.anchors.p2_odom.data(), sizeof(double) * 3);
    std::memcpy(dst.p2_bg, src.anchors.p2_bg.data(), sizeof(double) * 3);
    dst.p3_valid = src.anchors.p3_valid ? 1 : 0;
    std::memcpy(dst.p3_odom, src.anchors.p3_odom.data(), sizeof(double) * 3);
    std::memcpy(dst.p3_bg, src.anchors.p3_bg.data(), sizeof(double) * 3);
    dst.p4_valid = src.anchors.p4_valid ? 1 : 0;
    std::memcpy(dst.p4_odom, src.anchors.p4_odom.data(), sizeof(double) * 3);
    std::memcpy(dst.p4_bg, src.anchors.p4_bg.data(), sizeof(double) * 3);
}

}  // namespace

void qnc_default_bridge_detector_config(qnc_bridge_detector_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    const quad_nav_core::BridgeDetectorConfig def{};
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_detector_config_t));
    out_cfg->min_depth_m = def.support.min_depth_m;
    out_cfg->max_depth_m = def.support.max_depth_m;
    out_cfg->enable_self_mask = def.support.enable_self_mask ? 1 : 0;
    for (int i = 0; i < 3; ++i) {
        out_cfg->self_mask_min[i] = def.support.self_mask_min[i];
        out_cfg->self_mask_max[i] = def.support.self_mask_max[i];
    }
    out_cfg->foot_support_z_bg_m = def.support.foot_support_z_bg_m;
    out_cfg->foot_support_window_m = def.support.foot_support_window_m;
    out_cfg->max_ground_tilt_deg = def.support.max_ground_tilt_deg;
    out_cfg->ground_ransac_thresh_m = def.support.ground_ransac_thresh_m;
    out_cfg->ground_ransac_iters = def.support.ground_ransac_iters;
    out_cfg->min_ground_inliers = def.support.min_ground_inliers;
    out_cfg->max_plane_layers = def.support.max_plane_layers;
    out_cfg->roi_x_min_m = def.roi_x_min_m;
    out_cfg->roi_x_max_m = def.roi_x_max_m;
    out_cfg->roi_y_abs_max_m = def.roi_y_abs_max_m;
    out_cfg->roi_h_min_m = def.roi_h_min_m;
    out_cfg->roi_h_max_m = def.roi_h_max_m;
    out_cfg->nominal_width_m = def.nominal_width_m;
    out_cfg->width_min_m = def.width_min_m;
    out_cfg->width_max_m = def.width_max_m;
    out_cfg->nominal_height_m = def.nominal_height_m;
    out_cfg->height_min_m = def.height_min_m;
    out_cfg->height_max_m = def.height_max_m;
    out_cfg->length_min_m = def.length_min_m;
    out_cfg->length_max_m = def.length_max_m;
    out_cfg->min_covisible_length_m = def.min_covisible_length_m;
    out_cfg->max_edge_parallel_err_deg = def.max_edge_parallel_err_deg;
    out_cfg->max_width_fluctuation_m = def.max_width_fluctuation_m;
    out_cfg->min_component_points = def.min_component_points;
    out_cfg->min_visible_area_m2 = def.min_visible_area_m2;
    out_cfg->max_plane_tilt_deg = def.max_plane_tilt_deg;
    out_cfg->max_plane_rms_m = def.max_plane_rms_m;
    out_cfg->min_plane_inlier_ratio = def.min_plane_inlier_ratio;
    out_cfg->pixel_normal_max_tilt_deg = def.pixel_normal_max_tilt_deg;
    out_cfg->slice_step_m = def.slice_step_m;
    out_cfg->dropoff_min_height_diff_m = def.dropoff_min_height_diff_m;
    out_cfg->dropoff_strip_inner_m = def.dropoff_strip_inner_m;
    out_cfg->dropoff_strip_outer_m = def.dropoff_strip_outer_m;
    out_cfg->min_side_dropoff_ratio = def.min_side_dropoff_ratio;
    out_cfg->min_side_dropoff_slices = def.min_side_dropoff_slices;
    out_cfg->max_side_high_cont_ratio = def.max_side_high_cont_ratio;
    out_cfg->approach_corridor_min_m = def.approach_corridor_min_m;
    out_cfg->approach_corridor_max_m = def.approach_corridor_max_m;
    out_cfg->min_approach_ground_points = def.min_approach_ground_points;
    out_cfg->min_interior_continuity_ratio = def.min_interior_continuity_ratio;
    out_cfg->exit_range_margin_m = def.exit_range_margin_m;
    out_cfg->exit_fov_margin_px = def.exit_fov_margin_px;
    out_cfg->exit_check_dist_m = def.exit_check_dist_m;
    out_cfg->min_exit_ground_points = def.min_exit_ground_points;
}

qnc_bridge_detector_t* qnc_bridge_detector_create(const qnc_bridge_detector_config_t* cfg) {
    if (cfg == nullptr) {
        return new qnc_bridge_detector_t();
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_detector_config_t))) {
        return nullptr;
    }
    const auto cpp_cfg = from_c_bridge_cfg(*cfg);
    if (quad_nav_core::validate_bridge_detector_config(cpp_cfg) != quad_nav_core::Status::kOk) {
        return nullptr;
    }
    auto* handle = new qnc_bridge_detector_t();
    handle->impl.configure(cpp_cfg);
    return handle;
}

void qnc_bridge_detector_destroy(qnc_bridge_detector_t* detector) {
    delete detector;
}

void qnc_bridge_detector_reset(qnc_bridge_detector_t* detector) {
    if (detector != nullptr) {
        detector->impl.reset();
    }
}

int32_t qnc_bridge_detector_configure(
    qnc_bridge_detector_t* detector,
    const qnc_bridge_detector_config_t* cfg) {
    if (detector == nullptr || cfg == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_detector_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    return static_cast<int32_t>(detector->impl.configure(from_c_bridge_cfg(*cfg)));
}

int32_t qnc_bridge_detector_detect(
    qnc_bridge_detector_t* detector,
    double sim_time_s,
    int64_t step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    double foot_support_z_bg_override,
    qnc_bridge_detection_t* out_det) {
    if (detector == nullptr || depth_m == nullptr || K_row_major == nullptr ||
        T_body_optical_row_major == nullptr || imu_quat_wxyz == nullptr || out_det == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_det->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }

    quad_nav_core::DepthFrameView frame{};
    frame.sim_time_s = sim_time_s;
    frame.step_index = step_index;
    frame.depth_m = depth_m;
    frame.valid_mask = valid_mask;
    const auto intr_st = quad_nav_core::validate_intrinsics_matrix_3x3(
        K_row_major, width, height, frame.intrinsics);
    if (intr_st != quad_nav_core::Status::kOk) {
        return static_cast<int32_t>(intr_st);
    }
    std::memcpy(frame.T_body_optical.data(), T_body_optical_row_major, sizeof(double) * 16);

    const std::array<double, 4> q_wxyz = {
        imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3],
    };

    quad_nav_core::BridgeDetectionResult cpp_out{};
    const auto st = detector->impl.detect(frame, q_wxyz, cpp_out, foot_support_z_bg_override);
    to_c_bridge_detection(cpp_out, *out_det);
    return static_cast<int32_t>(st);
}

void qnc_default_obstacle_track_config(qnc_obstacle_track_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    const quad_nav_core::ObstacleTrackConfig def{};
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_obstacle_track_config_t));
    out_cfg->window_size = def.window_size;
    out_cfg->min_consistent_votes = def.min_consistent_votes;
    out_cfg->max_pos_innov_m = def.max_pos_innov_m;
    out_cfg->max_z_innov_m = def.max_z_innov_m;
    out_cfg->max_yaw_innov_deg = def.max_yaw_innov_deg;
    out_cfg->max_width_innov_m = def.max_width_innov_m;
    out_cfg->max_height_innov_m = def.max_height_innov_m;
    out_cfg->max_odom_pos_var_m2 = def.max_odom_pos_var_m2;
    out_cfg->max_odom_yaw_var_rad2 = def.max_odom_yaw_var_rad2;
    out_cfg->min_odom_confidence = def.min_odom_confidence;
    out_cfg->max_odom_age_s = def.max_odom_age_s;
    out_cfg->smooth_alpha_pos = def.smooth_alpha_pos;
    out_cfg->smooth_alpha_yaw = def.smooth_alpha_yaw;
    out_cfg->smooth_alpha_dim = def.smooth_alpha_dim;
    out_cfg->approach_offset_a_m = def.approach_offset_a_m;
    out_cfg->min_length_votes = def.min_length_votes;
    out_cfg->max_tentative_misses = def.max_tentative_misses;
    out_cfg->max_locked_misses = def.max_locked_misses;
    out_cfg->odom_buffer_capacity = def.odom_buffer_capacity;
}

qnc_obstacle_track_bank_t* qnc_obstacle_track_bank_create(const qnc_obstacle_track_config_t* cfg) {
    if (cfg == nullptr) {
        return new qnc_obstacle_track_bank_t();
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_obstacle_track_config_t))) {
        return nullptr;
    }
    const auto cpp_cfg = from_c_track_cfg(*cfg);
    if (quad_nav_core::validate_obstacle_track_config(cpp_cfg) != quad_nav_core::Status::kOk) {
        return nullptr;
    }
    auto* handle = new qnc_obstacle_track_bank_t();
    handle->impl.configure(cpp_cfg);
    return handle;
}

void qnc_obstacle_track_bank_destroy(qnc_obstacle_track_bank_t* bank) {
    delete bank;
}

void qnc_obstacle_track_bank_reset(qnc_obstacle_track_bank_t* bank) {
    if (bank != nullptr) {
        bank->impl.reset();
    }
}

int32_t qnc_obstacle_track_bank_configure(
    qnc_obstacle_track_bank_t* bank,
    const qnc_obstacle_track_config_t* cfg) {
    if (bank == nullptr || cfg == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_obstacle_track_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    return static_cast<int32_t>(bank->impl.configure(from_c_track_cfg(*cfg)));
}

int32_t qnc_obstacle_track_bank_push_odom(
    qnc_obstacle_track_bank_t* bank,
    const qnc_leg_odom_state_t* odom_state) {
    if (bank == nullptr || odom_state == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (odom_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    return static_cast<int32_t>(bank->impl.push_odom(from_c_leg_odom_state(*odom_state)));
}

int32_t qnc_obstacle_track_bank_interpolate_odom(
    const qnc_obstacle_track_bank_t* bank,
    double t_capture_s,
    qnc_leg_odom_state_t* out_state) {
    if (bank == nullptr || out_state == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::LegOdomState cpp_st{};
    const auto st = bank->impl.interpolate_odom(t_capture_s, cpp_st);
    if (st == quad_nav_core::Status::kOk) {
        to_c_leg_odom_state(cpp_st, *out_state);
    }
    return static_cast<int32_t>(st);
}

int32_t qnc_obstacle_track_bank_update(
    qnc_obstacle_track_bank_t* bank,
    const qnc_bridge_detection_t* det,
    const qnc_leg_odom_state_t* odom_at_capture,
    qnc_bridge_track_state_t* out_track) {
    if (bank == nullptr || det == nullptr || odom_at_capture == nullptr || out_track == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (det->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_detection_t)) ||
        odom_at_capture->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_track->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_track_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::BridgeTrackState cpp_out{};
    const auto st = bank->impl.update(
        from_c_bridge_detection(*det),
        from_c_leg_odom_state(*odom_at_capture),
        cpp_out);
    to_c_track_state(cpp_out, *out_track);
    return static_cast<int32_t>(st);
}

int32_t qnc_obstacle_track_bank_update_from_buffer(
    qnc_obstacle_track_bank_t* bank,
    const qnc_bridge_detection_t* det,
    qnc_bridge_track_state_t* out_track) {
    if (bank == nullptr || det == nullptr || out_track == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (det->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_track->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_track_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::BridgeTrackState cpp_out{};
    const auto st = bank->impl.update_from_buffer(from_c_bridge_detection(*det), cpp_out);
    to_c_track_state(cpp_out, *out_track);
    return static_cast<int32_t>(st);
}

int32_t qnc_obstacle_track_bank_predict_for_odom(
    const qnc_obstacle_track_bank_t* bank,
    const qnc_leg_odom_state_t* current_odom,
    const double R_bg_b_opt[9],
    qnc_bridge_track_state_t* out_track) {
    if (bank == nullptr || current_odom == nullptr || out_track == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (current_odom->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_track->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_track_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::array<double, 9> r_bg{};
    const std::array<double, 9>* r_ptr = nullptr;
    if (R_bg_b_opt != nullptr) {
        std::memcpy(r_bg.data(), R_bg_b_opt, sizeof(double) * 9);
        r_ptr = &r_bg;
    }
    quad_nav_core::BridgeTrackState cpp_out{};
    const auto st = bank->impl.predict_for_odom(
        from_c_leg_odom_state(*current_odom), r_ptr, cpp_out);
    to_c_track_state(cpp_out, *out_track);
    return static_cast<int32_t>(st);
}

}  // extern "C"

namespace {

quad_nav_core::BridgeFsmConfig from_c_fsm_config(const qnc_bridge_fsm_config_t& c) noexcept {
    quad_nav_core::BridgeFsmConfig cfg{};
    cfg.search_speed_m_s = c.search_speed_m_s;
    cfg.search_step_m = c.search_step_m;
    cfg.search_max_dist_m = c.search_max_dist_m;
    cfg.approach_offset_a_m = c.approach_offset_a_m;
    cfg.pre_entry_gate_dist_m = c.pre_entry_gate_dist_m;
    cfg.min_pre_entry_standoff_m = c.min_pre_entry_standoff_m;
    cfg.align_lat_tol_m = c.align_lat_tol_m;
    cfg.align_yaw_tol_rad = c.align_yaw_tol_rad;
    cfg.align_speed_m_s = c.align_speed_m_s;
    cfg.max_align_time_s = c.max_align_time_s;
    cfg.cross_speed_m_s = c.cross_speed_m_s;
    cfg.verify_speed_m_s = c.verify_speed_m_s;
    cfg.exit_clear_target_extra_m = c.exit_clear_target_extra_m;
    cfg.path_ds_m = c.path_ds_m;
    cfg.default_bridge_length_m = c.default_bridge_length_m;
    cfg.default_bridge_width_m = c.default_bridge_width_m;
    cfg.foot_radius_m = c.foot_radius_m;
    cfg.foot_contact_pad_m = c.foot_contact_pad_m;
    cfg.foot_swing_margin_m = c.foot_swing_margin_m;
    cfg.tracking_margin_m = c.tracking_margin_m;
    cfg.cov_sigma_mult = c.cov_sigma_mult;
    cfg.lock_lat_std_m = c.lock_lat_std_m;
    cfg.lock_yaw_std_rad = c.lock_yaw_std_rad;
    cfg.min_clearance_margin_m = c.min_clearance_margin_m;
    cfg.default_blind_dist_m = c.default_blind_dist_m;
    cfg.max_brake_decel_m_s2 = c.max_brake_decel_m_s2;
    cfg.brake_lead_time_s = c.brake_lead_time_s;
    cfg.min_support_runway_m = c.min_support_runway_m;
    cfg.reproject_pos_thresh_m = c.reproject_pos_thresh_m;
    cfg.reproject_yaw_thresh_deg = c.reproject_yaw_thresh_deg;
    cfg.entrance_freeze_dist_m = c.entrance_freeze_dist_m;
    cfg.exit_freeze_dist_m = c.exit_freeze_dist_m;
    cfg.far_edge_alpha_lat = c.far_edge_alpha_lat;
    cfg.far_edge_alpha_yaw = c.far_edge_alpha_yaw;
    cfg.far_edge_max_lat_innov_m = c.far_edge_max_lat_innov_m;
    cfg.far_edge_max_yaw_innov_deg = c.far_edge_max_yaw_innov_deg;
    cfg.exit_alpha_lon = c.exit_alpha_lon;
    cfg.exit_max_lon_innov_m = c.exit_max_lon_innov_m;
    cfg.min_exit_obs_votes = c.min_exit_obs_votes;
    cfg.blind_window_start_m = c.blind_window_start_m;
    cfg.max_early_vision_loss_frames = c.max_early_vision_loss_frames;
    cfg.early_vision_timeout_s = c.early_vision_timeout_s;
    cfg.allow_reacquire = (c.allow_reacquire != 0);
    cfg.max_reacquire_attempts = c.max_reacquire_attempts;
    cfg.max_blind_dist_m = c.max_blind_dist_m;
    cfg.max_blind_time_s = c.max_blind_time_s;
    cfg.max_blind_pos_std_m = c.max_blind_pos_std_m;
    cfg.max_blind_yaw_std_rad = c.max_blind_yaw_std_rad;
    cfg.min_odom_confidence_align = c.min_odom_confidence_align;
    cfg.min_odom_confidence_cross = c.min_odom_confidence_cross;
    cfg.max_low_conf_cross_ticks = c.max_low_conf_cross_ticks;
    cfg.odom_timeout_s = c.odom_timeout_s;
    cfg.max_tilt_stop_rad = c.max_tilt_stop_rad;
    cfg.rear_foot_clear_margin_m = c.rear_foot_clear_margin_m;
    cfg.verify_max_tilt_rad = c.verify_max_tilt_rad;
    cfg.verify_max_speed_m_s = c.verify_max_speed_m_s;
    cfg.verify_max_wz_rad_s = c.verify_max_wz_rad_s;
    cfg.verify_settle_ticks = c.verify_settle_ticks;
    cfg.align_flythrough_ext_m = c.align_flythrough_ext_m;
    cfg.verify_enter_before_exit_m = c.verify_enter_before_exit_m;
    cfg.tracker = from_c_tracker_config(c.tracker);
    return cfg;
}

quad_nav_core::BridgeTrackState from_c_track_state(const qnc_bridge_track_state_t& c) noexcept {
    quad_nav_core::BridgeTrackState s{};
    s.track_id = c.track_id;
    s.state = static_cast<quad_nav_core::TrackState>(c.state);
    s.is_locked = (c.is_locked != 0);
    s.is_duplicate_frame = (c.is_duplicate_frame != 0);
    s.last_update_time_s = c.last_update_time_s;
    std::memcpy(s.entrance_odom.data(), c.entrance_odom, sizeof(double) * 3);
    s.axis_yaw_odom = c.axis_yaw_odom;
    std::memcpy(s.entrance_bg_pred.data(), c.entrance_bg_pred, sizeof(double) * 3);
    s.axis_yaw_bg_pred = c.axis_yaw_bg_pred;
    s.width_m = c.width_m;
    s.height_m = c.height_m;
    s.length_known = (c.length_known != 0);
    s.length_m = c.length_m;
    s.consistent_votes = c.consistent_votes;
    s.window_count = c.window_count;
    s.total_hits = c.total_hits;
    s.consecutive_misses = c.consecutive_misses;
    s.last_pos_innov_m = c.last_pos_innov_m;
    s.last_yaw_innov_deg = c.last_yaw_innov_deg;
    s.confidence = c.confidence;
    s.anchors.p1_valid = (c.p1_valid != 0);
    std::memcpy(s.anchors.p1_odom.data(), c.p1_odom, sizeof(double) * 3);
    std::memcpy(s.anchors.p1_bg.data(), c.p1_bg, sizeof(double) * 3);
    s.anchors.p2_valid = (c.p2_valid != 0);
    std::memcpy(s.anchors.p2_odom.data(), c.p2_odom, sizeof(double) * 3);
    std::memcpy(s.anchors.p2_bg.data(), c.p2_bg, sizeof(double) * 3);
    s.anchors.p3_valid = (c.p3_valid != 0);
    std::memcpy(s.anchors.p3_odom.data(), c.p3_odom, sizeof(double) * 3);
    std::memcpy(s.anchors.p3_bg.data(), c.p3_bg, sizeof(double) * 3);
    s.anchors.p4_valid = (c.p4_valid != 0);
    std::memcpy(s.anchors.p4_odom.data(), c.p4_odom, sizeof(double) * 3);
    std::memcpy(s.anchors.p4_bg.data(), c.p4_bg, sizeof(double) * 3);
    return s;
}

quad_nav_core::BridgeDeckAheadObs from_c_deck_obs(const qnc_bridge_deck_obs_t& c) noexcept {
    quad_nav_core::BridgeDeckAheadObs o{};
    o.sim_time_s = c.sim_time_s;
    o.valid_frame = (c.valid_frame != 0);
    o.valid_depth_ratio = c.valid_depth_ratio;
    o.deck_visible = (c.deck_visible != 0);
    o.lateral_center_bg_m = c.lateral_center_bg_m;
    o.deck_yaw_bg_rad = c.deck_yaw_bg_rad;
    o.measured_width_m = c.measured_width_m;
    o.deck_x_min_bg_m = c.deck_x_min_bg_m;
    o.deck_x_max_bg_m = c.deck_x_max_bg_m;
    o.exit_edge_visible = (c.exit_edge_visible != 0);
    std::memcpy(o.exit_pos_bg.data(), c.exit_pos_bg, sizeof(double) * 3);
    o.confidence = c.confidence;
    return o;
}

void to_c_deck_obs(const quad_nav_core::BridgeDeckAheadObs& o, qnc_bridge_deck_obs_t& out) noexcept {
    out.struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_deck_obs_t));
    out.sim_time_s = o.sim_time_s;
    out.valid_frame = o.valid_frame ? 1 : 0;
    out.valid_depth_ratio = o.valid_depth_ratio;
    out.deck_visible = o.deck_visible ? 1 : 0;
    out.lateral_center_bg_m = o.lateral_center_bg_m;
    out.deck_yaw_bg_rad = o.deck_yaw_bg_rad;
    out.measured_width_m = o.measured_width_m;
    out.deck_x_min_bg_m = o.deck_x_min_bg_m;
    out.deck_x_max_bg_m = o.deck_x_max_bg_m;
    out.exit_edge_visible = o.exit_edge_visible ? 1 : 0;
    std::memcpy(out.exit_pos_bg, o.exit_pos_bg.data(), sizeof(double) * 3);
    out.confidence = o.confidence;
}

void to_c_fsm_output(const quad_nav_core::BridgeFsmOutput& s, qnc_bridge_fsm_output_t& out) noexcept {
    out.struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_fsm_output_t));
    out.state = static_cast<int32_t>(s.state);
    out.hold_reason = static_cast<int32_t>(s.hold_reason);
    out.vx_cmd = s.vx_cmd;
    out.vy_cmd = s.vy_cmd;
    out.wz_cmd = s.wz_cmd;
    out.entrance_frozen = s.entrance_frozen ? 1 : 0;
    out.exit_locked = s.exit_locked ? 1 : 0;
    out.exit_frozen = s.exit_frozen ? 1 : 0;
    out.blind_mode_active = s.blind_mode_active ? 1 : 0;
    out.clearance_gate_passed = s.clearance_gate_passed ? 1 : 0;
    out.all_feet_cleared_exit = s.all_feet_cleared_exit ? 1 : 0;
    out.skill_completed = s.skill_completed ? 1 : 0;
    out.plan_version = s.plan_version;
    out.exit_obs_votes = s.exit_obs_votes;
    out.early_vision_loss_count = s.early_vision_loss_count;
    out.bridge_width_m = s.bridge_width_m;
    out.bridge_length_m = s.bridge_length_m;
    out.bridge_axis_yaw_odom = s.bridge_axis_yaw_odom;
    std::memcpy(out.p1_odom, s.p1_odom.data(), sizeof(double) * 3);
    std::memcpy(out.p2_odom, s.p2_odom.data(), sizeof(double) * 3);
    std::memcpy(out.p4_odom, s.p4_odom.data(), sizeof(double) * 3);
    out.robot_x_in_h_m = s.robot_x_in_h_m;
    out.robot_y_in_h_m = s.robot_y_in_h_m;
    out.robot_yaw_in_h_rad = s.robot_yaw_in_h_rad;
    out.measured_foot_half_width_m = s.measured_foot_half_width_m;
    out.clearance_required_m = s.clearance_required_m;
    out.clearance_available_m = s.clearance_available_m;
    out.clearance_margin_m = s.clearance_margin_m;
    out.brake_dist_m = s.brake_dist_m;
    out.blind_dist_m = s.blind_dist_m;
    out.blind_time_s = s.blind_time_s;
    out.odom_pos_std_m = s.odom_pos_std_m;
    out.odom_yaw_std_rad = s.odom_yaw_std_rad;
    out.rear_foot_min_s_past_exit_m = s.rear_foot_min_s_past_exit_m;
    for (std::size_t leg = 0; leg < 4; ++leg) {
        out.foot_pos_odom[leg * 3 + 0] = s.foot_pos_odom[leg][0];
        out.foot_pos_odom[leg * 3 + 1] = s.foot_pos_odom[leg][1];
        out.foot_pos_odom[leg * 3 + 2] = s.foot_pos_odom[leg][2];
        out.foot_s_in_h[leg] = s.foot_s_in_h[leg];
        out.foot_t_in_h[leg] = s.foot_t_in_h[leg];
    }
    to_c_tracker_output(s.tracker_out, out.tracker_out);
}

}  // namespace

extern "C" {

void qnc_default_bridge_fsm_config(qnc_bridge_fsm_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    if (out_cfg->struct_size != 0U &&
        out_cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_fsm_config_t))) {
        return;
    }
    const quad_nav_core::BridgeFsmConfig def{};
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_fsm_config_t));
    out_cfg->search_speed_m_s = def.search_speed_m_s;
    out_cfg->search_step_m = def.search_step_m;
    out_cfg->search_max_dist_m = def.search_max_dist_m;
    out_cfg->approach_offset_a_m = def.approach_offset_a_m;
    out_cfg->pre_entry_gate_dist_m = def.pre_entry_gate_dist_m;
    out_cfg->min_pre_entry_standoff_m = def.min_pre_entry_standoff_m;
    out_cfg->align_lat_tol_m = def.align_lat_tol_m;
    out_cfg->align_yaw_tol_rad = def.align_yaw_tol_rad;
    out_cfg->align_speed_m_s = def.align_speed_m_s;
    out_cfg->max_align_time_s = def.max_align_time_s;
    out_cfg->cross_speed_m_s = def.cross_speed_m_s;
    out_cfg->verify_speed_m_s = def.verify_speed_m_s;
    out_cfg->exit_clear_target_extra_m = def.exit_clear_target_extra_m;
    out_cfg->path_ds_m = def.path_ds_m;
    out_cfg->default_bridge_length_m = def.default_bridge_length_m;
    out_cfg->default_bridge_width_m = def.default_bridge_width_m;
    out_cfg->foot_radius_m = def.foot_radius_m;
    out_cfg->foot_contact_pad_m = def.foot_contact_pad_m;
    out_cfg->foot_swing_margin_m = def.foot_swing_margin_m;
    out_cfg->tracking_margin_m = def.tracking_margin_m;
    out_cfg->cov_sigma_mult = def.cov_sigma_mult;
    out_cfg->lock_lat_std_m = def.lock_lat_std_m;
    out_cfg->lock_yaw_std_rad = def.lock_yaw_std_rad;
    out_cfg->min_clearance_margin_m = def.min_clearance_margin_m;
    out_cfg->default_blind_dist_m = def.default_blind_dist_m;
    out_cfg->max_brake_decel_m_s2 = def.max_brake_decel_m_s2;
    out_cfg->brake_lead_time_s = def.brake_lead_time_s;
    out_cfg->min_support_runway_m = def.min_support_runway_m;
    out_cfg->reproject_pos_thresh_m = def.reproject_pos_thresh_m;
    out_cfg->reproject_yaw_thresh_deg = def.reproject_yaw_thresh_deg;
    out_cfg->entrance_freeze_dist_m = def.entrance_freeze_dist_m;
    out_cfg->exit_freeze_dist_m = def.exit_freeze_dist_m;
    out_cfg->far_edge_alpha_lat = def.far_edge_alpha_lat;
    out_cfg->far_edge_alpha_yaw = def.far_edge_alpha_yaw;
    out_cfg->far_edge_max_lat_innov_m = def.far_edge_max_lat_innov_m;
    out_cfg->far_edge_max_yaw_innov_deg = def.far_edge_max_yaw_innov_deg;
    out_cfg->exit_alpha_lon = def.exit_alpha_lon;
    out_cfg->exit_max_lon_innov_m = def.exit_max_lon_innov_m;
    out_cfg->min_exit_obs_votes = def.min_exit_obs_votes;
    out_cfg->blind_window_start_m = def.blind_window_start_m;
    out_cfg->max_early_vision_loss_frames = def.max_early_vision_loss_frames;
    out_cfg->early_vision_timeout_s = def.early_vision_timeout_s;
    out_cfg->allow_reacquire = def.allow_reacquire ? 1 : 0;
    out_cfg->max_reacquire_attempts = def.max_reacquire_attempts;
    out_cfg->max_blind_dist_m = def.max_blind_dist_m;
    out_cfg->max_blind_time_s = def.max_blind_time_s;
    out_cfg->max_blind_pos_std_m = def.max_blind_pos_std_m;
    out_cfg->max_blind_yaw_std_rad = def.max_blind_yaw_std_rad;
    out_cfg->min_odom_confidence_align = def.min_odom_confidence_align;
    out_cfg->min_odom_confidence_cross = def.min_odom_confidence_cross;
    out_cfg->max_low_conf_cross_ticks = def.max_low_conf_cross_ticks;
    out_cfg->odom_timeout_s = def.odom_timeout_s;
    out_cfg->max_tilt_stop_rad = def.max_tilt_stop_rad;
    out_cfg->rear_foot_clear_margin_m = def.rear_foot_clear_margin_m;
    out_cfg->verify_max_tilt_rad = def.verify_max_tilt_rad;
    out_cfg->verify_max_speed_m_s = def.verify_max_speed_m_s;
    out_cfg->verify_max_wz_rad_s = def.verify_max_wz_rad_s;
    out_cfg->verify_settle_ticks = def.verify_settle_ticks;
    out_cfg->align_flythrough_ext_m = def.align_flythrough_ext_m;
    out_cfg->verify_enter_before_exit_m = def.verify_enter_before_exit_m;
    out_cfg->tracker.struct_size = 0U;
    qnc_default_path_tracker_config(&out_cfg->tracker);
}

int32_t qnc_default_bridge_fsm_config_checked(qnc_bridge_fsm_config_t* out_cfg, uint32_t out_size) {
    if (out_cfg == nullptr || out_size != static_cast<uint32_t>(sizeof(qnc_bridge_fsm_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    out_cfg->struct_size = 0U;
    qnc_default_bridge_fsm_config(out_cfg);
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

qnc_bridge_fsm_t* qnc_bridge_fsm_create(const qnc_bridge_fsm_config_t* cfg) {
    if (cfg == nullptr) {
        return new qnc_bridge_fsm_t();
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_fsm_config_t)) ||
        cfg->tracker.struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
        return nullptr;
    }
    const auto cpp_cfg = from_c_fsm_config(*cfg);
    if (quad_nav_core::validate_bridge_fsm_config(cpp_cfg) != quad_nav_core::Status::kOk) {
        return nullptr;
    }
    auto* handle = new qnc_bridge_fsm_t();
    handle->impl.configure(cpp_cfg);
    return handle;
}

void qnc_bridge_fsm_destroy(qnc_bridge_fsm_t* fsm) {
    delete fsm;
}

void qnc_bridge_fsm_reset(qnc_bridge_fsm_t* fsm) {
    if (fsm != nullptr) {
        fsm->impl.reset();
    }
}

int32_t qnc_bridge_fsm_configure(
    qnc_bridge_fsm_t* fsm,
    const qnc_bridge_fsm_config_t* cfg) {
    if (fsm == nullptr || cfg == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_fsm_config_t)) ||
        cfg->tracker.struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    return static_cast<int32_t>(fsm->impl.configure(from_c_fsm_config(*cfg)));
}

int32_t qnc_observe_bridge_deck_ahead(
    double sim_time_s,
    int64_t step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    double expected_width_m,
    double expected_height_m,
    double expected_yaw_bg_rad,
    double expected_lat_bg_m,
    qnc_bridge_deck_obs_t* out_obs) {
    if (depth_m == nullptr || K_row_major == nullptr ||
        T_body_optical_row_major == nullptr || imu_quat_wxyz == nullptr || out_obs == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_obs->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_deck_obs_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::DepthFrameView view{};
    view.sim_time_s = sim_time_s;
    view.step_index = step_index;
    view.depth_m = depth_m;
    view.valid_mask = valid_mask;
    const auto intr_st = quad_nav_core::validate_intrinsics_matrix_3x3(
        K_row_major, width, height, view.intrinsics);
    if (intr_st != quad_nav_core::Status::kOk) {
        return static_cast<int32_t>(intr_st);
    }
    std::memcpy(view.T_body_optical.data(), T_body_optical_row_major, sizeof(double) * 16);

    const std::array<double, 4> q_in{
        imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3]};
    quad_nav_core::BridgeDeckAheadObs cpp_obs{};
    const auto st = quad_nav_core::observe_bridge_deck_ahead(
        view, q_in, expected_width_m, expected_height_m,
        expected_yaw_bg_rad, expected_lat_bg_m, cpp_obs);
    to_c_deck_obs(cpp_obs, *out_obs);
    return static_cast<int32_t>(st);
}

int32_t qnc_bridge_fsm_step(
    qnc_bridge_fsm_t* fsm,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    const qnc_bridge_track_state_t* track_opt,
    int32_t has_new_vision_frame,
    int32_t vision_frame_valid,
    const qnc_bridge_deck_obs_t* deck_obs_opt,
    qnc_bridge_fsm_output_t* out_fsm) {
    if (fsm == nullptr || odom_state == nullptr || q_joints == nullptr || out_fsm == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (odom_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (track_opt != nullptr &&
        track_opt->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_track_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (deck_obs_opt != nullptr &&
        deck_obs_opt->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_deck_obs_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_fsm->struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_fsm_output_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }

    std::array<double, 12> q_arr{};
    std::memcpy(q_arr.data(), q_joints, sizeof(double) * 12);

    quad_nav_core::BridgeTrackState tr_cpp{};
    const quad_nav_core::BridgeTrackState* tr_ptr = nullptr;
    if (track_opt != nullptr) {
        tr_cpp = from_c_track_state(*track_opt);
        tr_ptr = &tr_cpp;
    }

    quad_nav_core::BridgeDeckAheadObs obs_cpp{};
    const quad_nav_core::BridgeDeckAheadObs* obs_ptr = nullptr;
    if (deck_obs_opt != nullptr) {
        obs_cpp = from_c_deck_obs(*deck_obs_opt);
        obs_ptr = &obs_cpp;
    }

    quad_nav_core::BridgeFsmOutput cpp_out{};
    const auto st = fsm->impl.step(
        sim_time_s,
        from_c_leg_odom_state(*odom_state),
        odom_age_s,
        q_arr,
        tr_ptr,
        has_new_vision_frame != 0,
        vision_frame_valid != 0,
        obs_ptr,
        cpp_out);
    to_c_fsm_output(cpp_out, *out_fsm);
    return static_cast<int32_t>(st);
}

int32_t qnc_bridge_fsm_get_active_path(
    const qnc_bridge_fsm_t* fsm,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length) {
    if (fsm == nullptr || out_count == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    static const quad_nav_core::Path2D kEmptyPath{};
    const auto& path = fsm->impl.has_active_path() ? fsm->impl.active_path() : kEmptyPath;
    return copy_path_to_c_buffer(path, out_pts, capacity, out_count, out_total_length);
}

// =========================================================================
// Stage 6 C ABI v8 converters & entrypoints (strict struct_size checks!)
// =========================================================================
namespace {

quad_nav_core::PoleSlalomDetectorConfig from_c_pole_det_cfg(
    const qnc_pole_slalom_detector_config_t& c) noexcept {
    quad_nav_core::PoleSlalomDetectorConfig cfg{};
    cfg.support.min_depth_m = c.min_depth_m;
    cfg.support.max_depth_m = c.max_depth_m;
    cfg.roi_x_min_m = c.roi_x_min_m;
    cfg.roi_x_max_m = c.roi_x_max_m;
    cfg.roi_y_abs_max_m = c.roi_y_abs_max_m;
    cfg.nominal_radius_m = c.nominal_radius_m;
    cfg.radius_min_m = c.radius_min_m;
    cfg.radius_max_m = c.radius_max_m;
    cfg.height_min_m = c.height_min_m;
    cfg.height_max_m = c.height_max_m;
    cfg.slice_h_min_m = c.slice_h_min_m;
    cfg.max_cluster_span_m = c.max_cluster_span_m;
    cfg.max_circle_rms_m = c.max_circle_rms_m;
    cfg.min_arc_span_deg = c.min_arc_span_deg;
    cfg.min_pole_points = c.min_pole_points;
    cfg.far_pole_dist_m = c.far_pole_dist_m;
    cfg.min_pole_points_far = c.min_pole_points_far;
    cfg.min_arc_span_far_deg = c.min_arc_span_far_deg;
    cfg.far_chord_min_m = c.far_chord_min_m;
    cfg.far_chord_max_m = c.far_chord_max_m;
    cfg.isolation_inner_r_m = c.isolation_inner_r_m;
    cfg.isolation_outer_r_m = c.isolation_outer_r_m;
    cfg.max_isolation_elev_points = c.max_isolation_elev_points;
    cfg.nominal_pitch_m = c.nominal_pitch_m;
    cfg.pitch_min_m = c.pitch_min_m;
    cfg.pitch_max_m = c.pitch_max_m;
    cfg.corner_angle_tol_deg = c.corner_angle_tol_deg;
    cfg.collinear_angle_tol_deg = c.collinear_angle_tol_deg;
    cfg.min_poles_for_pass = c.min_poles_for_pass;
    cfg.required_circle_offset_m = c.required_circle_offset_m;
    cfg.required_circle_radius_m = c.required_circle_radius_m;
    cfg.long_arm_pole_count = c.long_arm_pole_count;
    cfg.short_arm_pole_count = c.short_arm_pole_count;
    return cfg;
}

void to_c_pole_det(
    const quad_nav_core::PoleSlalomDetectionResult& d,
    qnc_pole_slalom_detection_t& o) noexcept {
    std::memset(&o, 0, sizeof(o));
    o.struct_size = static_cast<uint32_t>(sizeof(qnc_pole_slalom_detection_t));
    o.sim_time_s = d.sim_time_s;
    o.is_duplicate_frame = d.is_duplicate_frame ? 1 : 0;
    o.verdict = static_cast<int32_t>(d.verdict);
    o.action_gate = static_cast<int32_t>(d.action_gate);
    o.num_poles = d.num_poles;
    for (int32_t i = 0; i < d.num_poles && i < 12; ++i) {
        const auto& p = d.poles[static_cast<std::size_t>(i)];
        o.pole_centers_bg[i * 2 + 0] = p.center_bg[0];
        o.pole_centers_bg[i * 2 + 1] = p.center_bg[1];
        o.pole_radii_m[i] = p.radius_m;
        o.pole_heights_m[i] = p.height_m;
        o.pole_arc_deg[i] = p.arc_span_deg;
    }
    o.l_graph_valid = d.l_graph_valid ? 1 : 0;
    o.corner_detected = d.corner_detected ? 1 : 0;
    o.corner_pole_index = d.corner_pole_index;
    o.upstream_clear_verified = d.upstream_clear_verified ? 1 : 0;
    o.l_origin_bg[0] = d.l_origin_bg[0];
    o.l_origin_bg[1] = d.l_origin_bg[1];
    o.long_arm_yaw_bg = d.long_arm_yaw_bg;
    o.short_arm_yaw_bg = d.short_arm_yaw_bg;
    o.measured_pitch_m = d.measured_pitch_m;
    o.circles_source = static_cast<int32_t>(d.circles_source);
    o.circle_a_valid = d.circle_a_valid ? 1 : 0;
    o.circle_a_bg[0] = d.circle_a_bg[0]; o.circle_a_bg[1] = d.circle_a_bg[1];
    o.circle_b_valid = d.circle_b_valid ? 1 : 0;
    o.circle_b_bg[0] = d.circle_b_bg[0]; o.circle_b_bg[1] = d.circle_b_bg[1];
    o.circle_c_valid = d.circle_c_valid ? 1 : 0;
    o.circle_c_bg[0] = d.circle_c_bg[0]; o.circle_c_bg[1] = d.circle_c_bg[1];
    std::memcpy(o.R_bg_b, d.R_bg_b.data(), sizeof(double) * 9);
    o.has_ground_plane = d.has_ground_plane ? 1 : 0;
    o.ground_z_bg = d.ground_z_bg;
    o.confidence = d.confidence;
}

quad_nav_core::PoleSlalomDetectionResult from_c_pole_det(
    const qnc_pole_slalom_detection_t& c) noexcept {
    quad_nav_core::PoleSlalomDetectionResult d{};
    d.sim_time_s = c.sim_time_s;
    d.is_duplicate_frame = (c.is_duplicate_frame != 0);
    d.verdict = static_cast<quad_nav_core::EvidenceStatus>(c.verdict);
    d.action_gate = static_cast<quad_nav_core::ActionGateLabel>(c.action_gate);
    d.num_poles = std::clamp(c.num_poles, 0, 12);
    for (int32_t i = 0; i < d.num_poles; ++i) {
        auto& p = d.poles[static_cast<std::size_t>(i)];
        p.valid = true;
        p.center_bg = {c.pole_centers_bg[i * 2 + 0], c.pole_centers_bg[i * 2 + 1]};
        p.radius_m = c.pole_radii_m[i];
        p.height_m = c.pole_heights_m[i];
        p.arc_span_deg = c.pole_arc_deg[i];
    }
    d.l_graph_valid = (c.l_graph_valid != 0);
    d.corner_detected = (c.corner_detected != 0);
    d.corner_pole_index = c.corner_pole_index;
    d.upstream_clear_verified = (c.upstream_clear_verified != 0);
    d.l_origin_bg = {c.l_origin_bg[0], c.l_origin_bg[1]};
    d.long_arm_yaw_bg = c.long_arm_yaw_bg;
    d.short_arm_yaw_bg = c.short_arm_yaw_bg;
    d.measured_pitch_m = c.measured_pitch_m;
    d.circles_source = static_cast<quad_nav_core::RequiredCircleSource>(c.circles_source);
    d.circle_a_valid = (c.circle_a_valid != 0);
    d.circle_a_bg = {c.circle_a_bg[0], c.circle_a_bg[1]};
    d.circle_b_valid = (c.circle_b_valid != 0);
    d.circle_b_bg = {c.circle_b_bg[0], c.circle_b_bg[1]};
    d.circle_c_valid = (c.circle_c_valid != 0);
    d.circle_c_bg = {c.circle_c_bg[0], c.circle_c_bg[1]};
    std::memcpy(d.R_bg_b.data(), c.R_bg_b, sizeof(double) * 9);
    d.has_ground_plane = (c.has_ground_plane != 0);
    d.ground_z_bg = c.ground_z_bg;
    d.confidence = c.confidence;
    return d;
}

quad_nav_core::PoleSlalomFsmConfig from_c_pole_fsm_cfg(
    const qnc_pole_slalom_fsm_config_t& c) noexcept {
    quad_nav_core::PoleSlalomFsmConfig cfg{};
    cfg.search_speed_m_s = c.search_speed_m_s;
    cfg.search_step_m = c.search_step_m;
    cfg.search_max_dist_m = c.search_max_dist_m;
    cfg.slalom_cruise_speed_m_s = c.slalom_cruise_speed_m_s;
    cfg.slalom_lateral_offset_m = c.slalom_lateral_offset_m;
    cfg.pole_pitch_m = c.pole_pitch_m;
    cfg.required_circle_offset_m = c.required_circle_offset_m;
    cfg.required_circle_hit_tol_m = c.required_circle_hit_tol_m;
    cfg.long_arm_pole_count = c.long_arm_pole_count;
    cfg.short_arm_pole_count = c.short_arm_pole_count;
    cfg.default_l_turn_sign = c.default_l_turn_sign;
    cfg.first_weave_sign = c.first_weave_sign;
    cfg.entry_from_short_arm = (c.entry_from_short_arm != 0);
    cfg.heading_tangent_gain = c.heading_tangent_gain;
    cfg.heading_max_dev_deg = c.heading_max_dev_deg;
    cfg.corner_pre_yaw_dist_m = c.corner_pre_yaw_dist_m;
    cfg.corner_pre_yaw_deg = c.corner_pre_yaw_deg;
    cfg.pole_assoc_dist_m = c.pole_assoc_dist_m;
    cfg.pole_ema_alpha = c.pole_ema_alpha;
    cfg.min_pole_votes = c.min_pole_votes;
    cfg.min_confirmed_poles_to_start = c.min_confirmed_poles_to_start;
    cfg.replan_pole_shift_thresh_m = c.replan_pole_shift_thresh_m;
    cfg.path_ds_m = c.path_ds_m;
    cfg.min_odom_confidence = c.min_odom_confidence;
    cfg.odom_timeout_s = c.odom_timeout_s;
    cfg.max_tilt_stop_rad = c.max_tilt_stop_rad;
    cfg.verify_max_tilt_rad = c.verify_max_tilt_rad;
    cfg.verify_max_speed_m_s = c.verify_max_speed_m_s;
    cfg.verify_settle_ticks = c.verify_settle_ticks;
    cfg.tracker = from_c_tracker_config(c.tracker);
    cfg.curve_mode = static_cast<quad_nav_core::PoleSlalomCurveMode>(c.curve_mode);
    cfg.tight_pole_radius_m = c.tight_pole_radius_m;
    cfg.tight_corner_radius_m = c.tight_corner_radius_m;
    cfg.tight_xy_smooth_sigma_m = c.tight_xy_smooth_sigma_m;
    cfg.tight_yaw_smooth_sigma_m = c.tight_yaw_smooth_sigma_m;
    cfg.tight_heading_gain = c.tight_heading_gain;
    cfg.tight_heading_max_dev_deg = c.tight_heading_max_dev_deg;
    cfg.tight_yaw_lookahead_m = c.tight_yaw_lookahead_m;
    cfg.tight_cruise_speed_m_s = c.tight_cruise_speed_m_s;
    cfg.tight_max_vx_fwd_m_s = c.tight_max_vx_fwd_m_s;
    cfg.tight_max_vy_ff_m_s = c.tight_max_vy_ff_m_s;
    cfg.tight_max_vy_m_s = c.tight_max_vy_m_s;
    cfg.tight_max_wz_ff_rad_s = c.tight_max_wz_ff_rad_s;
    cfg.tight_max_wz_rad_s = c.tight_max_wz_rad_s;
    cfg.tight_max_lat_accel_m_s2 = c.tight_max_lat_accel_m_s2;
    cfg.tight_max_ax_m_s2 = c.tight_max_ax_m_s2;
    cfg.tight_decel_m_s2 = c.tight_decel_m_s2;
    cfg.tight_max_awz_plan_rad_s2 = c.tight_max_awz_plan_rad_s2;
    cfg.tight_max_awz_rad_s2 = c.tight_max_awz_rad_s2;
    cfg.tight_entry_preturn_dist_m = c.tight_entry_preturn_dist_m;
    cfg.tight_entry_align_tol_deg = c.tight_entry_align_tol_deg;
    cfg.tight_exit_clear_p5_dist_m = c.tight_exit_clear_p5_dist_m;
    cfg.tight_exit_realign_enabled = (c.tight_exit_realign_enabled != 0);
    cfg.tight_circle_a_ecc_m = c.tight_circle_a_ecc_m;
    cfg.tight_circle_b_ecc_m = c.tight_circle_b_ecc_m;
    cfg.tight_monotone_entry = (c.tight_monotone_entry != 0);
    cfg.tight_exit_speed_m_s = c.tight_exit_speed_m_s;
    return cfg;
}

void to_c_pole_fsm_output(
    const quad_nav_core::PoleSlalomFsmOutput& cpp_out,
    qnc_pole_slalom_fsm_output_t& out_fsm) noexcept {
    std::memset(&out_fsm, 0, sizeof(out_fsm));
    out_fsm.struct_size = static_cast<uint32_t>(sizeof(qnc_pole_slalom_fsm_output_t));
    out_fsm.state = static_cast<int32_t>(cpp_out.state);
    out_fsm.hold_reason = static_cast<int32_t>(cpp_out.hold_reason);
    out_fsm.vx_cmd = cpp_out.vx_cmd;
    out_fsm.vy_cmd = cpp_out.vy_cmd;
    out_fsm.wz_cmd = cpp_out.wz_cmd;
    out_fsm.confirmed_pole_count = cpp_out.confirmed_pole_count;
    out_fsm.corner_observed = cpp_out.corner_observed ? 1 : 0;
    out_fsm.circle_a_reached = cpp_out.circle_a_reached ? 1 : 0;
    out_fsm.circle_c_reached = cpp_out.circle_c_reached ? 1 : 0;
    out_fsm.circle_b_reached = cpp_out.circle_b_reached ? 1 : 0;
    out_fsm.skill_completed = cpp_out.skill_completed ? 1 : 0;
    out_fsm.plan_version = cpp_out.plan_version;
    out_fsm.circle_a_odom[0] = cpp_out.circle_a_odom[0];
    out_fsm.circle_a_odom[1] = cpp_out.circle_a_odom[1];
    out_fsm.circle_c_odom[0] = cpp_out.circle_c_odom[0];
    out_fsm.circle_c_odom[1] = cpp_out.circle_c_odom[1];
    out_fsm.circle_b_odom[0] = cpp_out.circle_b_odom[0];
    out_fsm.circle_b_odom[1] = cpp_out.circle_b_odom[1];
    for (int i = 0; i < 6; ++i) {
        out_fsm.estimated_poles_odom[i * 2 + 0] = cpp_out.estimated_poles_odom[static_cast<std::size_t>(i)][0];
        out_fsm.estimated_poles_odom[i * 2 + 1] = cpp_out.estimated_poles_odom[static_cast<std::size_t>(i)][1];
    }
    to_c_tracker_output(cpp_out.tracker_out, out_fsm.tracker_out);
    out_fsm.next_pole = cpp_out.next_pole;
    out_fsm.approaching_a = cpp_out.approaching_a ? 1 : 0;
    out_fsm.turn_sign_confirmed = cpp_out.turn_sign_confirmed ? 1 : 0;
    out_fsm.turn_sign_confirmed_time_s = cpp_out.turn_sign_confirmed_time_s;
    out_fsm.turn_sign_confirmed_next_pole = cpp_out.turn_sign_confirmed_next_pole;
    out_fsm.last_short_arm_obs_time_s = cpp_out.last_short_arm_obs_time_s;
    out_fsm.last_short_arm_obs_dist_to_b_m = cpp_out.last_short_arm_obs_dist_to_b_m;
    out_fsm.entry_a_heading_err_deg = cpp_out.entry_a_heading_err_deg;
}

quad_nav_core::RampStairsDetectorConfig from_c_rs_det_cfg(
    const qnc_ramp_stairs_detector_config_t& c) noexcept {
    quad_nav_core::RampStairsDetectorConfig cfg{};
    cfg.support.min_depth_m = c.min_depth_m;
    cfg.support.max_depth_m = c.max_depth_m;
    cfg.roi_x_min_m = c.roi_x_min_m;
    cfg.roi_x_max_m = c.roi_x_max_m;
    cfg.roi_y_abs_max_m = c.roi_y_abs_max_m;
    cfg.roi_h_abs_max_m = c.roi_h_abs_max_m;
    cfg.nominal_width_m = c.nominal_width_m;
    cfg.width_min_m = c.width_min_m;
    cfg.width_max_m = c.width_max_m;
    cfg.ramp_angle_min_deg = c.ramp_angle_min_deg;
    cfg.ramp_angle_max_deg = c.ramp_angle_max_deg;
    cfg.ramp_max_cross_slope_deg = c.ramp_max_cross_slope_deg;
    cfg.ramp_max_holdout_rms_m = c.ramp_max_holdout_rms_m;
    cfg.ramp_min_span_m = c.ramp_min_span_m;
    cfg.stair_rise_min_m = c.stair_rise_min_m;
    cfg.stair_rise_max_m = c.stair_rise_max_m;
    cfg.stair_tread_min_m = c.stair_tread_min_m;
    cfg.stair_tread_max_m = c.stair_tread_max_m;
    cfg.stair_min_levels = c.stair_min_levels;
    cfg.stair_max_holdout_rms_m = c.stair_max_holdout_rms_m;
    cfg.mutual_exclusion_error_ratio = c.mutual_exclusion_error_ratio;
    cfg.min_roi_points = c.min_roi_points;
    return cfg;
}

void to_c_rs_det(
    const quad_nav_core::RampStairsDetectionResult& d,
    qnc_ramp_stairs_detection_t& o) noexcept {
    std::memset(&o, 0, sizeof(o));
    o.struct_size = static_cast<uint32_t>(sizeof(qnc_ramp_stairs_detection_t));
    o.sim_time_s = d.sim_time_s;
    o.is_duplicate_frame = d.is_duplicate_frame ? 1 : 0;
    o.verdict = static_cast<int32_t>(d.verdict);
    o.detected_type = static_cast<int32_t>(d.detected_type);
    o.action_gate = static_cast<int32_t>(d.action_gate);
    o.is_descending = d.is_descending ? 1 : 0;
    std::memcpy(o.entrance_bg, d.entrance_bg.data(), sizeof(double) * 3);
    o.axis_yaw_bg = d.axis_yaw_bg;
    o.width_m = d.width_m;
    o.slope_deg = d.slope_deg;
    o.visible_length_m = d.visible_length_m;
    o.step_count = d.step_count;
    o.step_rise_m = d.step_rise_m;
    o.step_tread_m = d.step_tread_m;
    o.ramp_holdout_rms_m = d.ramp_holdout_rms_m;
    o.stairs_holdout_rms_m = d.stairs_holdout_rms_m;
    o.holdout_error_ratio = d.holdout_error_ratio;
    std::memcpy(o.R_bg_b, d.R_bg_b.data(), sizeof(double) * 9);
    o.has_ground_plane = d.has_ground_plane ? 1 : 0;
    o.ground_z_bg = d.ground_z_bg;
    o.confidence = d.confidence;
    o.left_edge_visible = d.left_edge_visible ? 1 : 0;
    o.right_edge_visible = d.right_edge_visible ? 1 : 0;
}

quad_nav_core::RampStairsDetectionResult from_c_rs_det(
    const qnc_ramp_stairs_detection_t& c) noexcept {
    quad_nav_core::RampStairsDetectionResult d{};
    d.sim_time_s = c.sim_time_s;
    d.is_duplicate_frame = (c.is_duplicate_frame != 0);
    d.verdict = static_cast<quad_nav_core::EvidenceStatus>(c.verdict);
    d.detected_type = static_cast<quad_nav_core::ObstacleType>(c.detected_type);
    d.action_gate = static_cast<quad_nav_core::ActionGateLabel>(c.action_gate);
    d.is_descending = (c.is_descending != 0);
    std::memcpy(d.entrance_bg.data(), c.entrance_bg, sizeof(double) * 3);
    d.axis_yaw_bg = c.axis_yaw_bg;
    d.width_m = c.width_m;
    d.slope_deg = c.slope_deg;
    d.visible_length_m = c.visible_length_m;
    d.step_count = c.step_count;
    d.step_rise_m = c.step_rise_m;
    d.step_tread_m = c.step_tread_m;
    d.ramp_holdout_rms_m = c.ramp_holdout_rms_m;
    d.stairs_holdout_rms_m = c.stairs_holdout_rms_m;
    d.holdout_error_ratio = c.holdout_error_ratio;
    std::memcpy(d.R_bg_b.data(), c.R_bg_b, sizeof(double) * 9);
    d.has_ground_plane = (c.has_ground_plane != 0);
    d.ground_z_bg = c.ground_z_bg;
    d.confidence = c.confidence;
    d.left_edge_visible = (c.left_edge_visible != 0);
    d.right_edge_visible = (c.right_edge_visible != 0);
    return d;
}

quad_nav_core::RampStairsFsmConfig from_c_rs_fsm_cfg(
    const qnc_ramp_stairs_fsm_config_t& c) noexcept {
    quad_nav_core::RampStairsFsmConfig cfg{};
    cfg.target_type = static_cast<quad_nav_core::ObstacleType>(c.target_type);
    cfg.expect_descending = (c.expect_descending != 0);
    cfg.search_speed_m_s = c.search_speed_m_s;
    cfg.search_step_m = c.search_step_m;
    cfg.search_max_dist_m = c.search_max_dist_m;
    cfg.min_lock_votes = c.min_lock_votes;
    cfg.lock_pos_tol_m = c.lock_pos_tol_m;
    cfg.lock_yaw_tol_deg = c.lock_yaw_tol_deg;
    cfg.approach_offset_m = c.approach_offset_m;
    cfg.align_lat_tol_m = c.align_lat_tol_m;
    cfg.align_yaw_tol_rad = c.align_yaw_tol_rad;
    cfg.align_speed_m_s = c.align_speed_m_s;
    cfg.cross_speed_ascend_m_s = c.cross_speed_ascend_m_s;
    cfg.cross_speed_descend_m_s = c.cross_speed_descend_m_s;
    cfg.nominal_length_m = c.nominal_length_m;
    cfg.exit_clear_extra_m = c.exit_clear_extra_m;
    cfg.rear_foot_clear_margin_m = c.rear_foot_clear_margin_m;
    cfg.path_ds_m = c.path_ds_m;
    cfg.min_odom_confidence = c.min_odom_confidence;
    cfg.max_low_conf_ticks = c.max_low_conf_ticks;
    cfg.odom_timeout_s = c.odom_timeout_s;
    cfg.max_tilt_stop_rad = c.max_tilt_stop_rad;
    cfg.verify_max_tilt_rad = c.verify_max_tilt_rad;
    cfg.verify_max_speed_m_s = c.verify_max_speed_m_s;
    cfg.verify_settle_ticks = c.verify_settle_ticks;
    cfg.tracker = from_c_tracker_config(c.tracker);
    return cfg;
}

quad_nav_core::RoughPitDetectorConfig from_c_pit_det_cfg(
    const qnc_rough_pit_detector_config_t& c) noexcept {
    quad_nav_core::RoughPitDetectorConfig cfg{};
    cfg.support.min_depth_m = c.min_depth_m;
    cfg.support.max_depth_m = c.max_depth_m;
    cfg.roi_x_min_m = c.roi_x_min_m;
    cfg.roi_x_max_m = c.roi_x_max_m;
    cfg.roi_y_abs_max_m = c.roi_y_abs_max_m;
    cfg.roi_h_min_m = c.roi_h_min_m;
    cfg.roi_h_max_m = c.roi_h_max_m;
    cfg.grid_res_m = c.grid_res_m;
    cfg.window_size_m = c.window_size_m;
    cfg.min_window_cells = c.min_window_cells;
    cfg.roughness_min_m = c.roughness_min_m;
    cfg.roughness_max_m = c.roughness_max_m;
    cfg.min_rough_area_m2 = c.min_rough_area_m2;
    cfg.min_rough_windows = c.min_rough_windows;
    cfg.wall_h_min_m = c.wall_h_min_m;
    cfg.wall_h_max_m = c.wall_h_max_m;
    cfg.inner_width_min_m = c.inner_width_min_m;
    cfg.inner_width_max_m = c.inner_width_max_m;
    cfg.nominal_inner_width_m = c.nominal_inner_width_m;
    return cfg;
}

void to_c_pit_det(
    const quad_nav_core::RoughPitDetectionResult& d,
    qnc_rough_pit_detection_t& o) noexcept {
    std::memset(&o, 0, sizeof(o));
    o.struct_size = static_cast<uint32_t>(sizeof(qnc_rough_pit_detection_t));
    o.sim_time_s = d.sim_time_s;
    o.is_duplicate_frame = d.is_duplicate_frame ? 1 : 0;
    o.verdict = static_cast<int32_t>(d.verdict);
    o.action_gate = static_cast<int32_t>(d.action_gate);
    std::memcpy(o.entrance_bg, d.entrance_bg.data(), sizeof(double) * 3);
    o.rough_center_bg[0] = d.rough_center_bg[0];
    o.rough_center_bg[1] = d.rough_center_bg[1];
    o.axis_yaw_bg = d.axis_yaw_bg;
    o.inner_width_m = d.inner_width_m;
    o.roughness_p90_p10_median_m = d.roughness_p90_p10_median_m;
    o.roughness_p90_p10_p90_m = d.roughness_p90_p10_p90_m;
    o.rough_area_m2 = d.rough_area_m2;
    o.rough_window_count = d.rough_window_count;
    o.walls_detected = d.walls_detected ? 1 : 0;
    o.separator_detected = d.separator_detected ? 1 : 0;
    o.wall_point_count = d.wall_point_count;
    std::memcpy(o.R_bg_b, d.R_bg_b.data(), sizeof(double) * 9);
    o.has_ground_plane = d.has_ground_plane ? 1 : 0;
    o.ground_z_bg = d.ground_z_bg;
    o.confidence = d.confidence;
}

quad_nav_core::RoughPitDetectionResult from_c_pit_det(
    const qnc_rough_pit_detection_t& c) noexcept {
    quad_nav_core::RoughPitDetectionResult d{};
    d.sim_time_s = c.sim_time_s;
    d.is_duplicate_frame = (c.is_duplicate_frame != 0);
    d.verdict = static_cast<quad_nav_core::EvidenceStatus>(c.verdict);
    d.action_gate = static_cast<quad_nav_core::ActionGateLabel>(c.action_gate);
    std::memcpy(d.entrance_bg.data(), c.entrance_bg, sizeof(double) * 3);
    d.rough_center_bg = {c.rough_center_bg[0], c.rough_center_bg[1]};
    d.axis_yaw_bg = c.axis_yaw_bg;
    d.inner_width_m = c.inner_width_m;
    d.roughness_p90_p10_median_m = c.roughness_p90_p10_median_m;
    d.roughness_p90_p10_p90_m = c.roughness_p90_p10_p90_m;
    d.rough_area_m2 = c.rough_area_m2;
    d.rough_window_count = c.rough_window_count;
    d.walls_detected = (c.walls_detected != 0);
    d.separator_detected = (c.separator_detected != 0);
    d.wall_point_count = c.wall_point_count;
    std::memcpy(d.R_bg_b.data(), c.R_bg_b, sizeof(double) * 9);
    d.has_ground_plane = (c.has_ground_plane != 0);
    d.ground_z_bg = c.ground_z_bg;
    d.confidence = c.confidence;
    return d;
}

quad_nav_core::RoughPitFsmConfig from_c_pit_fsm_cfg(
    const qnc_rough_pit_fsm_config_t& c) noexcept {
    quad_nav_core::RoughPitFsmConfig cfg{};
    cfg.search_speed_m_s = c.search_speed_m_s;
    cfg.search_step_m = c.search_step_m;
    cfg.search_max_dist_m = c.search_max_dist_m;
    cfg.min_lock_votes = c.min_lock_votes;
    cfg.lock_pos_tol_m = c.lock_pos_tol_m;
    cfg.lock_yaw_tol_deg = c.lock_yaw_tol_deg;
    cfg.align_speed_m_s = c.align_speed_m_s;
    cfg.cross_speed_m_s = c.cross_speed_m_s;
    cfg.arm1_length_m = c.arm1_length_m;
    cfg.arm2_length_m = c.arm2_length_m;
    cfg.l_turn_deg = c.l_turn_deg;
    cfg.exit_clear_extra_m = c.exit_clear_extra_m;
    cfg.rear_foot_clear_margin_m = c.rear_foot_clear_margin_m;
    cfg.path_ds_m = c.path_ds_m;
    cfg.min_odom_confidence = c.min_odom_confidence;
    cfg.max_low_conf_ticks = c.max_low_conf_ticks;
    cfg.odom_timeout_s = c.odom_timeout_s;
    cfg.max_tilt_stop_rad = c.max_tilt_stop_rad;
    cfg.verify_max_tilt_rad = c.verify_max_tilt_rad;
    cfg.verify_max_speed_m_s = c.verify_max_speed_m_s;
    cfg.verify_settle_ticks = c.verify_settle_ticks;
    cfg.tracker = from_c_tracker_config(c.tracker);
    return cfg;
}

quad_nav_core::ExtObstacleDetectorConfig from_c_ext_det_cfg(
    const qnc_ext_obstacle_detector_config_t& c) noexcept {
    quad_nav_core::ExtObstacleDetectorConfig cfg{};
    cfg.support.min_depth_m = c.min_depth_m;
    cfg.support.max_depth_m = c.max_depth_m;
    cfg.robot_standing_height_m = c.robot_standing_height_m;
    cfg.robot_crouch_height_m = c.robot_crouch_height_m;
    cfg.crouch_capability_enabled = (c.crouch_capability_enabled != 0);
    cfg.jump_capability_enabled = (c.jump_capability_enabled != 0);
    cfg.foothold_capability_enabled = (c.foothold_capability_enabled != 0);
    cfg.high_wall_width_min_m = c.high_wall_width_min_m;
    cfg.high_wall_width_max_m = c.high_wall_width_max_m;
    cfg.high_wall_height_min_m = c.high_wall_height_min_m;
    cfg.high_wall_height_max_m = c.high_wall_height_max_m;
    cfg.high_wall_min_vertical_coverage = c.high_wall_min_vertical_coverage;
    cfg.limit_frame_clear_width_min_m = c.limit_frame_clear_width_min_m;
    cfg.limit_frame_clear_width_max_m = c.limit_frame_clear_width_max_m;
    cfg.limit_frame_clear_height_min_m = c.limit_frame_clear_height_min_m;
    cfg.limit_frame_clear_height_max_m = c.limit_frame_clear_height_max_m;
    cfg.limit_frame_min_bg_pierce_rays = c.limit_frame_min_bg_pierce_rays;
    cfg.gap_min_width_m = c.gap_min_width_m;
    cfg.gap_max_width_m = c.gap_max_width_m;
    cfg.gap_max_bank_height_diff_m = c.gap_max_bank_height_diff_m;
    cfg.gap_max_edge_parallel_err_deg = c.gap_max_edge_parallel_err_deg;
    cfg.gap_min_pierce_rays = c.gap_min_pierce_rays;
    cfg.stone_size_min_m = c.stone_size_min_m;
    cfg.stone_size_max_m = c.stone_size_max_m;
    cfg.stone_safe_inner_half_m = c.stone_safe_inner_half_m;
    cfg.stone_min_count = c.stone_min_count;
    cfg.tire_outer_r_min_m = c.tire_outer_r_min_m;
    cfg.tire_outer_r_max_m = c.tire_outer_r_max_m;
    cfg.tire_pitch_min_m = c.tire_pitch_min_m;
    cfg.tire_pitch_max_m = c.tire_pitch_max_m;
    cfg.tire_height_min_m = c.tire_height_min_m;
    cfg.tire_height_max_m = c.tire_height_max_m;
    cfg.tire_min_count = c.tire_min_count;
    return cfg;
}

void to_c_ext_det(
    const quad_nav_core::ExtObstacleDetectionResult& d,
    qnc_ext_obstacle_detection_t& o) noexcept {
    std::memset(&o, 0, sizeof(o));
    o.struct_size = static_cast<uint32_t>(sizeof(qnc_ext_obstacle_detection_t));
    o.sim_time_s = d.sim_time_s;
    o.is_duplicate_frame = d.is_duplicate_frame ? 1 : 0;
    o.target_type = static_cast<int32_t>(d.target_type);
    o.verdict = static_cast<int32_t>(d.verdict);
    o.action_gate = static_cast<int32_t>(d.action_gate);
    o.passable_with_current_capability = d.passable_with_current_capability ? 1 : 0;
    std::memcpy(o.trigger_bg, d.trigger_bg.data(), sizeof(double) * 3);
    o.axis_yaw_bg = d.axis_yaw_bg;
    o.width_m = d.width_m;
    o.height_m = d.height_m;
    o.gap_or_pitch_m = d.gap_or_pitch_m;
    o.coverage_or_fill = d.coverage_or_fill;
    o.positive_ray_count = d.positive_ray_count;
    o.num_sub_targets = d.num_sub_targets;
    for (int32_t i = 0; i < d.num_sub_targets && i < 12; ++i) {
        const auto& t = d.sub_targets[static_cast<std::size_t>(i)];
        o.sub_target_centers_bg[i * 3 + 0] = t.center_bg[0];
        o.sub_target_centers_bg[i * 3 + 1] = t.center_bg[1];
        o.sub_target_centers_bg[i * 3 + 2] = t.center_bg[2];
        o.sub_target_sizes[i * 2 + 0] = t.size_x_m;
        o.sub_target_sizes[i * 2 + 1] = t.size_y_m;
        o.sub_target_safe_r[i] = t.safe_radius_m;
    }
    std::memcpy(o.R_bg_b, d.R_bg_b.data(), sizeof(double) * 9);
    o.has_ground_plane = d.has_ground_plane ? 1 : 0;
    o.ground_z_bg = d.ground_z_bg;
    o.confidence = d.confidence;
}

bool build_validated_depth_view(
    double sim_time_s,
    int64_t step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    quad_nav_core::DepthFrameView& view_out,
    int32_t& err_status_out) noexcept {
    if (depth_m == nullptr || K_row_major == nullptr || T_body_optical_row_major == nullptr) {
        err_status_out = static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
        return false;
    }
    view_out = quad_nav_core::DepthFrameView{};
    view_out.sim_time_s = sim_time_s;
    view_out.step_index = step_index;
    view_out.depth_m = depth_m;
    view_out.valid_mask = valid_mask;
    const auto intr_st = quad_nav_core::validate_intrinsics_matrix_3x3(
        K_row_major, width, height, view_out.intrinsics);
    if (intr_st != quad_nav_core::Status::kOk) {
        err_status_out = static_cast<int32_t>(intr_st);
        return false;
    }
    std::memcpy(view_out.T_body_optical.data(), T_body_optical_row_major, sizeof(double) * 16);
    err_status_out = static_cast<int32_t>(quad_nav_core::Status::kOk);
    return true;
}

}  // namespace

void qnc_default_pole_slalom_detector_config(qnc_pole_slalom_detector_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    quad_nav_core::PoleSlalomDetectorConfig d{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_pole_slalom_detector_config_t));
    out_cfg->min_depth_m = d.support.min_depth_m;
    out_cfg->max_depth_m = d.support.max_depth_m;
    out_cfg->roi_x_min_m = d.roi_x_min_m;
    out_cfg->roi_x_max_m = d.roi_x_max_m;
    out_cfg->roi_y_abs_max_m = d.roi_y_abs_max_m;
    out_cfg->nominal_radius_m = d.nominal_radius_m;
    out_cfg->radius_min_m = d.radius_min_m;
    out_cfg->radius_max_m = d.radius_max_m;
    out_cfg->height_min_m = d.height_min_m;
    out_cfg->height_max_m = d.height_max_m;
    out_cfg->slice_h_min_m = d.slice_h_min_m;
    out_cfg->max_cluster_span_m = d.max_cluster_span_m;
    out_cfg->max_circle_rms_m = d.max_circle_rms_m;
    out_cfg->min_arc_span_deg = d.min_arc_span_deg;
    out_cfg->min_pole_points = d.min_pole_points;
    out_cfg->far_pole_dist_m = d.far_pole_dist_m;
    out_cfg->min_pole_points_far = d.min_pole_points_far;
    out_cfg->min_arc_span_far_deg = d.min_arc_span_far_deg;
    out_cfg->far_chord_min_m = d.far_chord_min_m;
    out_cfg->far_chord_max_m = d.far_chord_max_m;
    out_cfg->isolation_inner_r_m = d.isolation_inner_r_m;
    out_cfg->isolation_outer_r_m = d.isolation_outer_r_m;
    out_cfg->max_isolation_elev_points = d.max_isolation_elev_points;
    out_cfg->nominal_pitch_m = d.nominal_pitch_m;
    out_cfg->pitch_min_m = d.pitch_min_m;
    out_cfg->pitch_max_m = d.pitch_max_m;
    out_cfg->corner_angle_tol_deg = d.corner_angle_tol_deg;
    out_cfg->collinear_angle_tol_deg = d.collinear_angle_tol_deg;
    out_cfg->min_poles_for_pass = d.min_poles_for_pass;
    out_cfg->required_circle_offset_m = d.required_circle_offset_m;
    out_cfg->required_circle_radius_m = d.required_circle_radius_m;
    out_cfg->long_arm_pole_count = d.long_arm_pole_count;
    out_cfg->short_arm_pole_count = d.short_arm_pole_count;
}

qnc_pole_slalom_detector_t* qnc_pole_slalom_detector_create(const qnc_pole_slalom_detector_config_t* cfg) {
    quad_nav_core::PoleSlalomDetectorConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_detector_config_t))) {
            return nullptr;
        }
        cpp_cfg = from_c_pole_det_cfg(*cfg);
        if (quad_nav_core::validate_pole_slalom_detector_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto* obj = new qnc_pole_slalom_detector_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_pole_slalom_detector_destroy(qnc_pole_slalom_detector_t* det) { delete det; }
void qnc_pole_slalom_detector_reset(qnc_pole_slalom_detector_t* det) { if (det) det->impl.reset(); }

int32_t qnc_pole_slalom_detector_detect(
    qnc_pole_slalom_detector_t* det,
    double sim_time_s,
    int64_t step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    double foot_support_z_bg_override,
    qnc_pole_slalom_detection_t* out_det) {
    if (det == nullptr || imu_quat_wxyz == nullptr || out_det == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_det->struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::DepthFrameView view{};
    int32_t err_st = 0;
    if (!build_validated_depth_view(
            sim_time_s, step_index, depth_m, valid_mask, width, height,
            K_row_major, T_body_optical_row_major, view, err_st)) {
        return err_st;
    }
    const std::array<double, 4> q_in{imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3]};
    quad_nav_core::PoleSlalomDetectionResult cpp_out{};
    const auto st = det->impl.detect(view, q_in, cpp_out, foot_support_z_bg_override);
    to_c_pole_det(cpp_out, *out_det);
    return static_cast<int32_t>(st);
}

void qnc_default_pole_slalom_fsm_config(qnc_pole_slalom_fsm_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    if (out_cfg->struct_size != 0U &&
        out_cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_fsm_config_t))) return;
    quad_nav_core::PoleSlalomFsmConfig d{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_pole_slalom_fsm_config_t));
    out_cfg->search_speed_m_s = d.search_speed_m_s;
    out_cfg->search_step_m = d.search_step_m;
    out_cfg->search_max_dist_m = d.search_max_dist_m;
    out_cfg->slalom_cruise_speed_m_s = d.slalom_cruise_speed_m_s;
    out_cfg->slalom_lateral_offset_m = d.slalom_lateral_offset_m;
    out_cfg->pole_pitch_m = d.pole_pitch_m;
    out_cfg->required_circle_offset_m = d.required_circle_offset_m;
    out_cfg->required_circle_hit_tol_m = d.required_circle_hit_tol_m;
    out_cfg->long_arm_pole_count = d.long_arm_pole_count;
    out_cfg->short_arm_pole_count = d.short_arm_pole_count;
    out_cfg->default_l_turn_sign = d.default_l_turn_sign;
    out_cfg->first_weave_sign = d.first_weave_sign;
    out_cfg->entry_from_short_arm = d.entry_from_short_arm ? 1 : 0;
    out_cfg->heading_tangent_gain = d.heading_tangent_gain;
    out_cfg->heading_max_dev_deg = d.heading_max_dev_deg;
    out_cfg->corner_pre_yaw_dist_m = d.corner_pre_yaw_dist_m;
    out_cfg->corner_pre_yaw_deg = d.corner_pre_yaw_deg;
    out_cfg->pole_assoc_dist_m = d.pole_assoc_dist_m;
    out_cfg->pole_ema_alpha = d.pole_ema_alpha;
    out_cfg->min_pole_votes = d.min_pole_votes;
    out_cfg->min_confirmed_poles_to_start = d.min_confirmed_poles_to_start;
    out_cfg->replan_pole_shift_thresh_m = d.replan_pole_shift_thresh_m;
    out_cfg->path_ds_m = d.path_ds_m;
    out_cfg->min_odom_confidence = d.min_odom_confidence;
    out_cfg->odom_timeout_s = d.odom_timeout_s;
    out_cfg->max_tilt_stop_rad = d.max_tilt_stop_rad;
    out_cfg->verify_max_tilt_rad = d.verify_max_tilt_rad;
    out_cfg->verify_max_speed_m_s = d.verify_max_speed_m_s;
    out_cfg->verify_settle_ticks = d.verify_settle_ticks;
    qnc_default_path_tracker_config(&out_cfg->tracker);
    out_cfg->tracker.max_vy_ff_m_s = d.tracker.max_vy_ff_m_s;
    out_cfg->curve_mode = static_cast<int32_t>(d.curve_mode);
    out_cfg->tight_pole_radius_m = d.tight_pole_radius_m;
    out_cfg->tight_corner_radius_m = d.tight_corner_radius_m;
    out_cfg->tight_xy_smooth_sigma_m = d.tight_xy_smooth_sigma_m;
    out_cfg->tight_yaw_smooth_sigma_m = d.tight_yaw_smooth_sigma_m;
    out_cfg->tight_heading_gain = d.tight_heading_gain;
    out_cfg->tight_heading_max_dev_deg = d.tight_heading_max_dev_deg;
    out_cfg->tight_yaw_lookahead_m = d.tight_yaw_lookahead_m;
    out_cfg->tight_cruise_speed_m_s = d.tight_cruise_speed_m_s;
    out_cfg->tight_max_vx_fwd_m_s = d.tight_max_vx_fwd_m_s;
    out_cfg->tight_max_vy_ff_m_s = d.tight_max_vy_ff_m_s;
    out_cfg->tight_max_vy_m_s = d.tight_max_vy_m_s;
    out_cfg->tight_max_wz_ff_rad_s = d.tight_max_wz_ff_rad_s;
    out_cfg->tight_max_wz_rad_s = d.tight_max_wz_rad_s;
    out_cfg->tight_max_lat_accel_m_s2 = d.tight_max_lat_accel_m_s2;
    out_cfg->tight_max_ax_m_s2 = d.tight_max_ax_m_s2;
    out_cfg->tight_decel_m_s2 = d.tight_decel_m_s2;
    out_cfg->tight_max_awz_plan_rad_s2 = d.tight_max_awz_plan_rad_s2;
    out_cfg->tight_max_awz_rad_s2 = d.tight_max_awz_rad_s2;
    out_cfg->tight_entry_preturn_dist_m = d.tight_entry_preturn_dist_m;
    out_cfg->tight_entry_align_tol_deg = d.tight_entry_align_tol_deg;
    out_cfg->tight_exit_clear_p5_dist_m = d.tight_exit_clear_p5_dist_m;
    out_cfg->tight_exit_realign_enabled = d.tight_exit_realign_enabled ? 1 : 0;
    out_cfg->tight_circle_a_ecc_m = d.tight_circle_a_ecc_m;
    out_cfg->tight_circle_b_ecc_m = d.tight_circle_b_ecc_m;
    out_cfg->tight_monotone_entry = d.tight_monotone_entry ? 1 : 0;
    out_cfg->tight_exit_speed_m_s = d.tight_exit_speed_m_s;
}

qnc_pole_slalom_fsm_t* qnc_pole_slalom_fsm_create(const qnc_pole_slalom_fsm_config_t* cfg) {
    quad_nav_core::PoleSlalomFsmConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_fsm_config_t)) ||
            cfg->tracker.struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
            return nullptr;
        }
        cpp_cfg = from_c_pole_fsm_cfg(*cfg);
        if (quad_nav_core::validate_pole_slalom_fsm_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto* obj = new qnc_pole_slalom_fsm_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_pole_slalom_fsm_destroy(qnc_pole_slalom_fsm_t* fsm) { delete fsm; }
void qnc_pole_slalom_fsm_reset(qnc_pole_slalom_fsm_t* fsm) { if (fsm) fsm->impl.reset(); }

int32_t qnc_pole_slalom_fsm_step(
    qnc_pole_slalom_fsm_t* fsm,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    const qnc_pole_slalom_detection_t* det_opt,
    qnc_pole_slalom_fsm_output_t* out_fsm) {
    if (fsm == nullptr || odom_state == nullptr || q_joints == nullptr || out_fsm == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (odom_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t)) ||
        out_fsm->struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_fsm_output_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (det_opt != nullptr &&
        det_opt->struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::array<double, 12> q_arr{};
    std::memcpy(q_arr.data(), q_joints, sizeof(double) * 12);
    quad_nav_core::PoleSlalomDetectionResult det_cpp{};
    const quad_nav_core::PoleSlalomDetectionResult* det_ptr = nullptr;
    if (det_opt != nullptr) {
        det_cpp = from_c_pole_det(*det_opt);
        det_ptr = &det_cpp;
    }
    quad_nav_core::PoleSlalomFsmOutput cpp_out{};
    const auto st = fsm->impl.step(
        sim_time_s, from_c_leg_odom_state(*odom_state), odom_age_s, q_arr, det_ptr, cpp_out);
    to_c_pole_fsm_output(cpp_out, *out_fsm);
    return static_cast<int32_t>(st);
}

void qnc_default_ramp_stairs_detector_config(qnc_ramp_stairs_detector_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    quad_nav_core::RampStairsDetectorConfig d{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_ramp_stairs_detector_config_t));
    out_cfg->min_depth_m = d.support.min_depth_m;
    out_cfg->max_depth_m = d.support.max_depth_m;
    out_cfg->roi_x_min_m = d.roi_x_min_m;
    out_cfg->roi_x_max_m = d.roi_x_max_m;
    out_cfg->roi_y_abs_max_m = d.roi_y_abs_max_m;
    out_cfg->roi_h_abs_max_m = d.roi_h_abs_max_m;
    out_cfg->nominal_width_m = d.nominal_width_m;
    out_cfg->width_min_m = d.width_min_m;
    out_cfg->width_max_m = d.width_max_m;
    out_cfg->ramp_angle_min_deg = d.ramp_angle_min_deg;
    out_cfg->ramp_angle_max_deg = d.ramp_angle_max_deg;
    out_cfg->ramp_max_cross_slope_deg = d.ramp_max_cross_slope_deg;
    out_cfg->ramp_max_holdout_rms_m = d.ramp_max_holdout_rms_m;
    out_cfg->ramp_min_span_m = d.ramp_min_span_m;
    out_cfg->stair_rise_min_m = d.stair_rise_min_m;
    out_cfg->stair_rise_max_m = d.stair_rise_max_m;
    out_cfg->stair_tread_min_m = d.stair_tread_min_m;
    out_cfg->stair_tread_max_m = d.stair_tread_max_m;
    out_cfg->stair_min_levels = d.stair_min_levels;
    out_cfg->stair_max_holdout_rms_m = d.stair_max_holdout_rms_m;
    out_cfg->mutual_exclusion_error_ratio = d.mutual_exclusion_error_ratio;
    out_cfg->min_roi_points = d.min_roi_points;
}

qnc_ramp_stairs_detector_t* qnc_ramp_stairs_detector_create(const qnc_ramp_stairs_detector_config_t* cfg) {
    quad_nav_core::RampStairsDetectorConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_detector_config_t))) {
            return nullptr;
        }
        cpp_cfg = from_c_rs_det_cfg(*cfg);
        if (quad_nav_core::validate_ramp_stairs_detector_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto* obj = new qnc_ramp_stairs_detector_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_ramp_stairs_detector_destroy(qnc_ramp_stairs_detector_t* det) { delete det; }
void qnc_ramp_stairs_detector_reset(qnc_ramp_stairs_detector_t* det) { if (det) det->impl.reset(); }

int32_t qnc_ramp_stairs_detector_detect(
    qnc_ramp_stairs_detector_t* det,
    double sim_time_s,
    int64_t step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    double foot_support_z_bg_override,
    qnc_ramp_stairs_detection_t* out_det) {
    if (det == nullptr || imu_quat_wxyz == nullptr || out_det == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_det->struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::DepthFrameView view{};
    int32_t err_st = 0;
    if (!build_validated_depth_view(
            sim_time_s, step_index, depth_m, valid_mask, width, height,
            K_row_major, T_body_optical_row_major, view, err_st)) {
        return err_st;
    }
    const std::array<double, 4> q_in{imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3]};
    quad_nav_core::RampStairsDetectionResult cpp_out{};
    const auto st = det->impl.detect(view, q_in, cpp_out, foot_support_z_bg_override);
    to_c_rs_det(cpp_out, *out_det);
    return static_cast<int32_t>(st);
}

void qnc_default_ramp_stairs_fsm_config(qnc_ramp_stairs_fsm_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    if (out_cfg->struct_size != 0U &&
        out_cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_fsm_config_t))) return;
    quad_nav_core::RampStairsFsmConfig d{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_ramp_stairs_fsm_config_t));
    out_cfg->target_type = static_cast<int32_t>(d.target_type);
    out_cfg->expect_descending = d.expect_descending ? 1 : 0;
    out_cfg->search_speed_m_s = d.search_speed_m_s;
    out_cfg->search_step_m = d.search_step_m;
    out_cfg->search_max_dist_m = d.search_max_dist_m;
    out_cfg->min_lock_votes = d.min_lock_votes;
    out_cfg->lock_pos_tol_m = d.lock_pos_tol_m;
    out_cfg->lock_yaw_tol_deg = d.lock_yaw_tol_deg;
    out_cfg->approach_offset_m = d.approach_offset_m;
    out_cfg->align_lat_tol_m = d.align_lat_tol_m;
    out_cfg->align_yaw_tol_rad = d.align_yaw_tol_rad;
    out_cfg->align_speed_m_s = d.align_speed_m_s;
    out_cfg->cross_speed_ascend_m_s = d.cross_speed_ascend_m_s;
    out_cfg->cross_speed_descend_m_s = d.cross_speed_descend_m_s;
    out_cfg->nominal_length_m = d.nominal_length_m;
    out_cfg->exit_clear_extra_m = d.exit_clear_extra_m;
    out_cfg->rear_foot_clear_margin_m = d.rear_foot_clear_margin_m;
    out_cfg->path_ds_m = d.path_ds_m;
    out_cfg->min_odom_confidence = d.min_odom_confidence;
    out_cfg->max_low_conf_ticks = d.max_low_conf_ticks;
    out_cfg->odom_timeout_s = d.odom_timeout_s;
    out_cfg->max_tilt_stop_rad = d.max_tilt_stop_rad;
    out_cfg->verify_max_tilt_rad = d.verify_max_tilt_rad;
    out_cfg->verify_max_speed_m_s = d.verify_max_speed_m_s;
    out_cfg->verify_settle_ticks = d.verify_settle_ticks;
    qnc_default_path_tracker_config(&out_cfg->tracker);
}

qnc_ramp_stairs_fsm_t* qnc_ramp_stairs_fsm_create(const qnc_ramp_stairs_fsm_config_t* cfg) {
    quad_nav_core::RampStairsFsmConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_fsm_config_t)) ||
            cfg->tracker.struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
            return nullptr;
        }
        cpp_cfg = from_c_rs_fsm_cfg(*cfg);
        if (quad_nav_core::validate_ramp_stairs_fsm_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto* obj = new qnc_ramp_stairs_fsm_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_ramp_stairs_fsm_destroy(qnc_ramp_stairs_fsm_t* fsm) { delete fsm; }
void qnc_ramp_stairs_fsm_reset(qnc_ramp_stairs_fsm_t* fsm) { if (fsm) fsm->impl.reset(); }

int32_t qnc_ramp_stairs_fsm_step(
    qnc_ramp_stairs_fsm_t* fsm,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    const qnc_ramp_stairs_detection_t* det_opt,
    qnc_ramp_stairs_fsm_output_t* out_fsm) {
    if (fsm == nullptr || odom_state == nullptr || q_joints == nullptr || out_fsm == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (odom_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t)) ||
        out_fsm->struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_fsm_output_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (det_opt != nullptr &&
        det_opt->struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::array<double, 12> q_arr{};
    std::memcpy(q_arr.data(), q_joints, sizeof(double) * 12);
    quad_nav_core::RampStairsDetectionResult det_cpp{};
    const quad_nav_core::RampStairsDetectionResult* det_ptr = nullptr;
    if (det_opt != nullptr) {
        det_cpp = from_c_rs_det(*det_opt);
        det_ptr = &det_cpp;
    }
    quad_nav_core::RampStairsFsmOutput cpp_out{};
    const auto st = fsm->impl.step(
        sim_time_s, from_c_leg_odom_state(*odom_state), odom_age_s, q_arr, det_ptr, cpp_out);
    std::memset(out_fsm, 0, sizeof(*out_fsm));
    out_fsm->struct_size = static_cast<uint32_t>(sizeof(qnc_ramp_stairs_fsm_output_t));
    out_fsm->state = static_cast<int32_t>(cpp_out.state);
    out_fsm->hold_reason = static_cast<int32_t>(cpp_out.hold_reason);
    out_fsm->locked_type = static_cast<int32_t>(cpp_out.locked_type);
    out_fsm->vx_cmd = cpp_out.vx_cmd;
    out_fsm->vy_cmd = cpp_out.vy_cmd;
    out_fsm->wz_cmd = cpp_out.wz_cmd;
    out_fsm->lock_votes = cpp_out.lock_votes;
    out_fsm->all_feet_cleared_exit = cpp_out.all_feet_cleared_exit ? 1 : 0;
    out_fsm->skill_completed = cpp_out.skill_completed ? 1 : 0;
    out_fsm->slope_deg = cpp_out.slope_deg;
    out_fsm->robot_x_in_h_m = cpp_out.robot_x_in_h_m;
    out_fsm->robot_y_in_h_m = cpp_out.robot_y_in_h_m;
    out_fsm->rear_foot_min_s_past_exit_m = cpp_out.rear_foot_min_s_past_exit_m;
    std::memcpy(out_fsm->entrance_odom, cpp_out.entrance_odom.data(), sizeof(double) * 3);
    std::memcpy(out_fsm->exit_odom, cpp_out.exit_odom.data(), sizeof(double) * 3);
    out_fsm->axis_yaw_odom = cpp_out.axis_yaw_odom;
    to_c_tracker_output(cpp_out.tracker_out, out_fsm->tracker_out);
    return static_cast<int32_t>(st);
}

void qnc_default_rough_pit_detector_config(qnc_rough_pit_detector_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    quad_nav_core::RoughPitDetectorConfig d{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_rough_pit_detector_config_t));
    out_cfg->min_depth_m = d.support.min_depth_m;
    out_cfg->max_depth_m = d.support.max_depth_m;
    out_cfg->roi_x_min_m = d.roi_x_min_m;
    out_cfg->roi_x_max_m = d.roi_x_max_m;
    out_cfg->roi_y_abs_max_m = d.roi_y_abs_max_m;
    out_cfg->roi_h_min_m = d.roi_h_min_m;
    out_cfg->roi_h_max_m = d.roi_h_max_m;
    out_cfg->grid_res_m = d.grid_res_m;
    out_cfg->window_size_m = d.window_size_m;
    out_cfg->min_window_cells = d.min_window_cells;
    out_cfg->roughness_min_m = d.roughness_min_m;
    out_cfg->roughness_max_m = d.roughness_max_m;
    out_cfg->min_rough_area_m2 = d.min_rough_area_m2;
    out_cfg->min_rough_windows = d.min_rough_windows;
    out_cfg->wall_h_min_m = d.wall_h_min_m;
    out_cfg->wall_h_max_m = d.wall_h_max_m;
    out_cfg->inner_width_min_m = d.inner_width_min_m;
    out_cfg->inner_width_max_m = d.inner_width_max_m;
    out_cfg->nominal_inner_width_m = d.nominal_inner_width_m;
}

qnc_rough_pit_detector_t* qnc_rough_pit_detector_create(const qnc_rough_pit_detector_config_t* cfg) {
    quad_nav_core::RoughPitDetectorConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_detector_config_t))) {
            return nullptr;
        }
        cpp_cfg = from_c_pit_det_cfg(*cfg);
        if (quad_nav_core::validate_rough_pit_detector_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto* obj = new qnc_rough_pit_detector_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_rough_pit_detector_destroy(qnc_rough_pit_detector_t* det) { delete det; }
void qnc_rough_pit_detector_reset(qnc_rough_pit_detector_t* det) {
    if (det) {
        det->impl.reset();
        det->last = {};
    }
}

int32_t qnc_rough_pit_detector_geometry(
    const qnc_rough_pit_detector_t* det, qnc_rough_pit_geometry_t* geometry) {
    if (!det || !geometry || geometry->struct_size != sizeof(*geometry)) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    const auto& d = det->last;
    geometry->entrance_front_edge_valid = d.entrance_front_edge_valid;
    geometry->corridor_valid = d.corridor_valid;
    geometry->corridor_dual_sided = d.corridor_dual_sided;
    geometry->corridor_yaw_bg = d.corridor_yaw_bg;
    geometry->corridor_width_m = d.corridor_width_m;
    geometry->far_dropoff_valid = d.far_dropoff_valid;
    for (int i = 0; i < 2; ++i) {
        geometry->corridor_point_bg[i] = d.corridor_point_bg[i];
        geometry->far_dropoff_bg[i] = d.far_dropoff_bg[i];
    }
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

int32_t qnc_rough_pit_detector_detect(
    qnc_rough_pit_detector_t* det,
    double sim_time_s,
    int64_t step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    double foot_support_z_bg_override,
    qnc_rough_pit_detection_t* out_det) {
    if (det == nullptr || imu_quat_wxyz == nullptr || out_det == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_det->struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::DepthFrameView view{};
    int32_t err_st = 0;
    if (!build_validated_depth_view(
            sim_time_s, step_index, depth_m, valid_mask, width, height,
            K_row_major, T_body_optical_row_major, view, err_st)) {
        return err_st;
    }
    const std::array<double, 4> q_in{imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3]};
    quad_nav_core::RoughPitDetectionResult cpp_out{};
    const auto st = det->impl.detect(view, q_in, cpp_out, foot_support_z_bg_override);
    if (st == quad_nav_core::Status::kOk) det->last = cpp_out;
    to_c_pit_det(cpp_out, *out_det);
    return static_cast<int32_t>(st);
}

void qnc_default_rough_pit_fsm_config(qnc_rough_pit_fsm_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    if (out_cfg->struct_size != 0U &&
        out_cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_fsm_config_t))) return;
    quad_nav_core::RoughPitFsmConfig d{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_rough_pit_fsm_config_t));
    out_cfg->search_speed_m_s = d.search_speed_m_s;
    out_cfg->search_step_m = d.search_step_m;
    out_cfg->search_max_dist_m = d.search_max_dist_m;
    out_cfg->min_lock_votes = d.min_lock_votes;
    out_cfg->lock_pos_tol_m = d.lock_pos_tol_m;
    out_cfg->lock_yaw_tol_deg = d.lock_yaw_tol_deg;
    out_cfg->align_speed_m_s = d.align_speed_m_s;
    out_cfg->cross_speed_m_s = d.cross_speed_m_s;
    out_cfg->arm1_length_m = d.arm1_length_m;
    out_cfg->arm2_length_m = d.arm2_length_m;
    out_cfg->l_turn_deg = d.l_turn_deg;
    out_cfg->exit_clear_extra_m = d.exit_clear_extra_m;
    out_cfg->rear_foot_clear_margin_m = d.rear_foot_clear_margin_m;
    out_cfg->path_ds_m = d.path_ds_m;
    out_cfg->min_odom_confidence = d.min_odom_confidence;
    out_cfg->max_low_conf_ticks = d.max_low_conf_ticks;
    out_cfg->odom_timeout_s = d.odom_timeout_s;
    out_cfg->max_tilt_stop_rad = d.max_tilt_stop_rad;
    out_cfg->verify_max_tilt_rad = d.verify_max_tilt_rad;
    out_cfg->verify_max_speed_m_s = d.verify_max_speed_m_s;
    out_cfg->verify_settle_ticks = d.verify_settle_ticks;
    qnc_default_path_tracker_config(&out_cfg->tracker);
}

qnc_rough_pit_fsm_t* qnc_rough_pit_fsm_create(const qnc_rough_pit_fsm_config_t* cfg) {
    quad_nav_core::RoughPitFsmConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_fsm_config_t)) ||
            cfg->tracker.struct_size != static_cast<uint32_t>(sizeof(qnc_path_tracker_config_t))) {
            return nullptr;
        }
        cpp_cfg = from_c_pit_fsm_cfg(*cfg);
        if (quad_nav_core::validate_rough_pit_fsm_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto* obj = new qnc_rough_pit_fsm_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_rough_pit_fsm_destroy(qnc_rough_pit_fsm_t* fsm) { delete fsm; }
void qnc_rough_pit_fsm_reset(qnc_rough_pit_fsm_t* fsm) { if (fsm) fsm->impl.reset(); }

int32_t qnc_rough_pit_fsm_step(
    qnc_rough_pit_fsm_t* fsm,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    const qnc_rough_pit_detection_t* det_opt,
    qnc_rough_pit_fsm_output_t* out_fsm) {
    if (fsm == nullptr || odom_state == nullptr || q_joints == nullptr || out_fsm == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (odom_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t)) ||
        out_fsm->struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_fsm_output_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (det_opt != nullptr &&
        det_opt->struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::array<double, 12> q_arr{};
    std::memcpy(q_arr.data(), q_joints, sizeof(double) * 12);
    quad_nav_core::RoughPitDetectionResult det_cpp{};
    const quad_nav_core::RoughPitDetectionResult* det_ptr = nullptr;
    if (det_opt != nullptr) {
        det_cpp = from_c_pit_det(*det_opt);
        det_ptr = &det_cpp;
    }
    quad_nav_core::RoughPitFsmOutput cpp_out{};
    const auto st = fsm->impl.step(
        sim_time_s, from_c_leg_odom_state(*odom_state), odom_age_s, q_arr, det_ptr, cpp_out);
    std::memset(out_fsm, 0, sizeof(*out_fsm));
    out_fsm->struct_size = static_cast<uint32_t>(sizeof(qnc_rough_pit_fsm_output_t));
    out_fsm->state = static_cast<int32_t>(cpp_out.state);
    out_fsm->hold_reason = static_cast<int32_t>(cpp_out.hold_reason);
    out_fsm->vx_cmd = cpp_out.vx_cmd;
    out_fsm->vy_cmd = cpp_out.vy_cmd;
    out_fsm->wz_cmd = cpp_out.wz_cmd;
    out_fsm->lock_votes = cpp_out.lock_votes;
    out_fsm->roughness_p90_p10_m = cpp_out.roughness_p90_p10_m;
    out_fsm->all_feet_cleared_exit = cpp_out.all_feet_cleared_exit ? 1 : 0;
    out_fsm->skill_completed = cpp_out.skill_completed ? 1 : 0;
    out_fsm->rear_foot_min_s_past_exit_m = cpp_out.rear_foot_min_s_past_exit_m;
    std::memcpy(out_fsm->entrance_odom, cpp_out.entrance_odom.data(), sizeof(double) * 3);
    std::memcpy(out_fsm->exit_odom, cpp_out.exit_odom.data(), sizeof(double) * 3);
    out_fsm->axis_yaw_odom = cpp_out.axis_yaw_odom;
    out_fsm->exit_yaw_odom = cpp_out.exit_yaw_odom;
    to_c_tracker_output(cpp_out.tracker_out, out_fsm->tracker_out);
    return static_cast<int32_t>(st);
}

void qnc_default_ext_obstacle_detector_config(qnc_ext_obstacle_detector_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    quad_nav_core::ExtObstacleDetectorConfig d{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_ext_obstacle_detector_config_t));
    out_cfg->min_depth_m = d.support.min_depth_m;
    out_cfg->max_depth_m = d.support.max_depth_m;
    out_cfg->robot_standing_height_m = d.robot_standing_height_m;
    out_cfg->robot_crouch_height_m = d.robot_crouch_height_m;
    out_cfg->crouch_capability_enabled = d.crouch_capability_enabled ? 1 : 0;
    out_cfg->jump_capability_enabled = d.jump_capability_enabled ? 1 : 0;
    out_cfg->foothold_capability_enabled = d.foothold_capability_enabled ? 1 : 0;
    out_cfg->high_wall_width_min_m = d.high_wall_width_min_m;
    out_cfg->high_wall_width_max_m = d.high_wall_width_max_m;
    out_cfg->high_wall_height_min_m = d.high_wall_height_min_m;
    out_cfg->high_wall_height_max_m = d.high_wall_height_max_m;
    out_cfg->high_wall_min_vertical_coverage = d.high_wall_min_vertical_coverage;
    out_cfg->limit_frame_clear_width_min_m = d.limit_frame_clear_width_min_m;
    out_cfg->limit_frame_clear_width_max_m = d.limit_frame_clear_width_max_m;
    out_cfg->limit_frame_clear_height_min_m = d.limit_frame_clear_height_min_m;
    out_cfg->limit_frame_clear_height_max_m = d.limit_frame_clear_height_max_m;
    out_cfg->limit_frame_min_bg_pierce_rays = d.limit_frame_min_bg_pierce_rays;
    out_cfg->gap_min_width_m = d.gap_min_width_m;
    out_cfg->gap_max_width_m = d.gap_max_width_m;
    out_cfg->gap_max_bank_height_diff_m = d.gap_max_bank_height_diff_m;
    out_cfg->gap_max_edge_parallel_err_deg = d.gap_max_edge_parallel_err_deg;
    out_cfg->gap_min_pierce_rays = d.gap_min_pierce_rays;
    out_cfg->stone_size_min_m = d.stone_size_min_m;
    out_cfg->stone_size_max_m = d.stone_size_max_m;
    out_cfg->stone_safe_inner_half_m = d.stone_safe_inner_half_m;
    out_cfg->stone_min_count = d.stone_min_count;
    out_cfg->tire_outer_r_min_m = d.tire_outer_r_min_m;
    out_cfg->tire_outer_r_max_m = d.tire_outer_r_max_m;
    out_cfg->tire_pitch_min_m = d.tire_pitch_min_m;
    out_cfg->tire_pitch_max_m = d.tire_pitch_max_m;
    out_cfg->tire_height_min_m = d.tire_height_min_m;
    out_cfg->tire_height_max_m = d.tire_height_max_m;
    out_cfg->tire_min_count = d.tire_min_count;
}

qnc_ext_obstacle_detector_t* qnc_ext_obstacle_detector_create(const qnc_ext_obstacle_detector_config_t* cfg) {
    quad_nav_core::ExtObstacleDetectorConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_ext_obstacle_detector_config_t))) {
            return nullptr;
        }
        cpp_cfg = from_c_ext_det_cfg(*cfg);
        if (quad_nav_core::validate_ext_obstacle_detector_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto* obj = new qnc_ext_obstacle_detector_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_ext_obstacle_detector_destroy(qnc_ext_obstacle_detector_t* det) { delete det; }
void qnc_ext_obstacle_detector_reset(qnc_ext_obstacle_detector_t* det) { if (det) det->impl.reset(); }

int32_t qnc_ext_obstacle_detector_detect(
    qnc_ext_obstacle_detector_t* det,
    int32_t target_type,
    double sim_time_s,
    int64_t step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    double foot_support_z_bg_override,
    qnc_ext_obstacle_detection_t* out_det) {
    if (det == nullptr || imu_quat_wxyz == nullptr || out_det == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_det->struct_size != static_cast<uint32_t>(sizeof(qnc_ext_obstacle_detection_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::DepthFrameView view{};
    int32_t err_st = 0;
    if (!build_validated_depth_view(
            sim_time_s, step_index, depth_m, valid_mask, width, height,
            K_row_major, T_body_optical_row_major, view, err_st)) {
        return err_st;
    }
    const std::array<double, 4> q_in{imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3]};
    quad_nav_core::ExtObstacleDetectionResult cpp_out{};
    const auto st = det->impl.detect(
        static_cast<quad_nav_core::ObstacleType>(target_type),
        view, q_in, cpp_out, foot_support_z_bg_override);
    to_c_ext_det(cpp_out, *out_det);
    return static_cast<int32_t>(st);
}

void qnc_default_mission_course_config(qnc_mission_course_config_t* out_cfg) {
    if (out_cfg == nullptr) return;
    if (out_cfg->struct_size != 0U &&
        out_cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_mission_course_config_t))) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_mission_course_config_t));
    out_cfg->num_stages = 1;
    quad_nav_core::TransitionHint def_hint{};
    for (int i = 0; i < 16; ++i) {
        out_cfg->stages[i].struct_size = static_cast<uint32_t>(sizeof(qnc_mission_stage_spec_t));
        out_cfg->stages[i].obstacle_type = static_cast<int32_t>(quad_nav_core::ObstacleType::kNarrowBridge);
        out_cfg->stages[i].nominal_length_m = 3.00;
        out_cfg->stages[i].nominal_width_m = 0.40;
        out_cfg->stages[i].arm2_length_m = 0.0;
        out_cfg->stages[i].l_turn_deg = 90.0;
        out_cfg->stages[i].expect_descending = 0;
        out_cfg->stages[i].capability_enabled = 1;
        out_cfg->stages[i].timeout_s = 45.0;
        out_cfg->stages[i].post_stage_turn_deg = 0.0;
        out_cfg->stages[i].transit_fwd_m = def_hint.transit_fwd_m;
        out_cfg->stages[i].transit_lat_m = def_hint.transit_lat_m;
        out_cfg->stages[i].transit_turn_deg = def_hint.transit_turn_deg;
        out_cfg->stages[i].search_yaw_half_deg = def_hint.search_yaw_half_deg;
        out_cfg->stages[i].expect_lock_dist_min_m = def_hint.expect_lock_dist_min_m;
        out_cfg->stages[i].expect_lock_dist_max_m = def_hint.expect_lock_dist_max_m;
        out_cfg->stages[i].max_safe_advance_m = def_hint.max_safe_advance_m;
    }
    qnc_default_bridge_detector_config(&out_cfg->bridge_detector);
    qnc_default_obstacle_track_config(&out_cfg->bridge_track);
    qnc_default_bridge_fsm_config(&out_cfg->bridge_fsm);
    qnc_default_pole_slalom_detector_config(&out_cfg->pole_detector);
    qnc_default_pole_slalom_fsm_config(&out_cfg->pole_fsm);
    qnc_default_ramp_stairs_detector_config(&out_cfg->ramp_stairs_detector);
    qnc_default_ramp_stairs_fsm_config(&out_cfg->ramp_fsm);
    out_cfg->ramp_fsm.target_type = static_cast<int32_t>(quad_nav_core::ObstacleType::kRamp);
    qnc_default_ramp_stairs_fsm_config(&out_cfg->stairs_fsm);
    out_cfg->stairs_fsm.target_type = static_cast<int32_t>(quad_nav_core::ObstacleType::kStairs);
    qnc_default_rough_pit_detector_config(&out_cfg->rough_pit_detector);
    qnc_default_rough_pit_fsm_config(&out_cfg->rough_pit_fsm);
    qnc_default_ext_obstacle_detector_config(&out_cfg->ext_detector);
    quad_nav_core::MissionCourseConfig def{};
    out_cfg->min_odom_confidence = def.min_odom_confidence;
    out_cfg->odom_timeout_s = def.odom_timeout_s;
    out_cfg->max_tilt_stop_rad = def.max_tilt_stop_rad;
    out_cfg->transition_turn_speed_rad_s = def.transition_turn_speed_rad_s;
}

qnc_mission_manager_t* qnc_mission_manager_create(const qnc_mission_course_config_t* cfg) {
    quad_nav_core::MissionCourseConfig cpp_cfg{};
    cpp_cfg.num_stages = 1;
    cpp_cfg.stages[0] = quad_nav_core::MissionStageSpec{};
    cpp_cfg.ramp_fsm.target_type = quad_nav_core::ObstacleType::kRamp;
    cpp_cfg.stairs_fsm.target_type = quad_nav_core::ObstacleType::kStairs;

    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_mission_course_config_t)) ||
            cfg->bridge_detector.struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_detector_config_t)) ||
            cfg->bridge_track.struct_size != static_cast<uint32_t>(sizeof(qnc_obstacle_track_config_t)) ||
            cfg->bridge_fsm.struct_size != static_cast<uint32_t>(sizeof(qnc_bridge_fsm_config_t)) ||
            cfg->pole_detector.struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_detector_config_t)) ||
            cfg->pole_fsm.struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_fsm_config_t)) ||
            cfg->ramp_stairs_detector.struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_detector_config_t)) ||
            cfg->ramp_fsm.struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_fsm_config_t)) ||
            cfg->stairs_fsm.struct_size != static_cast<uint32_t>(sizeof(qnc_ramp_stairs_fsm_config_t)) ||
            cfg->rough_pit_detector.struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_detector_config_t)) ||
            cfg->rough_pit_fsm.struct_size != static_cast<uint32_t>(sizeof(qnc_rough_pit_fsm_config_t)) ||
            cfg->ext_detector.struct_size != static_cast<uint32_t>(sizeof(qnc_ext_obstacle_detector_config_t))) {
            return nullptr;
        }
        if (cfg->num_stages < 1 || cfg->num_stages > 16) {
            return nullptr;
        }
        cpp_cfg.num_stages = cfg->num_stages;
        for (int32_t i = 0; i < cfg->num_stages; ++i) {
            if (cfg->stages[i].struct_size != static_cast<uint32_t>(sizeof(qnc_mission_stage_spec_t))) {
                return nullptr;
            }
            auto& s = cpp_cfg.stages[static_cast<std::size_t>(i)];
            s.obstacle_type = static_cast<quad_nav_core::ObstacleType>(cfg->stages[i].obstacle_type);
            s.nominal_length_m = cfg->stages[i].nominal_length_m;
            s.nominal_width_m = cfg->stages[i].nominal_width_m;
            s.arm2_length_m = cfg->stages[i].arm2_length_m;
            s.l_turn_deg = cfg->stages[i].l_turn_deg;
            s.expect_descending = (cfg->stages[i].expect_descending != 0);
            s.capability_enabled = (cfg->stages[i].capability_enabled != 0);
            s.timeout_s = cfg->stages[i].timeout_s;
            s.post_stage_turn_deg = cfg->stages[i].post_stage_turn_deg;
            s.transition_hint.transit_fwd_m = cfg->stages[i].transit_fwd_m;
            s.transition_hint.transit_lat_m = cfg->stages[i].transit_lat_m;
            s.transition_hint.transit_turn_deg = cfg->stages[i].transit_turn_deg;
            s.transition_hint.search_yaw_half_deg = cfg->stages[i].search_yaw_half_deg;
            s.transition_hint.expect_lock_dist_min_m = cfg->stages[i].expect_lock_dist_min_m;
            s.transition_hint.expect_lock_dist_max_m = cfg->stages[i].expect_lock_dist_max_m;
            s.transition_hint.max_safe_advance_m = cfg->stages[i].max_safe_advance_m;
        }
        cpp_cfg.bridge_detector = from_c_bridge_cfg(cfg->bridge_detector);
        cpp_cfg.bridge_track = from_c_track_cfg(cfg->bridge_track);
        cpp_cfg.bridge_fsm = from_c_fsm_config(cfg->bridge_fsm);
        cpp_cfg.pole_detector = from_c_pole_det_cfg(cfg->pole_detector);
        cpp_cfg.pole_fsm = from_c_pole_fsm_cfg(cfg->pole_fsm);
        cpp_cfg.ramp_stairs_detector = from_c_rs_det_cfg(cfg->ramp_stairs_detector);
        cpp_cfg.ramp_fsm = from_c_rs_fsm_cfg(cfg->ramp_fsm);
        cpp_cfg.stairs_fsm = from_c_rs_fsm_cfg(cfg->stairs_fsm);
        cpp_cfg.rough_pit_detector = from_c_pit_det_cfg(cfg->rough_pit_detector);
        cpp_cfg.rough_pit_fsm = from_c_pit_fsm_cfg(cfg->rough_pit_fsm);
        cpp_cfg.ext_detector = from_c_ext_det_cfg(cfg->ext_detector);
        cpp_cfg.min_odom_confidence = cfg->min_odom_confidence;
        cpp_cfg.odom_timeout_s = cfg->odom_timeout_s;
        cpp_cfg.max_tilt_stop_rad = cfg->max_tilt_stop_rad;
        cpp_cfg.transition_turn_speed_rad_s = cfg->transition_turn_speed_rad_s;
    }

    auto* obj = new qnc_mission_manager_t{};
    if (obj->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        delete obj;
        return nullptr;
    }
    return obj;
}

void qnc_mission_manager_destroy(qnc_mission_manager_t* mgr) { delete mgr; }
void qnc_mission_manager_reset(qnc_mission_manager_t* mgr) {
    if (mgr) {
        mgr->impl.reset();
        if (mgr->relay) mgr->relay->reset();
    }
}
int32_t qnc_mission_enable_relay(qnc_mission_manager_t* mgr, const char* json, int32_t mode) {
    if (!mgr || !json || mgr->relay || mgr->impl.mission_state() != quad_nav_core::MissionState::kIdle)
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    try {
        mgr->relay = std::make_unique<quad_nav_core::relay::Manager>(json, mode);
        return 0;
    } catch (...) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
}
int32_t qnc_mission_relay_report(const qnc_mission_manager_t* mgr, char* buf, uint32_t cap) {
    if (!mgr || !mgr->relay || !buf || !cap) return -1;
    try {
        const auto s = mgr->relay->report();
        if (s.size() >= cap) return -1;
        std::memcpy(buf, s.c_str(), s.size() + 1);
        return 0;
    } catch (...) {
        return -1;
    }
}

int32_t qnc_mission_manager_step(
    qnc_mission_manager_t* mgr,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    int32_t has_depth,
    double depth_time_s,
    int64_t depth_step_index,
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    qnc_mission_output_t* out_mission) {
    if (mgr == nullptr || odom_state == nullptr || q_joints == nullptr || out_mission == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (odom_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t)) ||
        out_mission->struct_size != static_cast<uint32_t>(sizeof(qnc_mission_output_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    std::array<double, 12> q_arr{};
    std::memcpy(q_arr.data(), q_joints, sizeof(double) * 12);

    quad_nav_core::DepthFrameView view{};
    const quad_nav_core::DepthFrameView* view_ptr = nullptr;
    std::array<double, 4> imu_q{};
    const std::array<double, 4>* imu_ptr = nullptr;
    if (has_depth != 0) {
        if (imu_quat_wxyz == nullptr) {
            return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
        }
        int32_t err_st = 0;
        if (!build_validated_depth_view(
                depth_time_s, depth_step_index, depth_m, valid_mask, width, height,
                K_row_major, T_body_optical_row_major, view, err_st)) {
            return err_st;
        }
        imu_q = {imu_quat_wxyz[0], imu_quat_wxyz[1], imu_quat_wxyz[2], imu_quat_wxyz[3]};
        view_ptr = &view;
        imu_ptr = &imu_q;
    }

    quad_nav_core::MissionOutput cpp_out{};
    const auto odom = from_c_leg_odom_state(*odom_state);
    quad_nav_core::Status st;
    try {
        st = mgr->relay
            ? mgr->relay->step(sim_time_s, odom, odom_age_s, q_arr, view_ptr, imu_ptr, cpp_out)
            : mgr->impl.step(sim_time_s, odom, odom_age_s, q_arr, view_ptr, imu_ptr, cpp_out);
    } catch (...) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }

    std::memset(out_mission, 0, sizeof(*out_mission));
    out_mission->struct_size = static_cast<uint32_t>(sizeof(qnc_mission_output_t));
    out_mission->mission_state = static_cast<int32_t>(cpp_out.mission_state);
    out_mission->active_skill_state = static_cast<int32_t>(cpp_out.active_skill_state);
    out_mission->hold_reason = static_cast<int32_t>(cpp_out.hold_reason);
    out_mission->action_gate = static_cast<int32_t>(cpp_out.action_gate);
    out_mission->failure_attribution = static_cast<int32_t>(cpp_out.failure_attribution);
    out_mission->active_stage_index = cpp_out.active_stage_index;
    out_mission->num_stages = cpp_out.num_stages;
    out_mission->completed_stages = cpp_out.completed_stages;
    out_mission->active_obstacle_type = static_cast<int32_t>(cpp_out.active_obstacle_type);
    out_mission->mission_completed = cpp_out.mission_completed ? 1 : 0;
    out_mission->vx_cmd = cpp_out.vx_cmd;
    out_mission->vy_cmd = cpp_out.vy_cmd;
    out_mission->wz_cmd = cpp_out.wz_cmd;
    out_mission->active_target_locked = cpp_out.active_target_locked ? 1 : 0;
    std::memcpy(out_mission->active_anchor_odom, cpp_out.active_anchor_odom.data(), sizeof(double) * 3);
    out_mission->active_axis_yaw_odom = cpp_out.active_axis_yaw_odom;
    out_mission->active_stage_elapsed_s = cpp_out.active_stage_elapsed_s;
    out_mission->rel_odom_pos_std_m = cpp_out.rel_odom_pos_std_m;
    out_mission->rel_odom_yaw_std_rad = cpp_out.rel_odom_yaw_std_rad;
    out_mission->trigger_ready = cpp_out.trigger_ready ? 1 : 0;
    out_mission->cliff_guard_active = cpp_out.cliff_guard_active ? 1 : 0;
    return static_cast<int32_t>(st);
}

int32_t qnc_mission_manager_get_stage_log(
    const qnc_mission_manager_t* mgr,
    int32_t stage_index,
    qnc_mission_stage_log_t* out_log) {
    if (mgr == nullptr || out_log == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_log->struct_size != static_cast<uint32_t>(sizeof(qnc_mission_stage_log_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (stage_index < 0 || stage_index >= mgr->impl.config().num_stages) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    const auto& lg = mgr->impl.stage_log(stage_index);
    std::memset(out_log, 0, sizeof(*out_log));
    out_log->struct_size = static_cast<uint32_t>(sizeof(qnc_mission_stage_log_t));
    out_log->stage_index = lg.stage_index;
    out_log->obstacle_type = static_cast<int32_t>(lg.obstacle_type);
    out_log->entered = lg.entered ? 1 : 0;
    out_log->locked = lg.locked ? 1 : 0;
    out_log->completed = lg.completed ? 1 : 0;
    out_log->enter_time_s = lg.enter_time_s;
    out_log->first_lock_time_s = lg.first_lock_time_s;
    out_log->first_lock_dist_m = lg.first_lock_dist_m;
    out_log->clear_time_s = lg.clear_time_s;
    out_log->action_gate = static_cast<int32_t>(lg.action_gate);
    out_log->failure_attribution = static_cast<int32_t>(lg.failure_attribution);
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

int32_t qnc_mission_manager_get_active_path(
    const qnc_mission_manager_t* mgr,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length) {
    if (mgr == nullptr || out_count == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    static const quad_nav_core::Path2D kEmptyPath{};
    const auto* active = mgr->relay ? mgr->relay->active_path() :
        (mgr->impl.has_active_path() ? &mgr->impl.active_path() : nullptr);
    const auto& path = active ? *active : kEmptyPath;
    return copy_path_to_c_buffer(path, out_pts, capacity, out_count, out_total_length);
}

int32_t qnc_mission_manager_get_action_request(
    const qnc_mission_manager_t* mgr,
    qnc_action_request_t* out_req) {
    if (mgr == nullptr || out_req == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_req->struct_size != static_cast<uint32_t>(sizeof(qnc_action_request_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    const auto& req = mgr->impl.active_action_request();
    std::memset(out_req, 0, sizeof(*out_req));
    out_req->struct_size = static_cast<uint32_t>(sizeof(qnc_action_request_t));
    out_req->valid = req.valid ? 1 : 0;
    out_req->trigger_ready = req.trigger_ready ? 1 : 0;
    out_req->stage_index = req.stage_index;
    out_req->obstacle_type = static_cast<int32_t>(req.obstacle_type);
    out_req->action_gate = static_cast<int32_t>(req.action_gate);
    std::memcpy(out_req->trigger_odom, req.trigger_odom.data(), sizeof(double) * 3);
    out_req->axis_yaw_odom = req.axis_yaw_odom;
    out_req->standoff_m = req.standoff_m;
    out_req->width_m = req.width_m;
    out_req->height_m = req.height_m;
    out_req->gap_or_pitch_m = req.gap_or_pitch_m;
    std::memcpy(out_req->exit_odom, req.exit_odom.data(), sizeof(double) * 3);
    out_req->num_footholds = req.num_footholds;
    for (int32_t i = 0; i < req.num_footholds && i < 12; ++i) {
        const auto& fh = req.foothold_targets_odom[static_cast<std::size_t>(i)];
        out_req->foothold_targets_odom[i * 3 + 0] = fh[0];
        out_req->foothold_targets_odom[i * 3 + 1] = fh[1];
        out_req->foothold_targets_odom[i * 3 + 2] = fh[2];
    }
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

int32_t qnc_mission_manager_set_action_feedback(
    qnc_mission_manager_t* mgr,
    const qnc_action_feedback_t* fb) {
    if (mgr == nullptr || fb == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (fb->struct_size != static_cast<uint32_t>(sizeof(qnc_action_feedback_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::ActionFeedback cpp_fb{};
    cpp_fb.active = (fb->active != 0);
    cpp_fb.completed = (fb->completed != 0);
    cpp_fb.failed = (fb->failed != 0);
    cpp_fb.suppress_airborne_estop = (fb->suppress_airborne_estop != 0);
    mgr->impl.set_action_feedback(cpp_fb);
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

int32_t qnc_mission_manager_get_pole_slalom_output(
    const qnc_mission_manager_t* mgr,
    qnc_pole_slalom_fsm_output_t* out_fsm) {
    if (mgr == nullptr || out_fsm == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (out_fsm->struct_size != static_cast<uint32_t>(sizeof(qnc_pole_slalom_fsm_output_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    to_c_pole_fsm_output(mgr->impl.last_pole_slalom_output(), *out_fsm);
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

uint32_t quad_nav_obstacle_reloc_config_size(void) {
    return static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_config_t));
}

uint32_t quad_nav_obstacle_reloc_obs_size(void) {
    return static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_obs_t));
}

uint32_t quad_nav_obstacle_reloc_result_size(void) {
    return static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_result_t));
}

void qnc_default_obstacle_reloc_config(qnc_obstacle_reloc_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    const quad_nav_core::ObstacleRelocConfig def{};
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size = static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_config_t));
    out_cfg->min_odom_confidence = def.min_odom_confidence;
    out_cfg->min_stance_legs = def.min_stance_legs;
    out_cfg->max_lin_speed_m_s = def.max_lin_speed_m_s;
    out_cfg->max_ang_speed_rad_s = def.max_ang_speed_rad_s;
    out_cfg->max_tilt_rad = def.max_tilt_rad;
    out_cfg->min_det_confidence = def.min_det_confidence;
    out_cfg->max_fit_rms_m = def.max_fit_rms_m;
    out_cfg->min_consistent_votes = def.min_consistent_votes;
    out_cfg->max_vote_span_s = def.max_vote_span_s;
    out_cfg->frame_consist_pos_m = def.frame_consist_pos_m;
    out_cfg->frame_consist_yaw_deg = def.frame_consist_yaw_deg;
    out_cfg->max_drift_pos_m = def.max_drift_pos_m;
    out_cfg->max_drift_yaw_deg = def.max_drift_yaw_deg;
    out_cfg->min_commit_pos_m = def.min_commit_pos_m;
    out_cfg->min_commit_yaw_deg = def.min_commit_yaw_deg;
}

qnc_obstacle_relocalizer_t* qnc_obstacle_relocalizer_create(const qnc_obstacle_reloc_config_t* cfg) {
    quad_nav_core::ObstacleRelocConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_config_t))) {
            return nullptr;
        }
        cpp_cfg.min_odom_confidence = cfg->min_odom_confidence;
        cpp_cfg.min_stance_legs = cfg->min_stance_legs;
        cpp_cfg.max_lin_speed_m_s = cfg->max_lin_speed_m_s;
        cpp_cfg.max_ang_speed_rad_s = cfg->max_ang_speed_rad_s;
        cpp_cfg.max_tilt_rad = cfg->max_tilt_rad;
        cpp_cfg.min_det_confidence = cfg->min_det_confidence;
        cpp_cfg.max_fit_rms_m = cfg->max_fit_rms_m;
        cpp_cfg.min_consistent_votes = cfg->min_consistent_votes;
        cpp_cfg.max_vote_span_s = cfg->max_vote_span_s;
        cpp_cfg.frame_consist_pos_m = cfg->frame_consist_pos_m;
        cpp_cfg.frame_consist_yaw_deg = cfg->frame_consist_yaw_deg;
        cpp_cfg.max_drift_pos_m = cfg->max_drift_pos_m;
        cpp_cfg.max_drift_yaw_deg = cfg->max_drift_yaw_deg;
        cpp_cfg.min_commit_pos_m = cfg->min_commit_pos_m;
        cpp_cfg.min_commit_yaw_deg = cfg->min_commit_yaw_deg;
        if (quad_nav_core::validate_obstacle_reloc_config(cpp_cfg) != quad_nav_core::Status::kOk) {
            return nullptr;
        }
    }
    auto handle = std::make_unique<qnc_obstacle_relocalizer_t>();
    if (handle->impl.configure(cpp_cfg) != quad_nav_core::Status::kOk) {
        return nullptr;
    }
    return handle.release();
}

void qnc_obstacle_relocalizer_destroy(qnc_obstacle_relocalizer_t* reloc) {
    delete reloc;
}

void qnc_obstacle_relocalizer_reset(qnc_obstacle_relocalizer_t* reloc, double tx, double ty, double tyaw) {
    if (reloc != nullptr) {
        reloc->impl.reset(quad_nav_core::Pose2D{tx, ty, tyaw});
    }
}

void qnc_obstacle_relocalizer_set_map_odom(qnc_obstacle_relocalizer_t* reloc, double tx, double ty, double tyaw) {
    if (reloc != nullptr) {
        reloc->impl.set_map_odom(quad_nav_core::Pose2D{tx, ty, tyaw});
    }
}

void qnc_obstacle_relocalizer_clear_votes(qnc_obstacle_relocalizer_t* reloc) {
    if (reloc != nullptr) {
        reloc->impl.clear_votes();
    }
}

int32_t qnc_obstacle_relocalizer_get_map_odom(const qnc_obstacle_relocalizer_t* reloc, double out_pose[3]) {
    if (reloc == nullptr || out_pose == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    const auto& t = reloc->impl.T_map_odom();
    out_pose[0] = t.x;
    out_pose[1] = t.y;
    out_pose[2] = t.yaw;
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

int32_t qnc_obstacle_relocalizer_observe(
    qnc_obstacle_relocalizer_t* reloc,
    const qnc_obstacle_reloc_obs_t* obs,
    const qnc_leg_odom_state_t* odom_state,
    qnc_obstacle_reloc_result_t* out_res) {
    if (reloc == nullptr || obs == nullptr || odom_state == nullptr || out_res == nullptr) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    if (obs->struct_size != static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_obs_t)) ||
        odom_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t)) ||
        out_res->struct_size != static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_result_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    quad_nav_core::ObstacleRelocObservation cpp_obs{};
    cpp_obs.sim_time_s = obs->sim_time_s;
    cpp_obs.landmark_id = obs->landmark_id;
    cpp_obs.dof_mode = static_cast<quad_nav_core::RelocDofMode>(obs->dof_mode);
    cpp_obs.feature_odom = {obs->feature_odom[0], obs->feature_odom[1], obs->feature_odom[2]};
    cpp_obs.prior_map = {obs->prior_map[0], obs->prior_map[1], obs->prior_map[2]};
    cpp_obs.det_confidence = obs->det_confidence;
    cpp_obs.fit_rms_m = obs->fit_rms_m;

    const quad_nav_core::LegOdomState cpp_odom = from_c_leg_odom_state(*odom_state);
    quad_nav_core::ObstacleRelocResult cpp_res{};
    const quad_nav_core::Status st = reloc->impl.observe(cpp_obs, cpp_odom, cpp_res);

    std::memset(out_res, 0, sizeof(*out_res));
    out_res->struct_size = static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_result_t));
    out_res->status = static_cast<int32_t>(cpp_res.status);
    out_res->applied = cpp_res.applied ? 1 : 0;
    out_res->dof_mode = static_cast<int32_t>(cpp_res.dof_mode);
    out_res->landmark_id = cpp_res.landmark_id;
    out_res->pending_votes = cpp_res.pending_votes;
    out_res->required_votes = cpp_res.required_votes;
    out_res->T_map_odom[0] = cpp_res.T_map_odom.x;
    out_res->T_map_odom[1] = cpp_res.T_map_odom.y;
    out_res->T_map_odom[2] = cpp_res.T_map_odom.yaw;
    out_res->map_body[0] = cpp_res.map_body.x;
    out_res->map_body[1] = cpp_res.map_body.y;
    out_res->map_body[2] = cpp_res.map_body.yaw;
    out_res->delta_pos_m = cpp_res.delta_pos_m;
    out_res->delta_yaw_rad = cpp_res.delta_yaw_rad;
    out_res->delta_x_m = cpp_res.delta_x_m;
    out_res->delta_y_m = cpp_res.delta_y_m;
    return static_cast<int32_t>(st);
}

}  // extern "C"
