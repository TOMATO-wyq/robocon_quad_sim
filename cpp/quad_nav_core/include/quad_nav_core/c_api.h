#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QUAD_NAV_CORE_ABI_VERSION 4U

typedef struct qnc_pointcloud_config_t {
    uint32_t struct_size;
    float min_depth_m;
    float max_depth_m;
    int32_t stride;
    int32_t enable_roi_crop;
    float roi_min[3];
    float roi_max[3];
    int32_t enable_self_mask;
    float self_mask_min[3];
    float self_mask_max[3];
    int32_t enable_voxel_downsample;
    double voxel_size_m;
} qnc_pointcloud_config_t;

typedef struct qnc_projection_stats_t {
    uint64_t valid_pixel_count;
    uint64_t filtered_self_mask_count;
    uint64_t filtered_roi_count;
    uint64_t num_points_base_link;
    uint64_t num_points_base_gravity;
    double roll_rad;
    double pitch_rad;
} qnc_projection_stats_t;

typedef struct qnc_validator_t qnc_validator_t;
typedef struct qnc_leg_odom_t qnc_leg_odom_t;
typedef struct qnc_path_tracker_t qnc_path_tracker_t;

typedef struct qnc_proprio_packet_t {
    uint32_t struct_size;
    double sim_time_s;
    double gyro_body[3];
    double acc_body[3];
    double q[12];
    double dq[12];
} qnc_proprio_packet_t;

typedef struct qnc_leg_odom_config_t {
    uint32_t struct_size;
    double gravity_m_s2;
    double foot_radius_m;
    double max_dt_s;
    double gyro_noise_rad_s;
    double acc_noise_m_s2;
    double gyro_bias_rw_rad_s2;
    double acc_bias_rw_m_s3;
    double leg_vel_noise_xy_m_s;
    double leg_vel_noise_z_m_s;
    double gravity_dir_noise;
    double gravity_acc_gate_m_s2;
    double stance_height_sigma_m;
    double stance_vz_sigma_m_s;
    double stance_innov_sigma_m_s;
    double stance_prob_min_update;
    double stance_alpha_up;
    double stance_alpha_down;
    double leg_min_z_grav_m;
    double freefall_acc_min_m_s2;
    double freefall_acc_max_m_s2;
    double huber_threshold_sigma;
    double reject_threshold_sigma;
    double zupt_dq_max_rad_s;
    double zupt_gyro_max_rad_s;
    double zupt_acc_dev_m_s2;
    double zupt_vel_noise_m_s;
    double zupt_gyro_bias_noise_rad_s;
    int32_t zupt_min_steps;
    double foot_z_anchor_noise_m;
    double foot_z_anchor_prob_thresh;
    double no_support_vel_noise_scale;
    double no_support_pos_noise_m_s;
} qnc_leg_odom_config_t;

typedef struct qnc_leg_odom_state_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t initialized;
    int32_t health;
    double confidence;
    double pos_odom[3];
    double quat_odom_body_wxyz[4];
    double vel_odom[3];
    double vel_body[3];
    double ang_vel_body[3];
    double gyro_bias[3];
    double acc_bias[3];
    double pose_cov_6x6[36];
    double twist_cov_6x6[36];
    double stance_prob[4];
    int32_t active_stance_legs;
    int32_t zupt_active;
} qnc_leg_odom_state_t;

typedef struct qnc_path_point_2d_t {
    uint32_t struct_size;
    double x;
    double y;
    double s;
    double tangent_yaw;
    double heading_yaw;
    double curvature;
} qnc_path_point_2d_t;

typedef struct qnc_quintic_scurve_config_t {
    uint32_t struct_size;
    double start_x;
    double start_y;
    double longitudinal_length_m;
    double lateral_offset_m;
    double frame_yaw_rad;
    double ds_m;
    double nominal_vx_m_s;
    double max_lateral_vel_m_s;
    int32_t keep_heading_aligned_to_frame;
    double start_heading_rad;
    double end_heading_rad;
} qnc_quintic_scurve_config_t;

typedef struct qnc_path_tracker_config_t {
    uint32_t struct_size;
    double cruise_speed_m_s;
    double min_approach_speed_m_s;
    double decel_m_s2;
    double max_lat_accel_m_s2;
    double max_vy_ff_m_s;
    double lookahead_min_m;
    double lookahead_max_m;
    double lookahead_vel_gain_s;
    double proj_search_window_m;
    double kp_xy;
    double kd_xy;
    double ki_xy;
    double max_int_xy_m_s;
    double kp_yaw;
    double kd_yaw;
    double ki_yaw;
    double max_int_yaw_rad_s;
    double vx_bias_comp_m_s;
    double vy_bias_comp_m_s;
    double wz_bias_comp_rad_s;
    double min_active_cmd_norm;
    double max_vx_fwd_m_s;
    double max_vx_bwd_m_s;
    double max_vy_m_s;
    double max_wz_rad_s;
    double max_ax_m_s2;
    double max_ay_m_s2;
    double max_awz_rad_s2;
    double goal_pos_tol_m;
    double goal_yaw_tol_rad;
    double brake_lead_time_s;
    double min_confidence;
    double odom_timeout_s;
    double max_dt_s;
    double max_tilt_slow_rad;
    double max_tilt_stop_rad;
} qnc_path_tracker_config_t;

typedef struct qnc_tracker_output_t {
    uint32_t struct_size;
    double vx_cmd;
    double vy_cmd;
    double wz_cmd;
    int32_t reached;
    int32_t saturated;
    int32_t tracker_status;
    double s_proj;
    double s_remaining;
    double cross_track_error_m;
    double heading_error_rad;
    double dist_to_goal_m;
    double ref_x;
    double ref_y;
    double ref_heading_rad;
    double ref_speed_m_s;
} qnc_tracker_output_t;

const char* qnc_status_to_string(int32_t status);
const char* qnc_tracker_status_to_string(int32_t tracker_status);

uint32_t quad_nav_abi_version(void);
size_t quad_nav_projection_config_size(void);
size_t quad_nav_projection_stats_size(void);
size_t quad_nav_proprio_packet_size(void);
size_t quad_nav_leg_odom_config_size(void);
size_t quad_nav_leg_odom_state_size(void);
size_t quad_nav_path_point_2d_size(void);
size_t quad_nav_quintic_scurve_config_size(void);
size_t quad_nav_path_tracker_config_size(void);
size_t quad_nav_tracker_output_size(void);

void qnc_default_pointcloud_config(qnc_pointcloud_config_t* out_cfg);

int32_t qnc_strip_yaw_from_quat_wxyz(
    const double quat_wxyz[4],
    double out_tilt_quat_wxyz[4]);

int32_t qnc_compute_gravity_alignment_rotation(
    const double quat_wxyz[4],
    double out_R_bg_b[9],
    double* out_roll_rad,
    double* out_pitch_rad);

int32_t qnc_project_depth_to_pointclouds(
    const float* depth_m,
    const uint8_t* valid_mask,
    int32_t width,
    int32_t height,
    const double K_row_major[9],
    const double T_body_optical_row_major[16],
    const double imu_quat_wxyz[4],
    const qnc_pointcloud_config_t* cfg,
    float* out_points_base_link,      // optional [capacity_base_link * 3], nullptr to skip
    uint64_t capacity_base_link,
    float* out_points_base_gravity,   // optional [capacity_base_gravity * 3], nullptr to skip
    uint64_t capacity_base_gravity,
    qnc_projection_stats_t* out_stats);

qnc_validator_t* qnc_validator_create(void);
void qnc_validator_destroy(qnc_validator_t* validator);
void qnc_validator_reset(qnc_validator_t* validator);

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
    int64_t depth_step_index);

// Stage 2: XZ2 kinematics & proprioceptive leg odometry EKF
void qnc_default_leg_odom_config(qnc_leg_odom_config_t* out_cfg);

int32_t qnc_compute_foot_position_body(
    int32_t leg_id,
    const double q_leg[3],
    double out_foot_pos_body[3]);

int32_t qnc_compute_foot_jacobian_body(
    int32_t leg_id,
    const double q_leg[3],
    double out_J_row_major[9]);

int32_t qnc_compute_base_velocity_from_leg(
    int32_t leg_id,
    const double q_leg[3],
    const double dq_leg[3],
    const double omega_body[3],
    double out_vel_body[3]);

qnc_leg_odom_t* qnc_leg_odom_create(const qnc_leg_odom_config_t* cfg);
void qnc_leg_odom_destroy(qnc_leg_odom_t* odom);
void qnc_leg_odom_reset(qnc_leg_odom_t* odom);
int32_t qnc_leg_odom_configure(qnc_leg_odom_t* odom, const qnc_leg_odom_config_t* cfg);
int32_t qnc_leg_odom_update(
    qnc_leg_odom_t* odom,
    const qnc_proprio_packet_t* pkt,
    qnc_leg_odom_state_t* out_state);
int32_t qnc_leg_odom_get_state(
    const qnc_leg_odom_t* odom,
    qnc_leg_odom_state_t* out_state);

// Stage 3: Geometric Path2D generation & 50 Hz omnidirectional decoupled path tracker
void qnc_default_quintic_scurve_config(qnc_quintic_scurve_config_t* out_cfg);

double qnc_compute_quintic_scurve_peak_vy(
    double longitudinal_length_m,
    double lateral_offset_m,
    double nominal_vx_m_s);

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
    double* out_total_length);

int32_t qnc_generate_quintic_scurve_path(
    const qnc_quintic_scurve_config_t* cfg,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length);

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
    double* out_total_length);

void qnc_default_path_tracker_config(qnc_path_tracker_config_t* out_cfg);
qnc_path_tracker_t* qnc_path_tracker_create(const qnc_path_tracker_config_t* cfg);
void qnc_path_tracker_destroy(qnc_path_tracker_t* tracker);
void qnc_path_tracker_reset(qnc_path_tracker_t* tracker);
int32_t qnc_path_tracker_configure(
    qnc_path_tracker_t* tracker,
    const qnc_path_tracker_config_t* cfg);
int32_t qnc_path_tracker_set_path(
    qnc_path_tracker_t* tracker,
    const qnc_path_point_2d_t* pts,
    uint64_t count);
int32_t qnc_path_tracker_track(
    qnc_path_tracker_t* tracker,
    const qnc_leg_odom_state_t* odom_state,
    double dt,
    double odom_age_s,
    qnc_tracker_output_t* out_cmd);

#ifdef __cplusplus
}
#endif
