#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QUAD_NAV_CORE_ABI_VERSION 5U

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
typedef struct qnc_bridge_detector_t qnc_bridge_detector_t;
typedef struct qnc_obstacle_track_bank_t qnc_obstacle_track_bank_t;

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

typedef struct qnc_bridge_detector_config_t {
    uint32_t struct_size;
    float min_depth_m;
    float max_depth_m;
    int32_t enable_self_mask;
    float self_mask_min[3];
    float self_mask_max[3];
    double foot_support_z_bg_m;
    double foot_support_window_m;
    double max_ground_tilt_deg;
    double ground_ransac_thresh_m;
    int32_t ground_ransac_iters;
    int32_t min_ground_inliers;
    int32_t max_plane_layers;
    double roi_x_min_m;
    double roi_x_max_m;
    double roi_y_abs_max_m;
    double roi_h_min_m;
    double roi_h_max_m;
    double nominal_width_m;
    double width_min_m;
    double width_max_m;
    double nominal_height_m;
    double height_min_m;
    double height_max_m;
    double length_min_m;
    double length_max_m;
    double min_covisible_length_m;
    double max_edge_parallel_err_deg;
    double max_width_fluctuation_m;
    int32_t min_component_points;
    double min_visible_area_m2;
    double max_plane_tilt_deg;
    double max_plane_rms_m;
    double min_plane_inlier_ratio;
    double pixel_normal_max_tilt_deg;
    double slice_step_m;
    double dropoff_min_height_diff_m;
    double dropoff_strip_inner_m;
    double dropoff_strip_outer_m;
    double min_side_dropoff_ratio;
    int32_t min_side_dropoff_slices;
    double max_side_high_cont_ratio;
    double approach_corridor_min_m;
    double approach_corridor_max_m;
    int32_t min_approach_ground_points;
    double min_interior_continuity_ratio;
    double exit_range_margin_m;
    int32_t exit_fov_margin_px;
    double exit_check_dist_m;
    int32_t min_exit_ground_points;
} qnc_bridge_detector_config_t;

typedef struct qnc_bridge_detection_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t is_duplicate_frame;
    int32_t verdict;
    int32_t bridge_vs_platform_status;
    int32_t reject_reason;
    double entrance_bg[3];
    double axis_yaw_bg;
    double R_bg_b[9];
    double width_m;
    double height_m;
    int32_t length_known;
    double length_m;
    double covisible_length_m;
    double plane_rms_m;
    double plane_inlier_ratio;
    double plane_tilt_deg;
    double edge_parallel_err_deg;
    double width_fluctuation_m;
    double visible_area_m2;
    int32_t inlier_point_count;
    double left_dropoff_ratio;
    double right_dropoff_ratio;
    double left_high_cont_ratio;
    double right_high_cont_ratio;
    double approach_ground_ratio;
    double interior_continuity_ratio;
    double confidence;
    int32_t has_ground_plane;
    double ground_z_bg;
    double ground_tilt_deg;
    int32_t negative_height_points;
    double left_edge_start_bg[2];
    double left_edge_end_bg[2];
    double right_edge_start_bg[2];
    double right_edge_end_bg[2];
    double entrance_left_bg[2];
    double entrance_right_bg[2];
} qnc_bridge_detection_t;

typedef struct qnc_obstacle_track_config_t {
    uint32_t struct_size;
    int32_t window_size;
    int32_t min_consistent_votes;
    double max_pos_innov_m;
    double max_z_innov_m;
    double max_yaw_innov_deg;
    double max_width_innov_m;
    double max_height_innov_m;
    double max_odom_pos_var_m2;
    double max_odom_yaw_var_rad2;
    double min_odom_confidence;
    double max_odom_age_s;
    double smooth_alpha_pos;
    double smooth_alpha_yaw;
    double smooth_alpha_dim;
    double approach_offset_a_m;
    int32_t min_length_votes;
    int32_t max_tentative_misses;
    int32_t max_locked_misses;
    int32_t odom_buffer_capacity;
} qnc_obstacle_track_config_t;

typedef struct qnc_bridge_track_state_t {
    uint32_t struct_size;
    int32_t track_id;
    int32_t state;
    int32_t is_locked;
    int32_t is_duplicate_frame;
    double last_update_time_s;
    double entrance_odom[3];
    double axis_yaw_odom;
    double entrance_bg_pred[3];
    double axis_yaw_bg_pred;
    double width_m;
    double height_m;
    int32_t length_known;
    double length_m;
    int32_t consistent_votes;
    int32_t window_count;
    int32_t total_hits;
    int32_t consecutive_misses;
    double last_pos_innov_m;
    double last_yaw_innov_deg;
    double confidence;
    int32_t p1_valid;
    double p1_odom[3];
    double p1_bg[3];
    int32_t p2_valid;
    double p2_odom[3];
    double p2_bg[3];
    int32_t p3_valid;
    double p3_odom[3];
    double p3_bg[3];
    int32_t p4_valid;
    double p4_odom[3];
    double p4_bg[3];
} qnc_bridge_track_state_t;

const char* qnc_status_to_string(int32_t status);
const char* qnc_tracker_status_to_string(int32_t tracker_status);
const char* qnc_evidence_status_to_string(int32_t evidence_status);
const char* qnc_bridge_reject_reason_to_string(int32_t reject_reason);
const char* qnc_track_state_to_string(int32_t track_state);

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
size_t quad_nav_bridge_detector_config_size(void);
size_t quad_nav_bridge_detection_size(void);
size_t quad_nav_obstacle_track_config_size(void);
size_t quad_nav_bridge_track_state_size(void);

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

// Stage 4: Unified geometric verifier, narrow bridge detector & odom multi-frame track bank
void qnc_default_bridge_detector_config(qnc_bridge_detector_config_t* out_cfg);
qnc_bridge_detector_t* qnc_bridge_detector_create(const qnc_bridge_detector_config_t* cfg);
void qnc_bridge_detector_destroy(qnc_bridge_detector_t* detector);
void qnc_bridge_detector_reset(qnc_bridge_detector_t* detector);
int32_t qnc_bridge_detector_configure(
    qnc_bridge_detector_t* detector,
    const qnc_bridge_detector_config_t* cfg);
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
    qnc_bridge_detection_t* out_det);

void qnc_default_obstacle_track_config(qnc_obstacle_track_config_t* out_cfg);
qnc_obstacle_track_bank_t* qnc_obstacle_track_bank_create(const qnc_obstacle_track_config_t* cfg);
void qnc_obstacle_track_bank_destroy(qnc_obstacle_track_bank_t* bank);
void qnc_obstacle_track_bank_reset(qnc_obstacle_track_bank_t* bank);
int32_t qnc_obstacle_track_bank_configure(
    qnc_obstacle_track_bank_t* bank,
    const qnc_obstacle_track_config_t* cfg);
int32_t qnc_obstacle_track_bank_push_odom(
    qnc_obstacle_track_bank_t* bank,
    const qnc_leg_odom_state_t* odom_state);
int32_t qnc_obstacle_track_bank_interpolate_odom(
    const qnc_obstacle_track_bank_t* bank,
    double t_capture_s,
    qnc_leg_odom_state_t* out_state);
int32_t qnc_obstacle_track_bank_update(
    qnc_obstacle_track_bank_t* bank,
    const qnc_bridge_detection_t* det,
    const qnc_leg_odom_state_t* odom_at_capture,
    qnc_bridge_track_state_t* out_track);
int32_t qnc_obstacle_track_bank_update_from_buffer(
    qnc_obstacle_track_bank_t* bank,
    const qnc_bridge_detection_t* det,
    qnc_bridge_track_state_t* out_track);
int32_t qnc_obstacle_track_bank_predict_for_odom(
    const qnc_obstacle_track_bank_t* bank,
    const qnc_leg_odom_state_t* current_odom,
    const double R_bg_b_opt[9],
    qnc_bridge_track_state_t* out_track);

#ifdef __cplusplus
}
#endif
