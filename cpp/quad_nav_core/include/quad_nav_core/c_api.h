#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QUAD_NAV_CORE_ABI_VERSION 3U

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

const char* qnc_status_to_string(int32_t status);

uint32_t quad_nav_abi_version(void);
size_t quad_nav_projection_config_size(void);
size_t quad_nav_projection_stats_size(void);
size_t quad_nav_proprio_packet_size(void);
size_t quad_nav_leg_odom_config_size(void);
size_t quad_nav_leg_odom_state_size(void);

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

#ifdef __cplusplus
}
#endif
