#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QUAD_NAV_CORE_ABI_VERSION 2U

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

const char* qnc_status_to_string(int32_t status);

uint32_t quad_nav_abi_version(void);
size_t quad_nav_projection_config_size(void);
size_t quad_nav_projection_stats_size(void);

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

#ifdef __cplusplus
}
#endif
