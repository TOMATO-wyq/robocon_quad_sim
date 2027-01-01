#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QUAD_NAV_CORE_ABI_VERSION 12U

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
    uint32_t struct_size;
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
typedef struct qnc_bridge_fsm_t qnc_bridge_fsm_t;
typedef struct qnc_pole_slalom_detector_t qnc_pole_slalom_detector_t;
typedef struct qnc_pole_slalom_fsm_t qnc_pole_slalom_fsm_t;
typedef struct qnc_ramp_stairs_detector_t qnc_ramp_stairs_detector_t;
typedef struct qnc_ramp_stairs_fsm_t qnc_ramp_stairs_fsm_t;
typedef struct qnc_rough_pit_detector_t qnc_rough_pit_detector_t;
typedef struct qnc_rough_pit_fsm_t qnc_rough_pit_fsm_t;
typedef struct qnc_ext_obstacle_detector_t qnc_ext_obstacle_detector_t;
typedef struct qnc_mission_manager_t qnc_mission_manager_t;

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
    int32_t brief_flight_max_ticks;       // default 0 (disabled); 1..3 for high-speed trot debounce
    double brief_flight_min_speed_m_s;    // minimum cruise speed (m/s) before brief-flight debounce activates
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

typedef struct qnc_bridge_fsm_config_t {
    uint32_t struct_size;
    double search_speed_m_s;
    double search_step_m;
    double search_max_dist_m;
    double approach_offset_a_m;
    double pre_entry_gate_dist_m;
    double min_pre_entry_standoff_m;
    double align_lat_tol_m;
    double align_yaw_tol_rad;
    double align_speed_m_s;
    double max_align_time_s;
    double cross_speed_m_s;
    double verify_speed_m_s;
    double exit_clear_target_extra_m;
    double path_ds_m;
    double default_bridge_length_m;
    double default_bridge_width_m;
    double foot_radius_m;
    double foot_contact_pad_m;
    double foot_swing_margin_m;
    double tracking_margin_m;
    double cov_sigma_mult;
    double lock_lat_std_m;
    double lock_yaw_std_rad;
    double min_clearance_margin_m;
    double default_blind_dist_m;
    double max_brake_decel_m_s2;
    double brake_lead_time_s;
    double min_support_runway_m;
    double reproject_pos_thresh_m;
    double reproject_yaw_thresh_deg;
    double entrance_freeze_dist_m;
    double exit_freeze_dist_m;
    double far_edge_alpha_lat;
    double far_edge_alpha_yaw;
    double far_edge_max_lat_innov_m;
    double far_edge_max_yaw_innov_deg;
    double exit_alpha_lon;
    double exit_max_lon_innov_m;
    int32_t min_exit_obs_votes;
    double blind_window_start_m;
    int32_t max_early_vision_loss_frames;
    double early_vision_timeout_s;
    int32_t allow_reacquire;
    int32_t max_reacquire_attempts;
    double max_blind_dist_m;
    double max_blind_time_s;
    double max_blind_pos_std_m;
    double max_blind_yaw_std_rad;
    double min_odom_confidence_align;
    double min_odom_confidence_cross;
    int32_t max_low_conf_cross_ticks;
    double odom_timeout_s;
    double max_tilt_stop_rad;
    double rear_foot_clear_margin_m;
    double verify_max_tilt_rad;
    double verify_max_speed_m_s;
    double verify_max_wz_rad_s;
    int32_t verify_settle_ticks;
    double align_flythrough_ext_m;
    double verify_enter_before_exit_m;
    qnc_path_tracker_config_t tracker;
} qnc_bridge_fsm_config_t;

typedef struct qnc_bridge_deck_obs_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t valid_frame;
    double valid_depth_ratio;
    int32_t deck_visible;
    double lateral_center_bg_m;
    double deck_yaw_bg_rad;
    double measured_width_m;
    double deck_x_min_bg_m;
    double deck_x_max_bg_m;
    int32_t exit_edge_visible;
    double exit_pos_bg[3];
    double confidence;
} qnc_bridge_deck_obs_t;

typedef struct qnc_bridge_fsm_output_t {
    uint32_t struct_size;
    int32_t state;
    int32_t hold_reason;
    double vx_cmd;
    double vy_cmd;
    double wz_cmd;
    int32_t entrance_frozen;
    int32_t exit_locked;
    int32_t exit_frozen;
    int32_t blind_mode_active;
    int32_t clearance_gate_passed;
    int32_t all_feet_cleared_exit;
    int32_t skill_completed;
    int32_t plan_version;
    int32_t exit_obs_votes;
    int32_t early_vision_loss_count;
    double bridge_width_m;
    double bridge_length_m;
    double bridge_axis_yaw_odom;
    double p1_odom[3];
    double p2_odom[3];
    double p4_odom[3];
    double robot_x_in_h_m;
    double robot_y_in_h_m;
    double robot_yaw_in_h_rad;
    double measured_foot_half_width_m;
    double clearance_required_m;
    double clearance_available_m;
    double clearance_margin_m;
    double brake_dist_m;
    double blind_dist_m;
    double blind_time_s;
    double odom_pos_std_m;
    double odom_yaw_std_rad;
    double rear_foot_min_s_past_exit_m;
    double foot_pos_odom[12];
    double foot_s_in_h[4];
    double foot_t_in_h[4];
    qnc_tracker_output_t tracker_out;
} qnc_bridge_fsm_output_t;

// Stage 6: Multi-obstacle detectors, single-stage skills & MissionManager (ABI v8)
typedef struct qnc_pole_slalom_detector_config_t {
    uint32_t struct_size;
    float min_depth_m;
    float max_depth_m;
    double roi_x_min_m;
    double roi_x_max_m;
    double roi_y_abs_max_m;
    double nominal_radius_m;
    double radius_min_m;
    double radius_max_m;
    double height_min_m;
    double height_max_m;
    double slice_h_min_m;
    double max_cluster_span_m;
    double max_circle_rms_m;
    double min_arc_span_deg;
    int32_t min_pole_points;
    double far_pole_dist_m;
    int32_t min_pole_points_far;
    double min_arc_span_far_deg;
    double far_chord_min_m;
    double far_chord_max_m;
    double isolation_inner_r_m;
    double isolation_outer_r_m;
    int32_t max_isolation_elev_points;
    double nominal_pitch_m;
    double pitch_min_m;
    double pitch_max_m;
    double corner_angle_tol_deg;
    double collinear_angle_tol_deg;
    int32_t min_poles_for_pass;
    double required_circle_offset_m;
    double required_circle_radius_m;
    int32_t long_arm_pole_count;
    int32_t short_arm_pole_count;
} qnc_pole_slalom_detector_config_t;

typedef struct qnc_pole_slalom_detection_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t is_duplicate_frame;
    int32_t verdict;
    int32_t action_gate;
    int32_t num_poles;
    double pole_centers_bg[24];  // 12 x 2
    double pole_radii_m[12];
    double pole_heights_m[12];
    double pole_arc_deg[12];
    int32_t l_graph_valid;
    int32_t corner_detected;
    int32_t corner_pole_index;
    int32_t upstream_clear_verified;
    double l_origin_bg[2];
    double long_arm_yaw_bg;
    double short_arm_yaw_bg;
    double measured_pitch_m;
    int32_t circles_source;
    int32_t circle_a_valid;
    double circle_a_bg[2];
    int32_t circle_b_valid;
    double circle_b_bg[2];
    int32_t circle_c_valid;
    double circle_c_bg[2];
    double R_bg_b[9];
    int32_t has_ground_plane;
    double ground_z_bg;
    double confidence;
} qnc_pole_slalom_detection_t;

typedef struct qnc_pole_slalom_fsm_config_t {
    uint32_t struct_size;
    double search_speed_m_s;
    double search_step_m;
    double search_max_dist_m;
    double slalom_cruise_speed_m_s;
    double slalom_lateral_offset_m;
    double pole_pitch_m;
    double required_circle_offset_m;
    double required_circle_hit_tol_m;
    int32_t long_arm_pole_count;
    int32_t short_arm_pole_count;
    int32_t default_l_turn_sign;
    int32_t first_weave_sign;
    int32_t entry_from_short_arm;
    double heading_tangent_gain;
    double heading_max_dev_deg;
    double corner_pre_yaw_dist_m;
    double corner_pre_yaw_deg;
    double pole_assoc_dist_m;
    double pole_ema_alpha;
    int32_t min_pole_votes;
    int32_t min_confirmed_poles_to_start;
    double replan_pole_shift_thresh_m;
    double path_ds_m;
    double min_odom_confidence;
    double odom_timeout_s;
    double max_tilt_stop_rad;
    double verify_max_tilt_rad;
    double verify_max_speed_m_s;
    int32_t verify_settle_ticks;
    qnc_path_tracker_config_t tracker;
    // ABI v10: switchable curve mode (0=legacy_wide default, 1=tight_tangent) & consensus params
    int32_t curve_mode;
    double tight_pole_radius_m;
    double tight_corner_radius_m;
    double tight_xy_smooth_sigma_m;
    double tight_yaw_smooth_sigma_m;
    double tight_heading_gain;
    double tight_heading_max_dev_deg;
    double tight_yaw_lookahead_m;
    double tight_cruise_speed_m_s;
    double tight_max_vx_fwd_m_s;
    double tight_max_vy_ff_m_s;
    double tight_max_vy_m_s;
    double tight_max_wz_ff_rad_s;
    double tight_max_wz_rad_s;
    double tight_max_lat_accel_m_s2;
    double tight_max_ax_m_s2;
    double tight_decel_m_s2;
    double tight_max_awz_plan_rad_s2;
    double tight_max_awz_rad_s2;
    double tight_entry_preturn_dist_m;
    double tight_entry_align_tol_deg;
    double tight_exit_clear_p5_dist_m;
    int32_t tight_exit_realign_enabled;
    double tight_circle_a_ecc_m;
    double tight_circle_b_ecc_m;
    int32_t tight_monotone_entry;
    double tight_exit_speed_m_s;
} qnc_pole_slalom_fsm_config_t;

typedef struct qnc_pole_slalom_fsm_output_t {
    uint32_t struct_size;
    int32_t state;
    int32_t hold_reason;
    double vx_cmd;
    double vy_cmd;
    double wz_cmd;
    int32_t confirmed_pole_count;
    int32_t corner_observed;
    int32_t circle_a_reached;
    int32_t circle_c_reached;
    int32_t circle_b_reached;
    int32_t skill_completed;
    int32_t plan_version;
    double circle_a_odom[2];
    double circle_c_odom[2];
    double circle_b_odom[2];
    double estimated_poles_odom[12];  // 6 x 2
    qnc_tracker_output_t tracker_out;
    // ABI v10: whitelisted internal FSM telemetry
    int32_t next_pole;
    int32_t approaching_a;
    int32_t turn_sign_confirmed;
    double turn_sign_confirmed_time_s;
    int32_t turn_sign_confirmed_next_pole;
    double last_short_arm_obs_time_s;
    double last_short_arm_obs_dist_to_b_m;
    double entry_a_heading_err_deg;
} qnc_pole_slalom_fsm_output_t;

typedef struct qnc_ramp_stairs_detector_config_t {
    uint32_t struct_size;
    float min_depth_m;
    float max_depth_m;
    double roi_x_min_m;
    double roi_x_max_m;
    double roi_y_abs_max_m;
    double roi_h_abs_max_m;
    double nominal_width_m;
    double width_min_m;
    double width_max_m;
    double ramp_angle_min_deg;
    double ramp_angle_max_deg;
    double ramp_max_cross_slope_deg;
    double ramp_max_holdout_rms_m;
    double ramp_min_span_m;
    double stair_rise_min_m;
    double stair_rise_max_m;
    double stair_tread_min_m;
    double stair_tread_max_m;
    int32_t stair_min_levels;
    double stair_max_holdout_rms_m;
    double mutual_exclusion_error_ratio;
    int32_t min_roi_points;
} qnc_ramp_stairs_detector_config_t;

typedef struct qnc_ramp_stairs_detection_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t is_duplicate_frame;
    int32_t verdict;
    int32_t detected_type;
    int32_t action_gate;
    int32_t is_descending;
    double entrance_bg[3];
    double axis_yaw_bg;
    double width_m;
    double slope_deg;
    double visible_length_m;
    int32_t step_count;
    double step_rise_m;
    double step_tread_m;
    double ramp_holdout_rms_m;
    double stairs_holdout_rms_m;
    double holdout_error_ratio;
    double R_bg_b[9];
    int32_t has_ground_plane;
    double ground_z_bg;
    double confidence;
    int32_t left_edge_visible;
    int32_t right_edge_visible;
} qnc_ramp_stairs_detection_t;

typedef struct qnc_ramp_stairs_fsm_config_t {
    uint32_t struct_size;
    int32_t target_type;
    int32_t expect_descending;
    double search_speed_m_s;
    double search_step_m;
    double search_max_dist_m;
    int32_t min_lock_votes;
    double lock_pos_tol_m;
    double lock_yaw_tol_deg;
    double approach_offset_m;
    double align_lat_tol_m;
    double align_yaw_tol_rad;
    double align_speed_m_s;
    double cross_speed_ascend_m_s;
    double cross_speed_descend_m_s;
    double nominal_length_m;
    double exit_clear_extra_m;
    double rear_foot_clear_margin_m;
    double path_ds_m;
    double min_odom_confidence;
    int32_t max_low_conf_ticks;
    double odom_timeout_s;
    double max_tilt_stop_rad;
    double verify_max_tilt_rad;
    double verify_max_speed_m_s;
    int32_t verify_settle_ticks;
    qnc_path_tracker_config_t tracker;
} qnc_ramp_stairs_fsm_config_t;

typedef struct qnc_ramp_stairs_fsm_output_t {
    uint32_t struct_size;
    int32_t state;
    int32_t hold_reason;
    int32_t locked_type;
    double vx_cmd;
    double vy_cmd;
    double wz_cmd;
    int32_t lock_votes;
    int32_t all_feet_cleared_exit;
    int32_t skill_completed;
    double slope_deg;
    double robot_x_in_h_m;
    double robot_y_in_h_m;
    double rear_foot_min_s_past_exit_m;
    double entrance_odom[3];
    double exit_odom[3];
    double axis_yaw_odom;
    qnc_tracker_output_t tracker_out;
} qnc_ramp_stairs_fsm_output_t;

typedef struct qnc_rough_pit_detector_config_t {
    uint32_t struct_size;
    float min_depth_m;
    float max_depth_m;
    double roi_x_min_m;
    double roi_x_max_m;
    double roi_y_abs_max_m;
    double roi_h_min_m;
    double roi_h_max_m;
    double grid_res_m;
    double window_size_m;
    int32_t min_window_cells;
    double roughness_min_m;
    double roughness_max_m;
    double min_rough_area_m2;
    int32_t min_rough_windows;
    double wall_h_min_m;
    double wall_h_max_m;
    double inner_width_min_m;
    double inner_width_max_m;
    double nominal_inner_width_m;
} qnc_rough_pit_detector_config_t;

typedef struct qnc_rough_pit_detection_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t is_duplicate_frame;
    int32_t verdict;
    int32_t action_gate;
    double entrance_bg[3];
    double rough_center_bg[2];
    double axis_yaw_bg;
    double inner_width_m;
    double roughness_p90_p10_median_m;
    double roughness_p90_p10_p90_m;
    double rough_area_m2;
    int32_t rough_window_count;
    int32_t walls_detected;
    int32_t separator_detected;
    int32_t wall_point_count;
    double R_bg_b[9];
    int32_t has_ground_plane;
    double ground_z_bg;
    double confidence;
} qnc_rough_pit_detection_t;

typedef struct qnc_rough_pit_fsm_config_t {
    uint32_t struct_size;
    double search_speed_m_s;
    double search_step_m;
    double search_max_dist_m;
    int32_t min_lock_votes;
    double lock_pos_tol_m;
    double lock_yaw_tol_deg;
    double align_speed_m_s;
    double cross_speed_m_s;
    double arm1_length_m;
    double arm2_length_m;
    double l_turn_deg;
    double exit_clear_extra_m;
    double rear_foot_clear_margin_m;
    double path_ds_m;
    double min_odom_confidence;
    int32_t max_low_conf_ticks;
    double odom_timeout_s;
    double max_tilt_stop_rad;
    double verify_max_tilt_rad;
    double verify_max_speed_m_s;
    int32_t verify_settle_ticks;
    qnc_path_tracker_config_t tracker;
} qnc_rough_pit_fsm_config_t;

typedef struct qnc_rough_pit_fsm_output_t {
    uint32_t struct_size;
    int32_t state;
    int32_t hold_reason;
    double vx_cmd;
    double vy_cmd;
    double wz_cmd;
    int32_t lock_votes;
    double roughness_p90_p10_m;
    int32_t all_feet_cleared_exit;
    int32_t skill_completed;
    double rear_foot_min_s_past_exit_m;
    double entrance_odom[3];
    double exit_odom[3];
    double axis_yaw_odom;
    double exit_yaw_odom;
    qnc_tracker_output_t tracker_out;
} qnc_rough_pit_fsm_output_t;

typedef struct qnc_ext_obstacle_detector_config_t {
    uint32_t struct_size;
    float min_depth_m;
    float max_depth_m;
    double robot_standing_height_m;
    double robot_crouch_height_m;
    int32_t crouch_capability_enabled;
    int32_t jump_capability_enabled;
    int32_t foothold_capability_enabled;
    double high_wall_width_min_m;
    double high_wall_width_max_m;
    double high_wall_height_min_m;
    double high_wall_height_max_m;
    double high_wall_min_vertical_coverage;
    double limit_frame_clear_width_min_m;
    double limit_frame_clear_width_max_m;
    double limit_frame_clear_height_min_m;
    double limit_frame_clear_height_max_m;
    int32_t limit_frame_min_bg_pierce_rays;
    double gap_min_width_m;
    double gap_max_width_m;
    double gap_max_bank_height_diff_m;
    double gap_max_edge_parallel_err_deg;
    int32_t gap_min_pierce_rays;
    double stone_size_min_m;
    double stone_size_max_m;
    double stone_safe_inner_half_m;
    int32_t stone_min_count;
    double tire_outer_r_min_m;
    double tire_outer_r_max_m;
    double tire_pitch_min_m;
    double tire_pitch_max_m;
    double tire_height_min_m;
    double tire_height_max_m;
    int32_t tire_min_count;
} qnc_ext_obstacle_detector_config_t;

typedef struct qnc_ext_obstacle_detection_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t is_duplicate_frame;
    int32_t target_type;
    int32_t verdict;
    int32_t action_gate;
    int32_t passable_with_current_capability;
    double trigger_bg[3];
    double axis_yaw_bg;
    double width_m;
    double height_m;
    double gap_or_pitch_m;
    double coverage_or_fill;
    int32_t positive_ray_count;
    int32_t num_sub_targets;
    double sub_target_centers_bg[36];  // 12 x 3
    double sub_target_sizes[24];       // 12 x 2
    double sub_target_safe_r[12];
    double R_bg_b[9];
    int32_t has_ground_plane;
    double ground_z_bg;
    double confidence;
} qnc_ext_obstacle_detection_t;

typedef struct qnc_mission_stage_spec_t {
    uint32_t struct_size;
    int32_t obstacle_type;
    double nominal_length_m;
    double nominal_width_m;
    double arm2_length_m;
    double l_turn_deg;
    int32_t expect_descending;
    int32_t capability_enabled;
    double timeout_s;
    double post_stage_turn_deg;
    double transit_fwd_m;
    double transit_lat_m;
    double transit_turn_deg;
    double search_yaw_half_deg;
    double expect_lock_dist_min_m;
    double expect_lock_dist_max_m;
    double max_safe_advance_m;
} qnc_mission_stage_spec_t;

typedef struct qnc_action_request_t {
    uint32_t struct_size;
    int32_t valid;
    int32_t trigger_ready;
    int32_t stage_index;
    int32_t obstacle_type;
    int32_t action_gate;
    double trigger_odom[3];
    double axis_yaw_odom;
    double standoff_m;
    double width_m;
    double height_m;
    double gap_or_pitch_m;
    double exit_odom[3];
    int32_t num_footholds;
    double foothold_targets_odom[36];  // 12 x 3
} qnc_action_request_t;

typedef struct qnc_action_feedback_t {
    uint32_t struct_size;
    int32_t active;
    int32_t completed;
    int32_t failed;
    int32_t suppress_airborne_estop;
} qnc_action_feedback_t;

typedef struct qnc_mission_course_config_t {
    uint32_t struct_size;
    int32_t num_stages;
    qnc_mission_stage_spec_t stages[16];
    qnc_bridge_detector_config_t bridge_detector;
    qnc_obstacle_track_config_t bridge_track;
    qnc_bridge_fsm_config_t bridge_fsm;
    qnc_pole_slalom_detector_config_t pole_detector;
    qnc_pole_slalom_fsm_config_t pole_fsm;
    qnc_ramp_stairs_detector_config_t ramp_stairs_detector;
    qnc_ramp_stairs_fsm_config_t ramp_fsm;
    qnc_ramp_stairs_fsm_config_t stairs_fsm;
    qnc_rough_pit_detector_config_t rough_pit_detector;
    qnc_rough_pit_fsm_config_t rough_pit_fsm;
    qnc_ext_obstacle_detector_config_t ext_detector;
    double min_odom_confidence;
    double odom_timeout_s;
    double max_tilt_stop_rad;
    double transition_turn_speed_rad_s;
} qnc_mission_course_config_t;

typedef struct qnc_mission_stage_log_t {
    uint32_t struct_size;
    int32_t stage_index;
    int32_t obstacle_type;
    int32_t entered;
    int32_t locked;
    int32_t completed;
    double enter_time_s;
    double first_lock_time_s;
    double first_lock_dist_m;
    double clear_time_s;
    int32_t action_gate;
    int32_t failure_attribution;
} qnc_mission_stage_log_t;

typedef struct qnc_mission_output_t {
    uint32_t struct_size;
    int32_t mission_state;
    int32_t active_skill_state;
    int32_t hold_reason;
    int32_t action_gate;
    int32_t failure_attribution;
    int32_t active_stage_index;
    int32_t num_stages;
    int32_t completed_stages;
    int32_t active_obstacle_type;
    int32_t mission_completed;
    double vx_cmd;
    double vy_cmd;
    double wz_cmd;
    int32_t active_target_locked;
    double active_anchor_odom[3];
    double active_axis_yaw_odom;
    double active_stage_elapsed_s;
    double rel_odom_pos_std_m;
    double rel_odom_yaw_std_rad;
    int32_t trigger_ready;
    int32_t cliff_guard_active;
} qnc_mission_output_t;

const char* qnc_status_to_string(int32_t status);
const char* qnc_tracker_status_to_string(int32_t tracker_status);
const char* qnc_evidence_status_to_string(int32_t evidence_status);
const char* qnc_bridge_reject_reason_to_string(int32_t reject_reason);
const char* qnc_track_state_to_string(int32_t track_state);
const char* qnc_fsm_state_to_string(int32_t fsm_state);
const char* qnc_hold_reason_to_string(int32_t hold_reason);
const char* qnc_obstacle_type_to_string(int32_t obstacle_type);
const char* qnc_action_gate_label_to_string(int32_t action_gate);
const char* qnc_mission_state_to_string(int32_t mission_state);
const char* qnc_mission_failure_attribution_to_string(int32_t attr);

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
size_t quad_nav_bridge_fsm_config_size(void);
size_t quad_nav_bridge_deck_obs_size(void);
size_t quad_nav_bridge_fsm_output_size(void);
size_t quad_nav_pole_slalom_detector_config_size(void);
size_t quad_nav_pole_slalom_detection_size(void);
size_t quad_nav_pole_slalom_fsm_config_size(void);
size_t quad_nav_pole_slalom_fsm_output_size(void);
size_t quad_nav_ramp_stairs_detector_config_size(void);
size_t quad_nav_ramp_stairs_detection_size(void);
size_t quad_nav_ramp_stairs_fsm_config_size(void);
size_t quad_nav_ramp_stairs_fsm_output_size(void);
size_t quad_nav_rough_pit_detector_config_size(void);
size_t quad_nav_rough_pit_detection_size(void);
size_t quad_nav_rough_pit_fsm_config_size(void);
size_t quad_nav_rough_pit_fsm_output_size(void);
size_t quad_nav_ext_obstacle_detector_config_size(void);
size_t quad_nav_ext_obstacle_detection_size(void);
size_t quad_nav_mission_stage_spec_size(void);
size_t quad_nav_mission_course_config_size(void);
size_t quad_nav_mission_stage_log_size(void);
size_t quad_nav_mission_output_size(void);
size_t quad_nav_action_request_size(void);
size_t quad_nav_action_feedback_size(void);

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
int32_t qnc_default_path_tracker_config_checked(qnc_path_tracker_config_t* out_cfg, uint32_t out_size);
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

// Stage 5: Single-stage autonomous BridgeSkillFSM, clearance gate & blind-zone handover
void qnc_default_bridge_fsm_config(qnc_bridge_fsm_config_t* out_cfg);
int32_t qnc_default_bridge_fsm_config_checked(qnc_bridge_fsm_config_t* out_cfg, uint32_t out_size);
qnc_bridge_fsm_t* qnc_bridge_fsm_create(const qnc_bridge_fsm_config_t* cfg);
void qnc_bridge_fsm_destroy(qnc_bridge_fsm_t* fsm);
void qnc_bridge_fsm_reset(qnc_bridge_fsm_t* fsm);
int32_t qnc_bridge_fsm_configure(
    qnc_bridge_fsm_t* fsm,
    const qnc_bridge_fsm_config_t* cfg);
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
    qnc_bridge_deck_obs_t* out_obs);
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
    qnc_bridge_fsm_output_t* out_fsm);
int32_t qnc_bridge_fsm_get_active_path(
    const qnc_bridge_fsm_t* fsm,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length);

// Stage 6 C ABI v8: Multi-obstacle detectors, skills & MissionManager
void qnc_default_pole_slalom_detector_config(qnc_pole_slalom_detector_config_t* out_cfg);
qnc_pole_slalom_detector_t* qnc_pole_slalom_detector_create(const qnc_pole_slalom_detector_config_t* cfg);
void qnc_pole_slalom_detector_destroy(qnc_pole_slalom_detector_t* det);
void qnc_pole_slalom_detector_reset(qnc_pole_slalom_detector_t* det);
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
    qnc_pole_slalom_detection_t* out_det);

void qnc_default_pole_slalom_fsm_config(qnc_pole_slalom_fsm_config_t* out_cfg);
qnc_pole_slalom_fsm_t* qnc_pole_slalom_fsm_create(const qnc_pole_slalom_fsm_config_t* cfg);
void qnc_pole_slalom_fsm_destroy(qnc_pole_slalom_fsm_t* fsm);
void qnc_pole_slalom_fsm_reset(qnc_pole_slalom_fsm_t* fsm);
int32_t qnc_pole_slalom_fsm_step(
    qnc_pole_slalom_fsm_t* fsm,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    const qnc_pole_slalom_detection_t* det_opt,
    qnc_pole_slalom_fsm_output_t* out_fsm);

void qnc_default_ramp_stairs_detector_config(qnc_ramp_stairs_detector_config_t* out_cfg);
qnc_ramp_stairs_detector_t* qnc_ramp_stairs_detector_create(const qnc_ramp_stairs_detector_config_t* cfg);
void qnc_ramp_stairs_detector_destroy(qnc_ramp_stairs_detector_t* det);
void qnc_ramp_stairs_detector_reset(qnc_ramp_stairs_detector_t* det);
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
    qnc_ramp_stairs_detection_t* out_det);

void qnc_default_ramp_stairs_fsm_config(qnc_ramp_stairs_fsm_config_t* out_cfg);
qnc_ramp_stairs_fsm_t* qnc_ramp_stairs_fsm_create(const qnc_ramp_stairs_fsm_config_t* cfg);
void qnc_ramp_stairs_fsm_destroy(qnc_ramp_stairs_fsm_t* fsm);
void qnc_ramp_stairs_fsm_reset(qnc_ramp_stairs_fsm_t* fsm);
int32_t qnc_ramp_stairs_fsm_step(
    qnc_ramp_stairs_fsm_t* fsm,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    const qnc_ramp_stairs_detection_t* det_opt,
    qnc_ramp_stairs_fsm_output_t* out_fsm);

void qnc_default_rough_pit_detector_config(qnc_rough_pit_detector_config_t* out_cfg);
qnc_rough_pit_detector_t* qnc_rough_pit_detector_create(const qnc_rough_pit_detector_config_t* cfg);
void qnc_rough_pit_detector_destroy(qnc_rough_pit_detector_t* det);
void qnc_rough_pit_detector_reset(qnc_rough_pit_detector_t* det);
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
    qnc_rough_pit_detection_t* out_det);

/* Optional diagnostics of the last successful detect. All coordinates in B_g.
 * Kept separate so ABI 12 callers retain their original detection layout. */
typedef struct qnc_rough_pit_geometry_t {
    uint32_t struct_size;
    int32_t entrance_front_edge_valid;
    int32_t corridor_valid;
    int32_t corridor_dual_sided;
    double corridor_point_bg[2];
    double corridor_yaw_bg;
    double corridor_width_m;
    int32_t far_dropoff_valid;
    double far_dropoff_bg[2];
} qnc_rough_pit_geometry_t;
int32_t qnc_rough_pit_detector_geometry(
    const qnc_rough_pit_detector_t* det, qnc_rough_pit_geometry_t* geometry);

void qnc_default_rough_pit_fsm_config(qnc_rough_pit_fsm_config_t* out_cfg);
qnc_rough_pit_fsm_t* qnc_rough_pit_fsm_create(const qnc_rough_pit_fsm_config_t* cfg);
void qnc_rough_pit_fsm_destroy(qnc_rough_pit_fsm_t* fsm);
void qnc_rough_pit_fsm_reset(qnc_rough_pit_fsm_t* fsm);
int32_t qnc_rough_pit_fsm_step(
    qnc_rough_pit_fsm_t* fsm,
    double sim_time_s,
    const qnc_leg_odom_state_t* odom_state,
    double odom_age_s,
    const double q_joints[12],
    const qnc_rough_pit_detection_t* det_opt,
    qnc_rough_pit_fsm_output_t* out_fsm);

void qnc_default_ext_obstacle_detector_config(qnc_ext_obstacle_detector_config_t* out_cfg);
qnc_ext_obstacle_detector_t* qnc_ext_obstacle_detector_create(const qnc_ext_obstacle_detector_config_t* cfg);
void qnc_ext_obstacle_detector_destroy(qnc_ext_obstacle_detector_t* det);
void qnc_ext_obstacle_detector_reset(qnc_ext_obstacle_detector_t* det);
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
    qnc_ext_obstacle_detection_t* out_det);

void qnc_default_mission_course_config(qnc_mission_course_config_t* out_cfg);
qnc_mission_manager_t* qnc_mission_manager_create(const qnc_mission_course_config_t* cfg);
// Optional stage 7 mode on a fresh handle. Existing ABI v8 layouts are unchanged.
int32_t qnc_mission_enable_relay(qnc_mission_manager_t* mgr, const char* route_json, int32_t mode);
int32_t qnc_mission_relay_report(const qnc_mission_manager_t* mgr, char* buffer, uint32_t capacity);
void qnc_mission_manager_destroy(qnc_mission_manager_t* mgr);
void qnc_mission_manager_reset(qnc_mission_manager_t* mgr);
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
    qnc_mission_output_t* out_mission);
int32_t qnc_mission_manager_get_stage_log(
    const qnc_mission_manager_t* mgr,
    int32_t stage_index,
    qnc_mission_stage_log_t* out_log);
int32_t qnc_mission_manager_get_active_path(
    const qnc_mission_manager_t* mgr,
    qnc_path_point_2d_t* out_pts,
    uint64_t capacity,
    uint64_t* out_count,
    double* out_total_length);
int32_t qnc_mission_manager_get_action_request(
    const qnc_mission_manager_t* mgr,
    qnc_action_request_t* out_req);
int32_t qnc_mission_manager_set_action_feedback(
    qnc_mission_manager_t* mgr,
    const qnc_action_feedback_t* fb);
int32_t qnc_mission_manager_get_pole_slalom_output(
    const qnc_mission_manager_t* mgr,
    qnc_pole_slalom_fsm_output_t* out_fsm);

/* =========================================================================
 * Unified Observable-DOF Obstacle Relocalizer (map -> odom) C API (additive)
 * ========================================================================= */
typedef struct qnc_obstacle_relocalizer_t qnc_obstacle_relocalizer_t;

typedef struct qnc_obstacle_reloc_config_t {
    uint32_t struct_size;
    double min_odom_confidence;
    int32_t min_stance_legs;
    double max_lin_speed_m_s;
    double max_ang_speed_rad_s;
    double max_tilt_rad;
    double min_det_confidence;
    double max_fit_rms_m;
    int32_t min_consistent_votes;
    double max_vote_span_s;
    double frame_consist_pos_m;
    double frame_consist_yaw_deg;
    double max_drift_pos_m;
    double max_drift_yaw_deg;
    double min_commit_pos_m;
    double min_commit_yaw_deg;
} qnc_obstacle_reloc_config_t;

typedef struct qnc_obstacle_reloc_obs_t {
    uint32_t struct_size;
    double sim_time_s;
    int32_t landmark_id;
    int32_t dof_mode;  /* 0 = Full 3-DOF (x,y,yaw), 1 = Observable 2-DOF (lon, yaw) */
    double feature_odom[3];  /* x, y, yaw */
    double prior_map[3];     /* x, y, yaw */
    double det_confidence;
    double fit_rms_m;
} qnc_obstacle_reloc_obs_t;

typedef struct qnc_obstacle_reloc_result_t {
    uint32_t struct_size;
    int32_t status;
    int32_t applied;
    int32_t dof_mode;
    int32_t landmark_id;
    int32_t pending_votes;
    int32_t required_votes;
    double T_map_odom[3];  /* x, y, yaw */
    double map_body[3];    /* x, y, yaw */
    double delta_pos_m;
    double delta_yaw_rad;
    double delta_x_m;
    double delta_y_m;
} qnc_obstacle_reloc_result_t;

uint32_t quad_nav_obstacle_reloc_config_size(void);
uint32_t quad_nav_obstacle_reloc_obs_size(void);
uint32_t quad_nav_obstacle_reloc_result_size(void);

void qnc_default_obstacle_reloc_config(qnc_obstacle_reloc_config_t* out_cfg);
qnc_obstacle_relocalizer_t* qnc_obstacle_relocalizer_create(const qnc_obstacle_reloc_config_t* cfg);
void qnc_obstacle_relocalizer_destroy(qnc_obstacle_relocalizer_t* reloc);
void qnc_obstacle_relocalizer_reset(qnc_obstacle_relocalizer_t* reloc, double tx, double ty, double tyaw);
void qnc_obstacle_relocalizer_set_map_odom(qnc_obstacle_relocalizer_t* reloc, double tx, double ty, double tyaw);
void qnc_obstacle_relocalizer_clear_votes(qnc_obstacle_relocalizer_t* reloc);
int32_t qnc_obstacle_relocalizer_get_map_odom(const qnc_obstacle_relocalizer_t* reloc, double out_pose[3]);
int32_t qnc_obstacle_relocalizer_observe(
    qnc_obstacle_relocalizer_t* reloc,
    const qnc_obstacle_reloc_obs_t* obs,
    const qnc_leg_odom_state_t* odom_state,
    qnc_obstacle_reloc_result_t* out_res);

#ifdef __cplusplus
}
#endif
