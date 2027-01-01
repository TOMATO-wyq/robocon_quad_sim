"""
C++17 核心库 (libquad_nav_core_c.so) 的零拷贝 ctypes 绑定与纯 NumPy 参考实现。
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from .types import (
    DepthFrame,
    ImuSample,
    JointSample,
    LegOdomConfig,
    LegOdomHealth,
    LegOdomState,
    PointCloudConfig,
    PointCloudResult,
    ProprioPacket,
    make_readonly_copy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIB_PATH = REPO_ROOT / "cpp" / "quad_nav_core" / "build" / "libquad_nav_core_c.so"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_cpp_core.sh"
EXPECTED_ABI_VERSION = 12


class _QncPointCloudConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("min_depth_m", ctypes.c_float),
        ("max_depth_m", ctypes.c_float),
        ("stride", ctypes.c_int32),
        ("enable_roi_crop", ctypes.c_int32),
        ("roi_min", ctypes.c_float * 3),
        ("roi_max", ctypes.c_float * 3),
        ("enable_self_mask", ctypes.c_int32),
        ("self_mask_min", ctypes.c_float * 3),
        ("self_mask_max", ctypes.c_float * 3),
        ("enable_voxel_downsample", ctypes.c_int32),
        ("voxel_size_m", ctypes.c_double),
    ]


class _QncProjectionStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("valid_pixel_count", ctypes.c_uint64),
        ("filtered_self_mask_count", ctypes.c_uint64),
        ("filtered_roi_count", ctypes.c_uint64),
        ("num_points_base_link", ctypes.c_uint64),
        ("num_points_base_gravity", ctypes.c_uint64),
        ("roll_rad", ctypes.c_double),
        ("pitch_rad", ctypes.c_double),
    ]


class _QncProprioPacket(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("gyro_body", ctypes.c_double * 3),
        ("acc_body", ctypes.c_double * 3),
        ("q", ctypes.c_double * 12),
        ("dq", ctypes.c_double * 12),
    ]


class _QncLegOdomConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("gravity_m_s2", ctypes.c_double),
        ("foot_radius_m", ctypes.c_double),
        ("max_dt_s", ctypes.c_double),
        ("gyro_noise_rad_s", ctypes.c_double),
        ("acc_noise_m_s2", ctypes.c_double),
        ("gyro_bias_rw_rad_s2", ctypes.c_double),
        ("acc_bias_rw_m_s3", ctypes.c_double),
        ("leg_vel_noise_xy_m_s", ctypes.c_double),
        ("leg_vel_noise_z_m_s", ctypes.c_double),
        ("gravity_dir_noise", ctypes.c_double),
        ("gravity_acc_gate_m_s2", ctypes.c_double),
        ("stance_height_sigma_m", ctypes.c_double),
        ("stance_vz_sigma_m_s", ctypes.c_double),
        ("stance_innov_sigma_m_s", ctypes.c_double),
        ("stance_prob_min_update", ctypes.c_double),
        ("stance_alpha_up", ctypes.c_double),
        ("stance_alpha_down", ctypes.c_double),
        ("leg_min_z_grav_m", ctypes.c_double),
        ("freefall_acc_min_m_s2", ctypes.c_double),
        ("freefall_acc_max_m_s2", ctypes.c_double),
        ("huber_threshold_sigma", ctypes.c_double),
        ("reject_threshold_sigma", ctypes.c_double),
        ("zupt_dq_max_rad_s", ctypes.c_double),
        ("zupt_gyro_max_rad_s", ctypes.c_double),
        ("zupt_acc_dev_m_s2", ctypes.c_double),
        ("zupt_vel_noise_m_s", ctypes.c_double),
        ("zupt_gyro_bias_noise_rad_s", ctypes.c_double),
        ("zupt_min_steps", ctypes.c_int32),
        ("foot_z_anchor_noise_m", ctypes.c_double),
        ("foot_z_anchor_prob_thresh", ctypes.c_double),
        ("no_support_vel_noise_scale", ctypes.c_double),
        ("no_support_pos_noise_m_s", ctypes.c_double),
    ]


class _QncLegOdomState(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("initialized", ctypes.c_int32),
        ("health", ctypes.c_int32),
        ("confidence", ctypes.c_double),
        ("pos_odom", ctypes.c_double * 3),
        ("quat_odom_body_wxyz", ctypes.c_double * 4),
        ("vel_odom", ctypes.c_double * 3),
        ("vel_body", ctypes.c_double * 3),
        ("ang_vel_body", ctypes.c_double * 3),
        ("gyro_bias", ctypes.c_double * 3),
        ("acc_bias", ctypes.c_double * 3),
        ("pose_cov_6x6", ctypes.c_double * 36),
        ("twist_cov_6x6", ctypes.c_double * 36),
        ("stance_prob", ctypes.c_double * 4),
        ("active_stance_legs", ctypes.c_int32),
        ("zupt_active", ctypes.c_int32),
    ]


class _QncPathPoint2D(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("s", ctypes.c_double),
        ("tangent_yaw", ctypes.c_double),
        ("heading_yaw", ctypes.c_double),
        ("curvature", ctypes.c_double),
    ]


class _QncQuinticSCurveConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("start_x", ctypes.c_double),
        ("start_y", ctypes.c_double),
        ("longitudinal_length_m", ctypes.c_double),
        ("lateral_offset_m", ctypes.c_double),
        ("frame_yaw_rad", ctypes.c_double),
        ("ds_m", ctypes.c_double),
        ("nominal_vx_m_s", ctypes.c_double),
        ("max_lateral_vel_m_s", ctypes.c_double),
        ("keep_heading_aligned_to_frame", ctypes.c_int32),
        ("start_heading_rad", ctypes.c_double),
        ("end_heading_rad", ctypes.c_double),
    ]


class _QncPathTrackerConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("cruise_speed_m_s", ctypes.c_double),
        ("min_approach_speed_m_s", ctypes.c_double),
        ("decel_m_s2", ctypes.c_double),
        ("max_lat_accel_m_s2", ctypes.c_double),
        ("max_vy_ff_m_s", ctypes.c_double),
        ("lookahead_min_m", ctypes.c_double),
        ("lookahead_max_m", ctypes.c_double),
        ("lookahead_vel_gain_s", ctypes.c_double),
        ("proj_search_window_m", ctypes.c_double),
        ("kp_xy", ctypes.c_double),
        ("kd_xy", ctypes.c_double),
        ("ki_xy", ctypes.c_double),
        ("max_int_xy_m_s", ctypes.c_double),
        ("kp_yaw", ctypes.c_double),
        ("kd_yaw", ctypes.c_double),
        ("ki_yaw", ctypes.c_double),
        ("max_int_yaw_rad_s", ctypes.c_double),
        ("vx_bias_comp_m_s", ctypes.c_double),
        ("vy_bias_comp_m_s", ctypes.c_double),
        ("wz_bias_comp_rad_s", ctypes.c_double),
        ("min_active_cmd_norm", ctypes.c_double),
        ("max_vx_fwd_m_s", ctypes.c_double),
        ("max_vx_bwd_m_s", ctypes.c_double),
        ("max_vy_m_s", ctypes.c_double),
        ("max_wz_rad_s", ctypes.c_double),
        ("max_ax_m_s2", ctypes.c_double),
        ("max_ay_m_s2", ctypes.c_double),
        ("max_awz_rad_s2", ctypes.c_double),
        ("goal_pos_tol_m", ctypes.c_double),
        ("goal_yaw_tol_rad", ctypes.c_double),
        ("brake_lead_time_s", ctypes.c_double),
        ("min_confidence", ctypes.c_double),
        ("odom_timeout_s", ctypes.c_double),
        ("max_dt_s", ctypes.c_double),
        ("max_tilt_slow_rad", ctypes.c_double),
        ("max_tilt_stop_rad", ctypes.c_double),
        ("brief_flight_max_ticks", ctypes.c_int32),
        ("brief_flight_min_speed_m_s", ctypes.c_double),
    ]


class _QncTrackerOutput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("vx_cmd", ctypes.c_double),
        ("vy_cmd", ctypes.c_double),
        ("wz_cmd", ctypes.c_double),
        ("reached", ctypes.c_int32),
        ("saturated", ctypes.c_int32),
        ("tracker_status", ctypes.c_int32),
        ("s_proj", ctypes.c_double),
        ("s_remaining", ctypes.c_double),
        ("cross_track_error_m", ctypes.c_double),
        ("heading_error_rad", ctypes.c_double),
        ("dist_to_goal_m", ctypes.c_double),
        ("ref_x", ctypes.c_double),
        ("ref_y", ctypes.c_double),
        ("ref_heading_rad", ctypes.c_double),
        ("ref_speed_m_s", ctypes.c_double),
    ]


class _QncBridgeDetectorConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("min_depth_m", ctypes.c_float),
        ("max_depth_m", ctypes.c_float),
        ("enable_self_mask", ctypes.c_int32),
        ("self_mask_min", ctypes.c_float * 3),
        ("self_mask_max", ctypes.c_float * 3),
        ("foot_support_z_bg_m", ctypes.c_double),
        ("foot_support_window_m", ctypes.c_double),
        ("max_ground_tilt_deg", ctypes.c_double),
        ("ground_ransac_thresh_m", ctypes.c_double),
        ("ground_ransac_iters", ctypes.c_int32),
        ("min_ground_inliers", ctypes.c_int32),
        ("max_plane_layers", ctypes.c_int32),
        ("roi_x_min_m", ctypes.c_double),
        ("roi_x_max_m", ctypes.c_double),
        ("roi_y_abs_max_m", ctypes.c_double),
        ("roi_h_min_m", ctypes.c_double),
        ("roi_h_max_m", ctypes.c_double),
        ("nominal_width_m", ctypes.c_double),
        ("width_min_m", ctypes.c_double),
        ("width_max_m", ctypes.c_double),
        ("nominal_height_m", ctypes.c_double),
        ("height_min_m", ctypes.c_double),
        ("height_max_m", ctypes.c_double),
        ("length_min_m", ctypes.c_double),
        ("length_max_m", ctypes.c_double),
        ("min_covisible_length_m", ctypes.c_double),
        ("max_edge_parallel_err_deg", ctypes.c_double),
        ("max_width_fluctuation_m", ctypes.c_double),
        ("min_component_points", ctypes.c_int32),
        ("min_visible_area_m2", ctypes.c_double),
        ("max_plane_tilt_deg", ctypes.c_double),
        ("max_plane_rms_m", ctypes.c_double),
        ("min_plane_inlier_ratio", ctypes.c_double),
        ("pixel_normal_max_tilt_deg", ctypes.c_double),
        ("slice_step_m", ctypes.c_double),
        ("dropoff_min_height_diff_m", ctypes.c_double),
        ("dropoff_strip_inner_m", ctypes.c_double),
        ("dropoff_strip_outer_m", ctypes.c_double),
        ("min_side_dropoff_ratio", ctypes.c_double),
        ("min_side_dropoff_slices", ctypes.c_int32),
        ("max_side_high_cont_ratio", ctypes.c_double),
        ("approach_corridor_min_m", ctypes.c_double),
        ("approach_corridor_max_m", ctypes.c_double),
        ("min_approach_ground_points", ctypes.c_int32),
        ("min_interior_continuity_ratio", ctypes.c_double),
        ("exit_range_margin_m", ctypes.c_double),
        ("exit_fov_margin_px", ctypes.c_int32),
        ("exit_check_dist_m", ctypes.c_double),
        ("min_exit_ground_points", ctypes.c_int32),
    ]


class _QncBridgeDetection(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("is_duplicate_frame", ctypes.c_int32),
        ("verdict", ctypes.c_int32),
        ("bridge_vs_platform_status", ctypes.c_int32),
        ("reject_reason", ctypes.c_int32),
        ("entrance_bg", ctypes.c_double * 3),
        ("axis_yaw_bg", ctypes.c_double),
        ("R_bg_b", ctypes.c_double * 9),
        ("width_m", ctypes.c_double),
        ("height_m", ctypes.c_double),
        ("length_known", ctypes.c_int32),
        ("length_m", ctypes.c_double),
        ("covisible_length_m", ctypes.c_double),
        ("plane_rms_m", ctypes.c_double),
        ("plane_inlier_ratio", ctypes.c_double),
        ("plane_tilt_deg", ctypes.c_double),
        ("edge_parallel_err_deg", ctypes.c_double),
        ("width_fluctuation_m", ctypes.c_double),
        ("visible_area_m2", ctypes.c_double),
        ("inlier_point_count", ctypes.c_int32),
        ("left_dropoff_ratio", ctypes.c_double),
        ("right_dropoff_ratio", ctypes.c_double),
        ("left_high_cont_ratio", ctypes.c_double),
        ("right_high_cont_ratio", ctypes.c_double),
        ("approach_ground_ratio", ctypes.c_double),
        ("interior_continuity_ratio", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("has_ground_plane", ctypes.c_int32),
        ("ground_z_bg", ctypes.c_double),
        ("ground_tilt_deg", ctypes.c_double),
        ("negative_height_points", ctypes.c_int32),
        ("left_edge_start_bg", ctypes.c_double * 2),
        ("left_edge_end_bg", ctypes.c_double * 2),
        ("right_edge_start_bg", ctypes.c_double * 2),
        ("right_edge_end_bg", ctypes.c_double * 2),
        ("entrance_left_bg", ctypes.c_double * 2),
        ("entrance_right_bg", ctypes.c_double * 2),
    ]


class _QncObstacleTrackConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("window_size", ctypes.c_int32),
        ("min_consistent_votes", ctypes.c_int32),
        ("max_pos_innov_m", ctypes.c_double),
        ("max_z_innov_m", ctypes.c_double),
        ("max_yaw_innov_deg", ctypes.c_double),
        ("max_width_innov_m", ctypes.c_double),
        ("max_height_innov_m", ctypes.c_double),
        ("max_odom_pos_var_m2", ctypes.c_double),
        ("max_odom_yaw_var_rad2", ctypes.c_double),
        ("min_odom_confidence", ctypes.c_double),
        ("max_odom_age_s", ctypes.c_double),
        ("smooth_alpha_pos", ctypes.c_double),
        ("smooth_alpha_yaw", ctypes.c_double),
        ("smooth_alpha_dim", ctypes.c_double),
        ("approach_offset_a_m", ctypes.c_double),
        ("min_length_votes", ctypes.c_int32),
        ("max_tentative_misses", ctypes.c_int32),
        ("max_locked_misses", ctypes.c_int32),
        ("odom_buffer_capacity", ctypes.c_int32),
    ]


class _QncBridgeTrackState(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("track_id", ctypes.c_int32),
        ("state", ctypes.c_int32),
        ("is_locked", ctypes.c_int32),
        ("is_duplicate_frame", ctypes.c_int32),
        ("last_update_time_s", ctypes.c_double),
        ("entrance_odom", ctypes.c_double * 3),
        ("axis_yaw_odom", ctypes.c_double),
        ("entrance_bg_pred", ctypes.c_double * 3),
        ("axis_yaw_bg_pred", ctypes.c_double),
        ("width_m", ctypes.c_double),
        ("height_m", ctypes.c_double),
        ("length_known", ctypes.c_int32),
        ("length_m", ctypes.c_double),
        ("consistent_votes", ctypes.c_int32),
        ("window_count", ctypes.c_int32),
        ("total_hits", ctypes.c_int32),
        ("consecutive_misses", ctypes.c_int32),
        ("last_pos_innov_m", ctypes.c_double),
        ("last_yaw_innov_deg", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("p1_valid", ctypes.c_int32),
        ("p1_odom", ctypes.c_double * 3),
        ("p1_bg", ctypes.c_double * 3),
        ("p2_valid", ctypes.c_int32),
        ("p2_odom", ctypes.c_double * 3),
        ("p2_bg", ctypes.c_double * 3),
        ("p3_valid", ctypes.c_int32),
        ("p3_odom", ctypes.c_double * 3),
        ("p3_bg", ctypes.c_double * 3),
        ("p4_valid", ctypes.c_int32),
        ("p4_odom", ctypes.c_double * 3),
        ("p4_bg", ctypes.c_double * 3),
    ]


class _QncBridgeFsmConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("search_speed_m_s", ctypes.c_double),
        ("search_step_m", ctypes.c_double),
        ("search_max_dist_m", ctypes.c_double),
        ("approach_offset_a_m", ctypes.c_double),
        ("pre_entry_gate_dist_m", ctypes.c_double),
        ("min_pre_entry_standoff_m", ctypes.c_double),
        ("align_lat_tol_m", ctypes.c_double),
        ("align_yaw_tol_rad", ctypes.c_double),
        ("align_speed_m_s", ctypes.c_double),
        ("max_align_time_s", ctypes.c_double),
        ("cross_speed_m_s", ctypes.c_double),
        ("verify_speed_m_s", ctypes.c_double),
        ("exit_clear_target_extra_m", ctypes.c_double),
        ("path_ds_m", ctypes.c_double),
        ("default_bridge_length_m", ctypes.c_double),
        ("default_bridge_width_m", ctypes.c_double),
        ("foot_radius_m", ctypes.c_double),
        ("foot_contact_pad_m", ctypes.c_double),
        ("foot_swing_margin_m", ctypes.c_double),
        ("tracking_margin_m", ctypes.c_double),
        ("cov_sigma_mult", ctypes.c_double),
        ("lock_lat_std_m", ctypes.c_double),
        ("lock_yaw_std_rad", ctypes.c_double),
        ("min_clearance_margin_m", ctypes.c_double),
        ("default_blind_dist_m", ctypes.c_double),
        ("max_brake_decel_m_s2", ctypes.c_double),
        ("brake_lead_time_s", ctypes.c_double),
        ("min_support_runway_m", ctypes.c_double),
        ("reproject_pos_thresh_m", ctypes.c_double),
        ("reproject_yaw_thresh_deg", ctypes.c_double),
        ("entrance_freeze_dist_m", ctypes.c_double),
        ("exit_freeze_dist_m", ctypes.c_double),
        ("far_edge_alpha_lat", ctypes.c_double),
        ("far_edge_alpha_yaw", ctypes.c_double),
        ("far_edge_max_lat_innov_m", ctypes.c_double),
        ("far_edge_max_yaw_innov_deg", ctypes.c_double),
        ("exit_alpha_lon", ctypes.c_double),
        ("exit_max_lon_innov_m", ctypes.c_double),
        ("min_exit_obs_votes", ctypes.c_int32),
        ("blind_window_start_m", ctypes.c_double),
        ("max_early_vision_loss_frames", ctypes.c_int32),
        ("early_vision_timeout_s", ctypes.c_double),
        ("allow_reacquire", ctypes.c_int32),
        ("max_reacquire_attempts", ctypes.c_int32),
        ("max_blind_dist_m", ctypes.c_double),
        ("max_blind_time_s", ctypes.c_double),
        ("max_blind_pos_std_m", ctypes.c_double),
        ("max_blind_yaw_std_rad", ctypes.c_double),
        ("min_odom_confidence_align", ctypes.c_double),
        ("min_odom_confidence_cross", ctypes.c_double),
        ("max_low_conf_cross_ticks", ctypes.c_int32),
        ("odom_timeout_s", ctypes.c_double),
        ("max_tilt_stop_rad", ctypes.c_double),
        ("rear_foot_clear_margin_m", ctypes.c_double),
        ("verify_max_tilt_rad", ctypes.c_double),
        ("verify_max_speed_m_s", ctypes.c_double),
        ("verify_max_wz_rad_s", ctypes.c_double),
        ("verify_settle_ticks", ctypes.c_int32),
        ("align_flythrough_ext_m", ctypes.c_double),
        ("verify_enter_before_exit_m", ctypes.c_double),
        ("tracker", _QncPathTrackerConfig),
    ]


class _QncBridgeDeckObs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("valid_frame", ctypes.c_int32),
        ("valid_depth_ratio", ctypes.c_double),
        ("deck_visible", ctypes.c_int32),
        ("lateral_center_bg_m", ctypes.c_double),
        ("deck_yaw_bg_rad", ctypes.c_double),
        ("measured_width_m", ctypes.c_double),
        ("deck_x_min_bg_m", ctypes.c_double),
        ("deck_x_max_bg_m", ctypes.c_double),
        ("exit_edge_visible", ctypes.c_int32),
        ("exit_pos_bg", ctypes.c_double * 3),
        ("confidence", ctypes.c_double),
    ]


class _QncBridgeFsmOutput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("state", ctypes.c_int32),
        ("hold_reason", ctypes.c_int32),
        ("vx_cmd", ctypes.c_double),
        ("vy_cmd", ctypes.c_double),
        ("wz_cmd", ctypes.c_double),
        ("entrance_frozen", ctypes.c_int32),
        ("exit_locked", ctypes.c_int32),
        ("exit_frozen", ctypes.c_int32),
        ("blind_mode_active", ctypes.c_int32),
        ("clearance_gate_passed", ctypes.c_int32),
        ("all_feet_cleared_exit", ctypes.c_int32),
        ("skill_completed", ctypes.c_int32),
        ("plan_version", ctypes.c_int32),
        ("exit_obs_votes", ctypes.c_int32),
        ("early_vision_loss_count", ctypes.c_int32),
        ("bridge_width_m", ctypes.c_double),
        ("bridge_length_m", ctypes.c_double),
        ("bridge_axis_yaw_odom", ctypes.c_double),
        ("p1_odom", ctypes.c_double * 3),
        ("p2_odom", ctypes.c_double * 3),
        ("p4_odom", ctypes.c_double * 3),
        ("robot_x_in_h_m", ctypes.c_double),
        ("robot_y_in_h_m", ctypes.c_double),
        ("robot_yaw_in_h_rad", ctypes.c_double),
        ("measured_foot_half_width_m", ctypes.c_double),
        ("clearance_required_m", ctypes.c_double),
        ("clearance_available_m", ctypes.c_double),
        ("clearance_margin_m", ctypes.c_double),
        ("brake_dist_m", ctypes.c_double),
        ("blind_dist_m", ctypes.c_double),
        ("blind_time_s", ctypes.c_double),
        ("odom_pos_std_m", ctypes.c_double),
        ("odom_yaw_std_rad", ctypes.c_double),
        ("rear_foot_min_s_past_exit_m", ctypes.c_double),
        ("foot_pos_odom", ctypes.c_double * 12),
        ("foot_s_in_h", ctypes.c_double * 4),
        ("foot_t_in_h", ctypes.c_double * 4),
        ("tracker_out", _QncTrackerOutput),
    ]


class _QncPoleSlalomDetectorConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("min_depth_m", ctypes.c_float),
        ("max_depth_m", ctypes.c_float),
        ("roi_x_min_m", ctypes.c_double),
        ("roi_x_max_m", ctypes.c_double),
        ("roi_y_abs_max_m", ctypes.c_double),
        ("nominal_radius_m", ctypes.c_double),
        ("radius_min_m", ctypes.c_double),
        ("radius_max_m", ctypes.c_double),
        ("height_min_m", ctypes.c_double),
        ("height_max_m", ctypes.c_double),
        ("slice_h_min_m", ctypes.c_double),
        ("max_cluster_span_m", ctypes.c_double),
        ("max_circle_rms_m", ctypes.c_double),
        ("min_arc_span_deg", ctypes.c_double),
        ("min_pole_points", ctypes.c_int32),
        ("far_pole_dist_m", ctypes.c_double),
        ("min_pole_points_far", ctypes.c_int32),
        ("min_arc_span_far_deg", ctypes.c_double),
        ("far_chord_min_m", ctypes.c_double),
        ("far_chord_max_m", ctypes.c_double),
        ("isolation_inner_r_m", ctypes.c_double),
        ("isolation_outer_r_m", ctypes.c_double),
        ("max_isolation_elev_points", ctypes.c_int32),
        ("nominal_pitch_m", ctypes.c_double),
        ("pitch_min_m", ctypes.c_double),
        ("pitch_max_m", ctypes.c_double),
        ("corner_angle_tol_deg", ctypes.c_double),
        ("collinear_angle_tol_deg", ctypes.c_double),
        ("min_poles_for_pass", ctypes.c_int32),
        ("required_circle_offset_m", ctypes.c_double),
        ("required_circle_radius_m", ctypes.c_double),
        ("long_arm_pole_count", ctypes.c_int32),
        ("short_arm_pole_count", ctypes.c_int32),
    ]


class _QncPoleSlalomDetection(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("is_duplicate_frame", ctypes.c_int32),
        ("verdict", ctypes.c_int32),
        ("action_gate", ctypes.c_int32),
        ("num_poles", ctypes.c_int32),
        ("pole_centers_bg", ctypes.c_double * 24),
        ("pole_radii_m", ctypes.c_double * 12),
        ("pole_heights_m", ctypes.c_double * 12),
        ("pole_arc_deg", ctypes.c_double * 12),
        ("l_graph_valid", ctypes.c_int32),
        ("corner_detected", ctypes.c_int32),
        ("corner_pole_index", ctypes.c_int32),
        ("upstream_clear_verified", ctypes.c_int32),
        ("l_origin_bg", ctypes.c_double * 2),
        ("long_arm_yaw_bg", ctypes.c_double),
        ("short_arm_yaw_bg", ctypes.c_double),
        ("measured_pitch_m", ctypes.c_double),
        ("circles_source", ctypes.c_int32),
        ("circle_a_valid", ctypes.c_int32),
        ("circle_a_bg", ctypes.c_double * 2),
        ("circle_b_valid", ctypes.c_int32),
        ("circle_b_bg", ctypes.c_double * 2),
        ("circle_c_valid", ctypes.c_int32),
        ("circle_c_bg", ctypes.c_double * 2),
        ("R_bg_b", ctypes.c_double * 9),
        ("has_ground_plane", ctypes.c_int32),
        ("ground_z_bg", ctypes.c_double),
        ("confidence", ctypes.c_double),
    ]


class _QncPoleSlalomFsmConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("search_speed_m_s", ctypes.c_double),
        ("search_step_m", ctypes.c_double),
        ("search_max_dist_m", ctypes.c_double),
        ("slalom_cruise_speed_m_s", ctypes.c_double),
        ("slalom_lateral_offset_m", ctypes.c_double),
        ("pole_pitch_m", ctypes.c_double),
        ("required_circle_offset_m", ctypes.c_double),
        ("required_circle_hit_tol_m", ctypes.c_double),
        ("long_arm_pole_count", ctypes.c_int32),
        ("short_arm_pole_count", ctypes.c_int32),
        ("default_l_turn_sign", ctypes.c_int32),
        ("first_weave_sign", ctypes.c_int32),
        ("entry_from_short_arm", ctypes.c_int32),
        ("heading_tangent_gain", ctypes.c_double),
        ("heading_max_dev_deg", ctypes.c_double),
        ("corner_pre_yaw_dist_m", ctypes.c_double),
        ("corner_pre_yaw_deg", ctypes.c_double),
        ("pole_assoc_dist_m", ctypes.c_double),
        ("pole_ema_alpha", ctypes.c_double),
        ("min_pole_votes", ctypes.c_int32),
        ("min_confirmed_poles_to_start", ctypes.c_int32),
        ("replan_pole_shift_thresh_m", ctypes.c_double),
        ("path_ds_m", ctypes.c_double),
        ("min_odom_confidence", ctypes.c_double),
        ("odom_timeout_s", ctypes.c_double),
        ("max_tilt_stop_rad", ctypes.c_double),
        ("verify_max_tilt_rad", ctypes.c_double),
        ("verify_max_speed_m_s", ctypes.c_double),
        ("verify_settle_ticks", ctypes.c_int32),
        ("tracker", _QncPathTrackerConfig),
        ("curve_mode", ctypes.c_int32),
        ("tight_pole_radius_m", ctypes.c_double),
        ("tight_corner_radius_m", ctypes.c_double),
        ("tight_xy_smooth_sigma_m", ctypes.c_double),
        ("tight_yaw_smooth_sigma_m", ctypes.c_double),
        ("tight_heading_gain", ctypes.c_double),
        ("tight_heading_max_dev_deg", ctypes.c_double),
        ("tight_yaw_lookahead_m", ctypes.c_double),
        ("tight_cruise_speed_m_s", ctypes.c_double),
        ("tight_max_vx_fwd_m_s", ctypes.c_double),
        ("tight_max_vy_ff_m_s", ctypes.c_double),
        ("tight_max_vy_m_s", ctypes.c_double),
        ("tight_max_wz_ff_rad_s", ctypes.c_double),
        ("tight_max_wz_rad_s", ctypes.c_double),
        ("tight_max_lat_accel_m_s2", ctypes.c_double),
        ("tight_max_ax_m_s2", ctypes.c_double),
        ("tight_decel_m_s2", ctypes.c_double),
        ("tight_max_awz_plan_rad_s2", ctypes.c_double),
        ("tight_max_awz_rad_s2", ctypes.c_double),
        ("tight_entry_preturn_dist_m", ctypes.c_double),
        ("tight_entry_align_tol_deg", ctypes.c_double),
        ("tight_exit_clear_p5_dist_m", ctypes.c_double),
        ("tight_exit_realign_enabled", ctypes.c_int32),
        ("tight_circle_a_ecc_m", ctypes.c_double),
        ("tight_circle_b_ecc_m", ctypes.c_double),
        ("tight_monotone_entry", ctypes.c_int32),
        ("tight_exit_speed_m_s", ctypes.c_double),
    ]


class _QncPoleSlalomFsmOutput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("state", ctypes.c_int32),
        ("hold_reason", ctypes.c_int32),
        ("vx_cmd", ctypes.c_double),
        ("vy_cmd", ctypes.c_double),
        ("wz_cmd", ctypes.c_double),
        ("confirmed_pole_count", ctypes.c_int32),
        ("corner_observed", ctypes.c_int32),
        ("circle_a_reached", ctypes.c_int32),
        ("circle_c_reached", ctypes.c_int32),
        ("circle_b_reached", ctypes.c_int32),
        ("skill_completed", ctypes.c_int32),
        ("plan_version", ctypes.c_int32),
        ("circle_a_odom", ctypes.c_double * 2),
        ("circle_c_odom", ctypes.c_double * 2),
        ("circle_b_odom", ctypes.c_double * 2),
        ("estimated_poles_odom", ctypes.c_double * 12),
        ("tracker_out", _QncTrackerOutput),
        ("next_pole", ctypes.c_int32),
        ("approaching_a", ctypes.c_int32),
        ("turn_sign_confirmed", ctypes.c_int32),
        ("turn_sign_confirmed_time_s", ctypes.c_double),
        ("turn_sign_confirmed_next_pole", ctypes.c_int32),
        ("last_short_arm_obs_time_s", ctypes.c_double),
        ("last_short_arm_obs_dist_to_b_m", ctypes.c_double),
        ("entry_a_heading_err_deg", ctypes.c_double),
    ]


class _QncRampStairsDetectorConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("min_depth_m", ctypes.c_float),
        ("max_depth_m", ctypes.c_float),
        ("roi_x_min_m", ctypes.c_double),
        ("roi_x_max_m", ctypes.c_double),
        ("roi_y_abs_max_m", ctypes.c_double),
        ("roi_h_abs_max_m", ctypes.c_double),
        ("nominal_width_m", ctypes.c_double),
        ("width_min_m", ctypes.c_double),
        ("width_max_m", ctypes.c_double),
        ("ramp_angle_min_deg", ctypes.c_double),
        ("ramp_angle_max_deg", ctypes.c_double),
        ("ramp_max_cross_slope_deg", ctypes.c_double),
        ("ramp_max_holdout_rms_m", ctypes.c_double),
        ("ramp_min_span_m", ctypes.c_double),
        ("stair_rise_min_m", ctypes.c_double),
        ("stair_rise_max_m", ctypes.c_double),
        ("stair_tread_min_m", ctypes.c_double),
        ("stair_tread_max_m", ctypes.c_double),
        ("stair_min_levels", ctypes.c_int32),
        ("stair_max_holdout_rms_m", ctypes.c_double),
        ("mutual_exclusion_error_ratio", ctypes.c_double),
        ("min_roi_points", ctypes.c_int32),
    ]


class _QncRampStairsDetection(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("is_duplicate_frame", ctypes.c_int32),
        ("verdict", ctypes.c_int32),
        ("detected_type", ctypes.c_int32),
        ("action_gate", ctypes.c_int32),
        ("is_descending", ctypes.c_int32),
        ("entrance_bg", ctypes.c_double * 3),
        ("axis_yaw_bg", ctypes.c_double),
        ("width_m", ctypes.c_double),
        ("slope_deg", ctypes.c_double),
        ("visible_length_m", ctypes.c_double),
        ("step_count", ctypes.c_int32),
        ("step_rise_m", ctypes.c_double),
        ("step_tread_m", ctypes.c_double),
        ("ramp_holdout_rms_m", ctypes.c_double),
        ("stairs_holdout_rms_m", ctypes.c_double),
        ("holdout_error_ratio", ctypes.c_double),
        ("R_bg_b", ctypes.c_double * 9),
        ("has_ground_plane", ctypes.c_int32),
        ("ground_z_bg", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("left_edge_visible", ctypes.c_int32),
        ("right_edge_visible", ctypes.c_int32),
    ]


class _QncRampStairsFsmConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("target_type", ctypes.c_int32),
        ("expect_descending", ctypes.c_int32),
        ("search_speed_m_s", ctypes.c_double),
        ("search_step_m", ctypes.c_double),
        ("search_max_dist_m", ctypes.c_double),
        ("min_lock_votes", ctypes.c_int32),
        ("lock_pos_tol_m", ctypes.c_double),
        ("lock_yaw_tol_deg", ctypes.c_double),
        ("approach_offset_m", ctypes.c_double),
        ("align_lat_tol_m", ctypes.c_double),
        ("align_yaw_tol_rad", ctypes.c_double),
        ("align_speed_m_s", ctypes.c_double),
        ("cross_speed_ascend_m_s", ctypes.c_double),
        ("cross_speed_descend_m_s", ctypes.c_double),
        ("nominal_length_m", ctypes.c_double),
        ("exit_clear_extra_m", ctypes.c_double),
        ("rear_foot_clear_margin_m", ctypes.c_double),
        ("path_ds_m", ctypes.c_double),
        ("min_odom_confidence", ctypes.c_double),
        ("max_low_conf_ticks", ctypes.c_int32),
        ("odom_timeout_s", ctypes.c_double),
        ("max_tilt_stop_rad", ctypes.c_double),
        ("verify_max_tilt_rad", ctypes.c_double),
        ("verify_max_speed_m_s", ctypes.c_double),
        ("verify_settle_ticks", ctypes.c_int32),
        ("tracker", _QncPathTrackerConfig),
    ]


class _QncRampStairsFsmOutput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("state", ctypes.c_int32),
        ("hold_reason", ctypes.c_int32),
        ("locked_type", ctypes.c_int32),
        ("vx_cmd", ctypes.c_double),
        ("vy_cmd", ctypes.c_double),
        ("wz_cmd", ctypes.c_double),
        ("lock_votes", ctypes.c_int32),
        ("all_feet_cleared_exit", ctypes.c_int32),
        ("skill_completed", ctypes.c_int32),
        ("slope_deg", ctypes.c_double),
        ("robot_x_in_h_m", ctypes.c_double),
        ("robot_y_in_h_m", ctypes.c_double),
        ("rear_foot_min_s_past_exit_m", ctypes.c_double),
        ("entrance_odom", ctypes.c_double * 3),
        ("exit_odom", ctypes.c_double * 3),
        ("axis_yaw_odom", ctypes.c_double),
        ("tracker_out", _QncTrackerOutput),
    ]


class _QncRoughPitDetectorConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("min_depth_m", ctypes.c_float),
        ("max_depth_m", ctypes.c_float),
        ("roi_x_min_m", ctypes.c_double),
        ("roi_x_max_m", ctypes.c_double),
        ("roi_y_abs_max_m", ctypes.c_double),
        ("roi_h_min_m", ctypes.c_double),
        ("roi_h_max_m", ctypes.c_double),
        ("grid_res_m", ctypes.c_double),
        ("window_size_m", ctypes.c_double),
        ("min_window_cells", ctypes.c_int32),
        ("roughness_min_m", ctypes.c_double),
        ("roughness_max_m", ctypes.c_double),
        ("min_rough_area_m2", ctypes.c_double),
        ("min_rough_windows", ctypes.c_int32),
        ("wall_h_min_m", ctypes.c_double),
        ("wall_h_max_m", ctypes.c_double),
        ("inner_width_min_m", ctypes.c_double),
        ("inner_width_max_m", ctypes.c_double),
        ("nominal_inner_width_m", ctypes.c_double),
    ]


class _QncRoughPitGeometry(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("entrance_front_edge_valid", ctypes.c_int32),
        ("corridor_valid", ctypes.c_int32),
        ("corridor_dual_sided", ctypes.c_int32),
        ("corridor_point_bg", ctypes.c_double * 2),
        ("corridor_yaw_bg", ctypes.c_double),
        ("corridor_width_m", ctypes.c_double),
        ("far_dropoff_valid", ctypes.c_int32),
        ("far_dropoff_bg", ctypes.c_double * 2),
    ]


class _QncRoughPitDetection(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("is_duplicate_frame", ctypes.c_int32),
        ("verdict", ctypes.c_int32),
        ("action_gate", ctypes.c_int32),
        ("entrance_bg", ctypes.c_double * 3),
        ("rough_center_bg", ctypes.c_double * 2),
        ("axis_yaw_bg", ctypes.c_double),
        ("inner_width_m", ctypes.c_double),
        ("roughness_p90_p10_median_m", ctypes.c_double),
        ("roughness_p90_p10_p90_m", ctypes.c_double),
        ("rough_area_m2", ctypes.c_double),
        ("rough_window_count", ctypes.c_int32),
        ("walls_detected", ctypes.c_int32),
        ("separator_detected", ctypes.c_int32),
        ("wall_point_count", ctypes.c_int32),
        ("R_bg_b", ctypes.c_double * 9),
        ("has_ground_plane", ctypes.c_int32),
        ("ground_z_bg", ctypes.c_double),
        ("confidence", ctypes.c_double),
    ]


class _QncRoughPitFsmConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("search_speed_m_s", ctypes.c_double),
        ("search_step_m", ctypes.c_double),
        ("search_max_dist_m", ctypes.c_double),
        ("min_lock_votes", ctypes.c_int32),
        ("lock_pos_tol_m", ctypes.c_double),
        ("lock_yaw_tol_deg", ctypes.c_double),
        ("align_speed_m_s", ctypes.c_double),
        ("cross_speed_m_s", ctypes.c_double),
        ("arm1_length_m", ctypes.c_double),
        ("arm2_length_m", ctypes.c_double),
        ("l_turn_deg", ctypes.c_double),
        ("exit_clear_extra_m", ctypes.c_double),
        ("rear_foot_clear_margin_m", ctypes.c_double),
        ("path_ds_m", ctypes.c_double),
        ("min_odom_confidence", ctypes.c_double),
        ("max_low_conf_ticks", ctypes.c_int32),
        ("odom_timeout_s", ctypes.c_double),
        ("max_tilt_stop_rad", ctypes.c_double),
        ("verify_max_tilt_rad", ctypes.c_double),
        ("verify_max_speed_m_s", ctypes.c_double),
        ("verify_settle_ticks", ctypes.c_int32),
        ("tracker", _QncPathTrackerConfig),
    ]


class _QncRoughPitFsmOutput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("state", ctypes.c_int32),
        ("hold_reason", ctypes.c_int32),
        ("vx_cmd", ctypes.c_double),
        ("vy_cmd", ctypes.c_double),
        ("wz_cmd", ctypes.c_double),
        ("lock_votes", ctypes.c_int32),
        ("roughness_p90_p10_m", ctypes.c_double),
        ("all_feet_cleared_exit", ctypes.c_int32),
        ("skill_completed", ctypes.c_int32),
        ("rear_foot_min_s_past_exit_m", ctypes.c_double),
        ("entrance_odom", ctypes.c_double * 3),
        ("exit_odom", ctypes.c_double * 3),
        ("axis_yaw_odom", ctypes.c_double),
        ("exit_yaw_odom", ctypes.c_double),
        ("tracker_out", _QncTrackerOutput),
    ]


class _QncExtObstacleDetectorConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("min_depth_m", ctypes.c_float),
        ("max_depth_m", ctypes.c_float),
        ("robot_standing_height_m", ctypes.c_double),
        ("robot_crouch_height_m", ctypes.c_double),
        ("crouch_capability_enabled", ctypes.c_int32),
        ("jump_capability_enabled", ctypes.c_int32),
        ("foothold_capability_enabled", ctypes.c_int32),
        ("high_wall_width_min_m", ctypes.c_double),
        ("high_wall_width_max_m", ctypes.c_double),
        ("high_wall_height_min_m", ctypes.c_double),
        ("high_wall_height_max_m", ctypes.c_double),
        ("high_wall_min_vertical_coverage", ctypes.c_double),
        ("limit_frame_clear_width_min_m", ctypes.c_double),
        ("limit_frame_clear_width_max_m", ctypes.c_double),
        ("limit_frame_clear_height_min_m", ctypes.c_double),
        ("limit_frame_clear_height_max_m", ctypes.c_double),
        ("limit_frame_min_bg_pierce_rays", ctypes.c_int32),
        ("gap_min_width_m", ctypes.c_double),
        ("gap_max_width_m", ctypes.c_double),
        ("gap_max_bank_height_diff_m", ctypes.c_double),
        ("gap_max_edge_parallel_err_deg", ctypes.c_double),
        ("gap_min_pierce_rays", ctypes.c_int32),
        ("stone_size_min_m", ctypes.c_double),
        ("stone_size_max_m", ctypes.c_double),
        ("stone_safe_inner_half_m", ctypes.c_double),
        ("stone_min_count", ctypes.c_int32),
        ("tire_outer_r_min_m", ctypes.c_double),
        ("tire_outer_r_max_m", ctypes.c_double),
        ("tire_pitch_min_m", ctypes.c_double),
        ("tire_pitch_max_m", ctypes.c_double),
        ("tire_height_min_m", ctypes.c_double),
        ("tire_height_max_m", ctypes.c_double),
        ("tire_min_count", ctypes.c_int32),
    ]


class _QncExtObstacleDetection(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("is_duplicate_frame", ctypes.c_int32),
        ("target_type", ctypes.c_int32),
        ("verdict", ctypes.c_int32),
        ("action_gate", ctypes.c_int32),
        ("passable_with_current_capability", ctypes.c_int32),
        ("trigger_bg", ctypes.c_double * 3),
        ("axis_yaw_bg", ctypes.c_double),
        ("width_m", ctypes.c_double),
        ("height_m", ctypes.c_double),
        ("gap_or_pitch_m", ctypes.c_double),
        ("coverage_or_fill", ctypes.c_double),
        ("positive_ray_count", ctypes.c_int32),
        ("num_sub_targets", ctypes.c_int32),
        ("sub_target_centers_bg", ctypes.c_double * 36),
        ("sub_target_sizes", ctypes.c_double * 24),
        ("sub_target_safe_r", ctypes.c_double * 12),
        ("R_bg_b", ctypes.c_double * 9),
        ("has_ground_plane", ctypes.c_int32),
        ("ground_z_bg", ctypes.c_double),
        ("confidence", ctypes.c_double),
    ]


class _QncMissionStageSpec(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("obstacle_type", ctypes.c_int32),
        ("nominal_length_m", ctypes.c_double),
        ("nominal_width_m", ctypes.c_double),
        ("arm2_length_m", ctypes.c_double),
        ("l_turn_deg", ctypes.c_double),
        ("expect_descending", ctypes.c_int32),
        ("capability_enabled", ctypes.c_int32),
        ("timeout_s", ctypes.c_double),
        ("post_stage_turn_deg", ctypes.c_double),
        ("transit_fwd_m", ctypes.c_double),
        ("transit_lat_m", ctypes.c_double),
        ("transit_turn_deg", ctypes.c_double),
        ("search_yaw_half_deg", ctypes.c_double),
        ("expect_lock_dist_min_m", ctypes.c_double),
        ("expect_lock_dist_max_m", ctypes.c_double),
        ("max_safe_advance_m", ctypes.c_double),
    ]


class _QncActionRequest(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("valid", ctypes.c_int32),
        ("trigger_ready", ctypes.c_int32),
        ("stage_index", ctypes.c_int32),
        ("obstacle_type", ctypes.c_int32),
        ("action_gate", ctypes.c_int32),
        ("trigger_odom", ctypes.c_double * 3),
        ("axis_yaw_odom", ctypes.c_double),
        ("standoff_m", ctypes.c_double),
        ("width_m", ctypes.c_double),
        ("height_m", ctypes.c_double),
        ("gap_or_pitch_m", ctypes.c_double),
        ("exit_odom", ctypes.c_double * 3),
        ("num_footholds", ctypes.c_int32),
        ("foothold_targets_odom", ctypes.c_double * 36),
    ]


class _QncActionFeedback(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("active", ctypes.c_int32),
        ("completed", ctypes.c_int32),
        ("failed", ctypes.c_int32),
        ("suppress_airborne_estop", ctypes.c_int32),
    ]


class _QncMissionCourseConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("num_stages", ctypes.c_int32),
        ("stages", _QncMissionStageSpec * 16),
        ("bridge_detector", _QncBridgeDetectorConfig),
        ("bridge_track", _QncObstacleTrackConfig),
        ("bridge_fsm", _QncBridgeFsmConfig),
        ("pole_detector", _QncPoleSlalomDetectorConfig),
        ("pole_fsm", _QncPoleSlalomFsmConfig),
        ("ramp_stairs_detector", _QncRampStairsDetectorConfig),
        ("ramp_fsm", _QncRampStairsFsmConfig),
        ("stairs_fsm", _QncRampStairsFsmConfig),
        ("rough_pit_detector", _QncRoughPitDetectorConfig),
        ("rough_pit_fsm", _QncRoughPitFsmConfig),
        ("ext_detector", _QncExtObstacleDetectorConfig),
        ("min_odom_confidence", ctypes.c_double),
        ("odom_timeout_s", ctypes.c_double),
        ("max_tilt_stop_rad", ctypes.c_double),
        ("transition_turn_speed_rad_s", ctypes.c_double),
    ]


class _QncMissionStageLog(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("stage_index", ctypes.c_int32),
        ("obstacle_type", ctypes.c_int32),
        ("entered", ctypes.c_int32),
        ("locked", ctypes.c_int32),
        ("completed", ctypes.c_int32),
        ("enter_time_s", ctypes.c_double),
        ("first_lock_time_s", ctypes.c_double),
        ("first_lock_dist_m", ctypes.c_double),
        ("clear_time_s", ctypes.c_double),
        ("action_gate", ctypes.c_int32),
        ("failure_attribution", ctypes.c_int32),
    ]


class _QncObstacleRelocConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("min_odom_confidence", ctypes.c_double),
        ("min_stance_legs", ctypes.c_int32),
        ("max_lin_speed_m_s", ctypes.c_double),
        ("max_ang_speed_rad_s", ctypes.c_double),
        ("max_tilt_rad", ctypes.c_double),
        ("min_det_confidence", ctypes.c_double),
        ("max_fit_rms_m", ctypes.c_double),
        ("min_consistent_votes", ctypes.c_int32),
        ("max_vote_span_s", ctypes.c_double),
        ("frame_consist_pos_m", ctypes.c_double),
        ("frame_consist_yaw_deg", ctypes.c_double),
        ("max_drift_pos_m", ctypes.c_double),
        ("max_drift_yaw_deg", ctypes.c_double),
        ("min_commit_pos_m", ctypes.c_double),
        ("min_commit_yaw_deg", ctypes.c_double),
    ]


class _QncObstacleRelocObs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sim_time_s", ctypes.c_double),
        ("landmark_id", ctypes.c_int32),
        ("dof_mode", ctypes.c_int32),
        ("feature_odom", ctypes.c_double * 3),
        ("prior_map", ctypes.c_double * 3),
        ("det_confidence", ctypes.c_double),
        ("fit_rms_m", ctypes.c_double),
    ]


class _QncObstacleRelocResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("applied", ctypes.c_int32),
        ("dof_mode", ctypes.c_int32),
        ("landmark_id", ctypes.c_int32),
        ("pending_votes", ctypes.c_int32),
        ("required_votes", ctypes.c_int32),
        ("T_map_odom", ctypes.c_double * 3),
        ("map_body", ctypes.c_double * 3),
        ("delta_pos_m", ctypes.c_double),
        ("delta_yaw_rad", ctypes.c_double),
        ("delta_x_m", ctypes.c_double),
        ("delta_y_m", ctypes.c_double),
    ]


class _QncMissionOutput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("mission_state", ctypes.c_int32),
        ("active_skill_state", ctypes.c_int32),
        ("hold_reason", ctypes.c_int32),
        ("action_gate", ctypes.c_int32),
        ("failure_attribution", ctypes.c_int32),
        ("active_stage_index", ctypes.c_int32),
        ("num_stages", ctypes.c_int32),
        ("completed_stages", ctypes.c_int32),
        ("active_obstacle_type", ctypes.c_int32),
        ("mission_completed", ctypes.c_int32),
        ("vx_cmd", ctypes.c_double),
        ("vy_cmd", ctypes.c_double),
        ("wz_cmd", ctypes.c_double),
        ("active_target_locked", ctypes.c_int32),
        ("active_anchor_odom", ctypes.c_double * 3),
        ("active_axis_yaw_odom", ctypes.c_double),
        ("active_stage_elapsed_s", ctypes.c_double),
        ("rel_odom_pos_std_m", ctypes.c_double),
        ("rel_odom_yaw_std_rad", ctypes.c_double),
        ("trigger_ready", ctypes.c_int32),
        ("cliff_guard_active", ctypes.c_int32),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _ensure_library_built(lib_path: Path) -> Path:
    if lib_path.is_file():
        return lib_path
    if os.environ.get("QUAD_NAV_AUTO_BUILD", "1") != "0" and BUILD_SCRIPT.is_file():
        subprocess.run(["bash", str(BUILD_SCRIPT)], check=True)
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"未找到 C++17 核心共享库 {lib_path}，请先运行: bash scripts/build_cpp_core.sh"
        )
    return lib_path


def verify_core_abi(lib: ctypes.CDLL) -> None:
    """校验 C++17 核心共享库 ABI 版本与结构体字节大小，防止加载旧 .so 静默内存错位。"""
    if not hasattr(lib, "quad_nav_abi_version"):
        raise RuntimeError(
            "libquad_nav_core_c.so 缺少 ABI 校验符号 'quad_nav_abi_version'（可能为旧版编译产物），"
            "请运行 ./scripts/build_cpp_core.sh 重新编译 C++17 核心库。"
        )

    lib.quad_nav_abi_version.argtypes = []
    lib.quad_nav_abi_version.restype = ctypes.c_uint32
    got_ver = int(lib.quad_nav_abi_version())
    if got_ver != EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"quad_nav_core C ABI 版本不匹配: 期望 {EXPECTED_ABI_VERSION}, 实际 {got_ver}，"
            "请运行 ./scripts/build_cpp_core.sh 重新编译 C++17 核心库。"
        )

    for sym, cname, struct_cls in (
        ("quad_nav_projection_config_size", "qnc_pointcloud_config_t", _QncPointCloudConfig),
        ("quad_nav_projection_stats_size", "qnc_projection_stats_t", _QncProjectionStats),
        ("quad_nav_proprio_packet_size", "qnc_proprio_packet_t", _QncProprioPacket),
        ("quad_nav_leg_odom_config_size", "qnc_leg_odom_config_t", _QncLegOdomConfig),
        ("quad_nav_leg_odom_state_size", "qnc_leg_odom_state_t", _QncLegOdomState),
        ("quad_nav_path_point_2d_size", "qnc_path_point_2d_t", _QncPathPoint2D),
        ("quad_nav_quintic_scurve_config_size", "qnc_quintic_scurve_config_t", _QncQuinticSCurveConfig),
        ("quad_nav_path_tracker_config_size", "qnc_path_tracker_config_t", _QncPathTrackerConfig),
        ("quad_nav_tracker_output_size", "qnc_tracker_output_t", _QncTrackerOutput),
        ("quad_nav_bridge_detector_config_size", "qnc_bridge_detector_config_t", _QncBridgeDetectorConfig),
        ("quad_nav_bridge_detection_size", "qnc_bridge_detection_t", _QncBridgeDetection),
        ("quad_nav_obstacle_track_config_size", "qnc_obstacle_track_config_t", _QncObstacleTrackConfig),
        ("quad_nav_bridge_track_state_size", "qnc_bridge_track_state_t", _QncBridgeTrackState),
        ("quad_nav_bridge_fsm_config_size", "qnc_bridge_fsm_config_t", _QncBridgeFsmConfig),
        ("quad_nav_bridge_deck_obs_size", "qnc_bridge_deck_obs_t", _QncBridgeDeckObs),
        ("quad_nav_bridge_fsm_output_size", "qnc_bridge_fsm_output_t", _QncBridgeFsmOutput),
        ("quad_nav_pole_slalom_detector_config_size", "qnc_pole_slalom_detector_config_t", _QncPoleSlalomDetectorConfig),
        ("quad_nav_pole_slalom_detection_size", "qnc_pole_slalom_detection_t", _QncPoleSlalomDetection),
        ("quad_nav_pole_slalom_fsm_config_size", "qnc_pole_slalom_fsm_config_t", _QncPoleSlalomFsmConfig),
        ("quad_nav_pole_slalom_fsm_output_size", "qnc_pole_slalom_fsm_output_t", _QncPoleSlalomFsmOutput),
        ("quad_nav_ramp_stairs_detector_config_size", "qnc_ramp_stairs_detector_config_t", _QncRampStairsDetectorConfig),
        ("quad_nav_ramp_stairs_detection_size", "qnc_ramp_stairs_detection_t", _QncRampStairsDetection),
        ("quad_nav_ramp_stairs_fsm_config_size", "qnc_ramp_stairs_fsm_config_t", _QncRampStairsFsmConfig),
        ("quad_nav_ramp_stairs_fsm_output_size", "qnc_ramp_stairs_fsm_output_t", _QncRampStairsFsmOutput),
        ("quad_nav_rough_pit_detector_config_size", "qnc_rough_pit_detector_config_t", _QncRoughPitDetectorConfig),
        ("quad_nav_rough_pit_detection_size", "qnc_rough_pit_detection_t", _QncRoughPitDetection),
        ("quad_nav_rough_pit_fsm_config_size", "qnc_rough_pit_fsm_config_t", _QncRoughPitFsmConfig),
        ("quad_nav_rough_pit_fsm_output_size", "qnc_rough_pit_fsm_output_t", _QncRoughPitFsmOutput),
        ("quad_nav_ext_obstacle_detector_config_size", "qnc_ext_obstacle_detector_config_t", _QncExtObstacleDetectorConfig),
        ("quad_nav_ext_obstacle_detection_size", "qnc_ext_obstacle_detection_t", _QncExtObstacleDetection),
        ("quad_nav_mission_stage_spec_size", "qnc_mission_stage_spec_t", _QncMissionStageSpec),
        ("quad_nav_mission_course_config_size", "qnc_mission_course_config_t", _QncMissionCourseConfig),
        ("quad_nav_mission_stage_log_size", "qnc_mission_stage_log_t", _QncMissionStageLog),
        ("quad_nav_mission_output_size", "qnc_mission_output_t", _QncMissionOutput),
        ("quad_nav_action_request_size", "qnc_action_request_t", _QncActionRequest),
        ("quad_nav_action_feedback_size", "qnc_action_feedback_t", _QncActionFeedback),
    ):
        if not hasattr(lib, sym):
            raise RuntimeError(
                f"libquad_nav_core_c.so 缺少 ABI 校验符号 '{sym}'（可能为旧版编译产物），"
                "请运行 ./scripts/build_cpp_core.sh 重新编译 C++17 核心库。"
            )
        fn = getattr(lib, sym)
        fn.argtypes = []
        fn.restype = ctypes.c_size_t
        exp_sz = ctypes.sizeof(struct_cls)
        got_sz = int(fn())
        if got_sz != exp_sz:
            raise RuntimeError(
                f"quad_nav_core C ABI 结构体 {cname} 字节大小不匹配: "
                f"Python={exp_sz}, C++={got_sz}，请运行 ./scripts/build_cpp_core.sh 重新编译。"
            )


def get_core_lib() -> ctypes.CDLL:
    """加载并缓存 libquad_nav_core_c.so，严格校验 ABI 版本与结构体尺寸。"""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = _ensure_library_built(DEFAULT_LIB_PATH)
    lib = ctypes.CDLL(str(lib_path))
    verify_core_abi(lib)

    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.qnc_status_to_string.argtypes = [ctypes.c_int32]
    lib.qnc_status_to_string.restype = ctypes.c_char_p

    lib.qnc_strip_yaw_from_quat_wxyz.argtypes = [c_double_p, c_double_p]
    lib.qnc_strip_yaw_from_quat_wxyz.restype = ctypes.c_int32

    lib.qnc_compute_gravity_alignment_rotation.argtypes = [
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.qnc_compute_gravity_alignment_rotation.restype = ctypes.c_int32

    lib.qnc_project_depth_to_pointclouds.argtypes = [
        c_float_p,
        c_uint8_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_double_p,
        c_double_p,
        c_double_p,
        ctypes.POINTER(_QncPointCloudConfig),
        c_float_p,
        ctypes.c_uint64,
        c_float_p,
        ctypes.c_uint64,
        ctypes.POINTER(_QncProjectionStats),
    ]
    lib.qnc_project_depth_to_pointclouds.restype = ctypes.c_int32

    lib.qnc_validator_create.argtypes = []
    lib.qnc_validator_create.restype = ctypes.c_void_p

    lib.qnc_validator_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_validator_destroy.restype = None

    lib.qnc_validator_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_validator_reset.restype = None

    lib.qnc_validator_validate_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_int64,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        ctypes.c_double,
        ctypes.c_int64,
        c_double_p,
        c_double_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int64,
    ]
    lib.qnc_validator_validate_step.restype = ctypes.c_int32

    lib.qnc_default_leg_odom_config.argtypes = [ctypes.POINTER(_QncLegOdomConfig)]
    lib.qnc_default_leg_odom_config.restype = None

    lib.qnc_compute_foot_position_body.argtypes = [ctypes.c_int32, c_double_p, c_double_p]
    lib.qnc_compute_foot_position_body.restype = ctypes.c_int32

    lib.qnc_compute_foot_jacobian_body.argtypes = [ctypes.c_int32, c_double_p, c_double_p]
    lib.qnc_compute_foot_jacobian_body.restype = ctypes.c_int32

    lib.qnc_compute_base_velocity_from_leg.argtypes = [
        ctypes.c_int32, c_double_p, c_double_p, c_double_p, c_double_p
    ]
    lib.qnc_compute_base_velocity_from_leg.restype = ctypes.c_int32

    lib.qnc_leg_odom_create.argtypes = [ctypes.POINTER(_QncLegOdomConfig)]
    lib.qnc_leg_odom_create.restype = ctypes.c_void_p

    lib.qnc_leg_odom_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_leg_odom_destroy.restype = None

    lib.qnc_leg_odom_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_leg_odom_reset.restype = None

    lib.qnc_leg_odom_configure.argtypes = [ctypes.c_void_p, ctypes.POINTER(_QncLegOdomConfig)]
    lib.qnc_leg_odom_configure.restype = ctypes.c_int32

    lib.qnc_leg_odom_update.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncProprioPacket),
        ctypes.POINTER(_QncLegOdomState),
    ]
    lib.qnc_leg_odom_update.restype = ctypes.c_int32

    lib.qnc_leg_odom_get_state.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncLegOdomState),
    ]
    lib.qnc_leg_odom_get_state.restype = ctypes.c_int32

    # Stage 3: Path generation & omnidirectional path tracker C ABI v4
    lib.qnc_tracker_status_to_string.argtypes = [ctypes.c_int32]
    lib.qnc_tracker_status_to_string.restype = ctypes.c_char_p

    lib.qnc_default_quintic_scurve_config.argtypes = [ctypes.POINTER(_QncQuinticSCurveConfig)]
    lib.qnc_default_quintic_scurve_config.restype = None

    lib.qnc_compute_quintic_scurve_peak_vy.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.qnc_compute_quintic_scurve_peak_vy.restype = ctypes.c_double

    lib.qnc_generate_straight_path.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_QncPathPoint2D),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.qnc_generate_straight_path.restype = ctypes.c_int32

    lib.qnc_generate_quintic_scurve_path.argtypes = [
        ctypes.POINTER(_QncQuinticSCurveConfig),
        ctypes.POINTER(_QncPathPoint2D),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.qnc_generate_quintic_scurve_path.restype = ctypes.c_int32

    lib.qnc_generate_catmull_rom_path.argtypes = [
        c_double_p,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_QncPathPoint2D),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.qnc_generate_catmull_rom_path.restype = ctypes.c_int32

    lib.qnc_default_path_tracker_config.argtypes = [ctypes.POINTER(_QncPathTrackerConfig)]
    lib.qnc_default_path_tracker_config.restype = None
    lib.qnc_default_path_tracker_config_checked.argtypes = [
        ctypes.POINTER(_QncPathTrackerConfig),
        ctypes.c_uint32,
    ]
    lib.qnc_default_path_tracker_config_checked.restype = ctypes.c_int32

    lib.qnc_path_tracker_create.argtypes = [ctypes.POINTER(_QncPathTrackerConfig)]
    lib.qnc_path_tracker_create.restype = ctypes.c_void_p

    lib.qnc_path_tracker_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_path_tracker_destroy.restype = None

    lib.qnc_path_tracker_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_path_tracker_reset.restype = None

    lib.qnc_path_tracker_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncPathTrackerConfig),
    ]
    lib.qnc_path_tracker_configure.restype = ctypes.c_int32

    lib.qnc_path_tracker_set_path.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncPathPoint2D),
        ctypes.c_uint64,
    ]
    lib.qnc_path_tracker_set_path.restype = ctypes.c_int32

    lib.qnc_path_tracker_track.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncLegOdomState),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_QncTrackerOutput),
    ]
    lib.qnc_path_tracker_track.restype = ctypes.c_int32

    # Stage 4: Bridge detector & multi-frame obstacle track bank
    lib.qnc_evidence_status_to_string.argtypes = [ctypes.c_int32]
    lib.qnc_evidence_status_to_string.restype = ctypes.c_char_p
    lib.qnc_bridge_reject_reason_to_string.argtypes = [ctypes.c_int32]
    lib.qnc_bridge_reject_reason_to_string.restype = ctypes.c_char_p
    lib.qnc_track_state_to_string.argtypes = [ctypes.c_int32]
    lib.qnc_track_state_to_string.restype = ctypes.c_char_p

    lib.qnc_default_bridge_detector_config.argtypes = [ctypes.POINTER(_QncBridgeDetectorConfig)]
    lib.qnc_default_bridge_detector_config.restype = None
    lib.qnc_bridge_detector_create.argtypes = [ctypes.POINTER(_QncBridgeDetectorConfig)]
    lib.qnc_bridge_detector_create.restype = ctypes.c_void_p
    lib.qnc_bridge_detector_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_bridge_detector_destroy.restype = None
    lib.qnc_bridge_detector_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_bridge_detector_reset.restype = None
    lib.qnc_bridge_detector_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncBridgeDetectorConfig),
    ]
    lib.qnc_bridge_detector_configure.restype = ctypes.c_int32
    lib.qnc_bridge_detector_detect.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_int64,
        c_float_p,
        c_uint8_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_double_p,
        c_double_p,
        c_double_p,
        ctypes.c_double,
        ctypes.POINTER(_QncBridgeDetection),
    ]
    lib.qnc_bridge_detector_detect.restype = ctypes.c_int32

    lib.qnc_default_obstacle_track_config.argtypes = [ctypes.POINTER(_QncObstacleTrackConfig)]
    lib.qnc_default_obstacle_track_config.restype = None
    lib.qnc_obstacle_track_bank_create.argtypes = [ctypes.POINTER(_QncObstacleTrackConfig)]
    lib.qnc_obstacle_track_bank_create.restype = ctypes.c_void_p
    lib.qnc_obstacle_track_bank_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_obstacle_track_bank_destroy.restype = None
    lib.qnc_obstacle_track_bank_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_obstacle_track_bank_reset.restype = None
    lib.qnc_obstacle_track_bank_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncObstacleTrackConfig),
    ]
    lib.qnc_obstacle_track_bank_configure.restype = ctypes.c_int32
    lib.qnc_obstacle_track_bank_push_odom.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncLegOdomState),
    ]
    lib.qnc_obstacle_track_bank_push_odom.restype = ctypes.c_int32
    lib.qnc_obstacle_track_bank_interpolate_odom.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.POINTER(_QncLegOdomState),
    ]
    lib.qnc_obstacle_track_bank_interpolate_odom.restype = ctypes.c_int32
    lib.qnc_obstacle_track_bank_update.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncBridgeDetection),
        ctypes.POINTER(_QncLegOdomState),
        ctypes.POINTER(_QncBridgeTrackState),
    ]
    lib.qnc_obstacle_track_bank_update.restype = ctypes.c_int32
    lib.qnc_obstacle_track_bank_update_from_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncBridgeDetection),
        ctypes.POINTER(_QncBridgeTrackState),
    ]
    lib.qnc_obstacle_track_bank_update_from_buffer.restype = ctypes.c_int32
    lib.qnc_obstacle_track_bank_predict_for_odom.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncLegOdomState),
        c_double_p,
        ctypes.POINTER(_QncBridgeTrackState),
    ]
    lib.qnc_obstacle_track_bank_predict_for_odom.restype = ctypes.c_int32

    # Stage 5: BridgeSkillFSM & on-deck visual observer C ABI v6
    lib.qnc_fsm_state_to_string.argtypes = [ctypes.c_int32]
    lib.qnc_fsm_state_to_string.restype = ctypes.c_char_p
    lib.qnc_hold_reason_to_string.argtypes = [ctypes.c_int32]
    lib.qnc_hold_reason_to_string.restype = ctypes.c_char_p

    lib.qnc_default_bridge_fsm_config.argtypes = [ctypes.POINTER(_QncBridgeFsmConfig)]
    lib.qnc_default_bridge_fsm_config.restype = None
    lib.qnc_default_bridge_fsm_config_checked.argtypes = [
        ctypes.POINTER(_QncBridgeFsmConfig),
        ctypes.c_uint32,
    ]
    lib.qnc_default_bridge_fsm_config_checked.restype = ctypes.c_int32
    lib.qnc_bridge_fsm_create.argtypes = [ctypes.POINTER(_QncBridgeFsmConfig)]
    lib.qnc_bridge_fsm_create.restype = ctypes.c_void_p
    lib.qnc_bridge_fsm_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_bridge_fsm_destroy.restype = None
    lib.qnc_bridge_fsm_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_bridge_fsm_reset.restype = None
    lib.qnc_bridge_fsm_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncBridgeFsmConfig),
    ]
    lib.qnc_bridge_fsm_configure.restype = ctypes.c_int32
    lib.qnc_observe_bridge_deck_ahead.argtypes = [
        ctypes.c_double,
        ctypes.c_int64,
        c_float_p,
        c_uint8_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_double_p,
        c_double_p,
        c_double_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_QncBridgeDeckObs),
    ]
    lib.qnc_observe_bridge_deck_ahead.restype = ctypes.c_int32
    lib.qnc_bridge_fsm_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.POINTER(_QncLegOdomState),
        ctypes.c_double,
        c_double_p,
        ctypes.POINTER(_QncBridgeTrackState),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_QncBridgeDeckObs),
        ctypes.POINTER(_QncBridgeFsmOutput),
    ]
    lib.qnc_bridge_fsm_step.restype = ctypes.c_int32
    lib.qnc_bridge_fsm_get_active_path.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncPathPoint2D),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.qnc_bridge_fsm_get_active_path.restype = ctypes.c_int32

    # Stage 6: Multi-obstacle detectors, skills & MissionManager C ABI v8
    for sym in (
        "qnc_obstacle_type_to_string",
        "qnc_action_gate_label_to_string",
        "qnc_mission_state_to_string",
        "qnc_mission_failure_attribution_to_string",
    ):
        fn = getattr(lib, sym)
        fn.argtypes = [ctypes.c_int32]
        fn.restype = ctypes.c_char_p

    # Pole slalom detector & FSM
    lib.qnc_default_pole_slalom_detector_config.argtypes = [ctypes.POINTER(_QncPoleSlalomDetectorConfig)]
    lib.qnc_default_pole_slalom_detector_config.restype = None
    lib.qnc_pole_slalom_detector_create.argtypes = [ctypes.POINTER(_QncPoleSlalomDetectorConfig)]
    lib.qnc_pole_slalom_detector_create.restype = ctypes.c_void_p
    lib.qnc_pole_slalom_detector_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_pole_slalom_detector_destroy.restype = None
    lib.qnc_pole_slalom_detector_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_pole_slalom_detector_reset.restype = None
    lib.qnc_pole_slalom_detector_detect.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_int64, c_float_p, c_uint8_p,
        ctypes.c_int32, ctypes.c_int32, c_double_p, c_double_p, c_double_p,
        ctypes.c_double, ctypes.POINTER(_QncPoleSlalomDetection),
    ]
    lib.qnc_pole_slalom_detector_detect.restype = ctypes.c_int32

    lib.qnc_default_pole_slalom_fsm_config.argtypes = [ctypes.POINTER(_QncPoleSlalomFsmConfig)]
    lib.qnc_default_pole_slalom_fsm_config.restype = None
    lib.qnc_pole_slalom_fsm_create.argtypes = [ctypes.POINTER(_QncPoleSlalomFsmConfig)]
    lib.qnc_pole_slalom_fsm_create.restype = ctypes.c_void_p
    lib.qnc_pole_slalom_fsm_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_pole_slalom_fsm_destroy.restype = None
    lib.qnc_pole_slalom_fsm_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_pole_slalom_fsm_reset.restype = None
    lib.qnc_pole_slalom_fsm_step.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(_QncLegOdomState), ctypes.c_double,
        c_double_p, ctypes.POINTER(_QncPoleSlalomDetection), ctypes.POINTER(_QncPoleSlalomFsmOutput),
    ]
    lib.qnc_pole_slalom_fsm_step.restype = ctypes.c_int32

    # Ramp/Stairs detector & FSM
    lib.qnc_default_ramp_stairs_detector_config.argtypes = [ctypes.POINTER(_QncRampStairsDetectorConfig)]
    lib.qnc_default_ramp_stairs_detector_config.restype = None
    lib.qnc_ramp_stairs_detector_create.argtypes = [ctypes.POINTER(_QncRampStairsDetectorConfig)]
    lib.qnc_ramp_stairs_detector_create.restype = ctypes.c_void_p
    lib.qnc_ramp_stairs_detector_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_ramp_stairs_detector_destroy.restype = None
    lib.qnc_ramp_stairs_detector_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_ramp_stairs_detector_reset.restype = None
    lib.qnc_ramp_stairs_detector_detect.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_int64, c_float_p, c_uint8_p,
        ctypes.c_int32, ctypes.c_int32, c_double_p, c_double_p, c_double_p,
        ctypes.c_double, ctypes.POINTER(_QncRampStairsDetection),
    ]
    lib.qnc_ramp_stairs_detector_detect.restype = ctypes.c_int32

    lib.qnc_default_ramp_stairs_fsm_config.argtypes = [ctypes.POINTER(_QncRampStairsFsmConfig)]
    lib.qnc_default_ramp_stairs_fsm_config.restype = None
    lib.qnc_ramp_stairs_fsm_create.argtypes = [ctypes.POINTER(_QncRampStairsFsmConfig)]
    lib.qnc_ramp_stairs_fsm_create.restype = ctypes.c_void_p
    lib.qnc_ramp_stairs_fsm_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_ramp_stairs_fsm_destroy.restype = None
    lib.qnc_ramp_stairs_fsm_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_ramp_stairs_fsm_reset.restype = None
    lib.qnc_ramp_stairs_fsm_step.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(_QncLegOdomState), ctypes.c_double,
        c_double_p, ctypes.POINTER(_QncRampStairsDetection), ctypes.POINTER(_QncRampStairsFsmOutput),
    ]
    lib.qnc_ramp_stairs_fsm_step.restype = ctypes.c_int32

    # Rough pit detector & FSM
    lib.qnc_default_rough_pit_detector_config.argtypes = [ctypes.POINTER(_QncRoughPitDetectorConfig)]
    lib.qnc_default_rough_pit_detector_config.restype = None
    lib.qnc_rough_pit_detector_create.argtypes = [ctypes.POINTER(_QncRoughPitDetectorConfig)]
    lib.qnc_rough_pit_detector_create.restype = ctypes.c_void_p
    lib.qnc_rough_pit_detector_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_rough_pit_detector_destroy.restype = None
    lib.qnc_rough_pit_detector_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_rough_pit_detector_reset.restype = None
    lib.qnc_rough_pit_detector_detect.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_int64, c_float_p, c_uint8_p,
        ctypes.c_int32, ctypes.c_int32, c_double_p, c_double_p, c_double_p,
        ctypes.c_double, ctypes.POINTER(_QncRoughPitDetection),
    ]
    lib.qnc_rough_pit_detector_detect.restype = ctypes.c_int32
    if hasattr(lib, "qnc_rough_pit_detector_geometry"):
        lib.qnc_rough_pit_detector_geometry.argtypes = [ctypes.c_void_p, ctypes.POINTER(_QncRoughPitGeometry)]
        lib.qnc_rough_pit_detector_geometry.restype = ctypes.c_int32

    lib.qnc_default_rough_pit_fsm_config.argtypes = [ctypes.POINTER(_QncRoughPitFsmConfig)]
    lib.qnc_default_rough_pit_fsm_config.restype = None
    lib.qnc_rough_pit_fsm_create.argtypes = [ctypes.POINTER(_QncRoughPitFsmConfig)]
    lib.qnc_rough_pit_fsm_create.restype = ctypes.c_void_p
    lib.qnc_rough_pit_fsm_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_rough_pit_fsm_destroy.restype = None
    lib.qnc_rough_pit_fsm_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_rough_pit_fsm_reset.restype = None
    lib.qnc_rough_pit_fsm_step.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(_QncLegOdomState), ctypes.c_double,
        c_double_p, ctypes.POINTER(_QncRoughPitDetection), ctypes.POINTER(_QncRoughPitFsmOutput),
    ]
    lib.qnc_rough_pit_fsm_step.restype = ctypes.c_int32

    # Extended obstacle detector
    lib.qnc_default_ext_obstacle_detector_config.argtypes = [ctypes.POINTER(_QncExtObstacleDetectorConfig)]
    lib.qnc_default_ext_obstacle_detector_config.restype = None
    lib.qnc_ext_obstacle_detector_create.argtypes = [ctypes.POINTER(_QncExtObstacleDetectorConfig)]
    lib.qnc_ext_obstacle_detector_create.restype = ctypes.c_void_p
    lib.qnc_ext_obstacle_detector_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_ext_obstacle_detector_destroy.restype = None
    lib.qnc_ext_obstacle_detector_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_ext_obstacle_detector_reset.restype = None
    lib.qnc_ext_obstacle_detector_detect.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_int64, c_float_p, c_uint8_p,
        ctypes.c_int32, ctypes.c_int32, c_double_p, c_double_p, c_double_p,
        ctypes.c_double, ctypes.POINTER(_QncExtObstacleDetection),
    ]
    lib.qnc_ext_obstacle_detector_detect.restype = ctypes.c_int32

    # Mission manager
    lib.qnc_default_mission_course_config.argtypes = [ctypes.POINTER(_QncMissionCourseConfig)]
    lib.qnc_default_mission_course_config.restype = None
    lib.qnc_mission_manager_create.argtypes = [ctypes.POINTER(_QncMissionCourseConfig)]
    lib.qnc_mission_manager_create.restype = ctypes.c_void_p
    lib.qnc_mission_manager_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_mission_manager_destroy.restype = None
    lib.qnc_mission_manager_reset.argtypes = [ctypes.c_void_p]
    lib.qnc_mission_manager_reset.restype = None
    lib.qnc_mission_manager_step.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(_QncLegOdomState), ctypes.c_double,
        c_double_p, ctypes.c_int32, ctypes.c_double, ctypes.c_int64, c_float_p, c_uint8_p,
        ctypes.c_int32, ctypes.c_int32, c_double_p, c_double_p, c_double_p,
        ctypes.POINTER(_QncMissionOutput),
    ]
    lib.qnc_mission_manager_step.restype = ctypes.c_int32
    lib.qnc_mission_manager_get_stage_log.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(_QncMissionStageLog),
    ]
    lib.qnc_mission_manager_get_stage_log.restype = ctypes.c_int32
    lib.qnc_mission_manager_get_active_path.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_QncPathPoint2D), ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.qnc_mission_manager_get_active_path.restype = ctypes.c_int32
    lib.qnc_mission_manager_get_action_request.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_QncActionRequest),
    ]
    lib.qnc_mission_manager_get_action_request.restype = ctypes.c_int32
    lib.qnc_mission_manager_set_action_feedback.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_QncActionFeedback),
    ]
    lib.qnc_mission_manager_set_action_feedback.restype = ctypes.c_int32
    lib.qnc_mission_manager_get_pole_slalom_output.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_QncPoleSlalomFsmOutput),
    ]
    lib.qnc_mission_manager_get_pole_slalom_output.restype = ctypes.c_int32

    # Unified observable-DOF obstacle relocalizer (map -> odom)
    lib.quad_nav_obstacle_reloc_config_size.argtypes = []
    lib.quad_nav_obstacle_reloc_config_size.restype = ctypes.c_uint32
    lib.quad_nav_obstacle_reloc_obs_size.argtypes = []
    lib.quad_nav_obstacle_reloc_obs_size.restype = ctypes.c_uint32
    lib.quad_nav_obstacle_reloc_result_size.argtypes = []
    lib.quad_nav_obstacle_reloc_result_size.restype = ctypes.c_uint32
    lib.qnc_default_obstacle_reloc_config.argtypes = [ctypes.POINTER(_QncObstacleRelocConfig)]
    lib.qnc_default_obstacle_reloc_config.restype = None
    lib.qnc_obstacle_relocalizer_create.argtypes = [ctypes.POINTER(_QncObstacleRelocConfig)]
    lib.qnc_obstacle_relocalizer_create.restype = ctypes.c_void_p
    lib.qnc_obstacle_relocalizer_destroy.argtypes = [ctypes.c_void_p]
    lib.qnc_obstacle_relocalizer_destroy.restype = None
    lib.qnc_obstacle_relocalizer_reset.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.qnc_obstacle_relocalizer_reset.restype = None
    lib.qnc_obstacle_relocalizer_set_map_odom.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.qnc_obstacle_relocalizer_set_map_odom.restype = None
    lib.qnc_obstacle_relocalizer_clear_votes.argtypes = [ctypes.c_void_p]
    lib.qnc_obstacle_relocalizer_clear_votes.restype = None
    lib.qnc_obstacle_relocalizer_get_map_odom.argtypes = [ctypes.c_void_p, c_double_p]
    lib.qnc_obstacle_relocalizer_get_map_odom.restype = ctypes.c_int32
    lib.qnc_obstacle_relocalizer_observe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_QncObstacleRelocObs),
        ctypes.POINTER(_QncLegOdomState),
        ctypes.POINTER(_QncObstacleRelocResult),
    ]
    lib.qnc_obstacle_relocalizer_observe.restype = ctypes.c_int32

    _LIB_CACHE = lib
    return lib


def _check_status(lib: ctypes.CDLL, rc: int, context: str) -> None:
    if rc != 0:
        msg = lib.qnc_status_to_string(rc).decode("utf-8", errors="replace")
        raise ValueError(f"quad_nav_core {context} 失败: {msg} (code={rc})")


def _to_c_config(cfg: PointCloudConfig) -> _QncPointCloudConfig:
    c_cfg = _QncPointCloudConfig()
    c_cfg.struct_size = ctypes.sizeof(_QncPointCloudConfig)
    c_cfg.min_depth_m = float(cfg.min_depth_m)
    c_cfg.max_depth_m = float(cfg.max_depth_m)
    c_cfg.stride = int(cfg.stride)
    c_cfg.enable_roi_crop = 1 if cfg.enable_roi_crop else 0
    for i in range(3):
        c_cfg.roi_min[i] = float(cfg.roi_min[i])
        c_cfg.roi_max[i] = float(cfg.roi_max[i])
        c_cfg.self_mask_min[i] = float(cfg.self_mask_min[i])
        c_cfg.self_mask_max[i] = float(cfg.self_mask_max[i])
    c_cfg.enable_self_mask = 1 if cfg.enable_self_mask else 0
    c_cfg.enable_voxel_downsample = 1 if cfg.enable_voxel_downsample else 0
    c_cfg.voxel_size_m = float(cfg.voxel_size_m)
    return c_cfg


def strip_yaw_from_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    """调用 C++ 核心剥离世界偏航角，返回仅含 roll/pitch (yaw=0) 的四元数 [w,x,y,z]。"""
    lib = get_core_lib()
    q_in = np.ascontiguousarray(quat_wxyz, dtype=np.float64).reshape(4)
    q_out = np.empty(4, dtype=np.float64)
    rc = lib.qnc_strip_yaw_from_quat_wxyz(
        q_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    _check_status(lib, rc, "strip_yaw_from_quat_wxyz")
    return q_out


def compute_gravity_alignment_rotation(quat_wxyz: np.ndarray) -> tuple[np.ndarray, float, float]:
    """调用 C++ 核心计算重力对齐旋转矩阵 R_bg_b = Ry(pitch) @ Rx(roll)，返回 (R[3,3], roll, pitch)。"""
    lib = get_core_lib()
    q_in = np.ascontiguousarray(quat_wxyz, dtype=np.float64).reshape(4)
    r_out = np.empty((3, 3), dtype=np.float64)
    roll = ctypes.c_double(0.0)
    pitch = ctypes.c_double(0.0)
    rc = lib.qnc_compute_gravity_alignment_rotation(
        q_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(roll),
        ctypes.byref(pitch),
    )
    _check_status(lib, rc, "compute_gravity_alignment_rotation")
    return r_out, float(roll.value), float(pitch.value)


def project_depth_cpp(
    depth_frame: DepthFrame,
    imu_quat_wxyz: np.ndarray,
    cfg: PointCloudConfig | None = None,
    *,
    compute_base_link: bool = True,
    compute_base_gravity: bool = True,
) -> PointCloudResult:
    """调用 C++17 核心完成深度反投影、T_BC 外参变换、重力对齐与可选滤波。"""
    lib = get_core_lib()
    pc_cfg = cfg if cfg is not None else PointCloudConfig(
        min_depth_m=depth_frame.min_depth_m,
        max_depth_m=depth_frame.max_depth_m,
    )
    c_cfg = _to_c_config(pc_cfg)

    depth_c = np.ascontiguousarray(depth_frame.depth_m, dtype=np.float32)
    if depth_c.ndim != 2:
        raise ValueError(f"depth_m 必须为 2D 数组，实际 shape={depth_c.shape}")
    h, w = int(depth_c.shape[0]), int(depth_c.shape[1])
    if w != depth_frame.width or h != depth_frame.height:
        raise ValueError(
            f"depth_m 尺寸 ({w}x{h}) 与元数据 ({depth_frame.width}x{depth_frame.height}) 不一致"
        )

    mask_c = np.ascontiguousarray(depth_frame.valid_mask, dtype=np.uint8)
    if mask_c.shape != (h, w):
        raise ValueError(f"valid_mask 尺寸 {mask_c.shape} 与 depth_m {(h, w)} 不一致")

    K_c = np.ascontiguousarray(depth_frame.K, dtype=np.float64).reshape(3, 3)
    T_c = np.ascontiguousarray(depth_frame.T_BC, dtype=np.float64).reshape(4, 4)
    q_c = np.ascontiguousarray(imu_quat_wxyz, dtype=np.float64).reshape(4)

    step = max(1, int(pc_cfg.stride))
    max_pts = ((h + step - 1) // step) * ((w + step - 1) // step)

    buf_bl = np.empty((max_pts, 3), dtype=np.float32) if compute_base_link else None
    buf_bg = np.empty((max_pts, 3), dtype=np.float32) if compute_base_gravity else None
    stats = _QncProjectionStats()
    stats.struct_size = ctypes.sizeof(_QncProjectionStats)

    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
    c_double_p = ctypes.POINTER(ctypes.c_double)

    rc = lib.qnc_project_depth_to_pointclouds(
        depth_c.ctypes.data_as(c_float_p),
        mask_c.ctypes.data_as(c_uint8_p),
        w,
        h,
        K_c.ctypes.data_as(c_double_p),
        T_c.ctypes.data_as(c_double_p),
        q_c.ctypes.data_as(c_double_p),
        ctypes.byref(c_cfg),
        buf_bl.ctypes.data_as(c_float_p) if buf_bl is not None else ctypes.cast(0, c_float_p),
        max_pts if buf_bl is not None else 0,
        buf_bg.ctypes.data_as(c_float_p) if buf_bg is not None else ctypes.cast(0, c_float_p),
        max_pts if buf_bg is not None else 0,
        ctypes.byref(stats),
    )
    _check_status(lib, rc, "project_depth_to_pointclouds")

    pts_bl = buf_bl[: stats.num_points_base_link].copy() if buf_bl is not None else None
    pts_bg = buf_bg[: stats.num_points_base_gravity].copy() if buf_bg is not None else None
    return PointCloudResult(
        points_base_link=pts_bl,
        points_base_gravity=pts_bg,
        valid_pixel_count=int(stats.valid_pixel_count),
        filtered_self_mask_count=int(stats.filtered_self_mask_count),
        filtered_roi_count=int(stats.filtered_roi_count),
        roll_rad=float(stats.roll_rad),
        pitch_rad=float(stats.pitch_rad),
    )


def project_depth_numpy_ref(
    depth_frame: DepthFrame,
    imu_quat_wxyz: np.ndarray,
    cfg: PointCloudConfig | None = None,
    *,
    compute_base_link: bool = True,
    compute_base_gravity: bool = True,
) -> PointCloudResult:
    """
    纯 NumPy/Python 参考实现（用于与 C++17 核心逐点数值等价性核对及性能对比基准）。
    """
    pc_cfg = cfg if cfg is not None else PointCloudConfig(
        min_depth_m=depth_frame.min_depth_m,
        max_depth_m=depth_frame.max_depth_m,
    )
    q = np.asarray(imu_quat_wxyz, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-9:
        raise ValueError("imu_quat_wxyz 非法")
    q = q / np.linalg.norm(q)
    w_q, x_q, y_q, z_q = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    # Extract unit gravity vector in body frame g_body = R_wb^T @ [0, 0, -1] (invariant to world yaw)
    gx = -2.0 * (x_q * z_q - w_q * y_q)
    gy = -2.0 * (y_q * z_q + w_q * x_q)
    gz = -(1.0 - 2.0 * (x_q * x_q + y_q * y_q))
    gnorm = math.sqrt(gx * gx + gy * gy + gz * gz)
    gx, gy, gz = gx / gnorm, gy / gnorm, gz / gnorm

    # Solve unique (roll, pitch) for R_bg_b = Ry(pitch) @ Rx(roll) with Euler yaw == 0
    pitch = math.asin(max(-1.0, min(1.0, gx)))
    if math.hypot(gy, gz) <= 1e-9:
        roll = 0.0
    else:
        neg_gy = 0.0 if abs(gy) <= 1e-15 else -gy
        roll = math.atan2(neg_gy, -gz)

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    R_bg_b = np.array(
        [
            [cp, sp * sr, sp * cr],
            [0.0, cr, -sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )

    step = max(1, int(pc_cfg.stride))
    depth_sub = depth_frame.depth_m[::step, ::step]
    mask_sub = depth_frame.valid_mask[::step, ::step].astype(bool)
    valid = (
        mask_sub
        & np.isfinite(depth_sub)
        & (depth_sub >= pc_cfg.min_depth_m)
        & (depth_sub <= pc_cfg.max_depth_m)
    )
    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        empty = np.zeros((0, 3), dtype=np.float32)
        return PointCloudResult(
            points_base_link=empty.copy() if compute_base_link else None,
            points_base_gravity=empty.copy() if compute_base_gravity else None,
            valid_pixel_count=0,
            filtered_self_mask_count=0,
            filtered_roi_count=0,
            roll_rad=roll,
            pitch_rad=pitch,
        )

    v_idx, u_idx = np.nonzero(valid)
    u = u_idx.astype(np.float64) * step
    v = v_idx.astype(np.float64) * step
    z = depth_sub[valid].astype(np.float64)

    K = np.asarray(depth_frame.K, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(K)):
        raise ValueError("内参矩阵 K 含非有限值")
    if (
        K[0, 0] <= 0.0
        or K[1, 1] <= 0.0
        or abs(K[0, 1]) > 1e-6
        or abs(K[1, 0]) > 1e-6
        or abs(K[2, 0]) > 1e-6
        or abs(K[2, 1]) > 1e-6
        or abs(K[2, 2] - 1.0) > 1e-6
    ):
        raise ValueError("内参矩阵 K 不符合标准针孔矩阵约束")
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    pts_c = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)

    R_bc = depth_frame.T_BC[:3, :3]
    t_bc = depth_frame.T_BC[:3, 3]
    pts_b = pts_c @ R_bc.T + t_bc

    self_masked = 0
    if pc_cfg.enable_self_mask:
        lo = np.asarray(pc_cfg.self_mask_min, dtype=np.float64)
        hi = np.asarray(pc_cfg.self_mask_max, dtype=np.float64)
        in_self = np.all((pts_b >= lo) & (pts_b <= hi), axis=-1)
        self_masked = int(np.count_nonzero(in_self))
        pts_b = pts_b[~in_self]

    pts_bg = pts_b @ R_bg_b.T if compute_base_gravity else None

    roi_filtered = 0
    if pc_cfg.enable_roi_crop:
        lo = np.asarray(pc_cfg.roi_min, dtype=np.float64)
        hi = np.asarray(pc_cfg.roi_max, dtype=np.float64)
        ref = pts_bg if compute_base_gravity else pts_b
        assert ref is not None
        keep = np.all((ref >= lo) & (ref <= hi), axis=-1)
        roi_filtered = int(ref.shape[0] - np.count_nonzero(keep))
        pts_b = pts_b[keep]
        if pts_bg is not None:
            pts_bg = pts_bg[keep]

    def _voxel_ds(pts: np.ndarray, voxel_size: float) -> np.ndarray:
        vs = float(voxel_size)
        if not math.isfinite(vs) or vs < 1e-4:
            raise ValueError(f"voxel_size_m 必须为 >= 1e-4 的有限实数: {voxel_size}")
        if pts.shape[0] == 0:
            return pts.astype(np.float32)
        pts32_64 = pts.astype(np.float32).astype(np.float64)
        scaled = np.floor(pts32_64 / vs)
        in_range = np.all(np.isfinite(scaled) & (scaled >= -1048576.0) & (scaled <= 1048575.0), axis=-1)
        pts32_64 = pts32_64[in_range]
        if pts32_64.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        keys = scaled[in_range].astype(np.int64)
        # Preserve first-seen voxel order matching C++ reference
        _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first_idx)
        n_vox = len(order)
        rank = np.empty(n_vox, dtype=np.int64)
        rank[order] = np.arange(n_vox)
        group = rank[inv]
        counts = np.bincount(group, minlength=n_vox).astype(np.float64)
        out = np.empty((n_vox, 3), dtype=np.float32)
        for ax in range(3):
            out[:, ax] = (np.bincount(group, weights=pts32_64[:, ax], minlength=n_vox) / counts).astype(np.float32)
        return out

    out_bl: np.ndarray | None = None
    out_bg: np.ndarray | None = None
    if compute_base_link:
        out_bl = _voxel_ds(pts_b, pc_cfg.voxel_size_m) if pc_cfg.enable_voxel_downsample else pts_b.astype(np.float32)
    if compute_base_gravity and pts_bg is not None:
        out_bg = _voxel_ds(pts_bg, pc_cfg.voxel_size_m) if pc_cfg.enable_voxel_downsample else pts_bg.astype(np.float32)

    return PointCloudResult(
        points_base_link=out_bl,
        points_base_gravity=out_bg,
        valid_pixel_count=valid_count,
        filtered_self_mask_count=self_masked,
        filtered_roi_count=roi_filtered,
        roll_rad=roll,
        pitch_rad=pitch,
    )


class CppSensorStreamValidator:
    """封装 C++17 SensorStreamValidator，严格校验单调时间戳、有限性与空帧不重用。"""

    def __init__(self) -> None:
        self._lib = get_core_lib()
        self._handle = self._lib.qnc_validator_create()
        if not self._handle:
            raise MemoryError("无法创建 C++ SensorStreamValidator 实例")

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_validator_reset(self._handle)

    def validate_step(
        self,
        *,
        packet_time_s: float,
        control_step: int,
        imu: ImuSample,
        joints: JointSample,
        depth_frame: DepthFrame | None,
    ) -> None:
        c_double_p = ctypes.POINTER(ctypes.c_double)
        ang = np.ascontiguousarray(imu.ang_vel_body_rad_s, dtype=np.float64).reshape(3)
        acc = np.ascontiguousarray(imu.lin_acc_body_m_s2, dtype=np.float64).reshape(3)
        quat = np.ascontiguousarray(imu.quat_wxyz, dtype=np.float64).reshape(4)
        grav = np.ascontiguousarray(imu.projected_gravity_body, dtype=np.float64).reshape(3)
        q = np.ascontiguousarray(joints.q, dtype=np.float64).reshape(12)
        dq = np.ascontiguousarray(joints.dq, dtype=np.float64).reshape(12)

        has_depth = 1 if depth_frame is not None else 0
        depth_t = float(depth_frame.sim_time_s) if depth_frame is not None else 0.0
        depth_step = int(depth_frame.step_index) if depth_frame is not None else 0

        rc = self._lib.qnc_validator_validate_step(
            self._handle,
            float(packet_time_s),
            int(control_step),
            float(imu.sim_time_s),
            int(imu.step_index),
            ang.ctypes.data_as(c_double_p),
            acc.ctypes.data_as(c_double_p),
            quat.ctypes.data_as(c_double_p),
            grav.ctypes.data_as(c_double_p),
            float(joints.sim_time_s),
            int(joints.step_index),
            q.ctypes.data_as(c_double_p),
            dq.ctypes.data_as(c_double_p),
            has_depth,
            depth_t,
            depth_step,
        )
        _check_status(self._lib, rc, "SensorStreamValidator.validate_step")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_validator_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def _to_c_leg_odom_config(cfg: LegOdomConfig) -> _QncLegOdomConfig:
    c = _QncLegOdomConfig()
    c.struct_size = ctypes.sizeof(_QncLegOdomConfig)
    c.gravity_m_s2 = float(cfg.gravity_m_s2)
    c.foot_radius_m = float(cfg.foot_radius_m)
    c.max_dt_s = float(cfg.max_dt_s)
    c.gyro_noise_rad_s = float(cfg.gyro_noise_rad_s)
    c.acc_noise_m_s2 = float(cfg.acc_noise_m_s2)
    c.gyro_bias_rw_rad_s2 = float(cfg.gyro_bias_rw_rad_s2)
    c.acc_bias_rw_m_s3 = float(cfg.acc_bias_rw_m_s3)
    c.leg_vel_noise_xy_m_s = float(cfg.leg_vel_noise_xy_m_s)
    c.leg_vel_noise_z_m_s = float(cfg.leg_vel_noise_z_m_s)
    c.gravity_dir_noise = float(cfg.gravity_dir_noise)
    c.gravity_acc_gate_m_s2 = float(cfg.gravity_acc_gate_m_s2)
    c.stance_height_sigma_m = float(cfg.stance_height_sigma_m)
    c.stance_vz_sigma_m_s = float(cfg.stance_vz_sigma_m_s)
    c.stance_innov_sigma_m_s = float(cfg.stance_innov_sigma_m_s)
    c.stance_prob_min_update = float(cfg.stance_prob_min_update)
    c.stance_alpha_up = float(cfg.stance_alpha_up)
    c.stance_alpha_down = float(cfg.stance_alpha_down)
    c.leg_min_z_grav_m = float(cfg.leg_min_z_grav_m)
    c.freefall_acc_min_m_s2 = float(cfg.freefall_acc_min_m_s2)
    c.freefall_acc_max_m_s2 = float(cfg.freefall_acc_max_m_s2)
    c.huber_threshold_sigma = float(cfg.huber_threshold_sigma)
    c.reject_threshold_sigma = float(cfg.reject_threshold_sigma)
    c.zupt_dq_max_rad_s = float(cfg.zupt_dq_max_rad_s)
    c.zupt_gyro_max_rad_s = float(cfg.zupt_gyro_max_rad_s)
    c.zupt_acc_dev_m_s2 = float(cfg.zupt_acc_dev_m_s2)
    c.zupt_vel_noise_m_s = float(cfg.zupt_vel_noise_m_s)
    c.zupt_gyro_bias_noise_rad_s = float(cfg.zupt_gyro_bias_noise_rad_s)
    c.zupt_min_steps = int(cfg.zupt_min_steps)
    c.foot_z_anchor_noise_m = float(cfg.foot_z_anchor_noise_m)
    c.foot_z_anchor_prob_thresh = float(cfg.foot_z_anchor_prob_thresh)
    c.no_support_vel_noise_scale = float(cfg.no_support_vel_noise_scale)
    c.no_support_pos_noise_m_s = float(cfg.no_support_pos_noise_m_s)
    return c


def _from_c_leg_odom_state(cs: _QncLegOdomState) -> LegOdomState:
    return LegOdomState(
        sim_time_s=float(cs.sim_time_s),
        initialized=bool(cs.initialized),
        health=LegOdomHealth(int(cs.health)),
        confidence=float(cs.confidence),
        pos_odom=make_readonly_copy(np.ctypeslib.as_array(cs.pos_odom), np.float64),
        quat_odom_body_wxyz=make_readonly_copy(np.ctypeslib.as_array(cs.quat_odom_body_wxyz), np.float64),
        vel_odom=make_readonly_copy(np.ctypeslib.as_array(cs.vel_odom), np.float64),
        vel_body=make_readonly_copy(np.ctypeslib.as_array(cs.vel_body), np.float64),
        ang_vel_body=make_readonly_copy(np.ctypeslib.as_array(cs.ang_vel_body), np.float64),
        gyro_bias=make_readonly_copy(np.ctypeslib.as_array(cs.gyro_bias), np.float64),
        acc_bias=make_readonly_copy(np.ctypeslib.as_array(cs.acc_bias), np.float64),
        pose_cov_6x6=make_readonly_copy(np.ctypeslib.as_array(cs.pose_cov_6x6).reshape(6, 6), np.float64),
        twist_cov_6x6=make_readonly_copy(np.ctypeslib.as_array(cs.twist_cov_6x6).reshape(6, 6), np.float64),
        stance_prob=make_readonly_copy(np.ctypeslib.as_array(cs.stance_prob), np.float64),
        active_stance_legs=int(cs.active_stance_legs),
        zupt_active=bool(cs.zupt_active),
    )


def compute_foot_position_body_cpp(leg_id: int, q_leg: np.ndarray) -> np.ndarray:
    """调用 C++17 核心计算单腿足心在 base_link 坐标系下的位置 r_B[3]。"""
    lib = get_core_lib()
    q_in = np.ascontiguousarray(q_leg, dtype=np.float64).reshape(3)
    out = np.empty(3, dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    rc = lib.qnc_compute_foot_position_body(int(leg_id), q_in.ctypes.data_as(c_dp), out.ctypes.data_as(c_dp))
    _check_status(lib, rc, "compute_foot_position_body")
    return out


def compute_foot_jacobian_body_cpp(leg_id: int, q_leg: np.ndarray) -> np.ndarray:
    """调用 C++17 核心计算单腿足心解析线速度雅可比 J[3, 3]。"""
    lib = get_core_lib()
    q_in = np.ascontiguousarray(q_leg, dtype=np.float64).reshape(3)
    out = np.empty((3, 3), dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    rc = lib.qnc_compute_foot_jacobian_body(int(leg_id), q_in.ctypes.data_as(c_dp), out.ctypes.data_as(c_dp))
    _check_status(lib, rc, "compute_foot_jacobian_body")
    return out


def compute_base_velocity_from_leg_cpp(
    leg_id: int,
    q_leg: np.ndarray,
    dq_leg: np.ndarray,
    omega_body: np.ndarray,
) -> np.ndarray:
    """调用 C++17 核心按单腿公式 v_B = -(J*dq + omega_B x r_B) 推算机身线速度。"""
    lib = get_core_lib()
    q_in = np.ascontiguousarray(q_leg, dtype=np.float64).reshape(3)
    dq_in = np.ascontiguousarray(dq_leg, dtype=np.float64).reshape(3)
    w_in = np.ascontiguousarray(omega_body, dtype=np.float64).reshape(3)
    out = np.empty(3, dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    rc = lib.qnc_compute_base_velocity_from_leg(
        int(leg_id),
        q_in.ctypes.data_as(c_dp),
        dq_in.ctypes.data_as(c_dp),
        w_in.ctypes.data_as(c_dp),
        out.ctypes.data_as(c_dp),
    )
    _check_status(lib, rc, "compute_base_velocity_from_leg")
    return out


class CppLegOdomEstimator:
    """封装 C++17 + Eigen 短距本体里程计 ES-EKF（仅接受白名单 ProprioPacket）。"""

    def __init__(self, cfg: LegOdomConfig | None = None) -> None:
        self._lib = get_core_lib()
        if cfg is None:
            self._handle = self._lib.qnc_leg_odom_create(None)
        else:
            c_cfg = _to_c_leg_odom_config(cfg)
            self._handle = self._lib.qnc_leg_odom_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise ValueError("无法创建 C++ LegOdomEstimator（配置非法或内存不足）")
        self._c_pkt = _QncProprioPacket()
        self._c_pkt.struct_size = ctypes.sizeof(_QncProprioPacket)
        self._c_state = _QncLegOdomState()
        self._c_state.struct_size = ctypes.sizeof(_QncLegOdomState)

    def reset(self) -> None:
        if self._handle:
            self._lib.qnc_leg_odom_reset(self._handle)

    def configure(self, cfg: LegOdomConfig) -> None:
        c_cfg = _to_c_leg_odom_config(cfg)
        rc = self._lib.qnc_leg_odom_configure(self._handle, ctypes.byref(c_cfg))
        _check_status(self._lib, rc, "LegOdomEstimator.configure")

    def update(self, pkt: ProprioPacket) -> LegOdomState:
        if not isinstance(pkt, ProprioPacket):
            raise TypeError(f"LegOdomEstimator.update 仅接受白名单 ProprioPacket，收到: {type(pkt).__name__}")
        cp = self._c_pkt
        cp.struct_size = ctypes.sizeof(_QncProprioPacket)
        cp.sim_time_s = float(pkt.sim_time_s)
        g = np.ascontiguousarray(pkt.gyro_body, dtype=np.float64).reshape(3)
        a = np.ascontiguousarray(pkt.acc_body, dtype=np.float64).reshape(3)
        q = np.ascontiguousarray(pkt.q, dtype=np.float64).reshape(12)
        dq = np.ascontiguousarray(pkt.dq, dtype=np.float64).reshape(12)
        ctypes.memmove(cp.gyro_body, g.ctypes.data, 24)
        ctypes.memmove(cp.acc_body, a.ctypes.data, 24)
        ctypes.memmove(cp.q, q.ctypes.data, 96)
        ctypes.memmove(cp.dq, dq.ctypes.data, 96)

        self._c_state.struct_size = ctypes.sizeof(_QncLegOdomState)
        rc = self._lib.qnc_leg_odom_update(
            self._handle,
            ctypes.byref(cp),
            ctypes.byref(self._c_state),
        )
        _check_status(self._lib, rc, "LegOdomEstimator.update")
        return _from_c_leg_odom_state(self._c_state)

    def state(self) -> LegOdomState:
        self._c_state.struct_size = ctypes.sizeof(_QncLegOdomState)
        rc = self._lib.qnc_leg_odom_get_state(self._handle, ctypes.byref(self._c_state))
        _check_status(self._lib, rc, "LegOdomEstimator.state")
        return _from_c_leg_odom_state(self._c_state)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.qnc_leg_odom_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
