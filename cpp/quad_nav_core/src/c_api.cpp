#include "quad_nav_core/c_api.h"

#include <algorithm>
#include <array>
#include <cstring>

#include "quad_nav_core/depth_projection.hpp"
#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/types.hpp"

struct qnc_validator_t {
    quad_nav_core::SensorStreamValidator impl;
};

struct qnc_leg_odom_t {
    quad_nav_core::LegOdomEstimator impl;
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

}  // namespace

extern "C" {

const char* qnc_status_to_string(int32_t status) {
    return quad_nav_core::status_to_string(static_cast<quad_nav_core::Status>(status));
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
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(qnc_pointcloud_config_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }

    quad_nav_core::DepthFrameView view{};
    view.depth_m = depth_m;
    view.valid_mask = valid_mask;
    view.intrinsics.width = width;
    view.intrinsics.height = height;
    view.intrinsics.fx = K_row_major[0];
    view.intrinsics.fy = K_row_major[4];
    view.intrinsics.cx = K_row_major[2];
    view.intrinsics.cy = K_row_major[5];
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
    if (out_state->struct_size != 0U &&
        out_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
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
    if (out_state->struct_size != 0U &&
        out_state->struct_size != static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t))) {
        return static_cast<int32_t>(quad_nav_core::Status::kInvalidArgument);
    }
    to_c_leg_odom_state(odom->impl.state(), *out_state);
    return static_cast<int32_t>(quad_nav_core::Status::kOk);
}

}  // extern "C"
