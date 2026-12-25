#include "quad_nav_core/c_api.h"

#include <algorithm>
#include <array>
#include <cstring>

#include "quad_nav_core/depth_projection.hpp"
#include "quad_nav_core/types.hpp"

struct qnc_validator_t {
    quad_nav_core::SensorStreamValidator impl;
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

}  // extern "C"
