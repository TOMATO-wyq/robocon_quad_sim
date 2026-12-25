#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <Eigen/Core>

#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

constexpr std::size_t kNumLegs = 4;
constexpr double kXz2FootRadiusM = 0.024;

enum class LegId : int32_t {
    kFL = 0,
    kFR = 1,
    kRR = 2,
    kRL = 3,
};

struct LegKinematicsParams {
    Eigen::Vector3d p_base_hip;
    Eigen::Vector3d p_hip_thigh;
    Eigen::Vector3d p_thigh_shank;
    Eigen::Vector3d p_shank_foot_center;
    Eigen::Vector3d axis_hip;
    Eigen::Vector3d axis_thigh;
    Eigen::Vector3d axis_shank;
    double foot_radius_m;
};

struct FootKinematicsResult {
    Eigen::Vector3d foot_pos_body = Eigen::Vector3d::Zero();
    Eigen::Matrix3d J_lin_body = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d J_ang_body = Eigen::Matrix3d::Zero();
};

const LegKinematicsParams& get_xz2_leg_params(LegId leg) noexcept;

// Compute foot sphere center position r_B in base_link frame (exact match to xz2.xml sites FL/FR/RR/RL).
Status compute_foot_position_body(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    Eigen::Vector3d& foot_pos_body_out) noexcept;

// Compute 3x3 analytical linear Jacobian J_v = d(r_B)/d(q_leg) in base_link frame.
Status compute_foot_jacobian_body(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    Eigen::Matrix3d& jacobian_out) noexcept;

// Compute foot center position, 3x3 linear Jacobian J_v, and 3x3 angular Jacobian J_w simultaneously.
Status compute_foot_kinematics_body(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    FootKinematicsResult& result_out) noexcept;

// Single-leg base linear velocity estimate assuming foot center is stationary:
// v_B = -(J_v * dq_leg + omega_B x r_B)
Status compute_base_velocity_from_leg(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    const Eigen::Vector3d& dq_leg,
    const Eigen::Vector3d& omega_body,
    Eigen::Vector3d& base_vel_body_out) noexcept;

// Single-leg base linear velocity estimate accounting for no-slip rolling of the spherical foot
// of radius foot_radius_m on a horizontal support plane whose upward unit normal in body frame is up_dir_body:
// v_B = -(J_v * dq_leg + omega_B x r_B + (omega_B + J_w * dq_leg) x (-foot_radius_m * up_dir_body))
Status compute_base_velocity_from_rolling_foot(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    const Eigen::Vector3d& dq_leg,
    const Eigen::Vector3d& omega_body,
    const Eigen::Vector3d& up_dir_body,
    double foot_radius_m,
    Eigen::Vector3d& base_vel_body_out,
    Eigen::Vector3d* foot_pos_body_out = nullptr,
    Eigen::Vector3d* foot_rel_vel_body_out = nullptr) noexcept;

}  // namespace quad_nav_core
