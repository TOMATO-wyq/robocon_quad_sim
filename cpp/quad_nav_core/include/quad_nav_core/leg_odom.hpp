#pragma once

#include <array>
#include <cstdint>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/types.hpp"

namespace quad_nav_core {

// Whitelist-only proprioceptive packet (strictly NO world pose/vel/yaw, NO contact truth, NO cmd).
struct ProprioPacket {
    double sim_time_s = 0.0;
    std::array<double, 3> gyro_body = {0.0, 0.0, 0.0};
    std::array<double, 3> acc_body = {0.0, 0.0, 9.81};
    std::array<double, kNumJoints> q = {};
    std::array<double, kNumJoints> dq = {};
};

enum class LegOdomHealth : int32_t {
    kUninitialized = 0,
    kHealthy = 1,
    kDegraded = 2,
    kAirborne = 3,
    kFault = 4,
};

struct LegOdomConfig {
    double gravity_m_s2 = 9.81;
    double foot_radius_m = kXz2FootRadiusM;
    double max_dt_s = 0.25;

    // IMU process noise continuous-time standard deviations
    double gyro_noise_rad_s = 0.015;
    double acc_noise_m_s2 = 0.65;
    double gyro_bias_rw_rad_s2 = 1e-4;
    double acc_bias_rw_m_s3 = 5e-3;

    // Leg velocity measurement base noise (m/s)
    double leg_vel_noise_xy_m_s = 0.055;
    double leg_vel_noise_z_m_s = 0.28;

    // Gravity direction tilt update noise (unit-vector rad equivalent)
    double gravity_dir_noise = 0.12;
    double gravity_acc_gate_m_s2 = 1.6;

    // Stance detector thresholds (purely kinematic + inertial, zero contact truth)
    double stance_height_sigma_m = 0.032;
    double stance_vz_sigma_m_s = 0.14;
    double stance_innov_sigma_m_s = 0.35;
    double stance_prob_min_update = 0.25;
    double stance_alpha_up = 0.45;
    double stance_alpha_down = 0.72;
    double leg_min_z_grav_m = -0.405;  // dangling over-extension limit
    double freefall_acc_min_m_s2 = 5.5;
    double freefall_acc_max_m_s2 = 22.0;

    // Robust gating (Huber + Chi-square reject)
    double huber_threshold_sigma = 2.0;
    double reject_threshold_sigma = 5.5;

    // ZUPT (Zero-Velocity Update) thresholds
    double zupt_dq_max_rad_s = 0.08;
    double zupt_gyro_max_rad_s = 0.05;
    double zupt_acc_dev_m_s2 = 0.35;
    double zupt_vel_noise_m_s = 0.004;
    double zupt_gyro_bias_noise_rad_s = 0.01;
    int32_t zupt_min_steps = 4;

    // Stance foot vertical anchor (eliminates vertical velocity rebound drift on flat & slopes)
    double foot_z_anchor_noise_m = 0.008;
    double foot_z_anchor_prob_thresh = 0.55;

    // Support-loss / airborne protection
    double no_support_vel_noise_scale = 6.0;
    double no_support_pos_noise_m_s = 0.25;
};

struct LegOdomState {
    double sim_time_s = 0.0;
    bool initialized = false;
    LegOdomHealth health = LegOdomHealth::kUninitialized;
    double confidence = 0.0;  // [0.0, 1.0]

    // Pose & velocity in odom frame O (initial origin (0,0,0), initial yaw=0, +Z anti-gravity)
    std::array<double, 3> pos_odom = {0.0, 0.0, 0.0};
    std::array<double, 4> quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
    std::array<double, 3> vel_odom = {0.0, 0.0, 0.0};
    std::array<double, 3> vel_body = {0.0, 0.0, 0.0};
    std::array<double, 3> ang_vel_body = {0.0, 0.0, 0.0};

    // Estimated IMU biases in body frame
    std::array<double, 3> gyro_bias = {0.0, 0.0, 0.0};
    std::array<double, 3> acc_bias = {0.0, 0.0, 0.0};

    // Diagonal & 6x6 covariances (row-major) for ROS 2 Odometry
    // pose_cov_6x6 order: (x, y, z, roll, pitch, yaw)
    // twist_cov_6x6 order: (vx, vy, vz, wx, wy, wz) in base_link frame
    std::array<double, 36> pose_cov_6x6 = {};
    std::array<double, 36> twist_cov_6x6 = {};

    // Per-leg stance probability [FL, FR, RR, RL] in [0, 1]
    std::array<double, kNumLegs> stance_prob = {0.0, 0.0, 0.0, 0.0};
    int32_t active_stance_legs = 0;
    bool zupt_active = false;
};

Status validate_proprio_packet(const ProprioPacket& pkt) noexcept;
Status validate_leg_odom_config(const LegOdomConfig& cfg) noexcept;

class LegOdomEstimator {
public:
    LegOdomEstimator() noexcept;
    explicit LegOdomEstimator(const LegOdomConfig& cfg) noexcept;

    Status configure(const LegOdomConfig& cfg) noexcept;
    void reset() noexcept;

    // Process one synchronous whitelist ProprioPacket.
    // On error (NaN/Inf, negative/zero/duplicate/regressing timestamp, etc.), returns non-kOk
    // and guarantees internal filter state is completely unmodified.
    Status update(const ProprioPacket& pkt, LegOdomState& state_out) noexcept;

    LegOdomState state() const noexcept;
    std::array<double, 15> state_variance_diag() const noexcept {
        std::array<double, 15> diag{};
        for (int i = 0; i < 15; ++i) {
            diag[static_cast<std::size_t>(i)] = P_(i, i);
        }
        return diag;
    }
    const LegOdomConfig& config() const noexcept { return cfg_; }
    bool is_initialized() const noexcept { return initialized_; }

private:
    using Mat15 = Eigen::Matrix<double, 15, 15>;
    using Vec15 = Eigen::Matrix<double, 15, 1>;

    void initialize_from_packet(const ProprioPacket& pkt) noexcept;
    void propagate_imu(
        const Eigen::Vector3d& gyro_meas,
        const Eigen::Vector3d& acc_meas,
        double dt) noexcept;
    void update_velocity_measurement(
        const Eigen::Vector3d& vel_odom_meas,
        const Eigen::Matrix3d& R_meas) noexcept;
    void update_pos_z_measurement(double z_odom_meas, double sigma_z) noexcept;
    void update_gravity_direction(const Eigen::Vector3d& acc_meas) noexcept;
    void update_zupt(const Eigen::Vector3d& gyro_meas, bool update_gyro_bias) noexcept;
    void inject_error_state(const Vec15& dx, bool allow_yaw_update) noexcept;
    void enforce_covariance_health() noexcept;
    LegOdomState build_state_snapshot(double sim_time_s) const noexcept;

    LegOdomConfig cfg_{};

    bool initialized_ = false;
    double last_time_s_ = 0.0;
    Eigen::Vector3d prev_gyro_meas_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d prev_acc_meas_ = Eigen::Vector3d(0.0, 0.0, 9.81);

    // Nominal state
    Eigen::Vector3d p_odom_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_odom_ = Eigen::Vector3d::Zero();
    Eigen::Quaterniond q_ob_ = Eigen::Quaterniond::Identity();
    Eigen::Vector3d bg_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_omega_body_ = Eigen::Vector3d::Zero();

    // Error covariance P (15x15): [dp(0:3), dv(3:6), dtheta_body(6:9), dbg(9:12), dba(12:15)]
    Mat15 P_ = Mat15::Identity();

    // Stance / ZUPT / Health state
    std::array<double, kNumLegs> stance_prob_ = {0.0, 0.0, 0.0, 0.0};
    std::array<bool, kNumLegs> foot_anchor_valid_ = {false, false, false, false};
    std::array<double, kNumLegs> foot_anchor_z_ = {0.0, 0.0, 0.0, 0.0};
    int32_t active_stance_legs_ = 0;
    int32_t static_streak_ = 0;
    int32_t strict_static_streak_ = 0;
    int32_t no_support_streak_ = 0;
    bool zupt_active_ = false;
    double confidence_ = 0.0;
    LegOdomHealth health_ = LegOdomHealth::kUninitialized;
};

}  // namespace quad_nav_core
