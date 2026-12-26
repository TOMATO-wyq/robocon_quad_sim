#include "quad_nav_core/leg_odom.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace quad_nav_core {

namespace {

inline bool all_finite_3(const std::array<double, 3>& a) noexcept {
    return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
}

inline bool all_finite_12(const std::array<double, kNumJoints>& a) noexcept {
    for (double v : a) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) noexcept {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return S;
}

inline Eigen::Quaterniond exp_so3_quat(const Eigen::Vector3d& phi) noexcept {
    const double theta = phi.norm();
    if (theta < 1e-10) {
        Eigen::Quaterniond dq(1.0, 0.5 * phi.x(), 0.5 * phi.y(), 0.5 * phi.z());
        dq.normalize();
        return dq;
    }
    const double half = 0.5 * theta;
    const double s = std::sin(half) / theta;
    return Eigen::Quaterniond(std::cos(half), s * phi.x(), s * phi.y(), s * phi.z());
}

inline Eigen::Matrix3d exp_so3_mat(const Eigen::Vector3d& phi) noexcept {
    const double theta = phi.norm();
    if (theta < 1e-10) {
        return Eigen::Matrix3d::Identity() + skew(phi);
    }
    const Eigen::Matrix3d K = skew(phi / theta);
    return Eigen::Matrix3d::Identity() + std::sin(theta) * K + (1.0 - std::cos(theta)) * (K * K);
}

inline void canonicalize_quat_sign(Eigen::Quaterniond& q) noexcept {
    q.normalize();
    if (q.w() < 0.0) {
        q.coeffs() = -q.coeffs();
    }
}

// Compute initial tilt-only orientation q_OB (yaw == 0) from body specific force f_B ~ R_OB^T * [0, 0, +g].
Eigen::Quaterniond initial_tilt_quat_from_acc(const Eigen::Vector3d& acc_body) noexcept {
    const double norm = acc_body.norm();
    if (!std::isfinite(norm) || norm < 2.0 || norm > 30.0) {
        return Eigen::Quaterniond::Identity();
    }
    const Eigen::Vector3d u = acc_body / norm;
    // For R_OB = Ry(pitch) * Rx(roll), R_OB^T * [0,0,1]^T = [-sin(p), cos(p)*sin(r), cos(p)*cos(r)]^T
    const double pitch = std::asin(std::clamp(-u.x(), -1.0, 1.0));
    double roll = 0.0;
    if (std::hypot(u.y(), u.z()) > 1e-9) {
        roll = std::atan2(u.y(), u.z());
    }
    const double cr2 = std::cos(0.5 * roll), sr2 = std::sin(0.5 * roll);
    const double cp2 = std::cos(0.5 * pitch), sp2 = std::sin(0.5 * pitch);
    // q_y(pitch) * q_x(roll)
    Eigen::Quaterniond q(
        cp2 * cr2,
        cp2 * sr2,
        sp2 * cr2,
        -sp2 * sr2);
    canonicalize_quat_sign(q);
    return q;
}

}  // namespace

Status validate_proprio_packet(const ProprioPacket& pkt) noexcept {
    if (!std::isfinite(pkt.sim_time_s) ||
        !all_finite_3(pkt.gyro_body) ||
        !all_finite_3(pkt.acc_body) ||
        !all_finite_12(pkt.q) ||
        !all_finite_12(pkt.dq)) {
        return Status::kNonFiniteValue;
    }
    if (pkt.sim_time_s <= 0.0) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

Status validate_leg_odom_config(const LegOdomConfig& cfg) noexcept {
    const double vals[] = {
        cfg.gravity_m_s2,
        cfg.foot_radius_m,
        cfg.max_dt_s,
        cfg.gyro_noise_rad_s,
        cfg.acc_noise_m_s2,
        cfg.gyro_bias_rw_rad_s2,
        cfg.acc_bias_rw_m_s3,
        cfg.leg_vel_noise_xy_m_s,
        cfg.leg_vel_noise_z_m_s,
        cfg.gravity_dir_noise,
        cfg.gravity_acc_gate_m_s2,
        cfg.stance_height_sigma_m,
        cfg.stance_vz_sigma_m_s,
        cfg.stance_innov_sigma_m_s,
        cfg.stance_prob_min_update,
        cfg.stance_alpha_up,
        cfg.stance_alpha_down,
        cfg.leg_min_z_grav_m,
        cfg.freefall_acc_min_m_s2,
        cfg.freefall_acc_max_m_s2,
        cfg.huber_threshold_sigma,
        cfg.reject_threshold_sigma,
        cfg.zupt_dq_max_rad_s,
        cfg.zupt_gyro_max_rad_s,
        cfg.zupt_acc_dev_m_s2,
        cfg.zupt_vel_noise_m_s,
        cfg.zupt_gyro_bias_noise_rad_s,
        cfg.foot_z_anchor_noise_m,
        cfg.foot_z_anchor_prob_thresh,
        cfg.no_support_vel_noise_scale,
        cfg.no_support_pos_noise_m_s,
    };
    for (double v : vals) {
        if (!std::isfinite(v)) {
            return Status::kNonFiniteValue;
        }
    }
    if (cfg.gravity_m_s2 <= 0.0 || cfg.foot_radius_m < 0.0 || cfg.max_dt_s <= 0.0 ||
        cfg.gyro_noise_rad_s <= 0.0 || cfg.acc_noise_m_s2 <= 0.0 ||
        cfg.gyro_bias_rw_rad_s2 <= 0.0 || cfg.acc_bias_rw_m_s3 <= 0.0 ||
        cfg.leg_vel_noise_xy_m_s <= 0.0 || cfg.leg_vel_noise_z_m_s <= 0.0 ||
        cfg.gravity_dir_noise <= 0.0 || cfg.gravity_acc_gate_m_s2 <= 0.0 ||
        cfg.stance_height_sigma_m <= 0.0 || cfg.stance_vz_sigma_m_s <= 0.0 ||
        cfg.stance_innov_sigma_m_s <= 0.0 ||
        !(cfg.stance_prob_min_update > 0.0 && cfg.stance_prob_min_update < 1.0) ||
        !(cfg.stance_alpha_up > 0.0 && cfg.stance_alpha_up <= 1.0) ||
        !(cfg.stance_alpha_down > 0.0 && cfg.stance_alpha_down <= 1.0) ||
        !(cfg.freefall_acc_min_m_s2 > 0.0 && cfg.freefall_acc_min_m_s2 < cfg.freefall_acc_max_m_s2) ||
        !(cfg.huber_threshold_sigma > 0.0 && cfg.huber_threshold_sigma < cfg.reject_threshold_sigma) ||
        cfg.zupt_dq_max_rad_s <= 0.0 || cfg.zupt_gyro_max_rad_s <= 0.0 ||
        cfg.zupt_acc_dev_m_s2 <= 0.0 || cfg.zupt_vel_noise_m_s <= 0.0 ||
        cfg.zupt_gyro_bias_noise_rad_s <= 0.0 || cfg.zupt_min_steps < 1 ||
        cfg.foot_z_anchor_noise_m <= 0.0 ||
        !(cfg.foot_z_anchor_prob_thresh > 0.0 && cfg.foot_z_anchor_prob_thresh < 1.0) ||
        cfg.no_support_vel_noise_scale < 1.0 || cfg.no_support_pos_noise_m_s < 0.0) {
        return Status::kInvalidArgument;
    }
    return Status::kOk;
}

LegOdomEstimator::LegOdomEstimator() noexcept {
    reset();
}

LegOdomEstimator::LegOdomEstimator(const LegOdomConfig& cfg) noexcept {
    if (validate_leg_odom_config(cfg) == Status::kOk) {
        cfg_ = cfg;
    }
    reset();
}

Status LegOdomEstimator::configure(const LegOdomConfig& cfg) noexcept {
    const Status st = validate_leg_odom_config(cfg);
    if (st != Status::kOk) {
        return st;
    }
    cfg_ = cfg;
    reset();
    return Status::kOk;
}

void LegOdomEstimator::reset() noexcept {
    initialized_ = false;
    last_time_s_ = 0.0;
    prev_gyro_meas_.setZero();
    prev_acc_meas_ = Eigen::Vector3d(0.0, 0.0, cfg_.gravity_m_s2);

    p_odom_.setZero();
    v_odom_.setZero();
    q_ob_ = Eigen::Quaterniond::Identity();
    bg_.setZero();
    ba_.setZero();
    last_omega_body_.setZero();

    P_.setZero();
    P_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-6;   // position
    P_.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 0.04;   // velocity
    P_.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * 1e-3;   // roll/pitch/yaw
    P_(8, 8) = 1e-6;                                             // initial yaw = 0 exact by definition
    P_.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * 1e-4;   // gyro bias
    P_.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * 1e-2; // acc bias

    stance_prob_ = {0.0, 0.0, 0.0, 0.0};
    foot_anchor_valid_ = {false, false, false, false};
    foot_anchor_z_ = {0.0, 0.0, 0.0, 0.0};
    active_stance_legs_ = 0;
    static_streak_ = 0;
    strict_static_streak_ = 0;
    no_support_streak_ = 0;
    zupt_active_ = false;
    confidence_ = 0.0;
    health_ = LegOdomHealth::kUninitialized;
}

void LegOdomEstimator::initialize_from_packet(const ProprioPacket& pkt) noexcept {
    const Eigen::Vector3d gyro_meas(pkt.gyro_body[0], pkt.gyro_body[1], pkt.gyro_body[2]);
    const Eigen::Vector3d acc_meas(pkt.acc_body[0], pkt.acc_body[1], pkt.acc_body[2]);

    reset();
    q_ob_ = initial_tilt_quat_from_acc(acc_meas);
    p_odom_.setZero();
    v_odom_.setZero();
    bg_.setZero();
    ba_.setZero();
    last_omega_body_ = gyro_meas;
    prev_gyro_meas_ = gyro_meas;
    prev_acc_meas_ = acc_meas;
    last_time_s_ = pkt.sim_time_s;
    initialized_ = true;

    const double acc_norm = acc_meas.norm();
    const bool freefall = (acc_norm < cfg_.freefall_acc_min_m_s2 || acc_norm > cfg_.freefall_acc_max_m_s2);

    // Initialize stance probabilities from foot heights on frame 0
    const Eigen::Matrix3d R_ob = q_ob_.toRotationMatrix();
    const Eigen::Vector3d up_body = R_ob.transpose().col(2);
    std::array<double, kNumLegs> foot_z_grav{};
    std::array<double, kNumLegs> foot_z_body{};
    double min_z_body = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < kNumLegs; ++i) {
        const Eigen::Vector3d q_leg(pkt.q[i * 3 + 0], pkt.q[i * 3 + 1], pkt.q[i * 3 + 2]);
        Eigen::Vector3d pf = Eigen::Vector3d::Zero();
        if (compute_foot_position_body(static_cast<LegId>(i), q_leg, pf) == Status::kOk) {
            foot_z_grav[i] = up_body.dot(pf) - cfg_.foot_radius_m;
            foot_z_body[i] = pf.z() - cfg_.foot_radius_m;
            min_z_body = std::min(min_z_body, foot_z_body[i]);
        } else {
            foot_z_grav[i] = 0.0;
            foot_z_body[i] = 0.0;
        }
    }

    int32_t active = 0;
    for (std::size_t i = 0; i < kNumLegs; ++i) {
        if (freefall || foot_z_grav[i] < cfg_.leg_min_z_grav_m) {
            stance_prob_[i] = 0.0;
        } else {
            const double dz = std::max(0.0, foot_z_body[i] - min_z_body);
            const double sh = std::exp(-std::pow(dz / cfg_.stance_height_sigma_m, 2));
            stance_prob_[i] = sh;
            if (sh >= cfg_.stance_prob_min_update) {
                ++active;
            }
            if (sh >= cfg_.foot_z_anchor_prob_thresh) {
                foot_anchor_valid_[i] = true;
                foot_anchor_z_[i] = foot_z_grav[i];  // p_odom_.z() == 0 at init
            }
        }
    }
    active_stance_legs_ = active;

    if (freefall || active == 0) {
        health_ = LegOdomHealth::kAirborne;
        confidence_ = 0.10;
        no_support_streak_ = 1;
    } else {
        health_ = LegOdomHealth::kHealthy;
        confidence_ = (active >= 2) ? 0.90 : 0.65;
    }
}

void LegOdomEstimator::propagate_imu(
    const Eigen::Vector3d& gyro_meas,
    const Eigen::Vector3d& acc_meas,
    double dt) noexcept {
    const Eigen::Vector3d omega_prev = prev_gyro_meas_ - bg_;
    const Eigen::Vector3d omega_curr = gyro_meas - bg_;
    const Eigen::Vector3d omega_mid = 0.5 * (omega_prev + omega_curr);

    const Eigen::Vector3d f_prev = prev_acc_meas_ - ba_;
    const Eigen::Vector3d f_curr = acc_meas - ba_;
    const Eigen::Vector3d f_mid = 0.5 * (f_prev + f_curr);

    const Eigen::Matrix3d R_prev = q_ob_.toRotationMatrix();
    const Eigen::Quaterniond q_mid = (q_ob_ * exp_so3_quat(0.5 * omega_mid * dt)).normalized();
    const Eigen::Matrix3d R_mid = q_mid.toRotationMatrix();

    Eigen::Quaterniond q_next = q_ob_ * exp_so3_quat(omega_mid * dt);
    canonicalize_quat_sign(q_next);
    const Eigen::Matrix3d R_next = q_next.toRotationMatrix();

    const Eigen::Vector3d g_odom(0.0, 0.0, -cfg_.gravity_m_s2);
    const Eigen::Vector3d a_prev = R_prev * f_prev + g_odom;
    const Eigen::Vector3d a_next = R_next * f_curr + g_odom;
    const Eigen::Vector3d a_avg = 0.5 * (a_prev + a_next);

    p_odom_ += v_odom_ * dt + 0.5 * a_avg * dt * dt;
    v_odom_ += a_avg * dt;
    q_ob_ = q_next;
    last_omega_body_ = omega_curr;

    // Error-state transition matrix Fx (15x15), body-frame right attitude error
    Mat15 Fx = Mat15::Identity();
    const Eigen::Matrix3d R_f_skew = R_mid * skew(f_mid);
    Fx.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
    Fx.block<3, 3>(0, 6) = -0.5 * R_f_skew * dt * dt;
    Fx.block<3, 3>(0, 12) = -0.5 * R_mid * dt * dt;

    Fx.block<3, 3>(3, 6) = -R_f_skew * dt;
    Fx.block<3, 3>(3, 12) = -R_mid * dt;

    Fx.block<3, 3>(6, 6) = exp_so3_mat(-omega_mid * dt);
    Fx.block<3, 3>(6, 9) = -Eigen::Matrix3d::Identity() * dt;

    // Discrete process noise Q_d
    Mat15 Qd = Mat15::Zero();
    const double sa2 = cfg_.acc_noise_m_s2 * cfg_.acc_noise_m_s2;
    const double sg2 = cfg_.gyro_noise_rad_s * cfg_.gyro_noise_rad_s;
    const double sbg2 = cfg_.gyro_bias_rw_rad_s2 * cfg_.gyro_bias_rw_rad_s2;
    const double sba2 = cfg_.acc_bias_rw_m_s3 * cfg_.acc_bias_rw_m_s3;

    const double q_p = 0.25 * sa2 * dt * dt * dt + 1e-6 * dt;
    const double q_v = sa2 * dt;
    const double q_pv = 0.5 * sa2 * dt * dt;
    const double q_th = sg2 * dt;

    Qd.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * q_p;
    Qd.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * q_pv;
    Qd.block<3, 3>(3, 0) = Eigen::Matrix3d::Identity() * q_pv;
    Qd.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * q_v;
    Qd.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * q_th;
    Qd.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * (sbg2 * dt);
    Qd.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * (sba2 * dt);

    P_ = Fx * P_ * Fx.transpose() + Qd;
    enforce_covariance_health();
}

void LegOdomEstimator::inject_error_state(const Vec15& dx, bool allow_yaw_update) noexcept {
    p_odom_ += dx.segment<3>(0);
    v_odom_ += dx.segment<3>(3);

    Eigen::Vector3d dtheta = dx.segment<3>(6);
    if (!allow_yaw_update) {
        // Project out world-vertical (yaw) axis in body frame so gravity update NEVER perturbs yaw
        const Eigen::Vector3d up_body = q_ob_.toRotationMatrix().transpose().col(2);
        dtheta -= up_body * up_body.dot(dtheta);
    }
    if (dtheta.norm() > 1e-12) {
        q_ob_ = q_ob_ * exp_so3_quat(dtheta);
        canonicalize_quat_sign(q_ob_);
    }

    bg_ += dx.segment<3>(9);
    ba_ += dx.segment<3>(12);

    // Clamp biases to physically reasonable bounds to prevent divergence under extreme disturbances
    bg_ = bg_.cwiseMax(-0.35).cwiseMin(0.35);
    ba_ = ba_.cwiseMax(-1.5).cwiseMin(1.5);
}

void LegOdomEstimator::enforce_covariance_health() noexcept {
    P_ = 0.5 * (P_ + P_.transpose());
    constexpr double kMinVar = 1e-12;
    constexpr double kMaxVar = 1e4;
    for (int i = 0; i < 15; ++i) {
        if (!std::isfinite(P_(i, i)) || P_(i, i) < kMinVar) {
            P_(i, i) = kMinVar;
        } else if (P_(i, i) > kMaxVar) {
            P_(i, i) = kMaxVar;
        }
    }
}

void LegOdomEstimator::update_velocity_measurement(
    const Eigen::Vector3d& vel_odom_meas,
    const Eigen::Matrix3d& R_meas) noexcept {
    // Observation model: z = v_odom + noise => H = [0, I_3, 0, 0, 0]
    Eigen::Matrix<double, 3, 15> H = Eigen::Matrix<double, 3, 15>::Zero();
    H.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();

    const Eigen::Vector3d innov = vel_odom_meas - v_odom_;
    const Eigen::Matrix3d S = P_.block<3, 3>(3, 3) + R_meas;
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(S);
    if (ldlt.info() != Eigen::Success) {
        return;
    }

    const Eigen::Matrix<double, 15, 3> PHt = P_.block<15, 3>(0, 3);
    Eigen::Matrix<double, 15, 3> K = ldlt.solve(PHt.transpose()).transpose();
    if (!K.allFinite()) {
        return;
    }

    // Decoupled velocity measurement update: zero masked gain rows BEFORE both dx and Joseph P update
    // so un-updated states (pos, attitude, gyro bias) never have their covariance artificially shrunk.
    K.block<3, 3>(0, 0).setZero();
    K.block<3, 3>(6, 0).setZero();
    K.block<3, 3>(9, 0).setZero();

    const Vec15 dx = K * innov;
    inject_error_state(dx, false);

    // Joseph form covariance update (consistent with masked gain K)
    const Mat15 I_KH = Mat15::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R_meas * K.transpose();
    enforce_covariance_health();
}

void LegOdomEstimator::update_pos_z_measurement(double z_odom_meas, double sigma_z) noexcept {
    // 1D observation on p_odom.z: H = e_2^T (index 2 in 15-DoF error state)
    const double r_var = sigma_z * sigma_z;
    const double innov = z_odom_meas - p_odom_.z();
    const double s = P_(2, 2) + r_var;
    if (!std::isfinite(s) || s < 1e-12) {
        return;
    }
    Vec15 K = P_.col(2) / s;
    if (!K.allFinite()) {
        return;
    }
    // Only correct vertical position and vertical velocity (zero masked rows of K BEFORE dx and P update)
    K(0) = 0.0;
    K(1) = 0.0;
    K(3) = 0.0;
    K(4) = 0.0;
    K.segment<3>(6).setZero();
    K.segment<3>(9).setZero();
    K.segment<3>(12).setZero();

    const Vec15 dx = K * innov;
    inject_error_state(dx, false);

    // Joseph form for rank-1 H = e_2^T (consistent with masked gain K)
    Mat15 I_KH = Mat15::Identity();
    I_KH.col(2) -= K;
    P_ = I_KH * P_ * I_KH.transpose() + (K * K.transpose()) * r_var;
    enforce_covariance_health();
}

void LegOdomEstimator::update_gravity_direction(const Eigen::Vector3d& acc_meas) noexcept {
    const Eigen::Vector3d f_corr = acc_meas - ba_;
    const double f_norm = f_corr.norm();
    const double acc_dev = std::abs(f_norm - cfg_.gravity_m_s2);
    if (!std::isfinite(f_norm) || f_norm < 1.0 || acc_dev > cfg_.gravity_acc_gate_m_s2) {
        return;
    }

    const Eigen::Vector3d z_u = f_corr / f_norm;
    const Eigen::Matrix3d R_ob = q_ob_.toRotationMatrix();
    const Eigen::Vector3d h_u = R_ob.transpose().col(2);  // predicted up vector in body frame

    const Eigen::Vector3d innov = z_u - h_u;

    // H_u = d(R_OB^T e_z)/d(dtheta_body) = [h_u]_x (strictly orthogonal to world yaw!)
    Eigen::Matrix<double, 3, 15> H = Eigen::Matrix<double, 3, 15>::Zero();
    H.block<3, 3>(0, 6) = skew(h_u);

    // Dynamically inflate measurement noise as dynamic acceleration increases
    const double dyn_scale = 1.0 + 4.0 * std::pow(acc_dev / cfg_.gravity_acc_gate_m_s2, 2);
    const double sigma = cfg_.gravity_dir_noise * dyn_scale;
    const Eigen::Matrix3d R_meas = Eigen::Matrix3d::Identity() * (sigma * sigma);

    const Eigen::Matrix3d S = H * P_ * H.transpose() + R_meas;
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(S);
    if (ldlt.info() != Eigen::Success) {
        return;
    }

    Eigen::Matrix<double, 15, 3> K = ldlt.solve((P_ * H.transpose()).transpose()).transpose();
    if (!K.allFinite()) {
        return;
    }

    // Gravity direction corrects roll/pitch only; zero masked rows of K (and project out yaw)
    // BEFORE both state injection and Joseph covariance update so un-updated states (including bg)
    // never lose variance.
    K.block<3, 3>(0, 0).setZero();
    K.block<3, 3>(3, 0).setZero();
    K.block<3, 3>(6, 0) -= h_u * (h_u.transpose() * K.block<3, 3>(6, 0));
    K.block<3, 3>(9, 0).setZero();
    K.block<3, 3>(12, 0).setZero();

    const Vec15 dx = K * innov;
    inject_error_state(dx, false);

    const Mat15 I_KH = Mat15::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R_meas * K.transpose();
    enforce_covariance_health();
}

void LegOdomEstimator::update_zupt(const Eigen::Vector3d& gyro_meas, bool update_gyro_bias) noexcept {
    // 1. Tight zero linear velocity update
    const double sv2 = cfg_.zupt_vel_noise_m_s * cfg_.zupt_vel_noise_m_s;
    update_velocity_measurement(Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity() * sv2);

    if (!update_gyro_bias) {
        return;
    }

    // 2. Online gyro bias update only during verified strict stillness
    Eigen::Matrix<double, 3, 15> H = Eigen::Matrix<double, 3, 15>::Zero();
    H.block<3, 3>(0, 9) = Eigen::Matrix3d::Identity();

    const Eigen::Vector3d innov = gyro_meas - bg_;
    const double sb2 = cfg_.zupt_gyro_bias_noise_rad_s * cfg_.zupt_gyro_bias_noise_rad_s;
    const Eigen::Matrix3d R_meas = Eigen::Matrix3d::Identity() * sb2;

    const Eigen::Matrix3d S = P_.block<3, 3>(9, 9) + R_meas;
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(S);
    if (ldlt.info() != Eigen::Success) {
        return;
    }
    Eigen::Matrix<double, 15, 3> K = ldlt.solve(P_.block<15, 3>(0, 9).transpose()).transpose();
    if (!K.allFinite()) {
        return;
    }
    // Zero masked rows of K BEFORE both dx and Joseph covariance update
    K.block<3, 3>(0, 0).setZero();
    K.block<3, 3>(3, 0).setZero();
    K.block<3, 3>(6, 0).setZero();
    K.block<3, 3>(12, 0).setZero();

    const Vec15 dx = K * innov;
    inject_error_state(dx, false);

    const Mat15 I_KH = Mat15::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R_meas * K.transpose();
    enforce_covariance_health();
}

Status LegOdomEstimator::update(const ProprioPacket& pkt, LegOdomState& state_out) noexcept {
    const Status st = validate_proprio_packet(pkt);
    if (st != Status::kOk) {
        return st;
    }

    if (!initialized_) {
        initialize_from_packet(pkt);
        state_out = build_state_snapshot(pkt.sim_time_s);
        return Status::kOk;
    }

    const double dt_raw = pkt.sim_time_s - last_time_s_;
    if (!(dt_raw > 0.0) || !std::isfinite(dt_raw)) {
        return Status::kNonMonotonicTimestamp;
    }

    const Eigen::Vector3d gyro_meas(pkt.gyro_body[0], pkt.gyro_body[1], pkt.gyro_body[2]);
    const Eigen::Vector3d acc_meas(pkt.acc_body[0], pkt.acc_body[1], pkt.acc_body[2]);

    // Handle unusually large dt safely by subdividing propagation and flagging degraded health
    const bool large_dt = (dt_raw > cfg_.max_dt_s);
    const double dt_eff = std::min(dt_raw, 2.0);
    const int n_sub = std::max(1, static_cast<int>(std::ceil(dt_eff / 0.05)));
    const double sub_dt = dt_eff / static_cast<double>(n_sub);
    for (int s = 0; s < n_sub; ++s) {
        propagate_imu(gyro_meas, acc_meas, sub_dt);
    }

    // Check free-fall / extreme impact anomaly from accelerometer specific force
    const double acc_norm = (acc_meas - ba_).norm();
    const bool freefall = (acc_norm < cfg_.freefall_acc_min_m_s2 || acc_norm > cfg_.freefall_acc_max_m_s2);

    // Compute per-leg kinematics and candidate base velocity estimates
    const Eigen::Matrix3d R_ob = q_ob_.toRotationMatrix();
    const Eigen::Vector3d up_body = R_ob.transpose().col(2);
    const Eigen::Vector3d omega_body = gyro_meas - bg_;

    std::array<Eigen::Vector3d, kNumLegs> v_odom_leg{};
    std::array<double, kNumLegs> foot_z_grav{};
    std::array<double, kNumLegs> foot_z_body{};
    std::array<double, kNumLegs> foot_vz_odom{};
    double min_z_grav = std::numeric_limits<double>::infinity();
    double min_z_body = std::numeric_limits<double>::infinity();
    double max_abs_dq = 0.0;

    for (std::size_t i = 0; i < kNumLegs; ++i) {
        const Eigen::Vector3d q_leg(pkt.q[i * 3 + 0], pkt.q[i * 3 + 1], pkt.q[i * 3 + 2]);
        const Eigen::Vector3d dq_leg(pkt.dq[i * 3 + 0], pkt.dq[i * 3 + 1], pkt.dq[i * 3 + 2]);
        max_abs_dq = std::max(max_abs_dq, dq_leg.cwiseAbs().maxCoeff());

        Eigen::Vector3d v_b = Eigen::Vector3d::Zero();
        Eigen::Vector3d pf = Eigen::Vector3d::Zero();
        Eigen::Vector3d v_rel_b = Eigen::Vector3d::Zero();
        compute_base_velocity_from_rolling_foot(
            static_cast<LegId>(i),
            q_leg,
            dq_leg,
            omega_body,
            up_body,
            cfg_.foot_radius_m,
            v_b,
            &pf,
            &v_rel_b);

        v_odom_leg[i] = R_ob * v_b;
        foot_z_grav[i] = up_body.dot(pf) - cfg_.foot_radius_m;
        foot_z_body[i] = pf.z() - cfg_.foot_radius_m;
        foot_vz_odom[i] = v_odom_.z() + up_body.dot(v_rel_b);
    }

    // Compute lowest supporting foot height excluding legs actively plunging downward off a ledge
    // (on flat ground all stance legs satisfy |foot_vz_odom| < 0.22 so behavior is bit-identical).
    for (std::size_t i = 0; i < kNumLegs; ++i) {
        if (std::abs(foot_vz_odom[i]) < 0.22) {
            min_z_grav = std::min(min_z_grav, foot_z_grav[i]);
            min_z_body = std::min(min_z_body, foot_z_body[i]);
        }
    }
    if (!std::isfinite(min_z_body)) {
        for (std::size_t i = 0; i < kNumLegs; ++i) {
            min_z_grav = std::min(min_z_grav, foot_z_grav[i]);
            min_z_body = std::min(min_z_body, foot_z_body[i]);
        }
    }

    // Build consensus velocity from the lowest legs (helps handle rapid body acceleration without false rejection).
    // When front and rear feet span a multi-elevation step/ledge (> 5.5 cm vertical separation),
    // prefer legs with tightest inertial velocity agreement instead of a plunging/impacting lower foot.
    std::array<std::size_t, kNumLegs> order = {0, 1, 2, 3};
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return foot_z_body[a] < foot_z_body[b];
    });
    const bool multi_level_step = (foot_z_body[order[2]] - foot_z_body[order[0]]) > 0.055;
    if (multi_level_step) {
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return (v_odom_leg[a] - v_odom_).norm() < (v_odom_leg[b] - v_odom_).norm();
        });
    }
    const Eigen::Vector3d v_low_pair = 0.5 * (v_odom_leg[order[0]] + v_odom_leg[order[1]]);
    const double low_pair_spread = (v_odom_leg[order[0]] - v_odom_leg[order[1]]).norm();

    // Estimate whitelist-only stance probabilities with hysteresis
    const double v_cov_std = std::sqrt(std::max(0.0, P_.block<3, 3>(3, 3).trace() / 3.0));
    const double innov_sigma = std::max(cfg_.stance_innov_sigma_m_s, 1.5 * v_cov_std + 0.25);

    std::array<double, kNumLegs> raw_prob{};
    for (std::size_t i = 0; i < kNumLegs; ++i) {
        if (freefall) {
            raw_prob[i] = 0.0;
            continue;
        }
        // Over-extended dangling leg penalty
        const double over_ext = std::max(0.0, cfg_.leg_min_z_grav_m - foot_z_grav[i]);
        const double s_reach = std::exp(-std::pow(over_ext / 0.015, 2));

        // Relative height above lowest supporting foot (use body-frame & gravity-aligned blend so
        // both level flat-ground tilt and sloped ramps keep all stance feet supported)
        const double dz_body = std::max(0.0, foot_z_body[i] - min_z_body);
        const double dz_grav = std::max(0.0, foot_z_grav[i] - min_z_grav);
        const double dz = 0.7 * dz_body + 0.3 * std::min(dz_body, dz_grav);
        const double s_h = std::exp(-std::pow(dz / cfg_.stance_height_sigma_m, 2));

        // Foot vertical speed near zero in odom frame.
        // When consecutive no-support ticks accumulate (e.g. stepping down a 10 cm ledge impact),
        // widen vz_sigma with vertical velocity uncertainty P_(5,5) just like innov_sigma above
        // so stance re-acquisition cannot deadlock after touchdown while flat/airborne remain intact.
        const double vz_cov_std = std::sqrt(std::max(0.0, P_(5, 5)));
        const double vz_sigma = (no_support_streak_ >= 2)
            ? std::max(cfg_.stance_vz_sigma_m_s, 2.0 * vz_cov_std + 0.15)
            : cfg_.stance_vz_sigma_m_s;
        const double s_vz = std::exp(-std::pow(foot_vz_odom[i] / vz_sigma, 2));

        // Innovation consistency vs inertial prediction (and multi-leg consensus when pair agrees)
        const double err_pred = (v_odom_leg[i] - v_odom_).norm();
        double err_ref = err_pred;
        if (low_pair_spread < 0.25 && err_pred < 1.2) {
            const double err_cons = (v_odom_leg[i] - v_low_pair).norm();
            err_ref = 0.65 * err_pred + 0.35 * err_cons;
        }
        const double s_innov = std::exp(-std::pow(err_ref / innov_sigma, 2));

        // Multi-elevation step/ledge support: when front and rear feet stand on surfaces differing
        // by up to ~14 cm (e.g. climbing onto or stepping off a 10 cm bridge), a kinematically
        // stationary foot (low |foot_vz_odom| and tight velocity agreement) remains in stance.
        const double s_h_eff =
            (std::abs(foot_vz_odom[i]) < 0.18 && err_pred < 0.24 && dz > 0.038 && dz < 0.14)
                ? std::max(s_h, 0.85)
                : s_h;

        raw_prob[i] = std::clamp(s_reach * s_h_eff * s_vz * s_innov, 0.0, 1.0);
    }

    // Asymmetric hysteresis smoothing: fast drop on liftoff/slip/airborne, cautious rise on touchdown impact
    for (std::size_t i = 0; i < kNumLegs; ++i) {
        if (freefall) {
            stance_prob_[i] = 0.0;
        } else {
            const double alpha = (raw_prob[i] >= stance_prob_[i]) ? cfg_.stance_alpha_up : cfg_.stance_alpha_down;
            stance_prob_[i] = std::clamp((1.0 - alpha) * stance_prob_[i] + alpha * raw_prob[i], 0.0, 1.0);
        }
    }

    // Sequential robust leg velocity fusion (rotated measurement noise into odom frame)
    int32_t updated_legs = 0;
    double sum_updated_prob = 0.0;
    double mean_norm_innov = 0.0;
    const Eigen::Matrix3d R_body_base = Eigen::Vector3d(
        cfg_.leg_vel_noise_xy_m_s * cfg_.leg_vel_noise_xy_m_s,
        cfg_.leg_vel_noise_xy_m_s * cfg_.leg_vel_noise_xy_m_s,
        cfg_.leg_vel_noise_z_m_s * cfg_.leg_vel_noise_z_m_s).asDiagonal();
    const Eigen::Matrix3d R_odom_base = R_ob * R_body_base * R_ob.transpose();

    if (!freefall) {
        for (std::size_t k = 0; k < kNumLegs; ++k) {
            const std::size_t i = order[k];  // process lowest/most reliable legs first
            const double p = stance_prob_[i];
            const double p_eff = std::min(p, raw_prob[i]);
            // Never fuse a leg that just lifted off or slipped on the current frame
            if (p < cfg_.stance_prob_min_update || p_eff < 0.25) {
                continue;
            }
            const double w_scale = 1.0 / std::max(0.04, p_eff * p_eff);
            Eigen::Matrix3d R_leg = R_odom_base * w_scale;

            const Eigen::Vector3d innov = v_odom_leg[i] - v_odom_;
            const Eigen::Matrix3d S = P_.block<3, 3>(3, 3) + R_leg;
            const Eigen::LDLT<Eigen::Matrix3d> ldlt(S);
            if (ldlt.info() != Eigen::Success) {
                continue;
            }
            const double maha2 = innov.dot(ldlt.solve(innov));
            if (!std::isfinite(maha2) || maha2 < 0.0) {
                continue;
            }
            const double maha = std::sqrt(maha2 / 3.0);
            if (maha > cfg_.reject_threshold_sigma) {
                // Reject slipping / airborne outlier leg and decay its stance probability
                stance_prob_[i] *= 0.25;
                continue;
            }
            if (maha > cfg_.huber_threshold_sigma) {
                const double huber_scale = (maha / cfg_.huber_threshold_sigma) * (maha / cfg_.huber_threshold_sigma);
                R_leg *= huber_scale;
            }

            update_velocity_measurement(v_odom_leg[i], R_leg);
            ++updated_legs;
            sum_updated_prob += p;
            mean_norm_innov += maha;
        }
    }

    if (updated_legs > 0) {
        mean_norm_innov /= static_cast<double>(updated_legs);
    }
    active_stance_legs_ = updated_legs;

    // Continuous stance foot vertical anchor update:
    // While a leg remains firmly planted, its ground contact Z in odom is constant,
    // which eliminates vertical rebound velocity integration drift without assuming global flat ground.
    if (freefall) {
        foot_anchor_valid_ = {false, false, false, false};
    } else {
        for (std::size_t i = 0; i < kNumLegs; ++i) {
            const double p = stance_prob_[i];
            if (p < cfg_.stance_prob_min_update) {
                foot_anchor_valid_[i] = false;
                continue;
            }
            if (!foot_anchor_valid_[i]) {
                if (p >= cfg_.foot_z_anchor_prob_thresh && std::abs(foot_vz_odom[i]) < 0.12) {
                    foot_anchor_valid_[i] = true;
                    foot_anchor_z_[i] = p_odom_.z() + foot_z_grav[i];
                }
            } else {
                const double z_meas = foot_anchor_z_[i] - foot_z_grav[i];
                const double sigma_z = cfg_.foot_z_anchor_noise_m / std::max(0.3, p);
                if (std::abs(z_meas - p_odom_.z()) < 0.08) {
                    update_pos_z_measurement(z_meas, sigma_z);
                } else {
                    // Large sudden mismatch (e.g., slip/step-down): re-latch safely
                    foot_anchor_z_[i] = p_odom_.z() + foot_z_grav[i];
                }
            }
        }
    }

    // Low-dynamic gravity direction update for roll/pitch (strictly zero yaw coupling)
    if (!freefall) {
        update_gravity_direction(acc_meas);
    }

    // ZUPT detection & stationary drift suppression
    const double min_stance_p = *std::min_element(stance_prob_.begin(), stance_prob_.end());
    double max_leg_speed = 0.0;
    for (std::size_t i = 0; i < kNumLegs; ++i) {
        max_leg_speed = std::max(max_leg_speed, v_odom_leg[i].norm());
    }
    const double acc_dev = std::abs(acc_norm - cfg_.gravity_m_s2);
    const bool is_quiet_now =
        (!freefall) &&
        (updated_legs >= 3) &&
        (min_stance_p > 0.25) &&
        (max_abs_dq < cfg_.zupt_dq_max_rad_s) &&
        (max_leg_speed < 0.08) &&
        (omega_body.norm() < cfg_.zupt_gyro_max_rad_s) &&
        (acc_dev < cfg_.zupt_acc_dev_m_s2);

    const double gyro_delta = (gyro_meas - prev_gyro_meas_).norm();
    const bool is_strictly_still =
        is_quiet_now &&
        (max_abs_dq < 0.015) &&
        (max_leg_speed < 0.015) &&
        (acc_dev < 0.12) &&
        (gyro_delta < 0.004);

    if (is_quiet_now) {
        ++static_streak_;
    } else {
        static_streak_ = 0;
    }
    if (is_strictly_still) {
        ++strict_static_streak_;
    } else {
        strict_static_streak_ = 0;
    }

    zupt_active_ = (static_streak_ >= cfg_.zupt_min_steps);
    if (zupt_active_) {
        const bool allow_bg_learn = (strict_static_streak_ >= 15);
        update_zupt(gyro_meas, allow_bg_learn);
    }

    // Loss-of-support / airborne protection: inflate covariance & drop confidence (NEVER use cmd!)
    if (freefall || updated_legs == 0) {
        ++no_support_streak_;
        const double inflate_v = (cfg_.acc_noise_m_s2 * cfg_.no_support_vel_noise_scale) *
                                 (cfg_.acc_noise_m_s2 * cfg_.no_support_vel_noise_scale) * dt_eff;
        const double inflate_p = (cfg_.no_support_pos_noise_m_s * cfg_.no_support_pos_noise_m_s) * dt_eff;
        P_.block<3, 3>(3, 3) += Eigen::Matrix3d::Identity() * inflate_v;
        P_.block<3, 3>(0, 0) += Eigen::Matrix3d::Identity() * inflate_p;
        if (freefall) {
            P_.block<3, 3>(6, 6) += Eigen::Matrix3d::Identity() * (0.04 * dt_eff);
        }
        enforce_covariance_health();
    } else {
        no_support_streak_ = 0;
    }

    // Compute confidence [0, 1] and health status
    double target_conf = 0.0;
    if (freefall) {
        target_conf = 0.05;
        health_ = LegOdomHealth::kAirborne;
    } else if (updated_legs == 0) {
        target_conf = std::max(0.05, 0.25 * std::exp(-0.25 * static_cast<double>(no_support_streak_)));
        health_ = (no_support_streak_ >= 3) ? LegOdomHealth::kAirborne : LegOdomHealth::kDegraded;
    } else {
        const double leg_factor = std::min(1.0, sum_updated_prob / 1.6);
        const double innov_factor = std::exp(-0.22 * mean_norm_innov * mean_norm_innov);
        const double vel_std = std::sqrt(std::max(0.0, P_.block<3, 3>(3, 3).trace() / 3.0));
        const double cov_factor = 1.0 / (1.0 + 1.5 * vel_std);
        target_conf = std::clamp(leg_factor * innov_factor * cov_factor, 0.15, 1.0);
        if (large_dt) {
            target_conf *= 0.5;
            health_ = LegOdomHealth::kDegraded;
        } else if (updated_legs == 1 && sum_updated_prob < 0.6) {
            health_ = LegOdomHealth::kDegraded;
        } else {
            health_ = LegOdomHealth::kHealthy;
        }
    }

    const double conf_alpha = (target_conf < confidence_) ? 0.55 : 0.25;
    confidence_ = std::clamp((1.0 - conf_alpha) * confidence_ + conf_alpha * target_conf, 0.0, 1.0);

    prev_gyro_meas_ = gyro_meas;
    prev_acc_meas_ = acc_meas;
    last_time_s_ = pkt.sim_time_s;

    state_out = build_state_snapshot(pkt.sim_time_s);
    return Status::kOk;
}

LegOdomState LegOdomEstimator::state() const noexcept {
    return build_state_snapshot(last_time_s_);
}

LegOdomState LegOdomEstimator::build_state_snapshot(double sim_time_s) const noexcept {
    LegOdomState out{};
    out.sim_time_s = sim_time_s;
    out.initialized = initialized_;
    out.health = health_;
    out.confidence = confidence_;

    out.pos_odom = {p_odom_.x(), p_odom_.y(), p_odom_.z()};
    out.quat_odom_body_wxyz = {q_ob_.w(), q_ob_.x(), q_ob_.y(), q_ob_.z()};
    out.vel_odom = {v_odom_.x(), v_odom_.y(), v_odom_.z()};

    const Eigen::Matrix3d R_ob = q_ob_.toRotationMatrix();
    const Eigen::Vector3d v_body = R_ob.transpose() * v_odom_;
    out.vel_body = {v_body.x(), v_body.y(), v_body.z()};
    out.ang_vel_body = {last_omega_body_.x(), last_omega_body_.y(), last_omega_body_.z()};
    out.gyro_bias = {bg_.x(), bg_.y(), bg_.z()};
    out.acc_bias = {ba_.x(), ba_.y(), ba_.z()};

    // Pose 6x6 covariance [p_odom(0:3), theta_body(3:6)]
    Eigen::Matrix<double, 6, 6> pose_cov = Eigen::Matrix<double, 6, 6>::Zero();
    pose_cov.block<3, 3>(0, 0) = P_.block<3, 3>(0, 0);
    pose_cov.block<3, 3>(0, 3) = P_.block<3, 3>(0, 6);
    pose_cov.block<3, 3>(3, 0) = P_.block<3, 3>(6, 0);
    pose_cov.block<3, 3>(3, 3) = P_.block<3, 3>(6, 6);

    // Twist 6x6 covariance in base_link frame [v_body(0:3), omega_body(3:6)]
    Eigen::Matrix<double, 6, 6> twist_cov = Eigen::Matrix<double, 6, 6>::Zero();
    twist_cov.block<3, 3>(0, 0) = R_ob.transpose() * P_.block<3, 3>(3, 3) * R_ob;
    const double sg2 = cfg_.gyro_noise_rad_s * cfg_.gyro_noise_rad_s;
    twist_cov.block<3, 3>(3, 3) = P_.block<3, 3>(9, 9) + Eigen::Matrix3d::Identity() * sg2;

    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            out.pose_cov_6x6[static_cast<std::size_t>(r * 6 + c)] = pose_cov(r, c);
            out.twist_cov_6x6[static_cast<std::size_t>(r * 6 + c)] = twist_cov(r, c);
        }
    }

    out.stance_prob = stance_prob_;
    out.active_stance_legs = active_stance_legs_;
    out.zupt_active = zupt_active_;
    return out;
}

}  // namespace quad_nav_core
