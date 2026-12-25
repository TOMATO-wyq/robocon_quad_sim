#include "quad_nav_core/kinematics.hpp"

#include <cmath>

#include <Eigen/Geometry>

namespace quad_nav_core {

namespace {

inline bool is_valid_leg(LegId leg) noexcept {
    const int32_t idx = static_cast<int32_t>(leg);
    return idx >= 0 && idx < static_cast<int32_t>(kNumLegs);
}

inline bool is_finite_vec3(const Eigen::Vector3d& v) noexcept {
    return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

inline Eigen::Matrix3d rot_axis_angle(const Eigen::Vector3d& unit_axis, double angle) noexcept {
    return Eigen::AngleAxisd(angle, unit_axis).toRotationMatrix();
}

LegKinematicsParams make_leg_params(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& p1,
    const Eigen::Vector3d& p2,
    const Eigen::Vector3d& p_foot_body,
    const Eigen::Vector3d& p_site_in_foot,
    const Eigen::Vector3d& a1_raw,
    const Eigen::Vector3d& a2_raw,
    const Eigen::Vector3d& a3_raw,
    double foot_radius_m) noexcept {
    LegKinematicsParams p{};
    p.p_base_hip = p0;
    p.p_hip_thigh = p1;
    p.p_thigh_shank = p2;
    p.p_shank_foot_center = p_foot_body + p_site_in_foot;
    p.axis_hip = a1_raw.normalized();
    p.axis_thigh = a2_raw.normalized();
    p.axis_shank = a3_raw.normalized();
    p.foot_radius_m = foot_radius_m;
    return p;
}

const std::array<LegKinematicsParams, kNumLegs>& all_xz2_leg_params() noexcept {
    // Exact geometry extracted from third_party/Nazarite-mjlab/.../Robots/XZ2/xmls/xz2.xml
    static const std::array<LegKinematicsParams, kNumLegs> kParams = {
        // kFL (0)
        make_leg_params(
            Eigen::Vector3d(0.1673, 0.075, 0.0),
            Eigen::Vector3d(0.06949999973794588, 0.009780001862245253, 2.124299427294085e-9),
            Eigen::Vector3d(0.0, 0.06102001125385734, -0.2099999967299504),
            Eigen::Vector3d(-0.2203450066711131, -0.01625932334222529, -0.1242358667754554),
            Eigen::Vector3d(0.2010102547221662, 0.03178561267481859, -0.1091663100155661),
            Eigen::Vector3d(0.9999999999999993, 2.679489580215133e-8, 2.679489646828515e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            0.02400000032058999),
        // kFR (1)
        make_leg_params(
            Eigen::Vector3d(0.1673, -0.075, 0.0),
            Eigen::Vector3d(0.06950000026205405, -0.009779998137754735, 1.60019118179755e-9),
            Eigen::Vector3d(-0.0008567617873356102, -0.0830199887146697, -0.2105872944719816),
            Eigen::Vector3d(-0.2194882466868499, 0.297340676626301, -0.1236485499467382),
            Eigen::Vector3d(0.2014274741162176, -0.2908144423796101, -0.1087075324237807),
            Eigen::Vector3d(0.9999999999999993, 2.679489580215133e-8, 2.679489646828515e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            0.02399999998779707),
        // kRR (2)
        make_leg_params(
            Eigen::Vector3d(-0.1673, -0.075, 0.0),
            Eigen::Vector3d(-0.06949999973794588, -0.009780001862245253, -2.124299427294085e-9),
            Eigen::Vector3d(0.0, -0.08901998874614246, -0.2100000047705635),
            Eigen::Vector3d(0.2532549933288871, 0.303340676657775, -0.1242358569580939),
            Eigen::Vector3d(-0.2726344576790786, -0.2908143839677998, -0.1092154990556924),
            Eigen::Vector3d(0.9999999999999993, 2.679489580215133e-8, 2.679489646828515e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            0.02400000070794046),
        // kRL (3)
        make_leg_params(
            Eigen::Vector3d(-0.1673, 0.075, 0.0),
            Eigen::Vector3d(-0.06950000026205405, 0.009779998137754735, -1.60019118179755e-9),
            Eigen::Vector3d(0.0, 0.08302001125385731, -0.2099999955509748),
            Eigen::Vector3d(0.2532549933288873, -0.03825932334222448, -0.1242358752643687),
            Eigen::Vector3d(-0.2716859556198691, 0.03178553951803736, -0.1081725364798249),
            Eigen::Vector3d(0.9999999999999993, 2.679489580215133e-8, 2.679489646828515e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            Eigen::Vector3d(0.0, 0.9999999999999987, 5.345268026725041e-8),
            0.02399999902236529),
    };
    return kParams;
}

}  // namespace

const LegKinematicsParams& get_xz2_leg_params(LegId leg) noexcept {
    const int32_t idx = is_valid_leg(leg) ? static_cast<int32_t>(leg) : 0;
    return all_xz2_leg_params()[static_cast<std::size_t>(idx)];
}

Status compute_foot_kinematics_body(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    FootKinematicsResult& result_out) noexcept {
    if (!is_valid_leg(leg)) {
        return Status::kInvalidArgument;
    }
    if (!is_finite_vec3(q_leg)) {
        return Status::kNonFiniteValue;
    }

    const LegKinematicsParams& p = all_xz2_leg_params()[static_cast<std::size_t>(leg)];
    const Eigen::Matrix3d R1 = rot_axis_angle(p.axis_hip, q_leg[0]);
    const Eigen::Matrix3d R2 = rot_axis_angle(p.axis_thigh, q_leg[1]);
    const Eigen::Matrix3d R3 = rot_axis_angle(p.axis_shank, q_leg[2]);

    const Eigen::Matrix3d R12 = R1 * R2;
    const Eigen::Matrix3d R123 = R12 * R3;

    const Eigen::Vector3d o1 = p.p_base_hip;
    const Eigen::Vector3d o2 = o1 + R1 * p.p_hip_thigh;
    const Eigen::Vector3d o3 = o2 + R12 * p.p_thigh_shank;
    const Eigen::Vector3d pf = o3 + R123 * p.p_shank_foot_center;

    const Eigen::Vector3d u1 = p.axis_hip;
    const Eigen::Vector3d u2 = R1 * p.axis_thigh;
    const Eigen::Vector3d u3 = R12 * p.axis_shank;

    result_out.foot_pos_body = pf;
    result_out.J_lin_body.col(0) = u1.cross(pf - o1);
    result_out.J_lin_body.col(1) = u2.cross(pf - o2);
    result_out.J_lin_body.col(2) = u3.cross(pf - o3);
    result_out.J_ang_body.col(0) = u1;
    result_out.J_ang_body.col(1) = u2;
    result_out.J_ang_body.col(2) = u3;
    return Status::kOk;
}

Status compute_foot_position_body(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    Eigen::Vector3d& foot_pos_body_out) noexcept {
    FootKinematicsResult kin{};
    const Status st = compute_foot_kinematics_body(leg, q_leg, kin);
    if (st != Status::kOk) {
        return st;
    }
    foot_pos_body_out = kin.foot_pos_body;
    return Status::kOk;
}

Status compute_foot_jacobian_body(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    Eigen::Matrix3d& jacobian_out) noexcept {
    FootKinematicsResult kin{};
    const Status st = compute_foot_kinematics_body(leg, q_leg, kin);
    if (st != Status::kOk) {
        return st;
    }
    jacobian_out = kin.J_lin_body;
    return Status::kOk;
}

Status compute_base_velocity_from_leg(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    const Eigen::Vector3d& dq_leg,
    const Eigen::Vector3d& omega_body,
    Eigen::Vector3d& base_vel_body_out) noexcept {
    if (!is_finite_vec3(dq_leg) || !is_finite_vec3(omega_body)) {
        return Status::kNonFiniteValue;
    }
    FootKinematicsResult kin{};
    const Status st = compute_foot_kinematics_body(leg, q_leg, kin);
    if (st != Status::kOk) {
        return st;
    }
    base_vel_body_out = -(kin.J_lin_body * dq_leg + omega_body.cross(kin.foot_pos_body));
    return Status::kOk;
}

Status compute_base_velocity_from_rolling_foot(
    LegId leg,
    const Eigen::Vector3d& q_leg,
    const Eigen::Vector3d& dq_leg,
    const Eigen::Vector3d& omega_body,
    const Eigen::Vector3d& up_dir_body,
    double foot_radius_m,
    Eigen::Vector3d& base_vel_body_out,
    Eigen::Vector3d* foot_pos_body_out,
    Eigen::Vector3d* foot_rel_vel_body_out) noexcept {
    if (!is_finite_vec3(dq_leg) || !is_finite_vec3(omega_body) ||
        !is_finite_vec3(up_dir_body) || !std::isfinite(foot_radius_m)) {
        return Status::kNonFiniteValue;
    }
    if (foot_radius_m < 0.0) {
        return Status::kInvalidArgument;
    }
    const double up_norm = up_dir_body.norm();
    if (!std::isfinite(up_norm) || up_norm < 1e-9) {
        return Status::kInvalidArgument;
    }
    const Eigen::Vector3d u_hat = up_dir_body / up_norm;

    FootKinematicsResult kin{};
    const Status st = compute_foot_kinematics_body(leg, q_leg, kin);
    if (st != Status::kOk) {
        return st;
    }

    const Eigen::Vector3d v_foot_rel = kin.J_lin_body * dq_leg + omega_body.cross(kin.foot_pos_body);
    const Eigen::Vector3d omega_foot_body = omega_body + kin.J_ang_body * dq_leg;
    const Eigen::Vector3d rolling_term = omega_foot_body.cross(-foot_radius_m * u_hat);

    base_vel_body_out = -(v_foot_rel + rolling_term);
    if (foot_pos_body_out != nullptr) {
        *foot_pos_body_out = kin.foot_pos_body;
    }
    if (foot_rel_vel_body_out != nullptr) {
        *foot_rel_vel_body_out = v_foot_rel;
    }
    return Status::kOk;
}

}  // namespace quad_nav_core
