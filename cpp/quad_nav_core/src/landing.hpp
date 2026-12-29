#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include <Eigen/Geometry>

#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"

namespace quad_nav_core {

// Standstill cross-check independent of the longitudinal leg-odometry integral.
// A level body can still straddle an edge; compare actual FK support heights.
inline bool on_level_landing(
    const LegOdomState& odom,
    const std::array<double, kNumJoints>& joints,
    const std::array<double, 3>& exit_odom,
    double yaw,
    double half_width) noexcept {
    if (odom.health != LegOdomHealth::kHealthy || odom.active_stance_legs < 2) {
        return false;
    }
    const auto& q = odom.quat_odom_body_wxyz;
    Eigen::Quaterniond rotation(q[0], q[1], q[2], q[3]);
    if (!std::isfinite(rotation.norm()) || std::abs(rotation.norm() - 1.0) > 0.02) {
        return false;
    }
    rotation.normalize();
    double lowest = 1.0;
    double highest = -1.0;
    for (int i = 0; i < 4; ++i) {
        Eigen::Vector3d foot;
        if (compute_foot_position_body(
                static_cast<LegId>(i),
                Eigen::Map<const Eigen::Vector3d>(&joints[static_cast<std::size_t>(3 * i)]),
                foot) != Status::kOk) {
            return false;
        }
        foot = rotation * foot;
        const double side = std::cos(yaw) * (odom.pos_odom[1] + foot.y() - exit_odom[1]) -
                            std::sin(yaw) * (odom.pos_odom[0] + foot.x() - exit_odom[0]);
        if (!foot.allFinite() || std::abs(side) + kXz2FootRadiusM > half_width) {
            return false;
        }
        lowest = std::min(lowest, foot.z());
        highest = std::max(highest, foot.z());
    }
    return (highest - lowest) <= 0.018;
}

}  // namespace quad_nav_core
