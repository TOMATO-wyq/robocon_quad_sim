#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "quad_nav_core/bridge_detector.hpp"
#include "quad_nav_core/bridge_fsm.hpp"
#include "quad_nav_core/mission_fsm.hpp"
#include "quad_nav_core/relay.hpp"
#include "quad_nav_core/obstacle_detectors_ext.hpp"
#include "quad_nav_core/obstacle_reloc.hpp"
#include "quad_nav_core/pole_slalom_detector.hpp"
#include "quad_nav_core/pole_slalom_fsm.hpp"
#include "quad_nav_core/ramp_stairs_detector.hpp"
#include "quad_nav_core/ramp_stairs_fsm.hpp"
#include "quad_nav_core/rough_pit_detector.hpp"
#include "quad_nav_core/rough_pit_fsm.hpp"
#include "quad_nav_core/depth_projection.hpp"
#include "quad_nav_core/geometry_verifier.hpp"
#include "quad_nav_core/kinematics.hpp"
#include "quad_nav_core/leg_odom.hpp"
#include "quad_nav_core/obstacle_track.hpp"
#include "quad_nav_core/path_generator.hpp"
#include "quad_nav_core/path_tracker.hpp"
#include "quad_nav_core/types.hpp"

#ifdef QUAD_NAV_CORE_HAS_C_API
#include "quad_nav_core/c_api.h"
#endif

namespace {

using namespace quad_nav_core;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

std::array<double, 4> euler_zyx_to_quat_wxyz(double roll, double pitch, double yaw) {
    const double cr = std::cos(0.5 * roll), sr = std::sin(0.5 * roll);
    const double cp = std::cos(0.5 * pitch), sp = std::sin(0.5 * pitch);
    const double cy = std::cos(0.5 * yaw), sy = std::sin(0.5 * yaw);
    return {
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    };
}

std::array<double, 9> quat_to_rot(const std::array<double, 4>& q) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
    };
}

void test_validation_and_stream_monotonicity() {
    SensorStreamValidator val;
    ImuData imu{};
    JointStateData joints{};

    // Step 1 valid without depth
    imu.sim_time_s = 0.02;
    imu.step_index = 4;
    joints.sim_time_s = 0.02;
    joints.step_index = 4;
    check(val.validate_step(0.02, 1, imu, joints, false, 0.0, 0) == Status::kOk,
          "step 1 without depth should pass");

    // Step 2 valid with depth
    imu.sim_time_s = 0.04;
    imu.step_index = 8;
    joints.sim_time_s = 0.04;
    joints.step_index = 8;
    check(val.validate_step(0.04, 2, imu, joints, true, 0.04, 8) == Status::kOk,
          "step 2 with depth should pass");

    // Non-monotonic timestamp rejected
    check(val.validate_step(0.04, 3, imu, joints, false, 0.0, 0) == Status::kNonMonotonicTimestamp,
          "non-monotonic step timestamp must be rejected");

    // Reused depth timestamp rejected
    imu.sim_time_s = 0.06;
    imu.step_index = 12;
    joints.sim_time_s = 0.06;
    joints.step_index = 12;
    check(val.validate_step(0.06, 3, imu, joints, true, 0.04, 8) == Status::kTimestampMismatch,
          "stale depth timestamp must be rejected");

    // NaN IMU rejected
    ImuData bad_imu = imu;
    bad_imu.ang_vel_body[0] = std::numeric_limits<double>::quiet_NaN();
    check(val.validate_step(0.06, 3, bad_imu, joints, false, 0.0, 0) == Status::kNonFiniteValue,
          "NaN in IMU must be rejected");

    // Inf joint rejected
    JointStateData bad_joints = joints;
    bad_joints.dq[5] = std::numeric_limits<double>::infinity();
    check(val.validate_step(0.06, 3, imu, bad_joints, false, 0.0, 0) == Status::kNonFiniteValue,
          "Inf in joints must be rejected");

    // Zero quaternion rejected
    ImuData zero_q = imu;
    zero_q.quat_wxyz = {0.0, 0.0, 0.0, 0.0};
    check(val.validate_step(0.06, 3, zero_q, joints, false, 0.0, 0) == Status::kInvalidQuaternion,
          "zero quaternion must be rejected");
}

void test_gravity_alignment_yaw_invariance() {
    const double roll = 0.14;
    const double pitch = -0.19;
    std::array<double, 9> R_ref{};
    const auto q0 = euler_zyx_to_quat_wxyz(roll, pitch, 0.0);
    double r0 = 0.0, p0 = 0.0;
    check(compute_gravity_alignment_rotation(q0, R_ref, &r0, &p0) == Status::kOk,
          "gravity alignment baseline ok");
    check(std::abs(r0 - roll) < 1e-12 && std::abs(p0 - pitch) < 1e-12,
          "recovered roll/pitch match input");

    for (double yaw : {-2.4, -0.7, 0.85, 2.9}) {
        const auto q = euler_zyx_to_quat_wxyz(roll, pitch, yaw);
        std::array<double, 9> R_bg_b{};
        double r_out = 0.0, p_out = 0.0;
        check(compute_gravity_alignment_rotation(q, R_bg_b, &r_out, &p_out) == Status::kOk,
              "gravity alignment with yaw ok");
        for (std::size_t i = 0; i < 9; ++i) {
            check(std::abs(R_bg_b[i] - R_ref[i]) < 1e-12,
                  "R_bg_b must be strictly invariant to yaw");
        }
        // Verify gravity vector in body frame maps to [0, 0, -1] in base_gravity
        const auto R_wb = quat_to_rot(q);
        // g_body = R_wb^T * [0, 0, -1] = [-R_wb[2,0], -R_wb[2,1], -R_wb[2,2]]
        const double gx = -R_wb[6], gy = -R_wb[7], gz = -R_wb[8];
        const double bg_x = R_bg_b[0] * gx + R_bg_b[1] * gy + R_bg_b[2] * gz;
        const double bg_y = R_bg_b[3] * gx + R_bg_b[4] * gy + R_bg_b[5] * gz;
        const double bg_z = R_bg_b[6] * gx + R_bg_b[7] * gy + R_bg_b[8] * gz;
        check(std::abs(bg_x) < 1e-12 && std::abs(bg_y) < 1e-12 && std::abs(bg_z + 1.0) < 1e-12,
              "R_bg_b must map body gravity to [0, 0, -1]");

        // Verify strip_yaw_from_quat_wxyz produces exact ZYX Euler yaw == 0 (< 1e-14 rad)
        // and matches R_bg_b = Ry(pitch) * Rx(roll) across all world yaw angles
        std::array<double, 4> q_tilt{};
        check(strip_yaw_from_quat_wxyz(q, q_tilt) == Status::kOk, "strip_yaw ok");
        const double tw = q_tilt[0], tx = q_tilt[1], ty = q_tilt[2], tz = q_tilt[3];
        const double yaw_euler = std::atan2(2.0 * (tw * tz + tx * ty), 1.0 - 2.0 * (ty * ty + tz * tz));
        check(std::abs(yaw_euler) < 1e-14, "stripped quaternion must have exact ZYX Euler yaw == 0");
        std::array<double, 9> R_from_tilt{};
        check(compute_gravity_alignment_rotation(q_tilt, R_from_tilt) == Status::kOk, "R from q_tilt ok");
        for (std::size_t i = 0; i < 9; ++i) {
            check(std::abs(R_from_tilt[i] - R_ref[i]) < 1e-14,
                  "R_bg_b(strip_yaw(q)) must match R_bg_b(q)");
        }
        check(std::abs(R_bg_b[3]) < 1e-15, "Ry(pitch)*Rx(roll) must have R[1,0] == 0 (no pseudo-yaw)");
    }

    // Explicit combined roll/pitch (6 deg, -7.5 deg) check: zero pseudo-yaw & exact Ry(pitch)*Rx(roll)
    const double r6 = 6.0 * 3.14159265358979323846 / 180.0;
    const double pm75 = -7.5 * 3.14159265358979323846 / 180.0;
    const auto q_6_m75_0 = euler_zyx_to_quat_wxyz(r6, pm75, 0.0);
    std::array<double, 4> q_ref_6_m75{};
    check(strip_yaw_from_quat_wxyz(q_6_m75_0, q_ref_6_m75) == Status::kOk, "6/-7.5 strip_yaw ok");
    for (double yw : {-1.8, 0.576, 2.3}) {
        std::array<double, 4> q_cur{};
        check(strip_yaw_from_quat_wxyz(euler_zyx_to_quat_wxyz(r6, pm75, yw), q_cur) == Status::kOk,
              "6/-7.5 with world yaw ok");
        for (std::size_t i = 0; i < 4; ++i) {
            check(std::abs(q_cur[i] - q_ref_6_m75[i]) < 1e-14,
                  "6/-7.5 strip_yaw must be invariant to world yaw (< 1e-14)");
        }
        const double y_e = std::atan2(
            2.0 * (q_cur[0] * q_cur[3] + q_cur[1] * q_cur[2]),
            1.0 - 2.0 * (q_cur[2] * q_cur[2] + q_cur[3] * q_cur[3]));
        check(std::abs(y_e) < 1e-14, "6/-7.5 ZYX Euler yaw must be < 1e-14 rad");
    }

    // Singularity & boundary tests: pitch = +90 deg (same g_body, different yaw)
    const double s2 = std::sqrt(0.5);
    const std::array<double, 4> q_p90_a = {s2, 0.0, s2, 0.0};
    const std::array<double, 4> q_p90_b = {0.5, 0.5, 0.5, -0.5};
    std::array<double, 4> t_a{}, t_b{};
    check(strip_yaw_from_quat_wxyz(q_p90_a, t_a) == Status::kOk, "pitch+90 a ok");
    check(strip_yaw_from_quat_wxyz(q_p90_b, t_b) == Status::kOk, "pitch+90 b ok");
    for (std::size_t i = 0; i < 4; ++i) {
        check(std::abs(t_a[i] - t_b[i]) < 1e-14,
              "pitch=+90 deg equivalent gravity poses must produce identical strip_yaw result");
    }

    // Singularity test: pitch = -90 deg (same g_body, different yaw)
    const std::array<double, 4> q_m90_a = {s2, 0.0, -s2, 0.0};
    const std::array<double, 4> q_m90_b = {0.5, -0.5, -0.5, -0.5};
    std::array<double, 4> tm_a{}, tm_b{};
    check(strip_yaw_from_quat_wxyz(q_m90_a, tm_a) == Status::kOk, "pitch-90 a ok");
    check(strip_yaw_from_quat_wxyz(q_m90_b, tm_b) == Status::kOk, "pitch-90 b ok");
    for (std::size_t i = 0; i < 4; ++i) {
        check(std::abs(tm_a[i] - tm_b[i]) < 1e-14,
              "pitch=-90 deg equivalent gravity poses must produce identical strip_yaw result");
    }

    // Collinear upright & anti-parallel inverted boundaries
    std::array<double, 4> t_up{}, t_inv_a{}, t_inv_b{};
    check(strip_yaw_from_quat_wxyz({std::cos(0.6), 0.0, 0.0, std::sin(0.6)}, t_up) == Status::kOk,
          "collinear upright ok");
    check(std::abs(t_up[0] - 1.0) < 1e-12 && std::abs(t_up[1]) < 1e-12 &&
          std::abs(t_up[2]) < 1e-12 && std::abs(t_up[3]) < 1e-12,
          "pure yaw upright must strip to identity");
    check(strip_yaw_from_quat_wxyz({0.0, 1.0, 0.0, 0.0}, t_inv_a) == Status::kOk, "inverted a ok");
    check(strip_yaw_from_quat_wxyz({0.0, 0.0, 1.0, 0.0}, t_inv_b) == Status::kOk, "inverted b ok");
    for (std::size_t i = 0; i < 4; ++i) {
        check(std::abs(t_inv_a[i] - t_inv_b[i]) < 1e-12,
              "inverted 180 deg poses with different yaw must map to canonical tilt");
    }
}

void test_voxel_overflow_and_lower_bound() {
    std::vector<Point3f> pts = {Point3f{1.0f, 0.5f, -0.3f}};
    std::vector<Point3f> out;
    // Extremely small voxel size must return error cleanly with zero UBSan overflow
    check(voxel_downsample_points(pts, 1e-20, out) == Status::kInvalidArgument,
          "voxel_size_m=1e-20 must be rejected");
    check(voxel_downsample_points(pts, 0.0, out) == Status::kInvalidArgument,
          "voxel_size_m=0 must be rejected");
    check(voxel_downsample_points(pts, 5e-5, out) == Status::kInvalidArgument,
          "voxel_size_m < 1e-4 must be rejected");

    // Extreme point coordinate with valid voxel size must not trigger float-cast-overflow
    std::vector<Point3f> huge_pts = {Point3f{1e30f, -1e30f, 1e30f}, Point3f{1.0f, 2.0f, 3.0f}};
    check(voxel_downsample_points(huge_pts, 0.01, out) == Status::kOk,
          "huge coordinate skipped safely without UBSan overflow");
    check(out.size() == 1, "valid point retained after skipping out-of-range huge point");
}

void test_synthetic_flat_ground_and_blind_zone() {
    const auto intr = make_d435i_default_intrinsics(424, 240, 58.0);
    const auto ext = make_d435i_default_extrinsics();
    std::array<double, 16> T_bc{};
    check(extrinsics_to_T_body_optical(ext, T_bc) == Status::kOk, "extrinsics to T_bc ok");

    // Robot at height h = 0.303 m, tilted by roll = +7 deg, pitch = -9 deg, yaw = +42 deg
    const double h = 0.303;
    const double roll = 7.0 * 3.14159265358979323846 / 180.0;
    const double pitch = -9.0 * 3.14159265358979323846 / 180.0;
    const double yaw = 42.0 * 3.14159265358979323846 / 180.0;
    const auto q_wb = euler_zyx_to_quat_wxyz(roll, pitch, yaw);
    std::array<double, 9> R_bg_b{};
    check(compute_gravity_alignment_rotation(q_wb, R_bg_b) == Status::kOk, "R_bg_b ok");

    // Plane in base_gravity is z_bg = -h.
    // For each pixel (u, v), ray in optical is d_opt = [(u-cx)/fx, (v-cy)/fy, 1].
    // Transform to base_gravity: p_bg = t_bg + z * (R_bg_b * R_bc * d_opt)
    const double tx = T_bc[3], ty = T_bc[7], tz = T_bc[11];
    const double tbz = R_bg_b[6] * tx + R_bg_b[7] * ty + R_bg_b[8] * tz;
    const double m20 = R_bg_b[6] * T_bc[0] + R_bg_b[7] * T_bc[4] + R_bg_b[8] * T_bc[8];
    const double m21 = R_bg_b[6] * T_bc[1] + R_bg_b[7] * T_bc[5] + R_bg_b[8] * T_bc[9];
    const double m22 = R_bg_b[6] * T_bc[2] + R_bg_b[7] * T_bc[6] + R_bg_b[8] * T_bc[10];

    std::vector<float> depth(static_cast<std::size_t>(intr.width * intr.height),
                             std::numeric_limits<float>::quiet_NaN());
    std::vector<uint8_t> valid(static_cast<std::size_t>(intr.width * intr.height), 0);

    for (int v = 0; v < intr.height; ++v) {
        const double yn = (static_cast<double>(v) - intr.cy) / intr.fy;
        for (int u = 0; u < intr.width; ++u) {
            const double xn = (static_cast<double>(u) - intr.cx) / intr.fx;
            const double dz_bg = m20 * xn + m21 * yn + m22;
            const std::size_t idx = static_cast<std::size_t>(v) * intr.width + u;
            if (dz_bg < -1e-6) {
                const double z_opt = (-h - tbz) / dz_bg;
                if (z_opt >= 0.28 && z_opt <= 3.50) {
                    depth[idx] = static_cast<float>(z_opt);
                    valid[idx] = 1;
                }
            }
        }
    }

    // Inject blind-zone (< 0.28m) and NaN pixels with valid_mask=1 to verify zero leak!
    depth[0] = 0.03f; valid[0] = 1;
    depth[1] = 0.06f; valid[1] = 1;
    depth[2] = 0.27f; valid[2] = 1;
    depth[3] = std::numeric_limits<float>::quiet_NaN(); valid[3] = 1;
    depth[4] = 4.00f; valid[4] = 1;

    DepthFrameView view{};
    view.depth_m = depth.data();
    view.valid_mask = valid.data();
    view.intrinsics = intr;
    view.T_body_optical = T_bc;

    PointCloudConfig cfg{};
    cfg.min_depth_m = 0.28f;
    cfg.max_depth_m = 3.50f;
    cfg.stride = 1;

    ProjectionOutput out{};
    check(project_depth_to_pointclouds(view, q_wb, cfg, true, true, out) == Status::kOk,
          "synthetic flat ground projection ok");
    check(out.points_base_gravity.size() > 10000, "enough flat ground points");
    check(out.points_base_link.size() == out.points_base_gravity.size(),
          "base_link and base_gravity point counts match");

    double max_err = 0.0;
    for (const auto& pt : out.points_base_gravity) {
        max_err = std::max(max_err, std::abs(static_cast<double>(pt.z) + h));
    }
    check(max_err < 1e-5, "synthetic flat ground z_bg error must be < 1e-5 m");

    // Test 1cm voxel downsampling preserves ground height and reduces point count
    PointCloudConfig cfg_vox = cfg;
    cfg_vox.enable_voxel_downsample = true;
    cfg_vox.voxel_size_m = 0.01f;
    ProjectionOutput out_vox{};
    check(project_depth_to_pointclouds(view, q_wb, cfg_vox, false, true, out_vox) == Status::kOk,
          "voxel downsampled projection ok");
    check(out_vox.points_base_gravity.size() < out.points_base_gravity.size(),
          "voxel downsampling reduces point count");
    double max_vox_err = 0.0;
    for (const auto& pt : out_vox.points_base_gravity) {
        max_vox_err = std::max(max_vox_err, std::abs(static_cast<double>(pt.z) + h));
    }
    check(max_vox_err < 1e-5, "voxel downsampled flat ground z_bg error must be < 1e-5 m");

    // Test self-mask and ROI crop
    PointCloudConfig cfg_filter = cfg;
    cfg_filter.enable_roi_crop = true;
    cfg_filter.roi_min = {0.5f, -0.5f, -0.4f};
    cfg_filter.roi_max = {1.5f, 0.5f, 0.2f};
    ProjectionOutput out_roi{};
    check(project_depth_to_pointclouds(view, q_wb, cfg_filter, false, true, out_roi) == Status::kOk,
          "ROI filtered projection ok");
    check(!out_roi.points_base_gravity.empty(), "ROI contains ground points");
    for (const auto& pt : out_roi.points_base_gravity) {
        check(pt.x >= 0.5f - 1e-6f && pt.x <= 1.5f + 1e-6f &&
              pt.y >= -0.5f - 1e-6f && pt.y <= 0.5f + 1e-6f &&
              pt.z >= -0.4f - 1e-6f && pt.z <= 0.2f + 1e-6f,
              "ROI points must stay within bounds");
    }

#ifdef QUAD_NAV_CORE_HAS_C_API
    // C ABI version, struct size & round-trip test
    check(quad_nav_abi_version() == QUAD_NAV_CORE_ABI_VERSION, "C ABI version matches header");
    check(quad_nav_projection_config_size() == sizeof(qnc_pointcloud_config_t), "C ABI config size matches");
    check(quad_nav_projection_stats_size() == sizeof(qnc_projection_stats_t), "C ABI stats size matches");

    qnc_pointcloud_config_t c_cfg{};
    qnc_default_pointcloud_config(&c_cfg);
    double K[9] = {intr.fx, 0.0, intr.cx, 0.0, intr.fy, intr.cy, 0.0, 0.0, 1.0};
    std::vector<float> buf_bg(static_cast<std::size_t>(intr.width * intr.height) * 3);
    qnc_projection_stats_t stats{};
    stats.struct_size = static_cast<uint32_t>(sizeof(qnc_projection_stats_t));
    int32_t rc = qnc_project_depth_to_pointclouds(
        depth.data(), valid.data(), intr.width, intr.height,
        K, T_bc.data(), q_wb.data(), &c_cfg,
        nullptr, 0, buf_bg.data(), static_cast<uint64_t>(intr.width * intr.height), &stats);
    check(rc == 0, "C API projection succeeds");
    check(stats.num_points_base_gravity == out.points_base_gravity.size(),
          "C API point count matches C++ API");

    // Wrong struct_size must be rejected
    qnc_pointcloud_config_t bad_cfg = c_cfg;
    bad_cfg.struct_size = 76;
    check(qnc_project_depth_to_pointclouds(
              depth.data(), valid.data(), intr.width, intr.height,
              K, T_bc.data(), q_wb.data(), &bad_cfg,
              nullptr, 0, buf_bg.data(), static_cast<uint64_t>(intr.width * intr.height), &stats) != 0,
          "C API must reject mismatched struct_size");
#endif
}

void test_stage2_kinematics_and_finite_diff() {
    const std::array<Eigen::Vector3d, 3> test_qs = {
        Eigen::Vector3d(0.0, 0.98, -1.84),
        Eigen::Vector3d(0.25, 0.72, -1.45),
        Eigen::Vector3d(-0.31, 1.15, -2.10),
    };
    const double eps = 1e-7;
    for (int li = 0; li < 4; ++li) {
        const auto leg = static_cast<LegId>(li);
        for (const auto& q : test_qs) {
            Eigen::Vector3d pf = Eigen::Vector3d::Zero();
            Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
            check(compute_foot_position_body(leg, q, pf) == Status::kOk, "FK succeeds");
            check(compute_foot_jacobian_body(leg, q, J) == Status::kOk, "Jacobian succeeds");
            check(pf.z() < -0.10 && pf.z() > -0.46, "foot z in physical range");

            // Central finite-difference Jacobian verification (< 1e-6)
            Eigen::Matrix3d J_fd = Eigen::Matrix3d::Zero();
            for (int c = 0; c < 3; ++c) {
                Eigen::Vector3d qp = q;
                Eigen::Vector3d qm = q;
                qp[c] += eps;
                qm[c] -= eps;
                Eigen::Vector3d pp, pm;
                check(compute_foot_position_body(leg, qp, pp) == Status::kOk, "FK +eps ok");
                check(compute_foot_position_body(leg, qm, pm) == Status::kOk, "FK -eps ok");
                J_fd.col(c) = (pp - pm) / (2.0 * eps);
            }
            const double jac_err = (J - J_fd).cwiseAbs().maxCoeff();
            check(jac_err < 1e-6, "analytical Jacobian matches finite difference < 1e-6");

            // Base velocity sign & formula verification
            const Eigen::Vector3d dq(0.2, -0.5, 0.7);
            const Eigen::Vector3d omega(0.1, -0.2, 0.3);
            Eigen::Vector3d v_b = Eigen::Vector3d::Zero();
            check(compute_base_velocity_from_leg(leg, q, dq, omega, v_b) == Status::kOk,
                  "compute_base_velocity_from_leg ok");
            const Eigen::Vector3d v_expected = -(J * dq + omega.cross(pf));
            check((v_b - v_expected).norm() < 1e-12, "single-leg velocity formula exact");
        }
    }

    // Invalid leg & NaN rejection
    Eigen::Vector3d out_v;
    Eigen::Matrix3d out_j;
    check(compute_foot_position_body(static_cast<LegId>(4), Eigen::Vector3d::Zero(), out_v) == Status::kInvalidArgument,
          "reject invalid leg id");
    check(compute_foot_jacobian_body(
              LegId::kFL,
              Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0),
              out_j) == Status::kNonFiniteValue,
          "reject NaN q_leg");
}

void test_stage2_leg_odom_static_airborne_and_faults() {
    LegOdomEstimator odom;
    LegOdomState st{};

    // Standing pose with slight roll/pitch and small gyro bias
    const double roll = 0.06;
    const double pitch = -0.05;
    const double cr = std::cos(roll), sr = std::sin(roll);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    // R_ob = Ry(pitch) * Rx(roll) -> f_B = R_ob^T * [0,0,9.81]
    const Eigen::Vector3d f_static(
        -9.81 * sp,
        9.81 * cp * sr,
        9.81 * cp * cr);
    const Eigen::Vector3d bg_true(0.008, -0.006, 0.012);

    ProprioPacket pkt{};
    for (int l = 0; l < 4; ++l) {
        pkt.q[l * 3 + 0] = 0.0;
        pkt.q[l * 3 + 1] = 0.98;
        pkt.q[l * 3 + 2] = -1.84;
        pkt.dq[l * 3 + 0] = 0.0;
        pkt.dq[l * 3 + 1] = 0.0;
        pkt.dq[l * 3 + 2] = 0.0;
    }
    pkt.gyro_body = {bg_true.x(), bg_true.y(), bg_true.z()};
    pkt.acc_body = {f_static.x(), f_static.y(), f_static.z()};

    // Reject zero/negative timestamps before init
    pkt.sim_time_s = 0.0;
    check(odom.update(pkt, st) == Status::kInvalidArgument, "reject zero timestamp");
    pkt.sim_time_s = -0.02;
    check(odom.update(pkt, st) == Status::kInvalidArgument, "reject negative timestamp");
    check(!odom.is_initialized(), "failed packets must not initialize odom");

    // 5s static standing (250 steps @ 50Hz)
    for (int k = 1; k <= 250; ++k) {
        pkt.sim_time_s = 0.02 * static_cast<double>(k);
        check(odom.update(pkt, st) == Status::kOk, "static update ok");
    }
    const double drift = Eigen::Vector3d(st.pos_odom[0], st.pos_odom[1], st.pos_odom[2]).norm();
    check(drift < 0.01, "5s static drift < 1 cm");
    check(st.zupt_active, "ZUPT activates during sustained standing");
    check(st.health == LegOdomHealth::kHealthy, "healthy during static standing");
    check(st.confidence > 0.75, "high confidence during static standing");
    // Online gyro bias should converge toward bg_true
    const Eigen::Vector3d bg_est(st.gyro_bias[0], st.gyro_bias[1], st.gyro_bias[2]);
    check((bg_est - bg_true).norm() < 0.005, "online gyro bias converges during ZUPT");

    // Fault injection: duplicate, regressing, NaN/Inf must fail and NOT corrupt state
    const LegOdomState before_fault = odom.state();
    ProprioPacket bad = pkt;
    check(odom.update(bad, st) == Status::kNonMonotonicTimestamp, "reject duplicate timestamp");
    bad.sim_time_s = pkt.sim_time_s - 0.04;
    check(odom.update(bad, st) == Status::kNonMonotonicTimestamp, "reject regressing timestamp");
    bad.sim_time_s = pkt.sim_time_s + 0.02;
    bad.gyro_body[1] = std::numeric_limits<double>::quiet_NaN();
    check(odom.update(bad, st) == Status::kNonFiniteValue, "reject NaN gyro");
    bad = pkt;
    bad.sim_time_s = pkt.sim_time_s + 0.02;
    bad.q[5] = std::numeric_limits<double>::infinity();
    check(odom.update(bad, st) == Status::kNonFiniteValue, "reject Inf joint q");
    const LegOdomState after_fault = odom.state();
    check(after_fault.sim_time_s == before_fault.sim_time_s &&
          after_fault.pos_odom == before_fault.pos_odom &&
          after_fault.quat_odom_body_wxyz == before_fault.quat_odom_body_wxyz,
          "faulty packets must not corrupt internal state");

    // Airborne / free-fall degradation check
    const double cov_trace_before =
        before_fault.pose_cov_6x6[0] + before_fault.pose_cov_6x6[7] + before_fault.pose_cov_6x6[14];
    const double conf_before = before_fault.confidence;
    for (int k = 1; k <= 20; ++k) {
        ProprioPacket air = pkt;
        air.sim_time_s = before_fault.sim_time_s + 0.02 * static_cast<double>(k);
        air.acc_body = {0.0, 0.0, 0.2};  // free-fall specific force ~ 0
        check(odom.update(air, st) == Status::kOk, "airborne update ok without crash");
    }
    const double cov_trace_after =
        st.pose_cov_6x6[0] + st.pose_cov_6x6[7] + st.pose_cov_6x6[14];
    check(st.confidence < conf_before * 0.35, "airborne drops confidence sharply");
    check(cov_trace_after > cov_trace_before * 5.0, "airborne inflates position covariance");
    check(st.health == LegOdomHealth::kAirborne, "airborne health flag set");

#ifdef QUAD_NAV_CORE_HAS_C_API
    check(quad_nav_proprio_packet_size() == sizeof(qnc_proprio_packet_t), "C ABI proprio packet size");
    check(quad_nav_leg_odom_config_size() == sizeof(qnc_leg_odom_config_t), "C ABI leg odom config size");
    check(quad_nav_leg_odom_state_size() == sizeof(qnc_leg_odom_state_t), "C ABI leg odom state size");

    qnc_leg_odom_config_t lcfg{};
    qnc_default_leg_odom_config(&lcfg);
    qnc_leg_odom_t* c_odom = qnc_leg_odom_create(&lcfg);
    check(c_odom != nullptr, "C API leg_odom_create succeeds");

    qnc_proprio_packet_t c_pkt{};
    c_pkt.struct_size = static_cast<uint32_t>(sizeof(qnc_proprio_packet_t));
    c_pkt.sim_time_s = 0.02;
    c_pkt.acc_body[2] = 9.81;
    for (int l = 0; l < 4; ++l) {
        c_pkt.q[l * 3 + 1] = 0.98;
        c_pkt.q[l * 3 + 2] = -1.84;
    }
    qnc_leg_odom_state_t c_st{};
    c_st.struct_size = static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t));
    check(qnc_leg_odom_update(c_odom, &c_pkt, &c_st) == 0, "C API leg_odom_update succeeds");
    check(c_st.initialized == 1, "C API leg_odom initialized");

    c_pkt.struct_size = 16;
    check(qnc_leg_odom_update(c_odom, &c_pkt, &c_st) != 0, "C API rejects bad proprio struct_size");
    qnc_leg_odom_destroy(c_odom);
#endif
}

void test_stage3_support_and_input_safety() {
    Path2D path;
    PathTracker tracker;
    LegOdomEstimator estimator;
    check(generate_straight_path({0.,0.},{2.,0.},.02,path)==Status::kOk &&
          tracker.set_path(path)==Status::kOk,"2 m safety fixture");
    ProprioPacket pkt{};
    pkt.acc_body={0.,0.,9.81};
    LegOdomState s{},good{};
    TrackerOutput out{};
    auto stopped = [&] { return out.vx_cmd==0. && out.vy_cmd==0. && out.wz_cmd==0. &&
                                 !out.reached && !out.saturated; };
    auto resume = [&] {
        check(tracker.track(good,.02,out)==Status::kOk && out.vx_cmd>0. &&
              out.vx_cmd<=.02*tracker.config().max_ax_m_s2+1e-9,
              "healthy recovery uses the first acceleration step, no stale command");
    };
    for (int k=1;k<=32;++k) {
        pkt.sim_time_s=k*.02;
        for (int leg=0;leg<4;++leg) {
            pkt.q[3*leg+1]=.72;
            pkt.q[3*leg+2]=-1.44+.1*std::max(0,k-30);
            pkt.dq[3*leg+2]=k>30?5.:0.;
        }
        check(estimator.update(pkt,s)==Status::kOk,"stance data accepted");
        const auto result=tracker.track(s,.02,out);
        if (k==30) {
            good=s;
            check(result==Status::kOk && s.health==LegOdomHealth::kHealthy && out.vx_cmd>0.,"moving at tick 30");
        } else if (k>30) {
            std::cout<<"support tick "<<k<<" legs="<<s.active_stance_legs<<" conf="<<s.confidence
                     <<" vx="<<out.vx_cmd<<" vy="<<out.vy_cmd<<" wz="<<out.wz_cmd<<"\n";
            check(s.health==LegOdomHealth::kDegraded && s.active_stance_legs==0 && stopped(),
                  "exact stop during zero-stance confidence lag");
        }
    }
    good.sim_time_s=.66;
    resume();
    auto supported=good;
    supported.health=LegOdomHealth::kDegraded;
    supported.active_stance_legs=1;
    check(tracker.track(supported,.02,out)==Status::kOk && out.vx_cmd>0.,
          "supported degradation above threshold remains available");
    for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity()}) {
        auto corrupt=[&](auto field) {
            for (std::size_t i=0;i<(good.*field).size();++i) {
                auto fault=good;
                (fault.*field)[i]=bad;
                const auto result=tracker.track(fault,.02,out);
                check(result!=Status::kOk && stopped(),"nonfinite odometry forces immediate zero on all axes");
                good.sim_time_s+=.02;
                resume();
            }
        };
        corrupt(&LegOdomState::pos_odom);
        corrupt(&LegOdomState::vel_body);
        corrupt(&LegOdomState::vel_odom);
        corrupt(&LegOdomState::ang_vel_body);
        corrupt(&LegOdomState::quat_odom_body_wxyz);
        corrupt(&LegOdomState::gyro_bias);
        corrupt(&LegOdomState::acc_bias);
        corrupt(&LegOdomState::stance_prob);
        corrupt(&LegOdomState::pose_cov_6x6);
        corrupt(&LegOdomState::twist_cov_6x6);
    }
}

void test_stage3_path_generator_and_tracker() {
    // 1. Straight path generation + invalid input rejection
    Path2D straight{};
    check(generate_straight_path(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(2.0, 0.0), 0.02, straight) == Status::kOk,
          "straight path 2m succeeds");
    check(std::abs(straight.total_length - 2.0) < 1e-12, "straight length == 2.0m");
    check(straight.points.size() == 101, "straight 2m @ 0.02m has 101 points");
    check(std::abs(straight.max_abs_curvature) < 1e-12, "straight curvature == 0");

    Path2D bad_path{};
    check(generate_straight_path(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 0.0), 0.02, bad_path) != Status::kOk,
          "zero-length straight path rejected");
    check(generate_straight_path(
              Eigen::Vector2d(std::numeric_limits<double>::quiet_NaN(), 0.0),
              Eigen::Vector2d(1.0, 0.0), 0.02, bad_path) == Status::kNonFiniteValue,
          "NaN straight path rejected");
    check(generate_straight_path(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 0.0), -0.02, bad_path) != Status::kOk,
          "negative ds rejected");

    // 2. Quintic S-curve: exact 0 endpoint 1st/2nd derivatives, peak vy check, heading alignment
    QuinticSCurveConfig scfg{};
    scfg.start_x = 0.0;
    scfg.start_y = 0.0;
    scfg.longitudinal_length_m = 2.0;
    scfg.lateral_offset_m = 0.20;
    scfg.frame_yaw_rad = 0.35;
    scfg.ds_m = 0.02;
    scfg.nominal_vx_m_s = 0.40;
    scfg.max_lateral_vel_m_s = 0.30;
    scfg.keep_heading_aligned_to_frame = true;

    const double peak_vy = compute_quintic_scurve_peak_vy(2.0, 0.20, 0.40);
    check(std::abs(peak_vy - 0.075) < 1e-12, "quintic peak vy == 1.875 * 0.20 * 0.40 / 2.0 == 0.075");

    Path2D scurve{};
    check(generate_quintic_scurve_path(scfg, scurve) == Status::kOk, "quintic S-curve succeeds");
    check(scurve.total_length > 2.0 && scurve.total_length < 2.05, "S-curve arc length slightly > 2.0m");
    check(std::abs(wrap_angle_rad(scurve.points.front().tangent_yaw - scfg.frame_yaw_rad)) < 1e-12,
          "S-curve start tangent == frame_yaw (1st derivative == 0)");
    check(std::abs(wrap_angle_rad(scurve.points.back().tangent_yaw - scfg.frame_yaw_rad)) < 1e-12,
          "S-curve end tangent == frame_yaw (1st derivative == 0)");
    check(std::abs(scurve.points.front().curvature) < 1e-12, "S-curve start curvature == 0 (2nd deriv == 0)");
    check(std::abs(scurve.points.back().curvature) < 1e-12, "S-curve end curvature == 0 (2nd deriv == 0)");
    for (const auto& pt : scurve.points) {
        check(std::abs(wrap_angle_rad(pt.heading_yaw - scfg.frame_yaw_rad)) < 1e-12,
              "S-curve default heading stays aligned to corridor frame_yaw");
    }

    // Reject S-curve violating peak vy constraint
    QuinticSCurveConfig bad_scfg = scfg;
    bad_scfg.max_lateral_vel_m_s = 0.05;  // < 0.075
    check(generate_quintic_scurve_path(bad_scfg, bad_path) == Status::kInvalidArgument,
          "quintic S-curve exceeding max_lateral_vel_m_s rejected");
    bad_scfg = scfg;
    bad_scfg.longitudinal_length_m = 0.0;
    check(generate_quintic_scurve_path(bad_scfg, bad_path) == Status::kInvalidArgument,
          "quintic S-curve with non-positive length rejected");

    // 3. Catmull-Rom spline generation + invalid input rejection
    std::vector<Eigen::Vector2d> wps = {
        {0.0, 0.0}, {0.8, 0.15}, {1.6, -0.15}, {2.4, 0.0},
    };
    Path2D spline{};
    check(generate_catmull_rom_path(wps, 0.02, spline, true, 0.0, 0.5) == Status::kOk,
          "Catmull-Rom spline succeeds");
    check(spline.total_length > 2.4, "Catmull-Rom spline length > chord");
    check((Eigen::Vector2d(spline.points.front().x, spline.points.front().y) - wps.front()).norm() < 1e-9,
          "Catmull-Rom starts at first waypoint");
    check((Eigen::Vector2d(spline.points.back().x, spline.points.back().y) - wps.back()).norm() < 1e-9,
          "Catmull-Rom ends at last waypoint");

    std::vector<Eigen::Vector2d> empty_wps;
    check(generate_catmull_rom_path(empty_wps, 0.02, bad_path) == Status::kInvalidArgument,
          "empty waypoints rejected");
    std::vector<Eigen::Vector2d> dup_wps = {{0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};
    check(generate_catmull_rom_path(dup_wps, 0.02, bad_path) == Status::kInvalidArgument,
          "duplicate consecutive waypoints rejected");

    // 4. PathTracker omnidirectional tracking, monotonic projection, rate limiter, safety stops
    PathTracker tracker;
    check(tracker.set_path(straight) == Status::kOk, "tracker set_path ok");

    LegOdomState odom{};
    odom.sim_time_s = 0.02;
    odom.initialized = true;
    odom.health = LegOdomHealth::kHealthy;
    odom.confidence = 0.95;
    odom.active_stance_legs = 4;
    odom.pos_odom = {0.0, -0.05, 0.0};  // 5 cm to right of straight line
    odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
    odom.vel_odom = {0.0, 0.0, 0.0};
    odom.ang_vel_body = {0.0, 0.0, 0.0};

    TrackerOutput cmd1{};
    check(tracker.track(odom, 0.02, cmd1) == Status::kOk, "tracker step 1 ok");
    check(cmd1.tracker_status == TrackerStatus::kTracking && !cmd1.reached, "tracking active");
    check(cmd1.vx_cmd > 0.0 && cmd1.vy_cmd > 0.0, "positive vx and +vy correction toward y=0");
    // Rate limiter check on first step from 0: <= max_ax * dt
    check(cmd1.vx_cmd <= tracker.config().max_ax_m_s2 * 0.02 + 1e-9, "vx rate limiter enforced");
    check(cmd1.vy_cmd <= tracker.config().max_ay_m_s2 * 0.02 + 1e-9, "vy rate limiter enforced");

    // Monotonic forward projection check
    odom.sim_time_s = 0.04;
    odom.pos_odom = {0.60, 0.0, 0.0};
    TrackerOutput cmd2{};
    check(tracker.track(odom, 0.02, cmd2) == Status::kOk, "tracker step 2 ok");
    check(std::abs(cmd2.s_proj - 0.60) < 1e-6, "s_proj advanced to 0.60 m");
    odom.sim_time_s = 0.06;
    odom.pos_odom = {0.40, 0.0, 0.0};  // moved backward -> s_proj must stay monotonic!
    TrackerOutput cmd3{};
    check(tracker.track(odom, 0.02, cmd3) == Status::kOk, "tracker step 3 ok");
    check(cmd3.s_proj >= cmd2.s_proj - 1e-12, "s_proj must be strictly monotonic non-decreasing");

    // Safety stop: low confidence
    LegOdomState low_conf = odom;
    low_conf.confidence = 0.15;
    TrackerOutput stop_out{};
    check(tracker.track(low_conf, 0.02, stop_out) == Status::kOk, "low confidence handled safely");
    check(stop_out.tracker_status == TrackerStatus::kSafetyStopLowConfidence &&
          stop_out.vx_cmd == 0.0 && stop_out.vy_cmd == 0.0 && stop_out.wz_cmd == 0.0,
          "low confidence emits exact zero velocity");

    // Safety stop: airborne health
    LegOdomState air_odom = odom;
    air_odom.health = LegOdomHealth::kAirborne;
    check(tracker.track(air_odom, 0.02, stop_out) == Status::kOk, "airborne handled safely");
    check(stop_out.tracker_status == TrackerStatus::kSafetyStopLowConfidence &&
          stop_out.vx_cmd == 0.0 && stop_out.vy_cmd == 0.0 && stop_out.wz_cmd == 0.0,
          "airborne emits exact zero velocity");

    // Safety stop: odom timeout
    check(tracker.track(odom, 0.02, stop_out, 0.20) == Status::kOk, "timeout handled safely");
    check(stop_out.tracker_status == TrackerStatus::kSafetyStopTimeout &&
          stop_out.vx_cmd == 0.0 && stop_out.vy_cmd == 0.0 && stop_out.wz_cmd == 0.0,
          "timeout emits exact zero velocity");

    // Safety stop: large tilt
    LegOdomState tilted = odom;
    tilted.quat_odom_body_wxyz = euler_zyx_to_quat_wxyz(0.55, 0.0, 0.0);
    check(tracker.track(tilted, 0.02, stop_out) == Status::kOk, "large tilt handled safely");
    check(stop_out.tracker_status == TrackerStatus::kSafetyStopTilt &&
          stop_out.vx_cmd == 0.0 && stop_out.vy_cmd == 0.0 && stop_out.wz_cmd == 0.0,
          "large tilt emits exact zero velocity");

    // Safety stop: NaN input and dt <= 0
    LegOdomState nan_odom = odom;
    nan_odom.pos_odom[0] = std::numeric_limits<double>::quiet_NaN();
    check(tracker.track(nan_odom, 0.02, stop_out) == Status::kNonFiniteValue, "NaN odom rejected");
    check(stop_out.vx_cmd == 0.0 && stop_out.vy_cmd == 0.0 && stop_out.wz_cmd == 0.0, "NaN emits zero vel");
    check(tracker.track(odom, 0.0, stop_out) == Status::kInvalidArgument, "dt==0 rejected");
    check(stop_out.vx_cmd == 0.0 && stop_out.vy_cmd == 0.0 && stop_out.wz_cmd == 0.0, "dt==0 emits zero vel");
    check(tracker.track(odom, -0.02, stop_out) == Status::kInvalidArgument, "dt<0 rejected");

    // Goal reached -> exact zero velocity and reached == true
    LegOdomState at_goal = odom;
    at_goal.pos_odom = {1.995, 0.002, 0.0};
    at_goal.vel_odom = {0.0, 0.0, 0.0};
    TrackerOutput goal_out{};
    check(tracker.track(at_goal, 0.02, goal_out) == Status::kOk, "at_goal track ok");
    check(goal_out.reached && goal_out.tracker_status == TrackerStatus::kReached &&
          goal_out.vx_cmd == 0.0 && goal_out.vy_cmd == 0.0 && goal_out.wz_cmd == 0.0,
          "at_goal outputs exact zero velocity and reached=true");

#ifdef QUAD_NAV_CORE_HAS_C_API
    check(quad_nav_abi_version() >= 4U, "C ABI version >= 4");
    check(quad_nav_path_point_2d_size() == sizeof(qnc_path_point_2d_t), "C ABI path_point_2d size");
    check(quad_nav_quintic_scurve_config_size() == sizeof(qnc_quintic_scurve_config_t), "C ABI quintic cfg size");
    check(quad_nav_path_tracker_config_size() == sizeof(qnc_path_tracker_config_t), "C ABI tracker cfg size");
    check(quad_nav_tracker_output_size() == sizeof(qnc_tracker_output_t), "C ABI tracker out size");

    qnc_quintic_scurve_config_t c_scfg{};
    qnc_default_quintic_scurve_config(&c_scfg);
    uint64_t count = 0;
    double total_len = 0.0;
    check(qnc_generate_quintic_scurve_path(&c_scfg, nullptr, 0, &count, &total_len) == 0,
          "C API quintic size query ok");
    check(count >= 50 && total_len > 2.0, "C API quintic count & length valid");
    std::vector<qnc_path_point_2d_t> c_pts(static_cast<std::size_t>(count));
    check(qnc_generate_quintic_scurve_path(&c_scfg, c_pts.data(), count, &count, &total_len) ==
              static_cast<int32_t>(Status::kInvalidArgument),
          "C API quintic rejects out_points[0].struct_size == 0");
    c_pts[0].struct_size = 1U;
    check(qnc_generate_quintic_scurve_path(&c_scfg, c_pts.data(), count, &count, &total_len) ==
              static_cast<int32_t>(Status::kInvalidArgument),
          "C API quintic rejects out_points[0].struct_size == 1");
    for (auto& pt : c_pts) {
        pt.struct_size = static_cast<uint32_t>(sizeof(qnc_path_point_2d_t));
    }
    check(qnc_generate_quintic_scurve_path(&c_scfg, c_pts.data(), count, &count, &total_len) == 0,
          "C API quintic generation ok");

    // Reject bad struct_size
    c_scfg.struct_size = 12;
    check(qnc_generate_quintic_scurve_path(&c_scfg, nullptr, 0, &count, &total_len) != 0,
          "C API rejects bad quintic struct_size");

    qnc_path_tracker_config_t c_tcfg{};
    qnc_default_path_tracker_config(&c_tcfg);
    qnc_path_tracker_t* c_tr = qnc_path_tracker_create(&c_tcfg);
    check(c_tr != nullptr, "C API tracker create ok");
    check(qnc_path_tracker_set_path(c_tr, c_pts.data(), count) == 0, "C API tracker set_path ok");

    qnc_leg_odom_state_t c_odom{};
    c_odom.struct_size = static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t));
    c_odom.sim_time_s = 0.02;
    c_odom.initialized = 1;
    c_odom.health = static_cast<int32_t>(LegOdomHealth::kHealthy);
    c_odom.confidence = 0.95;
    c_odom.active_stance_legs = 4;
    c_odom.quat_odom_body_wxyz[0] = 1.0;

    qnc_tracker_output_t c_out{};
    c_out.struct_size = static_cast<uint32_t>(sizeof(qnc_tracker_output_t));
    check(qnc_path_tracker_track(c_tr, &c_odom, 0.02, 0.0, &c_out) == 0, "C API tracker track ok");
    check(c_out.vx_cmd > 0.0 && c_out.reached == 0, "C API tracker produces positive vx");

    c_odom.struct_size = 8;
    check(qnc_path_tracker_track(c_tr, &c_odom, 0.02, 0.0, &c_out) != 0,
          "C API tracker rejects bad odom struct_size");
    check(c_out.vx_cmd == 0.0 && c_out.vy_cmd == 0.0 && c_out.wz_cmd == 0.0,
          "C API must not return a previous command for a bad odometry packet");
    qnc_path_tracker_destroy(c_tr);
#endif

    // Configurable high-speed fast-gait brief-flight debounce tests:
    // 1) Default (brief_flight_max_ticks == 0) MUST stop on tick 1 of active_stance_legs == 0 even at 0.65 m/s.
    // 2) Enabled (brief_flight_max_ticks == 2, min_speed == 0.45) tolerates 1-2 ticks of upright high-speed flight,
    //    resets cleanly on touchdown, and stops IMMEDIATELY on tick 3 (>= 3 ticks) or true suspension / tilt / low speed.
    {
        Path2D straight{};
        check(generate_straight_path(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(3.0, 0.0), 0.02, straight) == Status::kOk,
              "Stage3 brief-flight path");

        // Config validation
        PathTrackerConfig bad_cfg{};
        bad_cfg.brief_flight_max_ticks = -1;
        check(validate_path_tracker_config(bad_cfg) == Status::kInvalidArgument, "Reject brief_flight_max_ticks < 0");
        bad_cfg.brief_flight_max_ticks = 4;
        check(validate_path_tracker_config(bad_cfg) == Status::kInvalidArgument, "Reject brief_flight_max_ticks > 3");
        bad_cfg.brief_flight_max_ticks = 2;
        bad_cfg.brief_flight_min_speed_m_s = -0.1;
        check(validate_path_tracker_config(bad_cfg) == Status::kInvalidArgument, "Reject negative min speed");
        bad_cfg.brief_flight_min_speed_m_s = 0.0;
        check(validate_path_tracker_config(bad_cfg) == Status::kInvalidArgument,
              "Reject brief_flight_min_speed_m_s == 0 when debounce enabled");

        // Helper for high-speed cruising odom
        auto make_cruise_odom = [](double t, double x, double vx, int32_t stance, LegOdomHealth h, double conf, double pitch_rad = 0.0) {
            LegOdomState o{};
            o.sim_time_s = t;
            o.initialized = true;
            o.health = h;
            o.confidence = conf;
            o.active_stance_legs = stance;
            o.pos_odom = {x, 0.0, 0.0};
            o.vel_odom = {vx, 0.0, 0.0};
            o.vel_body = {vx, 0.0, 0.0};
            o.quat_odom_body_wxyz = {std::cos(0.5 * pitch_rad), 0.0, std::sin(0.5 * pitch_rad), 0.0};
            return o;
        };

        // 1) Default config (brief_flight_max_ticks == 0): stops immediately on tick 1 even at 0.65 m/s!
        PathTrackerConfig def_fast{};
        check(def_fast.brief_flight_max_ticks == 0, "Default brief_flight_max_ticks must be 0");
        def_fast.cruise_speed_m_s = 0.65;
        def_fast.max_vx_fwd_m_s = 0.80;
        def_fast.max_ax_m_s2 = 2.5;
        PathTracker tr_def(def_fast);
        check(tr_def.set_path(straight) == Status::kOk, "def_fast set_path");
        TrackerOutput out{};
        for (int k = 0; k < 20; ++k) {
            check(tr_def.track(make_cruise_odom(0.02 * (k + 1), 0.01 * k, 0.62, 2, LegOdomHealth::kHealthy, 0.90), 0.02, out) == Status::kOk,
                  "def_fast cruise warmup");
        }
        check(out.vx_cmd > 0.50, "def_fast reached high speed");
        check(tr_def.track(make_cruise_odom(0.42, 0.22, 0.62, 0, LegOdomHealth::kDegraded, 0.45), 0.02, out) == Status::kOk,
              "def_fast unsupported tick");
        check(out.tracker_status == TrackerStatus::kSafetyStopLowConfidence &&
              out.vx_cmd == 0.0 && out.vy_cmd == 0.0 && out.wz_cmd == 0.0,
              "Default brief_flight_max_ticks=0 stops immediately on tick 1");

        // 2) Enabled (brief_flight_max_ticks == 2, min_speed == 0.45):
        PathTrackerConfig en_cfg = def_fast;
        en_cfg.brief_flight_max_ticks = 2;
        en_cfg.brief_flight_min_speed_m_s = 0.45;
        en_cfg.min_confidence = 0.03;  // simulate BridgeSkillFSM CROSS low min_confidence
        PathTracker tr_en(en_cfg);
        check(tr_en.set_path(straight) == Status::kOk, "en_cfg set_path");
        for (int k = 0; k < 20; ++k) {
            check(tr_en.track(make_cruise_odom(0.02 * (k + 1), 0.01 * k, 0.62, 2, LegOdomHealth::kHealthy, 0.90), 0.02, out) == Status::kOk,
                  "en_cfg warmup");
        }
        check(out.vx_cmd > 0.55, "en_cfg at high speed");
        // Tick 1 & Tick 2 of natural brief flight: maintain speed without zeroing!
        check(tr_en.track(make_cruise_odom(0.42, 0.22, 0.62, 0, LegOdomHealth::kAirborne, 0.42), 0.02, out) == Status::kOk,
              "en_cfg flight tick 1");
        check(out.tracker_status == TrackerStatus::kTracking && out.vx_cmd > 0.50,
              "Enabled debounce keeps speed on flight tick 1");
        check(tr_en.track(make_cruise_odom(0.44, 0.23, 0.62, 0, LegOdomHealth::kAirborne, 0.22), 0.02, out) == Status::kOk,
              "en_cfg flight tick 2");
        check(out.tracker_status == TrackerStatus::kTracking && out.vx_cmd > 0.50,
              "Enabled debounce keeps speed on flight tick 2");
        // Tick 3..10 of sustained zero-support (even HEALTHY, conf=0.45, vx=0.62):
        // MUST stay strictly at 0.0 m/s with ZERO sawtooth restart until genuine touchdown!
        for (int s_tick = 3; s_tick <= 10; ++s_tick) {
            check(tr_en.track(
                      make_cruise_odom(0.40 + 0.02 * s_tick, 0.21 + 0.01 * s_tick, 0.62, 0, LegOdomHealth::kHealthy, 0.45),
                      0.02, out) == Status::kOk,
                  "en_cfg sustained zero-support tick");
            check(out.tracker_status == TrackerStatus::kSafetyStopLowConfidence &&
                  out.vx_cmd == 0.0 && out.vy_cmd == 0.0 && out.wz_cmd == 0.0,
                  "Sustained zero-support ticks 3..10 MUST stay strictly zero without sawtooth restart");
        }

        // Touchdown (active_stance_legs > 0) resets streak; verify clean recovery AND true suspension (conf=0.05) stops on tick 1!
        for (int k = 0; k < 15; ++k) {
            check(tr_en.track(make_cruise_odom(0.62 + 0.02 * k, 0.32 + 0.01 * k, 0.62, 2, LegOdomHealth::kHealthy, 0.90), 0.02, out) == Status::kOk,
                  "en_cfg re-accel");
        }
        check(out.vx_cmd > 0.50, "en_cfg back at speed");
        check(tr_en.track(make_cruise_odom(0.94, 0.48, 0.62, 0, LegOdomHealth::kAirborne, 0.05), 0.02, out) == Status::kOk,
              "en_cfg true suspension");
        check(out.tracker_status == TrackerStatus::kSafetyStopLowConfidence && out.vx_cmd == 0.0,
              "True suspension (conf=0.05) stops immediately on tick 1 even with debounce enabled");

        // Abnormal tilt during brief flight stops immediately on tick 1!
        for (int k = 0; k < 15; ++k) {
            check(tr_en.track(make_cruise_odom(0.96 + 0.02 * k, 0.50 + 0.01 * k, 0.62, 2, LegOdomHealth::kHealthy, 0.90), 0.02, out) == Status::kOk,
                  "en_cfg re-accel tilt");
        }
        check(tr_en.track(make_cruise_odom(1.28, 0.66, 0.62, 0, LegOdomHealth::kAirborne, 0.42, 0.30), 0.02, out) == Status::kOk,
              "en_cfg tilted flight");
        check(out.tracker_status == TrackerStatus::kSafetyStopLowConfidence && out.vx_cmd == 0.0,
              "Tilted unsupported tick stops immediately on tick 1");

        // ABI v10 & checked default-config size protection (prevents stale ABI v8 buffer overrun)
        check(quad_nav_abi_version() == QUAD_NAV_CORE_ABI_VERSION && quad_nav_abi_version() >= 9U,
              "ABI version bumped to >= 9 (v10)");
        qnc_path_tracker_config_t tr_c{};
        check(qnc_default_path_tracker_config_checked(&tr_c, 296U) != 0,
              "Checked tracker default writer rejects stale v8 size 296");
        check(qnc_default_path_tracker_config_checked(&tr_c, static_cast<uint32_t>(sizeof(tr_c))) == 0 &&
              tr_c.struct_size == sizeof(tr_c) && tr_c.brief_flight_max_ticks == 0,
              "Checked tracker default writer succeeds on exact v9 size");
        qnc_path_tracker_config_t stale_tr{};
        stale_tr.struct_size = 296U;
        stale_tr.cruise_speed_m_s = 123.0;
        qnc_default_path_tracker_config(&stale_tr);
        check(stale_tr.struct_size == 296U && stale_tr.cruise_speed_m_s == 123.0,
              "Unchecked tracker default writer refuses to overwrite mismatched non-zero struct_size");
        qnc_bridge_fsm_config_t bf_c{};
        check(qnc_default_bridge_fsm_config_checked(&bf_c, 760U) != 0,
              "Checked bridge_fsm default writer rejects stale v8 size 760");
        check(qnc_default_bridge_fsm_config_checked(&bf_c, static_cast<uint32_t>(sizeof(bf_c))) == 0 &&
              bf_c.struct_size == sizeof(bf_c) && bf_c.tracker.struct_size == sizeof(qnc_path_tracker_config_t),
              "Checked bridge_fsm default writer succeeds on exact v9 size");

        // Low cruise speed (< brief_flight_min_speed_m_s) stops immediately on tick 1!
        PathTrackerConfig low_spd = en_cfg;
        low_spd.cruise_speed_m_s = 0.35;
        PathTracker tr_low(low_spd);
        check(tr_low.set_path(straight) == Status::kOk, "low_spd set_path");
        for (int k = 0; k < 10; ++k) {
            check(tr_low.track(make_cruise_odom(0.02 * (k + 1), 0.01 * k, 0.32, 2, LegOdomHealth::kHealthy, 0.90), 0.02, out) == Status::kOk,
                  "low_spd warmup");
        }
        check(tr_low.track(make_cruise_odom(0.24, 0.12, 0.32, 0, LegOdomHealth::kDegraded, 0.45), 0.02, out) == Status::kOk,
              "low_spd unsupported");
        check(out.tracker_status == TrackerStatus::kSafetyStopLowConfidence && out.vx_cmd == 0.0,
              "Low-speed cruise (< brief_flight_min_speed_m_s) stops immediately on tick 1");
    }
}

struct SynthBox {
    double cx, cy, z_top;
    double half_l, half_w;
    double yaw;
};

// Exact analytical ray-traced synthetic D435i depth frame in B_g (ground z = z_ground + optional boxes + roughness)
void render_synthetic_scene(
    const CameraIntrinsics& intr,
    const std::array<double, 16>& T_bc,
    double z_ground_bg,
    const std::vector<SynthBox>& boxes,
    bool rough_top_noise,
    bool nan_right_half,
    std::vector<float>& depth_out,
    std::vector<uint8_t>& mask_out) {
    const int32_t w = intr.width;
    const int32_t h = intr.height;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    depth_out.assign(n, qnan);
    mask_out.assign(n, 0U);

    Eigen::Matrix3d R_bc;
    R_bc << T_bc[0], T_bc[1], T_bc[2],
            T_bc[4], T_bc[5], T_bc[6],
            T_bc[8], T_bc[9], T_bc[10];
    const Eigen::Vector3d cam_o(T_bc[3], T_bc[7], T_bc[11]);

    for (int32_t v = 0; v < h; ++v) {
        const double yn = (static_cast<double>(v) - intr.cy) / intr.fy;
        for (int32_t u = 0; u < w; ++u) {
            if (nan_right_half && u > w / 2 + 10) {
                continue;
            }
            const double xn = (static_cast<double>(u) - intr.cx) / intr.fx;
            const Eigen::Vector3d dir_opt(xn, yn, 1.0);
            const Eigen::Vector3d dir_bg = R_bc * dir_opt;  // optical z = t parameter

            double best_z_opt = 1e9;
            // Ground plane z = z_ground_bg
            if (dir_bg.z() < -1e-6) {
                const double t = (z_ground_bg - cam_o.z()) / dir_bg.z();
                if (t >= 0.28 && t <= 3.50) {
                    best_z_opt = t;
                }
            }

            // Analytical ray-OBB intersection for each box (top + 4 vertical sides)
            for (const auto& box : boxes) {
                const double ca = std::cos(box.yaw);
                const double sa = std::sin(box.yaw);
                // Transform ray into box local frame
                const Eigen::Vector3d rel_o(cam_o.x() - box.cx, cam_o.y() - box.cy, cam_o.z());
                const Eigen::Vector3d lo(
                    ca * rel_o.x() + sa * rel_o.y(),
                    -sa * rel_o.x() + ca * rel_o.y(),
                    rel_o.z());
                const Eigen::Vector3d ld(
                    ca * dir_bg.x() + sa * dir_bg.y(),
                    -sa * dir_bg.x() + ca * dir_bg.y(),
                    dir_bg.z());

                double z_top_eff = box.z_top;
                double tmin = 0.28;
                double tmax = 3.50;
                const double bmin[3] = {-box.half_l, -box.half_w, z_ground_bg};
                const double bmax[3] = {box.half_l, box.half_w, z_top_eff};
                const double o_arr[3] = {lo.x(), lo.y(), lo.z()};
                const double d_arr[3] = {ld.x(), ld.y(), ld.z()};
                bool hit = true;
                for (int ax = 0; ax < 3; ++ax) {
                    if (std::abs(d_arr[ax]) < 1e-9) {
                        if (o_arr[ax] < bmin[ax] || o_arr[ax] > bmax[ax]) {
                            hit = false;
                            break;
                        }
                    } else {
                        double t1 = (bmin[ax] - o_arr[ax]) / d_arr[ax];
                        double t2 = (bmax[ax] - o_arr[ax]) / d_arr[ax];
                        if (t1 > t2) std::swap(t1, t2);
                        tmin = std::max(tmin, t1);
                        tmax = std::min(tmax, t2);
                        if (tmin > tmax) {
                            hit = false;
                            break;
                        }
                    }
                }
                if (hit && tmin < best_z_opt) {
                    double t_hit = tmin;
                    if (rough_top_noise) {
                        // Deterministic checkerboard block height perturbations (±2.4 cm)
                        const Eigen::Vector3d p_loc = lo + t_hit * ld;
                        const int bx = static_cast<int>(std::floor((p_loc.x() + 5.0) / 0.05));
                        const int by = static_cast<int>(std::floor((p_loc.y() + 5.0) / 0.05));
                        const double dz = (((bx * 7 + by * 13) & 3) - 1.5) * 0.016;
                        if (std::abs(ld.z()) > 1e-4) {
                            t_hit = std::clamp(t_hit + dz / ld.z(), 0.28, 3.50);
                        }
                    }
                    best_z_opt = t_hit;
                }
            }

            if (best_z_opt >= 0.28 && best_z_opt <= 3.50) {
                const std::size_t idx = static_cast<std::size_t>(v) * static_cast<std::size_t>(w) + static_cast<std::size_t>(u);
                depth_out[idx] = static_cast<float>(best_z_opt);
                mask_out[idx] = 1U;
            }
        }
    }
}

void test_stage4_bridge_detector_and_track_bank() {
    const auto intr = make_d435i_default_intrinsics(424, 240, 58.0);
    const auto ext = make_d435i_default_extrinsics();
    std::array<double, 16> T_bc{};
    check(extrinsics_to_T_body_optical(ext, T_bc) == Status::kOk, "Stage4 T_bc ok");
    const std::array<double, 4> q_id = {1.0, 0.0, 0.0, 0.0};
    const double z_ground = -0.303;

    BridgeDetector det;
    BridgeDetectionResult res{};
    std::vector<float> depth;
    std::vector<uint8_t> mask;

    auto make_view = [&](double t) {
        DepthFrameView fv{};
        fv.sim_time_s = t;
        fv.step_index = static_cast<int64_t>(t * 25.0);
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        fv.intrinsics = intr;
        fv.T_body_optical = T_bc;
        return fv;
    };

    // 1. Positive case: 3.0m x 0.40m x 0.10m narrow bridge with entrance at x=1.50, y=0.08, yaw=+6 deg
    //    (exit is at x=4.50 > 3.50m, so length_known MUST be false!)
    const double yaw_rad = 6.0 * 3.14159265358979323846 / 180.0;
    const double ex_true = 1.50;
    const double ey_true = 0.08;
    const SynthBox bridge_long{
        ex_true + 1.50 * std::cos(yaw_rad),
        ey_true + 1.50 * std::sin(yaw_rad),
        z_ground + 0.10,
        1.50, 0.20, yaw_rad,
    };
    render_synthetic_scene(intr, T_bc, z_ground, {bridge_long}, false, false, depth, mask);
    check(det.detect(make_view(0.04), q_id, res) == Status::kOk, "Stage4 positive detect ok");
    if (res.verdict != EvidenceStatus::kPass) {
        std::cerr << "  [DIAG] reason=" << bridge_reject_reason_to_string(res.reject_reason)
                  << " has_gnd=" << res.has_ground_plane << " gnd_z=" << res.ground_z_bg
                  << " inliers=" << res.inlier_point_count << " area=" << res.visible_area_m2
                  << " rms=" << res.plane_rms_m << " ratio=" << res.plane_inlier_ratio
                  << " h=" << res.height_m << " w=" << res.width_m << " wfluct=" << res.width_fluctuation_m
                  << " cov=" << res.covisible_length_m << " par=" << res.edge_parallel_err_deg
                  << " app=" << res.approach_ground_ratio << " int=" << res.interior_continuity_ratio
                  << " ldrop=" << res.left_dropoff_ratio << " rdrop=" << res.right_dropoff_ratio
                  << " lhi=" << res.left_high_cont_ratio << " rhi=" << res.right_high_cont_ratio << "\n";
    }
    check(res.verdict == EvidenceStatus::kPass, "Stage4 positive verdict PASS");
    check(res.bridge_vs_platform_status == EvidenceStatus::kPass, "Stage4 bridge_vs_platform PASS");
    check(!res.length_known && std::isnan(res.length_m), "Stage4 truncated exit keeps length_known=false & NaN");
    check(std::abs(res.width_m - 0.40) < 0.025, "Stage4 width accuracy < 2.5cm");
    check(std::abs(res.height_m - 0.10) < 0.015, "Stage4 height accuracy < 1.5cm");
    const double err_x = std::abs(res.entrance_bg[0] - ex_true);
    const double err_y = std::abs(res.entrance_bg[1] - ey_true);
    const double err_yaw_deg = std::abs(std::atan2(std::sin(res.axis_yaw_bg - yaw_rad), std::cos(res.axis_yaw_bg - yaw_rad))) * 180.0 / 3.14159265358979323846;
    check(err_x < 0.025, "Stage4 synthetic entrance X err < 2.5cm");
    check(err_y < 0.015, "Stage4 synthetic entrance Y err < 1.5cm");
    check(err_yaw_deg < 1.5, "Stage4 synthetic axis yaw err < 1.5deg");

    // 2. Duplicate depth frame MUST return kDuplicateDepthTimestamp and is_duplicate_frame=true
    BridgeDetectionResult dup_res{};
    check(det.detect(make_view(0.04), q_id, dup_res) == Status::kDuplicateDepthTimestamp,
          "Stage4 duplicate timestamp detected");
    check(dup_res.is_duplicate_frame, "Stage4 duplicate flag set");

    // 3. Negative case A: 0.80m x 0.80m square platform (same 0.10m height!) MUST BE REJECTED
    const SynthBox sq_plat{1.80, 0.0, z_ground + 0.10, 0.40, 0.40, 0.0};
    render_synthetic_scene(intr, T_bc, z_ground, {sq_plat}, false, false, depth, mask);
    check(det.detect(make_view(0.08), q_id, res) == Status::kOk, "Stage4 sq platform runs");
    check(res.verdict != EvidenceStatus::kPass, "Stage4 0.80m square platform rejected");

    // 4. Negative case B: Half-NaN-clipped 0.80m platform (only 0.40m visible, NaN on right!)
    //    NaN MUST NEVER count as a drop-off!
    render_synthetic_scene(intr, T_bc, z_ground, {sq_plat}, false, true, depth, mask);
    check(det.detect(make_view(0.12), q_id, res) == Status::kOk, "Stage4 NaN-clipped platform runs");
    check(res.verdict != EvidenceStatus::kPass, "Stage4 NaN-clipped platform never falsely passes");

    // 5. Negative case C: Rough gravel/wood block surface (0.40m wide but rough top!) MUST BE REJECTED
    render_synthetic_scene(intr, T_bc, z_ground, {bridge_long}, true, false, depth, mask);
    check(det.detect(make_view(0.16), q_id, res) == Status::kOk, "Stage4 rough gravel runs");
    check(res.verdict != EvidenceStatus::kPass, "Stage4 rough surface rejected");

    // 6. Negative case D: Empty flat ground & all-NaN frame MUST BE REJECTED
    render_synthetic_scene(intr, T_bc, z_ground, {}, false, false, depth, mask);
    check(det.detect(make_view(0.20), q_id, res) == Status::kOk, "Stage4 flat ground runs");
    check(res.verdict != EvidenceStatus::kPass, "Stage4 flat ground rejected");

    std::fill(depth.begin(), depth.end(), std::numeric_limits<float>::quiet_NaN());
    std::fill(mask.begin(), mask.end(), 0U);
    check(det.detect(make_view(0.24), q_id, res) == Status::kOk, "Stage4 all-NaN runs");
    check(res.verdict != EvidenceStatus::kPass, "Stage4 all-NaN rejected");

    // 7. Short bridge with fully visible exit (L = 1.20m) -> length_known MUST be true!
    const SynthBox bridge_short{1.80, 0.0, z_ground + 0.10, 0.60, 0.20, 0.0};
    render_synthetic_scene(intr, T_bc, z_ground, {bridge_short}, false, false, depth, mask);
    check(det.detect(make_view(0.28), q_id, res) == Status::kOk, "Stage4 short bridge runs");
    check(res.verdict == EvidenceStatus::kPass && res.length_known && std::abs(res.length_m - 1.20) < 0.06,
          "Stage4 fully visible exit sets length_known=true accurately");

    // 8. Multi-frame ObstacleTrackBank: odom interpolation, duplicate non-voting, 4/6 lock, P1..P4 anchors
    ObstacleTrackBank bank;
    for (int k = 0; k < 20; ++k) {
        LegOdomState ost{};
        ost.sim_time_s = 1.0 + 0.02 * k;
        ost.initialized = true;
        ost.health = LegOdomHealth::kHealthy;
        ost.confidence = 0.95;
        ost.pos_odom = {0.01 * k, 0.0, 0.0};
        ost.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
        ost.pose_cov_6x6[0] = 1e-4;
        ost.pose_cov_6x6[7] = 1e-4;
        ost.pose_cov_6x6[14] = 1e-4;
        ost.pose_cov_6x6[35] = 1e-4;
        check(bank.push_odom(ost) == Status::kOk, "Stage4 push_odom ok");
    }
    LegOdomState interp{};
    check(bank.interpolate_odom(1.05, interp) == Status::kOk, "Stage4 interpolate_odom midpoint ok");
    check(std::abs(interp.pos_odom[0] - 0.025) < 1e-6, "Stage4 interpolate_odom exact linear pos");

    det.reset();
    BridgeTrackState tr_st{};
    for (int f = 0; f < 4; ++f) {
        const double tf = 1.04 + 0.04 * f;
        // Move bridge closer in B_g as robot moves forward +0.02 m per depth frame in odom
        const double robot_x = 0.02 + 0.02 * f;
        const SynthBox b_moving{1.50 - robot_x + 1.50, 0.0, z_ground + 0.10, 1.50, 0.20, 0.0};
        render_synthetic_scene(intr, T_bc, z_ground, {b_moving}, false, false, depth, mask);
        check(det.detect(make_view(tf), q_id, res) == Status::kOk && res.verdict == EvidenceStatus::kPass,
              "Stage4 approach frame PASS");
        check(bank.update_from_buffer(res, tr_st) == Status::kOk, "Stage4 track update_from_buffer ok");
        if (f < 3) {
            check(!tr_st.is_locked, "Stage4 not locked before 4 consistent frames");
        } else {
            check(tr_st.is_locked && tr_st.consistent_votes == 4, "Stage4 locked on 4th consistent frame");
            check(tr_st.anchors.p1_valid && tr_st.anchors.p2_valid && !tr_st.anchors.p3_valid && !tr_st.anchors.p4_valid,
                  "Stage4 P1/P2 valid, P3/P4 invalid when exit unseen");
            check(std::abs(tr_st.anchors.p2_odom[0] - 1.50) < 0.03, "Stage4 locked odom P2 X accurate");
            check(std::abs(tr_st.anchors.p1_odom[0] - (1.50 - 0.45)) < 0.03, "Stage4 locked odom P1 = (-a, 0)");
        }
        // Feed duplicate depth frame -> MUST NOT vote!
        const int32_t votes_before = tr_st.consistent_votes;
        BridgeTrackState dup_tr{};
        check(bank.update_from_buffer(res, dup_tr) == Status::kDuplicateDepthTimestamp,
              "Stage4 bank rejects duplicate timestamp vote");
        check(dup_tr.is_duplicate_frame && dup_tr.consistent_votes == votes_before,
              "Stage4 duplicate frame does not increment votes");
    }

#ifdef QUAD_NAV_CORE_HAS_C_API
    check(quad_nav_abi_version() >= 5U, "C ABI version >= 5");
    check(quad_nav_bridge_detector_config_size() == sizeof(qnc_bridge_detector_config_t), "C ABI bridge cfg size");
    check(quad_nav_bridge_detection_size() == sizeof(qnc_bridge_detection_t), "C ABI bridge det size");
    check(quad_nav_obstacle_track_config_size() == sizeof(qnc_obstacle_track_config_t), "C ABI track cfg size");
    check(quad_nav_bridge_track_state_size() == sizeof(qnc_bridge_track_state_t), "C ABI track state size");

    qnc_bridge_detector_config_t c_bcfg{};
    qnc_default_bridge_detector_config(&c_bcfg);
    qnc_bridge_detector_t* c_det = qnc_bridge_detector_create(&c_bcfg);
    check(c_det != nullptr, "C API bridge detector create ok");
    c_bcfg.struct_size = 16;
    check(qnc_bridge_detector_create(&c_bcfg) == nullptr, "C API bridge detector rejects bad struct_size");

    qnc_obstacle_track_config_t c_tkcfg{};
    qnc_default_obstacle_track_config(&c_tkcfg);
    qnc_obstacle_track_bank_t* c_bank = qnc_obstacle_track_bank_create(&c_tkcfg);
    check(c_bank != nullptr, "C API track bank create ok");
    c_tkcfg.struct_size = 16;
    check(qnc_obstacle_track_bank_create(&c_tkcfg) == nullptr, "C API track bank rejects bad struct_size");

    qnc_bridge_detector_destroy(c_det);
    qnc_obstacle_track_bank_destroy(c_bank);
#endif
}

void test_stage5_bridge_fsm_and_c_abi_v6() {
    using namespace quad_nav_core;

    // Helper: standing canonical XZ2 joint angles
    const std::array<double, 12> q_stand = {
        0.0, 0.72, -1.44,
        0.0, 0.72, -1.44,
        0.0, 0.72, -1.44,
        0.0, 0.72, -1.44,
    };

    auto make_odom = [](double t, double x, double y, double yaw, double conf = 0.92,
                        double var_xy = 1e-4, double var_yaw = 1e-4) {
        LegOdomState st{};
        st.sim_time_s = t;
        st.initialized = true;
        st.health = LegOdomHealth::kHealthy;
        st.confidence = conf;
        st.active_stance_legs = 4;
        st.pos_odom = {x, y, 0.0};
        st.quat_odom_body_wxyz = {std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw)};
        st.pose_cov_6x6[0] = var_xy;
        st.pose_cov_6x6[7] = var_xy;
        st.pose_cov_6x6[14] = 1e-4;
        st.pose_cov_6x6[35] = var_yaw;
        return st;
    };

    auto make_locked_track = [](double t, double ex, double ey, double yaw, double w, bool len_known, double L) {
        BridgeTrackState tr{};
        tr.track_id = 1;
        tr.state = TrackState::kLocked;
        tr.is_locked = true;
        tr.last_update_time_s = t;
        tr.entrance_odom = {ex, ey, -0.20};
        tr.axis_yaw_odom = yaw;
        tr.width_m = w;
        tr.height_m = 0.10;
        tr.length_known = len_known;
        tr.length_m = len_known ? L : std::numeric_limits<double>::quiet_NaN();
        tr.consistent_votes = 4;
        tr.window_count = 6;
        tr.confidence = 0.90;
        return tr;
    };

    // 1. Full SEARCH -> LOCK -> ALIGN -> CROSS -> VERIFY -> NEXT kinematic closed-loop with FK(q) clearance
    BridgeSkillFSM fsm;
    BridgeFsmOutput out{};
    double t = 1.0;
    double rx = 0.0, ry = 0.06, ryaw = 0.05;
    bool saw_search = false, saw_lock = false, saw_align = false, saw_cross = false, saw_verify = false, saw_next = false;

    for (int k = 0; k < 600; ++k) {
        t += 0.02;
        auto odom = make_odom(t, rx, ry, ryaw);
        BridgeTrackState tr = make_locked_track(t, 1.30, 0.0, 0.0, 0.40, true, 1.50);
        const BridgeTrackState* tr_ptr = (k >= 5 && rx < 2.00) ? &tr : nullptr;
        const bool new_vis = (k % 2 == 0);
        // Simulate forced blind zone past x = 2.0 m (0.8 m before exit at 2.80 m, ~1.12 m total blind run)
        const bool vis_valid = (rx < 2.00);
        check(fsm.step(t, odom, 0.0, q_stand, tr_ptr, new_vis, vis_valid, nullptr, out) == Status::kOk,
              "Stage5 FSM step ok");

        if (out.state == BridgeFsmState::kSearch) saw_search = true;
        if (out.state == BridgeFsmState::kLock) saw_lock = true;
        if (out.state == BridgeFsmState::kAlign) saw_align = true;
        if (out.state == BridgeFsmState::kCross) saw_cross = true;
        if (out.state == BridgeFsmState::kVerify) saw_verify = true;
        if (out.state == BridgeFsmState::kNext) {
            saw_next = true;
            // Verify FK(q) rear feet truly cleared P4 = 1.30 + 1.50 = 2.80 m
            check(out.all_feet_cleared_exit && out.rear_foot_min_s_past_exit_m >= 0.039,
                  "Stage5 NEXT triggered strictly after FK(q) rear-foot clearance");
            check(out.blind_mode_active && out.exit_frozen && out.entrance_frozen,
                  "Stage5 blind handover froze entrance/exit boundaries properly");
            break;
        }
        // Simple kinematic plant integration
        const double cy = std::cos(ryaw), sy = std::sin(ryaw);
        rx += (cy * out.vx_cmd - sy * out.vy_cmd) * 0.02;
        ry += (sy * out.vx_cmd + cy * out.vy_cmd) * 0.02;
        ryaw = wrap_angle_rad(ryaw + out.wz_cmd * 0.02);
    }
    check(saw_search && saw_lock && saw_align && saw_cross && saw_verify && saw_next,
          "Stage5 full SEARCH->LOCK->ALIGN->CROSS->VERIFY->NEXT sequence");

    // 1b. Blind distance limit protection: walking blind beyond max_blind_dist_m -> HOLD
    {
        BridgeFsmConfig lim_cfg{};
        lim_cfg.max_blind_dist_m = 0.60;
        BridgeSkillFSM fsm_lim(lim_cfg);
        double tl = 1.0, lx = 0.88;
        auto tr_l = make_locked_track(tl, 1.30, 0.0, 0.0, 0.40, true, 2.50);
        check(fsm_lim.step(tl, make_odom(tl, lx, 0.0, 0.0), 0.0, q_stand, &tr_l, true, true, nullptr, out) == Status::kOk,
              "Stage5 blind limit lock");
        tl += 0.02;
        check(fsm_lim.step(tl, make_odom(tl, lx, 0.0, 0.0), 0.0, q_stand, &tr_l, true, true, nullptr, out) == Status::kOk,
              "Stage5 blind limit enter CROSS");
        check(out.state == BridgeFsmState::kCross, "Stage5 blind limit in CROSS");
        bool hit_blind_hold = false;
        for (int k = 0; k < 200; ++k) {
            tl += 0.02;
            lx += 0.01;
            check(fsm_lim.step(tl, make_odom(tl, lx, 0.0, 0.0), 0.0, q_stand, nullptr, (k % 2 == 0), false, nullptr, out) == Status::kOk,
                  "Stage5 blind limit step");
            if (out.state == BridgeFsmState::kHold && out.hold_reason == BridgeHoldReason::kBlindDistLimitExceeded) {
                hit_blind_hold = true;
                break;
            }
        }
        check(hit_blind_hold, "Stage5 blind distance limit triggers HOLD");
    }

    // 2. Unexpected early vision loss (before blind_window_start_m) -> immediate HOLD!
    fsm.reset();
    t = 10.0;
    auto odom_far = make_odom(t, 0.0, 0.0, 0.0);
    auto tr_far = make_locked_track(t, 1.50, 0.0, 0.0, 0.40, false, 3.0);
    check(fsm.step(t, odom_far, 0.0, q_stand, &tr_far, true, true, nullptr, out) == Status::kOk, "Stage5 lock far");
    check(out.state == BridgeFsmState::kLock, "Stage5 entered LOCK");
    t += 0.02;
    check(fsm.step(t, make_odom(t, 0.0, 0.0, 0.0), 0.0, q_stand, &tr_far, false, true, nullptr, out) == Status::kOk, "Stage5 align tick");
    check(out.state == BridgeFsmState::kAlign, "Stage5 entered ALIGN");
    for (int miss = 0; miss < 3; ++miss) {
        t += 0.04;
        check(fsm.step(t, make_odom(t, 0.05 * (miss + 1), 0.0, 0.0), 0.0, q_stand, nullptr, true, false, nullptr, out) == Status::kOk,
              "Stage5 early vision drop tick");
    }
    check(out.state == BridgeFsmState::kHold && out.hold_reason == BridgeHoldReason::kUnexpectedEarlyVisionLoss,
          "Stage5 early vision loss triggers HOLD");
    check(out.vx_cmd == 0.0 && out.vy_cmd == 0.0 && out.wz_cmd == 0.0, "Stage5 HOLD outputs exact zero velocity");

    // 3. Narrow bridge / insufficient clearance gate blocks entry into CROSS -> HOLD!
    fsm.reset();
    t = 20.0;
    auto tr_narrow = make_locked_track(t, 0.42, 0.0, 0.0, 0.30, true, 2.0);  // W=0.30m < 2*b_foot_sweep!
    check(fsm.step(t, make_odom(t, 0.0, 0.0, 0.0), 0.0, q_stand, &tr_narrow, true, true, nullptr, out) == Status::kOk, "Stage5 narrow lock");
    t += 0.02;
    check(fsm.step(t, make_odom(t, 0.02, 0.0, 0.0), 0.0, q_stand, &tr_narrow, true, true, nullptr, out) == Status::kOk, "Stage5 narrow gate");
    check(out.state == BridgeFsmState::kHold && out.hold_reason == BridgeHoldReason::kClearanceMarginInsufficient,
          "Stage5 clearance gate blocks too-narrow bridge into HOLD");

    // 4. NaN / non-monotonic timestamp / bad joint safety rejection
    fsm.reset();
    auto bad_q = q_stand;
    bad_q[3] = std::numeric_limits<double>::quiet_NaN();
    check(fsm.step(1.0, make_odom(1.0, 0.0, 0.0, 0.0), 0.0, bad_q, nullptr, false, false, nullptr, out) == Status::kInvalidJointData,
          "Stage5 rejects NaN joint");
    check(out.vx_cmd == 0.0 && out.vy_cmd == 0.0 && out.wz_cmd == 0.0, "Stage5 NaN joint outputs zero vel");
    check(fsm.step(0.5, make_odom(0.5, 0.0, 0.0, 0.0), 0.0, q_stand, nullptr, false, false, nullptr, out) == Status::kNonMonotonicTimestamp,
          "Stage5 rejects regressed timestamp");

    // 5. Synthetic on-deck observer (observe_bridge_deck_ahead) accurately detects deck centerline & exit edge
    {
        CameraIntrinsics intr{};
        intr.width = 424;
        intr.height = 240;
        const double fovy = 58.0 * 3.14159265358979323846 / 180.0;
        intr.fy = (intr.height * 0.5) / std::tan(fovy * 0.5);
        intr.fx = intr.fy;
        intr.cx = (intr.width - 1) * 0.5;
        intr.cy = (intr.height - 1) * 0.5;
        std::array<double, 16> T_bc{};
        check(extrinsics_to_T_body_optical(make_d435i_default_extrinsics(), T_bc) == Status::kOk, "Stage5 extrinsics");
        const std::array<double, 4> q_id = {1.0, 0.0, 0.0, 0.0};

        // Robot standing on bridge deck at z_deck = -0.303, ground below at z_ground = -0.403, exit at x = 1.40 m
        std::vector<float> depth;
        std::vector<uint8_t> mask;
        const SynthBox deck_ahead{0.70, 0.02, -0.303, 0.70, 0.20, 0.0};  // x in [0.0, 1.40], y in [-0.18, 0.22]
        render_synthetic_scene(intr, T_bc, -0.403, {deck_ahead}, false, false, depth, mask);
        DepthFrameView dv{};
        dv.sim_time_s = 2.0;
        dv.step_index = 10;
        dv.depth_m = depth.data();
        dv.valid_mask = mask.data();
        dv.intrinsics = intr;
        dv.T_body_optical = T_bc;

        BridgeDeckAheadObs obs{};
        check(observe_bridge_deck_ahead(dv, q_id, 0.40, 0.10, 0.0, 0.0, obs) == Status::kOk, "Stage5 deck obs ok");
        check(obs.valid_frame && obs.deck_visible && obs.exit_edge_visible, "Stage5 deck & exit detected");
        check(std::abs(obs.lateral_center_bg_m - 0.02) < 0.02, "Stage5 deck lateral center accurate");
        check(std::abs(obs.exit_pos_bg[0] - 1.40) < 0.04, "Stage5 deck exit X accurate");
    }

#ifdef QUAD_NAV_CORE_HAS_C_API
    check(quad_nav_abi_version() >= 7U, "C ABI version >= 7");
    check(quad_nav_projection_stats_size() == sizeof(qnc_projection_stats_t), "C ABI projection stats size");
    check(quad_nav_bridge_fsm_config_size() == sizeof(qnc_bridge_fsm_config_t), "C ABI fsm cfg size");
    check(quad_nav_bridge_deck_obs_size() == sizeof(qnc_bridge_deck_obs_t), "C ABI deck obs size");
    check(quad_nav_bridge_fsm_output_size() == sizeof(qnc_bridge_fsm_output_t), "C ABI fsm out size");

    qnc_bridge_fsm_config_t c_fcfg{};
    qnc_default_bridge_fsm_config(&c_fcfg);
    qnc_bridge_fsm_t* c_fsm = qnc_bridge_fsm_create(&c_fcfg);
    check(c_fsm != nullptr, "C API bridge fsm create ok");
    c_fcfg.struct_size = 16;
    check(qnc_bridge_fsm_create(&c_fcfg) == nullptr, "C API bridge fsm rejects bad struct_size");
    qnc_bridge_fsm_destroy(c_fsm);
#endif
}

void test_codex_hardening_regressions() {
    using namespace quad_nav_core;

    // 1. Stage 2 LegOdom masked gain / Joseph covariance consistency:
    //    Constant wz = 0.4 rad/s for 10 s (500 steps @ 50Hz), no ZUPT -> masked bg_x variance MUST NOT shrink!
    {
        LegOdomEstimator est;
        const std::array<double, 12> q_stand = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        const std::array<double, 12> dq_zero = {};
        LegOdomState st{};
        ProprioPacket pkt{};
        pkt.sim_time_s = 0.02;
        pkt.gyro_body = {0.0, 0.0, 0.4};
        pkt.acc_body = {0.0, 0.0, 9.81};
        pkt.q = q_stand;
        pkt.dq = dq_zero;
        check(est.update(pkt, st) == Status::kOk, "Codex LegOdom init ok");
        const double bg_x_var_init = est.state_variance_diag()[9];
        const double bg_y_var_init = est.state_variance_diag()[10];
        const double bg_z_var_init = est.state_variance_diag()[11];

        for (int k = 1; k <= 500; ++k) {
            pkt.sim_time_s = 0.02 * (k + 1);
            pkt.gyro_body = {0.0, 0.0, 0.4};
            pkt.acc_body = {0.0, 0.0, 9.81};
            check(est.update(pkt, st) == Status::kOk, "Codex LegOdom constant wz step ok");
            check(!st.zupt_active, "Codex LegOdom no ZUPT while spinning at 0.4 rad/s");
        }
        const auto diag_end = est.state_variance_diag();
        check(diag_end[9] >= bg_x_var_init - 1e-12, "Codex LegOdom masked bg_x variance never shrinks without ZUPT");
        check(diag_end[10] >= bg_y_var_init - 1e-12, "Codex LegOdom masked bg_y variance never shrinks without ZUPT");
        check(diag_end[11] >= bg_z_var_init - 1e-12, "Codex LegOdom masked bg_z variance never shrinks without ZUPT");
        check(std::abs(st.gyro_bias[0]) < 1e-12 && std::abs(st.gyro_bias[1]) < 1e-12 && std::abs(st.gyro_bias[2]) < 1e-12,
              "Codex LegOdom masked gyro bias stays unmodified without ZUPT");
    }

    // 2. Stage 4 Geometry Counterexample A: 1.40 m bridge with pixel rows 75 & 76 masked to NaN
    //    MUST NOT report length_known=true or fabricate P3/P4!
    {
        const auto intr = make_d435i_default_intrinsics(424, 240, 58.0);
        std::array<double, 16> T_bc{};
        check(extrinsics_to_T_body_optical(make_d435i_default_extrinsics(), T_bc) == Status::kOk, "Codex T_bc");
        const std::array<double, 4> q_id = {1.0, 0.0, 0.0, 0.0};
        const double z_ground = -0.303;

        // 1.40 m bridge starting at x = 1.00 m -> far end at x = 2.40 m (rows 75..76 cut near 2.25..2.40 m!)
        const SynthBox bridge_140{1.70, 0.0, z_ground + 0.10, 0.70, 0.20, 0.0};
        std::vector<float> depth;
        std::vector<uint8_t> mask;
        render_synthetic_scene(intr, T_bc, z_ground, {bridge_140}, false, false, depth, mask);

        BridgeDetector det;
        DepthFrameView fv{};
        fv.sim_time_s = 1.00;
        fv.step_index = 1;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        fv.intrinsics = intr;
        fv.T_body_optical = T_bc;

        BridgeDetectionResult res_full{};
        check(det.detect(fv, q_id, res_full) == Status::kOk, "Codex 1.40m unmasked detect ok");
        check(res_full.verdict == EvidenceStatus::kPass && res_full.length_known &&
              std::abs(res_full.length_m - 1.40) < 0.06,
              "Codex 1.40m unmasked bridge detects full length accurately");

        // Now mask pixel rows 75 and 76 (0-indexed) to NaN across image width
        for (int row : {75, 76}) {
            for (int u = 0; u < intr.width; ++u) {
                const std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(intr.width) + static_cast<std::size_t>(u);
                depth[idx] = std::numeric_limits<float>::quiet_NaN();
                mask[idx] = 0U;
            }
        }
        fv.sim_time_s = 1.04;
        fv.step_index = 2;
        BridgeDetectionResult res_cut{};
        check(det.detect(fv, q_id, res_cut) == Status::kOk, "Codex 1.40m rows 75-76 NaN detect ok");
        check(!res_cut.length_known && std::isnan(res_cut.length_m),
              "Codex 1.40m bridge with rows 75-76 NaN MUST NOT fabricate length_known/P3/P4");

        // Also verify same behavior if bridge starts at x = 1.20 m (far end at 2.60 m, rows 75-76 cut mid/far deck)
        const SynthBox bridge_140_b{1.90, 0.0, z_ground + 0.10, 0.70, 0.20, 0.0};
        render_synthetic_scene(intr, T_bc, z_ground, {bridge_140_b}, false, false, depth, mask);
        for (int row : {75, 76}) {
            for (int u = 0; u < intr.width; ++u) {
                const std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(intr.width) + static_cast<std::size_t>(u);
                depth[idx] = std::numeric_limits<float>::quiet_NaN();
                mask[idx] = 0U;
            }
        }
        fv.sim_time_s = 1.08;
        fv.step_index = 3;
        BridgeDetectionResult res_cut_b{};
        check(det.detect(fv, q_id, res_cut_b) == Status::kOk, "Codex 1.40m_b rows 75-76 NaN detect ok");
        check(!res_cut_b.length_known && std::isnan(res_cut_b.length_m),
              "Codex 1.40m_b bridge with rows 75-76 NaN MUST NOT fabricate length_known");
    }

    // 3. Stage 4 Geometry Counterexample B: 0.80 m square platform with |y| in (0.20, 0.41) set to NaN
    //    MUST NOT skip the NaN curtain to treat distant ground as drop-off!
    {
        const auto intr = make_d435i_default_intrinsics(424, 240, 58.0);
        std::array<double, 16> T_bc{};
        check(extrinsics_to_T_body_optical(make_d435i_default_extrinsics(), T_bc) == Status::kOk, "Codex T_bc 2");
        const std::array<double, 4> q_id = {1.0, 0.0, 0.0, 0.0};
        const double z_ground = -0.303;

        const SynthBox sq_plat{1.80, 0.0, z_ground + 0.10, 0.40, 0.40, 0.0};
        std::vector<float> depth;
        std::vector<uint8_t> mask;
        render_synthetic_scene(intr, T_bc, z_ground, {sq_plat}, false, false, depth, mask);

        // Mask all pixels whose 3D point in B_g has |y| in (0.20, 0.41) to NaN
        for (int v = 0; v < intr.height; ++v) {
            const double yn = (static_cast<double>(v) - intr.cy) / intr.fy;
            for (int u = 0; u < intr.width; ++u) {
                const std::size_t idx = static_cast<std::size_t>(v) * static_cast<std::size_t>(intr.width) + static_cast<std::size_t>(u);
                if (mask[idx] == 0U || !std::isfinite(depth[idx])) {
                    continue;
                }
                const double z = static_cast<double>(depth[idx]);
                const double xn = (static_cast<double>(u) - intr.cx) / intr.fx;
                const double y_bg = T_bc[4] * (xn * z) + T_bc[5] * (yn * z) + T_bc[6] * z + T_bc[7];
                if (std::abs(y_bg) > 0.20 && std::abs(y_bg) < 0.41) {
                    depth[idx] = std::numeric_limits<float>::quiet_NaN();
                    mask[idx] = 0U;
                }
            }
        }

        BridgeDetector det;
        DepthFrameView fv{};
        fv.sim_time_s = 2.00;
        fv.step_index = 10;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        fv.intrinsics = intr;
        fv.T_body_optical = T_bc;

        BridgeDetectionResult res_plat{};
        check(det.detect(fv, q_id, res_plat) == Status::kOk, "Codex NaN-curtain platform runs");
        check(res_plat.verdict != EvidenceStatus::kPass,
              "Codex 0.80m platform with |y| in (0.20, 0.41) NaN MUST NOT pass as narrow bridge");
    }

    // 4. ObstacleTrackBank::update timestamp mismatch & NaN/out-of-range confidence rejection + K 3x3 check
    {
        ObstacleTrackBank bank;
        LegOdomState ost{};
        ost.sim_time_s = 1.00;
        ost.initialized = true;
        ost.health = LegOdomHealth::kHealthy;
        ost.confidence = 0.95;
        ost.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
        ost.pose_cov_6x6[0] = 1e-4;
        ost.pose_cov_6x6[7] = 1e-4;
        ost.pose_cov_6x6[14] = 1e-4;
        ost.pose_cov_6x6[35] = 1e-4;

        BridgeDetectionResult det_res{};
        det_res.sim_time_s = 2.50;  // 1.50 s mismatch > 0.10 s max_odom_age_s!
        det_res.verdict = EvidenceStatus::kPass;
        det_res.bridge_vs_platform_status = EvidenceStatus::kPass;
        det_res.entrance_bg = {1.5, 0.0, -0.2};
        det_res.width_m = 0.40;
        det_res.height_m = 0.10;
        det_res.confidence = 0.90;

        BridgeTrackState tr_out{};
        check(bank.update(det_res, ost, tr_out) == Status::kTimestampMismatch,
              "Codex ObstacleTrackBank::update rejects stale odom timestamp mismatch");

        det_res.sim_time_s = 1.02;
        det_res.confidence = std::numeric_limits<double>::quiet_NaN();
        check(bank.update(det_res, ost, tr_out) == Status::kInvalidArgument,
              "Codex ObstacleTrackBank::update rejects NaN confidence");
        det_res.confidence = -0.1;
        check(bank.update(det_res, ost, tr_out) == Status::kInvalidArgument,
              "Codex ObstacleTrackBank::update rejects negative confidence");
        det_res.confidence = 1.5;
        check(bank.update(det_res, ost, tr_out) == Status::kInvalidArgument,
              "Codex ObstacleTrackBank::update rejects confidence > 1");
        det_res.confidence = 0.90;

        LegOdomState bad_ost = ost;
        bad_ost.confidence = 1.01;
        check(bank.push_odom(bad_ost) == Status::kInvalidArgument,
              "Codex ObstacleTrackBank::push_odom rejects odom.confidence > 1.0");
        check(bank.update(det_res, bad_ost, tr_out) == Status::kInvalidArgument,
              "Codex ObstacleTrackBank::update rejects odom.confidence > 1.0");
        bad_ost.confidence = -0.01;
        check(bank.push_odom(bad_ost) == Status::kInvalidArgument,
              "Codex ObstacleTrackBank::push_odom rejects odom.confidence < 0.0");
        check(bank.update(det_res, bad_ost, tr_out) == Status::kInvalidArgument,
              "Codex ObstacleTrackBank::update rejects odom.confidence < 0.0");

        // Full 3x3 K matrix validation (K[0,1]=NaN, K[2,2]=0, skew!=0)
        CameraIntrinsics intr_out{};
        double K_nan[9] = {300.0, std::numeric_limits<double>::quiet_NaN(), 212.0,
                           0.0, 300.0, 120.0,
                           0.0, 0.0, 1.0};
        check(validate_intrinsics_matrix_3x3(K_nan, 424, 240, intr_out) == Status::kNonFiniteValue,
              "Codex K[0,1]=NaN rejected");
        double K_zero22[9] = {300.0, 0.0, 212.0, 0.0, 300.0, 120.0, 0.0, 0.0, 0.0};
        check(validate_intrinsics_matrix_3x3(K_zero22, 424, 240, intr_out) == Status::kInvalidIntrinsics,
              "Codex K[2,2]=0 rejected");
        double K_skew[9] = {300.0, 0.01, 212.0, 0.0, 300.0, 120.0, 0.0, 0.0, 1.0};
        check(validate_intrinsics_matrix_3x3(K_skew, 424, 240, intr_out) == Status::kInvalidIntrinsics,
              "Codex non-zero skew K[0,1] rejected");
    }

#ifdef QUAD_NAV_CORE_HAS_C_API
    // 5. Exhaustive C ABI v7 output struct_size strictness (0, 1, wrong size MUST fail with kInvalidArgument!)
    {
        const double K_ok[9] = {300.0, 0.0, 1.5, 0.0, 300.0, 1.5, 0.0, 0.0, 1.0};
        const double K_bad_nan[9] = {300.0, std::numeric_limits<double>::quiet_NaN(), 1.5,
                                     0.0, 300.0, 1.5, 0.0, 0.0, 1.0};
        const double K_bad_k22[9] = {300.0, 0.0, 1.5, 0.0, 300.0, 1.5, 0.0, 0.0, 0.0};
        const double T_id[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        const double q_id[4] = {1.0, 0.0, 0.0, 0.0};
        float depth_buf[16];
        uint8_t mask_buf[16];
        for (int i = 0; i < 16; ++i) { depth_buf[i] = 1.0f; mask_buf[i] = 1U; }

        qnc_pointcloud_config_t pc_cfg{};
        qnc_default_pointcloud_config(&pc_cfg);
        for (uint32_t bad_sz : {0U, 1U, static_cast<uint32_t>(sizeof(qnc_projection_stats_t) + 4)}) {
            qnc_projection_stats_t stats{};
            stats.struct_size = bad_sz;
            check(qnc_project_depth_to_pointclouds(
                      depth_buf, mask_buf, 4, 4, K_ok, T_id, q_id, &pc_cfg,
                      nullptr, 0, nullptr, 0, &stats) == static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI project_depth rejects bad out_stats.struct_size");
        }
        qnc_projection_stats_t good_stats{};
        good_stats.struct_size = static_cast<uint32_t>(sizeof(qnc_projection_stats_t));
        check(qnc_project_depth_to_pointclouds(
                  depth_buf, mask_buf, 4, 4, K_bad_nan, T_id, q_id, &pc_cfg,
                  nullptr, 0, nullptr, 0, &good_stats) != static_cast<int32_t>(Status::kOk),
              "C ABI project_depth rejects K[0,1]=NaN");
        check(qnc_project_depth_to_pointclouds(
                  depth_buf, mask_buf, 4, 4, K_bad_k22, T_id, q_id, &pc_cfg,
                  nullptr, 0, nullptr, 0, &good_stats) != static_cast<int32_t>(Status::kOk),
              "C ABI project_depth rejects K[2,2]=0");

        qnc_leg_odom_t* odom = qnc_leg_odom_create(nullptr);
        qnc_proprio_packet_t pkt{};
        pkt.struct_size = static_cast<uint32_t>(sizeof(qnc_proprio_packet_t));
        pkt.sim_time_s = 0.02;
        pkt.acc_body[2] = 9.81;
        for (uint32_t bad_sz : {0U, 1U}) {
            qnc_leg_odom_state_t ost{};
            ost.struct_size = bad_sz;
            check(qnc_leg_odom_update(odom, &pkt, &ost) == static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI leg_odom_update rejects bad out_state.struct_size");
            check(qnc_leg_odom_get_state(odom, &ost) == static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI leg_odom_get_state rejects bad out_state.struct_size");
        }
        qnc_leg_odom_state_t valid_ost{};
        valid_ost.struct_size = static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t));
        check(qnc_leg_odom_update(odom, &pkt, &valid_ost) == static_cast<int32_t>(Status::kOk),
              "C ABI leg_odom_update succeeds with exact struct_size");

        qnc_path_tracker_t* trk = qnc_path_tracker_create(nullptr);
        for (uint32_t bad_sz : {0U, 1U}) {
            qnc_tracker_output_t tout{};
            tout.struct_size = bad_sz;
            check(qnc_path_tracker_track(trk, &valid_ost, 0.02, 0.0, &tout) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI path_tracker_track rejects bad out_cmd.struct_size");
        }

        qnc_bridge_detector_t* bdet = qnc_bridge_detector_create(nullptr);
        for (uint32_t bad_sz : {0U, 1U}) {
            qnc_bridge_detection_t bout{};
            bout.struct_size = bad_sz;
            check(qnc_bridge_detector_detect(
                      bdet, 0.04, 1, depth_buf, mask_buf, 4, 4, K_ok, T_id, q_id,
                      std::numeric_limits<double>::quiet_NaN(), &bout) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI bridge_detector_detect rejects bad out_det.struct_size");
        }
        qnc_bridge_detection_t good_bdet{};
        good_bdet.struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_detection_t));
        check(qnc_bridge_detector_detect(
                  bdet, 0.04, 1, depth_buf, mask_buf, 4, 4, K_bad_k22, T_id, q_id,
                  std::numeric_limits<double>::quiet_NaN(), &good_bdet) != static_cast<int32_t>(Status::kOk),
              "C ABI bridge_detector_detect rejects K[2,2]=0");

        qnc_obstacle_track_bank_t* bank = qnc_obstacle_track_bank_create(nullptr);
        for (uint32_t bad_sz : {0U, 1U}) {
            qnc_leg_odom_state_t ist{};
            ist.struct_size = bad_sz;
            check(qnc_obstacle_track_bank_interpolate_odom(bank, 0.02, &ist) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI bank_interpolate_odom rejects bad out_state.struct_size");
            qnc_bridge_track_state_t btr{};
            btr.struct_size = bad_sz;
            check(qnc_obstacle_track_bank_update(bank, &good_bdet, &valid_ost, &btr) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI bank_update rejects bad out_track.struct_size");
            check(qnc_obstacle_track_bank_update_from_buffer(bank, &good_bdet, &btr) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI bank_update_from_buffer rejects bad out_track.struct_size");
            check(qnc_obstacle_track_bank_predict_for_odom(bank, &valid_ost, nullptr, &btr) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI bank_predict_for_odom rejects bad out_track.struct_size");
        }

        qnc_bridge_fsm_t* fsm = qnc_bridge_fsm_create(nullptr);
        const double q12[12] = {0,0.72,-1.44, 0,0.72,-1.44, 0,0.72,-1.44, 0,0.72,-1.44};
        for (uint32_t bad_sz : {0U, 1U}) {
            qnc_bridge_deck_obs_t dobs{};
            dobs.struct_size = bad_sz;
            check(qnc_observe_bridge_deck_ahead(
                      0.04, 1, depth_buf, mask_buf, 4, 4, K_ok, T_id, q_id,
                      0.40, 0.10, 0.0, 0.0, &dobs) == static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI observe_bridge_deck_ahead rejects bad out_obs.struct_size");
            qnc_bridge_fsm_output_t fout{};
            fout.struct_size = bad_sz;
            check(qnc_bridge_fsm_step(
                      fsm, 0.04, &valid_ost, 0.0, q12, nullptr, 0, 0, nullptr, &fout) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI bridge_fsm_step rejects bad out_fsm.struct_size");
        }
        qnc_bridge_deck_obs_t good_dobs{};
        good_dobs.struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_deck_obs_t));
        check(qnc_observe_bridge_deck_ahead(
                  0.04, 1, depth_buf, mask_buf, 4, 4, K_bad_nan, T_id, q_id,
                  0.40, 0.10, 0.0, 0.0, &good_dobs) != static_cast<int32_t>(Status::kOk),
              "C ABI observe_bridge_deck_ahead rejects K[0,1]=NaN");

        // All Path2D C ABI outputs must validate out_pts[i].struct_size == sizeof(qnc_path_point_2d_t)
        qnc_bridge_fsm_output_t good_fout{};
        good_fout.struct_size = static_cast<uint32_t>(sizeof(qnc_bridge_fsm_output_t));
        check(qnc_bridge_fsm_step(fsm, 0.04, &valid_ost, 0.0, q12, nullptr, 0, 0, nullptr, &good_fout) ==
                  static_cast<int32_t>(Status::kOk),
              "C ABI bridge_fsm_step ok before get_active_path");
        const double cr_wps[6] = {0.0, 0.0, 0.5, 0.1, 1.0, 0.0};
        for (uint32_t bad_sz : {0U, 1U}) {
            std::vector<qnc_path_point_2d_t> bad_pts(256);
            for (auto& pt : bad_pts) {
                pt.struct_size = static_cast<uint32_t>(sizeof(qnc_path_point_2d_t));
            }
            bad_pts[0].struct_size = bad_sz;
            uint64_t p_cnt = 0;
            double p_len = 0.0;
            check(qnc_generate_straight_path(0.0, 0.0, 1.0, 0.0, 0.05, 0, 0.0, 0.0,
                                             bad_pts.data(), bad_pts.size(), &p_cnt, &p_len) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI generate_straight_path rejects bad out_pts[0].struct_size");
            check(qnc_generate_catmull_rom_path(cr_wps, 3, 0.05, 1, 0.0, 0.5,
                                                bad_pts.data(), bad_pts.size(), &p_cnt, &p_len) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI generate_catmull_rom_path rejects bad out_pts[0].struct_size");
            check(qnc_bridge_fsm_get_active_path(fsm, bad_pts.data(), bad_pts.size(), &p_cnt, &p_len) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "C ABI bridge_fsm_get_active_path rejects bad out_pts[0].struct_size");
        }

        qnc_bridge_fsm_destroy(fsm);
        qnc_obstacle_track_bank_destroy(bank);
        qnc_bridge_detector_destroy(bdet);
        qnc_path_tracker_destroy(trk);
        qnc_leg_odom_destroy(odom);
    }
#endif
}

void test_stage6_detectors_skills_mission_and_abi_v8() {
    using namespace quad_nav_core;

    // 1. Validate all Stage 6 string helpers and configs
    check(std::string(obstacle_type_to_string(ObstacleType::kPoleSlalom)) == "l_piles_slalom",
          "Stage6 obstacle type string");
    check(std::string(action_gate_label_to_string(ActionGateLabel::kActionCrouch)) == "ACTION_CROUCH",
          "Stage6 action gate string");
    check(std::string(mission_failure_attribution_to_string(MissionFailureAttribution::kCapabilityGate)) ==
              "gait_capability_gap",
          "Stage6 attribution string");

    // On an incline the odometry can pass the predicted exit before the body does.
    // On a short landing, start braking as the body reaches the last stair.
    for (auto type : {ObstacleType::kRamp, ObstacleType::kStairs}) {
        RampStairsFsmConfig cfg{};
        cfg.target_type = type;
        cfg.nominal_length_m = type == ObstacleType::kRamp ? 1.0 : 0.8;
        RampStairsSkillFSM skill(cfg);
        RampStairsDetectionResult det{};
        det.verdict = EvidenceStatus::kPass;
        det.detected_type = type;
        det.entrance_bg = {cfg.approach_offset_m, 0., 0.};
        det.slope_deg = 20.0;
        LegOdomState odom{};
        odom.initialized = true;
        odom.health = LegOdomHealth::kHealthy;
        odom.active_stance_legs = 4;
        odom.confidence = 0.9;
        const std::array<double, 12> stand = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        RampStairsFsmOutput out{};
        auto tick = [&](double x, double pitch, bool detect) {
            odom.sim_time_s += 0.02;
            odom.pos_odom[0] = x;
            odom.quat_odom_body_wxyz = {std::cos(pitch/2), 0., std::sin(pitch/2), 0.};
            det.sim_time_s = odom.sim_time_s;
            check(skill.step(odom.sim_time_s, odom, 0., stand, detect ? &det : nullptr, out) == Status::kOk,
                  "Stage6 landing update");
        };
        for (int i = 0; i < cfg.min_lock_votes; ++i) tick(0., 0., true);
        check(out.state == BridgeFsmState::kCross, "Stage6 landing approach");
        const double edge = cfg.approach_offset_m + cfg.nominal_length_m;
        for (int i = 0; i < 20; ++i) tick(edge - 0.3, 0., false);
        if (type == ObstacleType::kStairs) {
            tick(edge + 0.01, 0., false);
            check(out.vx_cmd > 0.0 && out.vx_cmd <= 0.22, "Stage6 brake on the top landing");
        } else {
            for (int i = 0; i < 10; ++i) tick(edge + 0.4, -0.17, false);
            check(out.state == BridgeFsmState::kVerify && !out.skill_completed,
                  "Stage6 slope must not be mistaken for the top landing");
        }
        for (int i = 0; i < 8; ++i) tick(edge + 0.42, 0., false);
        check(out.state == BridgeFsmState::kNext && out.skill_completed, "Stage6 level landing verified");
    }

    // A straight rough traversal has a planned run-out beyond the nominal exit,
    // and requires confirmed paired wall ends (not nominal length alone) to complete.
    {
        RoughPitFsmConfig cfg{};
        RoughPitSkillFSM skill(cfg);
        RoughPitDetectionResult det{};
        det.verdict = EvidenceStatus::kPass;
        det.entrance_bg = {1.0, 0., 0.};
        LegOdomState odom{};
        odom.initialized = true;
        odom.health = LegOdomHealth::kHealthy;
        odom.active_stance_legs = 4;
        odom.confidence = 0.9;
        odom.quat_odom_body_wxyz = {1., 0., 0., 0.};
        const std::array<double, 12> stand = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        RoughPitFsmOutput out{};
        auto tick = [&](double x, bool detect) {
            odom.sim_time_s += 0.02;
            odom.pos_odom[0] = x;
            det.sim_time_s = odom.sim_time_s;
            check(skill.step(odom.sim_time_s, odom, 0., stand, detect ? &det : nullptr, out) == Status::kOk,
                  "Stage6 straight pit update");
        };
        for (int i = 0; i < cfg.min_lock_votes; ++i) tick(0., true);
        const double edge = det.entrance_bg[0] + cfg.arm1_length_m;
        // Without paired-wall-end confirmation, settling at nominal run-out must HOLD (not claim clear).
        for (int i = 0; i < 10; ++i) tick(edge + 0.40, false);
        check(out.rear_foot_min_s_past_exit_m >= cfg.rear_foot_clear_margin_m &&
              out.state == BridgeFsmState::kCross && !out.skill_completed,
              "Stage6 straight pit needs the run-out even after FK clearance");
        for (int i = 0; i < 12; ++i) tick(edge + cfg.exit_clear_extra_m, false);
        check(out.state == BridgeFsmState::kHold &&
              out.hold_reason == BridgeHoldReason::kSupportLengthInsufficient &&
              !out.skill_completed,
              "Stage6 straight pit refuses to claim clear without observed paired wall ends");

        // Now repeat WITH confirmed paired wall ends: must complete cleanly after clearance.
        skill.reset();
        odom.sim_time_s = 0.0;
        for (int i = 0; i < cfg.min_lock_votes; ++i) tick(0., true);
        det.paired_wall_ends = true;
        for (int i = 0; i < cfg.min_lock_votes; ++i) {
            const double rx = edge - 0.60 + 0.04 * i;
            det.far_edge_bg = {edge - rx, 0.0};
            tick(rx, true);
        }
        det.paired_wall_ends = false;
        for (int i = 0; i < 12; ++i) tick(edge + cfg.exit_clear_extra_m, false);
        check(out.state == BridgeFsmState::kNext && out.skill_completed && out.all_feet_cleared_exit,
              "Stage6 straight pit completed after confirmed paired wall ends and settled clearance");
    }

    // RoughPitDetector paired_wall_ends geometry check:
    // 1) Dual parallel side walls ending together with observed flat floor beyond -> paired_wall_ends = true
    // 2) Single cropped wall (only left wall visible, right wall continues past FOV) -> paired_wall_ends = false
    // 3) Diagonal separator inside pit -> paired_wall_ends = false
    {
        const auto intr = make_d435i_default_intrinsics(424, 240, 58.0);
        std::array<double, 16> T_bc{};
        check(extrinsics_to_T_body_optical(make_d435i_default_extrinsics(), T_bc) == Status::kOk,
              "Stage6 rough pit T_bc");
        const std::array<double, 4> q_id = {1.0, 0.0, 0.0, 0.0};
        const double z_ground = -0.303;
        std::vector<float> depth;
        std::vector<uint8_t> mask;
        RoughPitDetector pit_det;
        DepthFrameView fv{};
        fv.intrinsics = intr;
        fv.T_body_optical = T_bc;

        // Case 1: Dual parallel side walls x in [0.60, 1.80], y = +/- 0.50, height = 0.15 m, flat floor beyond 1.80 m
        const SynthBox wall_l{1.20, +0.50, z_ground + 0.15, 0.60, 0.025, 0.0};
        const SynthBox wall_r{1.20, -0.50, z_ground + 0.15, 0.60, 0.025, 0.0};
        render_synthetic_scene(intr, T_bc, z_ground, {wall_l, wall_r}, false, false, depth, mask);
        fv.sim_time_s = 1.00;
        fv.step_index = 1;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        RoughPitDetectionResult r_paired{};
        check(pit_det.detect(fv, q_id, r_paired) == Status::kOk, "Stage6 paired walls detect ok");
        check(r_paired.paired_wall_ends && std::abs(r_paired.far_edge_bg[0] - 1.80) < 0.15,
              "Stage6 dual parallel wall ends + flat floor beyond confirms exit line");

        // Case 2: Asymmetric / single cropped wall (left ends at 1.40, right continues to 2.80)
        const SynthBox wall_l_short{1.00, +0.50, z_ground + 0.15, 0.40, 0.025, 0.0};
        const SynthBox wall_r_long{1.70, -0.50, z_ground + 0.15, 1.10, 0.025, 0.0};
        render_synthetic_scene(intr, T_bc, z_ground, {wall_l_short, wall_r_long}, false, false, depth, mask);
        fv.sim_time_s = 1.04;
        fv.step_index = 2;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        RoughPitDetectionResult r_asym{};
        check(pit_det.detect(fv, q_id, r_asym) == Status::kOk, "Stage6 asymmetric walls detect ok");
        check(!r_asym.paired_wall_ends, "Stage6 cropped/asymmetric single wall end must NOT claim exit");

        // Case 3: Perpendicular end-wall / L-pit separator blocking floor beyond walls
        const SynthBox wall_end{1.82, 0.0, z_ground + 0.15, 0.025, 0.52, 0.0};
        render_synthetic_scene(intr, T_bc, z_ground, {wall_l, wall_r, wall_end}, false, false, depth, mask);
        fv.sim_time_s = 1.08;
        fv.step_index = 3;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        RoughPitDetectionResult r_blocked{};
        check(pit_det.detect(fv, q_id, r_blocked) == Status::kOk, "Stage6 blocked end-wall detect ok");
        check(!r_blocked.paired_wall_ends, "Stage6 perpendicular blocking end wall must NOT claim exit");

        // Case 4: Elevated L-pit Arm-2 corridor (1.00 m wide elevated bed + 0.13 m cliff drop-off on
        // both sides, offset -0.15 m laterally, terminating at x = 1.05 m) must detect BOTH live
        // lateral corridor centerline AND zero-shadow far-wall drop-off!
        const double z_bed = -0.303;      // robot standing ON elevated pit bed (h_rel ~ 0)
        const double z_arena = z_bed - 0.13;  // arena floor -13 cm below bed
        const SynthBox elev_arm2{0.65, -0.15, z_bed, 0.40, 0.50, 0.0};  // x in [0.25, 1.05], y in [-0.65, +0.35]
        render_synthetic_scene(intr, T_bc, z_arena, {elev_arm2}, false, false, depth, mask);
        fv.sim_time_s = 1.12;
        fv.step_index = 4;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        RoughPitDetectionResult r_arm2{};
        check(pit_det.detect(fv, q_id, r_arm2, z_bed) == Status::kOk, "Stage6 elevated Arm-2 detect ok");
        check(r_arm2.corridor_valid && std::abs(r_arm2.corridor_point_bg[1] - (-0.15)) < 0.06 &&
                  std::abs(r_arm2.corridor_yaw_bg) < 0.12,
              "Stage6 elevated Arm-2 visual corridor centerline accurate within 6 cm");
        check(r_arm2.far_dropoff_valid && std::abs(r_arm2.far_dropoff_bg[0] - 1.05) < 0.08 &&
                  r_arm2.paired_wall_ends,
              "Stage6 elevated Arm-2 far drop-off edge accurate within 8 cm (no shadow bias)");
    }

    // RoughPitSkillFSM L-pit: Arm-1 far-wall corner anchoring under longitudinal odom drift +
    // Arm-2 continuous visual centerline re-centering (verifying exit_odom_ & active_path_ actually update!).
    {
        RoughPitFsmConfig lcfg{};
        lcfg.arm1_length_m = 1.48;
        lcfg.arm2_length_m = 1.48;
        lcfg.l_turn_deg = 90.0;
        RoughPitSkillFSM lskill(lcfg);
        LegOdomState odom{};
        odom.initialized = true;
        odom.health = LegOdomHealth::kHealthy;
        odom.active_stance_legs = 4;
        odom.confidence = 0.92;
        odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
        const std::array<double, 12> stand = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        RoughPitDetectionResult det{};
        det.verdict = EvidenceStatus::kPass;
        det.entrance_bg = {0.80, 0.0, 0.0};
        det.entrance_front_edge_valid = true;
        RoughPitFsmOutput out{};
        auto step_l = [&](double x, double y, double yaw, const RoughPitDetectionResult* dptr) {
            odom.sim_time_s += 0.04;
            odom.pos_odom = {x, y, 0.0};
            odom.quat_odom_body_wxyz = {std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw)};
            check(lskill.step(odom.sim_time_s, odom, 0.0, stand, dptr, out) == Status::kOk,
                  "Stage6 L-pit FSM step");
        };
        // Lock entrance at x = 0.80 -> nominal corner at x = 2.28
        for (int i = 0; i < lcfg.min_lock_votes; ++i) {
            det.sim_time_s = odom.sim_time_s + 0.04;
            step_l(0.0, 0.0, 0.0, &det);
        }
        check(out.state == BridgeFsmState::kCross, "Stage6 L-pit locked into CROSS");
        const double nominal_exit_x = out.exit_odom[0];
        check(std::abs(nominal_exit_x - 2.28) < 0.05, "Stage6 L-pit nominal corner at 2.28");

        // Simulate +0.25 m longitudinal odom slip on Arm 1: far wall is actually at x_odom = 3.03 (corner at 2.53)
        RoughPitDetectionResult far_det{};
        far_det.verdict = EvidenceStatus::kPass;
        far_det.far_dropoff_valid = true;
        for (int i = 0; i < 4; ++i) {
            const double rx = 1.60 + 0.04 * i;
            far_det.sim_time_s = odom.sim_time_s + 0.04;
            far_det.far_dropoff_bg = {3.03 - rx, 0.0};
            step_l(rx, 0.0, 0.0, &far_det);
        }
        check(out.exit_odom[0] > nominal_exit_x + 0.15 && std::abs(out.exit_odom[0] - 2.53) < 0.08,
              "Stage6 Arm-1 far-wall corner anchor shifts corner_odom & exit_odom to absorb slip");

        // Turn 90 deg left into Arm 2 (yaw = +pi/2) with +0.18 m lateral drift (robot at x = 2.53,
        // true Arm-2 centerline at x = 2.35 -> in B_g facing +Y, x=2.35 is +0.18 m to the LEFT/+Y_bg!).
        const double yaw_arm2 = 0.5 * 3.14159265358979323846;
        step_l(2.53, 0.10, yaw_arm2, nullptr);
        RoughPitDetectionResult arm2_det{};
        arm2_det.verdict = EvidenceStatus::kPass;
        arm2_det.corridor_valid = true;
        arm2_det.corridor_dual_sided = true;
        arm2_det.corridor_yaw_bg = 0.0;
        arm2_det.corridor_width_m = 1.00;
        for (int i = 0; i < 6; ++i) {
            arm2_det.sim_time_s = odom.sim_time_s + 0.04;
            arm2_det.corridor_point_bg = {0.80, +0.18};  // centerline is 18 cm to robot's left (x = 2.35)
            step_l(2.53, 0.20 + 0.05 * i, yaw_arm2, &arm2_det);
        }
        check(std::abs(out.exit_odom[0] - 2.35) < 0.06,
              "Stage6 Arm-2 visual corridor centering shifts exit_odom onto true Arm-2 midline");
        check(out.vy_cmd > 0.05,
              "Stage6 Arm-2 visual corridor centering actively commands lateral recovery toward midline");
    }

    // PoleSlalomSkillFSM strict ordered alternating passage enforcement:
    // Crossing P0 on the WRONG side must trigger HOLD immediately instead of claiming completion.
    {
        PoleSlalomFsmConfig pcfg{};
        PoleSlalomSkillFSM pskill(pcfg);
        LegOdomState odom{};
        odom.initialized = true;
        odom.health = LegOdomHealth::kHealthy;
        odom.active_stance_legs = 4;
        odom.confidence = 0.95;
        odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
        const std::array<double, 12> stand = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        PoleSlalomDetectionResult pdet{};
        pdet.verdict = EvidenceStatus::kPass;
        pdet.num_poles = 2;
        pdet.poles[0].valid = true;
        pdet.poles[0].center_bg = {1.0, 0.0};
        pdet.poles[1].valid = true;
        pdet.poles[1].center_bg = {1.9, 0.0};
        PoleSlalomFsmOutput pout{};
        // Lock L-array with P0 at x=1.0, P1 at x=1.9 (Circle A at x=0.55)
        for (int k = 0; k < 2; ++k) {
            odom.sim_time_s = 0.02 * (k + 1);
            pdet.sim_time_s = odom.sim_time_s;
            check(pskill.step(odom.sim_time_s, odom, 0.0, stand, &pdet, pout) == Status::kOk,
                  "Stage6 slalom lock step");
        }
        check(pout.state == BridgeFsmState::kCross, "Stage6 slalom locked into CROSS");
        // Pass through Circle A (0.55, 0.0), then cross P0 (1.0, 0.0) on the WRONG side (y = -0.40 instead of +0.40)
        odom.sim_time_s = 0.06; odom.pos_odom = {0.55, 0.0, 0.0};
        check(pskill.step(odom.sim_time_s, odom, 0.0, stand, nullptr, pout) == Status::kOk, "Stage6 reach Circle A");
        check(pout.circle_a_reached, "Stage6 Circle A reached");
        odom.sim_time_s = 0.08; odom.pos_odom = {0.95, -0.40, 0.0};
        check(pskill.step(odom.sim_time_s, odom, 0.0, stand, nullptr, pout) == Status::kOk, "Stage6 approach wrong side");
        odom.sim_time_s = 0.10; odom.pos_odom = {1.05, -0.40, 0.0};
        check(pskill.step(odom.sim_time_s, odom, 0.0, stand, nullptr, pout) == Status::kOk, "Stage6 cross wrong side");
        check(pout.state == BridgeFsmState::kHold && !pout.skill_completed,
              "Stage6 crossing P0 on wrong side triggers HOLD");
    }

    // 2. MissionManager airborne e-stop & multi-stage config validation
    {
        MissionCourseConfig mcfg{};
        mcfg.num_stages = 3;
        mcfg.stages[0].obstacle_type = ObstacleType::kNarrowBridge;
        mcfg.stages[1].obstacle_type = ObstacleType::kPoleSlalom;
        mcfg.stages[2].obstacle_type = ObstacleType::kLimitFrame;
        mcfg.stages[2].capability_enabled = false;
        mcfg.ramp_fsm.target_type = ObstacleType::kRamp;
        mcfg.stairs_fsm.target_type = ObstacleType::kStairs;
        MissionManager mgr;
        check(mgr.configure(mcfg) == Status::kOk, "Stage6 MissionManager configure ok");

        LegOdomState odom{};
        odom.initialized = true;
        odom.health = LegOdomHealth::kAirborne;  // airborne!
        odom.confidence = 0.0;
        odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
        const std::array<double, 12> q_stand = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        MissionOutput mout{};
        for (int k = 0; k < 10; ++k) {
            check(mgr.step(0.02 * (k + 1), odom, 0.0, q_stand, nullptr, nullptr, mout) == Status::kOk,
                  "Stage6 MissionManager airborne step ok");
            check(mout.vx_cmd == 0.0 && mout.vy_cmd == 0.0 && mout.wz_cmd == 0.0,
                  "Stage6 airborne outputs exact zero velocity immediately");
        }
        check(mout.mission_state == MissionState::kSafetyHold, "Stage6 sustained airborne triggers SAFETY_HOLD");
    }

#ifdef QUAD_NAV_CORE_HAS_C_API
    // 3. Strict C ABI v12 version, struct_size (0 / wrong), and 9-entry K checks
    check(quad_nav_abi_version() == 12U, "C ABI version upgraded to 12");
    check(quad_nav_pole_slalom_detector_config_size() == sizeof(qnc_pole_slalom_detector_config_t),
          "ABI v8 pole det cfg size");
    check(quad_nav_pole_slalom_detection_size() == sizeof(qnc_pole_slalom_detection_t),
          "ABI v8 pole det size");
    check(quad_nav_ramp_stairs_detector_config_size() == sizeof(qnc_ramp_stairs_detector_config_t),
          "ABI v8 rs det cfg size");
    check(quad_nav_rough_pit_detector_config_size() == sizeof(qnc_rough_pit_detector_config_t),
          "ABI v8 pit det cfg size");
    check(quad_nav_ext_obstacle_detector_config_size() == sizeof(qnc_ext_obstacle_detector_config_t),
          "ABI v8 ext det cfg size");
    check(quad_nav_mission_course_config_size() == sizeof(qnc_mission_course_config_t),
          "ABI v8 mission cfg size");
    check(quad_nav_mission_output_size() == sizeof(qnc_mission_output_t),
          "ABI v8 mission out size");
    check(quad_nav_mission_stage_log_size() == sizeof(qnc_mission_stage_log_t),
          "ABI v8 mission log size");

    // Reject struct_size == 0 and wrong struct_size on create & detect/step
    {
        qnc_pole_slalom_detector_config_t pcfg{};
        qnc_default_pole_slalom_detector_config(&pcfg);
        qnc_pole_slalom_detector_t* pdet = qnc_pole_slalom_detector_create(&pcfg);
        check(pdet != nullptr, "ABI v8 pole det create ok");
        pcfg.struct_size = 0;
        check(qnc_pole_slalom_detector_create(&pcfg) == nullptr, "ABI v8 pole det rejects struct_size=0");
        pcfg.struct_size = 12;
        check(qnc_pole_slalom_detector_create(&pcfg) == nullptr, "ABI v8 pole det rejects wrong struct_size");

        float dbuf[16] = {1.0f};
        uint8_t mbuf[16] = {1};
        const double K_ok[9] = {2.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0};
        const double K_bad_skew[9] = {2.0, 0.5, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0};
        const double T_id[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        const double q_id[4] = {1.0, 0.0, 0.0, 0.0};

        qnc_pole_slalom_detection_t pdet_out{};
        pdet_out.struct_size = 0;
        check(qnc_pole_slalom_detector_detect(
                  pdet, 0.04, 1, dbuf, mbuf, 4, 4, K_ok, T_id, q_id,
                  std::numeric_limits<double>::quiet_NaN(), &pdet_out) ==
                  static_cast<int32_t>(Status::kInvalidArgument),
              "ABI v8 pole detect rejects out struct_size=0");
        pdet_out.struct_size = static_cast<uint32_t>(sizeof(qnc_pole_slalom_detection_t));
        check(qnc_pole_slalom_detector_detect(
                  pdet, 0.04, 1, dbuf, mbuf, 4, 4, K_bad_skew, T_id, q_id,
                  std::numeric_limits<double>::quiet_NaN(), &pdet_out) !=
                  static_cast<int32_t>(Status::kOk),
              "ABI v8 pole detect rejects nonzero skew in K");
        qnc_pole_slalom_detector_destroy(pdet);

        qnc_mission_course_config_t mcfg{};
        qnc_default_mission_course_config(&mcfg);
        qnc_mission_manager_t* mmgr = qnc_mission_manager_create(&mcfg);
        check(mmgr != nullptr, "ABI v8 mission manager create ok");
        mcfg.struct_size = 0;
        check(qnc_mission_manager_create(&mcfg) == nullptr, "ABI v8 mission manager rejects struct_size=0");

        qnc_leg_odom_state_t ost{};
        ost.struct_size = static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t));
        ost.initialized = 1;
        ost.health = static_cast<int32_t>(LegOdomHealth::kHealthy);
        ost.confidence = 0.95;
        ost.quat_odom_body_wxyz[0] = 1.0;
        const double q12[12] = {0,0.72,-1.44, 0,0.72,-1.44, 0,0.72,-1.44, 0,0.72,-1.44};

        qnc_mission_output_t mout{};
        mout.struct_size = 0;
        check(qnc_mission_manager_step(
                  mmgr, 0.02, &ost, 0.0, q12, 0, 0.0, 0, nullptr, nullptr, 0, 0,
                  nullptr, nullptr, nullptr, &mout) == static_cast<int32_t>(Status::kInvalidArgument),
              "ABI v8 mission step rejects out struct_size=0");
        mout.struct_size = static_cast<uint32_t>(sizeof(qnc_mission_output_t));
        check(qnc_mission_manager_step(
                  mmgr, 0.02, &ost, 0.0, q12, 1, 0.02, 1, dbuf, mbuf, 4, 4,
                  K_bad_skew, T_id, q_id, &mout) != static_cast<int32_t>(Status::kOk),
              "ABI v8 mission step rejects bad K");
        qnc_mission_stage_log_t mlog{};
        mlog.struct_size = 0;
        check(qnc_mission_manager_get_stage_log(mmgr, 0, &mlog) ==
                  static_cast<int32_t>(Status::kInvalidArgument),
              "ABI v8 mission log rejects struct_size=0");
        mlog.struct_size = static_cast<uint32_t>(sizeof(qnc_mission_stage_log_t));
        check(qnc_mission_manager_get_stage_log(mmgr, 0, &mlog) == static_cast<int32_t>(Status::kOk),
              "ABI v8 mission log ok");

        // Carbon Top-5: ActionRequest & ActionFeedback strict struct_size checks + suppress_airborne_estop
        check(quad_nav_action_request_size() == sizeof(qnc_action_request_t),
              "ABI v8 action request size");
        check(quad_nav_action_feedback_size() == sizeof(qnc_action_feedback_t),
              "ABI v8 action feedback size");
        qnc_action_request_t areq{};
        areq.struct_size = 0;
        check(qnc_mission_manager_get_action_request(mmgr, &areq) ==
                  static_cast<int32_t>(Status::kInvalidArgument),
              "ABI v8 action request rejects struct_size=0");
        areq.struct_size = static_cast<uint32_t>(sizeof(qnc_action_request_t));
        check(qnc_mission_manager_get_action_request(mmgr, &areq) ==
                  static_cast<int32_t>(Status::kOk),
              "ABI v8 action request ok");
        qnc_action_feedback_t afb{};
        afb.struct_size = 0;
        check(qnc_mission_manager_set_action_feedback(mmgr, &afb) ==
                  static_cast<int32_t>(Status::kInvalidArgument),
              "ABI v8 action feedback rejects struct_size=0");
        // Activate stage 0 with one healthy tick before enabling external ActionFeedback
        check(qnc_mission_manager_step(
                  mmgr, 0.02, &ost, 0.0, q12, 0, 0.0, 0, nullptr, nullptr, 0, 0,
                  nullptr, nullptr, nullptr, &mout) == static_cast<int32_t>(Status::kOk),
              "ABI v8 mission initial healthy step ok");
        afb.struct_size = static_cast<uint32_t>(sizeof(qnc_action_feedback_t));
        afb.active = 1;
        afb.suppress_airborne_estop = 1;
        check(qnc_mission_manager_set_action_feedback(mmgr, &afb) ==
                  static_cast<int32_t>(Status::kOk),
              "ABI v8 action feedback ok");
        // A normal bridge has no jump request, even if a sender claims flight.
        ActionRequest ready{};
        ready.valid = ready.trigger_ready = true;
        ready.action_gate = ActionGateLabel::kActionJump;
        ActionFeedback flying{};
        flying.active = flying.suppress_airborne_estop = true;
        auto permitted = [&] { return executing_jump(MissionState::kCapabilityHold, 0, ready, flying); };
        check(permitted(), "ready active jump owns flight");
        check(!executing_jump(MissionState::kRunningStage, 0, ready, flying) &&
              !executing_jump(MissionState::kCapabilityHold, 1, ready, flying),
              "wrong stage or state cannot authorize flight");
        flying.completed = true;
        check(!permitted(), "terminal feedback revokes flight");
        flying.completed = false;
        ready.action_gate = ActionGateLabel::kHoldUnknown;
        check(!permitted(), "non-jump action cannot authorize flight");
        qnc_leg_odom_state_t o_air = ost;
        o_air.health = static_cast<int32_t>(LegOdomHealth::kAirborne);
        o_air.confidence = 0.0;
        for (int k = 0; k < 12; ++k) {
            check(qnc_mission_manager_step(
                      mmgr, 0.04 + 0.02 * k, &o_air, 0.0, q12, 0, 0.0, 0, nullptr, nullptr, 0, 0,
                      nullptr, nullptr, nullptr, &mout) == static_cast<int32_t>(Status::kOk),
                  "ABI v8 airborne step with suppress_airborne_estop ok");
            check((mout.mission_state == static_cast<int32_t>(MissionState::kSafetyHold)) == (k >= 7) &&
                  mout.vx_cmd == 0.0 && mout.vy_cmd == 0.0 && mout.wz_cmd == 0.0,
                  "unsolicited suppression still stops and latches after eight samples");
        }
        for (uint32_t bad_sz : {0U, 1U}) {
            std::vector<qnc_path_point_2d_t> m_pts(256);
            for (auto& pt : m_pts) {
                pt.struct_size = static_cast<uint32_t>(sizeof(qnc_path_point_2d_t));
            }
            m_pts[0].struct_size = bad_sz;
            uint64_t m_cnt = 0;
            double m_len = 0.0;
            check(qnc_mission_manager_get_active_path(mmgr, m_pts.data(), m_pts.size(), &m_cnt, &m_len) ==
                      static_cast<int32_t>(Status::kInvalidArgument),
                  "ABI v8 mission_manager_get_active_path rejects bad out_pts[0].struct_size");
        }
        qnc_mission_manager_destroy(mmgr);

        // Carbon Top-5: ExtObstacleDetector duplicate-frame timestamp gate
        qnc_ext_obstacle_detector_config_t ecfg{};
        qnc_default_ext_obstacle_detector_config(&ecfg);
        ecfg.stone_min_count = 3;
        ecfg.tire_min_count = 3;
        qnc_ext_obstacle_detector_t* edet = qnc_ext_obstacle_detector_create(&ecfg);
        check(edet != nullptr, "ABI v8 ext det create with non-default fields ok");
        qnc_ext_obstacle_detection_t edet_out{};
        edet_out.struct_size = static_cast<uint32_t>(sizeof(qnc_ext_obstacle_detection_t));
        check(qnc_ext_obstacle_detector_detect(
                  edet, static_cast<int32_t>(ObstacleType::kHighWall),
                  1.00, 10, dbuf, mbuf, 4, 4, K_ok, T_id, q_id,
                  std::numeric_limits<double>::quiet_NaN(), &edet_out) ==
                  static_cast<int32_t>(Status::kOk),
              "ABI v8 ext det frame 1 ok");
        check(edet_out.is_duplicate_frame == 0, "ABI v8 ext det frame 1 not duplicate");
        check(qnc_ext_obstacle_detector_detect(
                  edet, static_cast<int32_t>(ObstacleType::kHighWall),
                  1.00, 10, dbuf, mbuf, 4, 4, K_ok, T_id, q_id,
                  std::numeric_limits<double>::quiet_NaN(), &edet_out) ==
                  static_cast<int32_t>(Status::kOk),
              "ABI v8 ext det duplicate frame ok");
        check(edet_out.is_duplicate_frame == 1, "ABI v8 ext det same timestamp marked duplicate");
        qnc_ext_obstacle_detector_destroy(edet);

        // ABI v10: switchable tight_tangent slalom curve mode & 3D transition guards
        {
            PoleSlalomFsmConfig def_cfg{};
            check(def_cfg.curve_mode == PoleSlalomCurveMode::kLegacyWide,
                  "PoleSlalomFsmConfig defaults strictly to kLegacyWide (25089d2)");

            PoleSlalomFsmConfig tcfg{};
            tcfg.curve_mode = PoleSlalomCurveMode::kTightTangent;
            check(validate_pole_slalom_fsm_config(tcfg) == Status::kOk,
                  "Default consensus tight_tangent config validates OK");

            PoleSlalomSkillFSM fsm(tcfg);
            LegOdomState od{};
            od.initialized = true;
            od.health = LegOdomHealth::kHealthy;
            od.confidence = 0.95;
            od.pos_odom = {2.10, -2.00, 0.30};
            od.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
            std::array<double, kNumJoints> qz{};
            PoleSlalomDetectionResult pdet{};
            pdet.num_poles = 3;
            pdet.poles[0].valid = true; pdet.poles[0].center_bg = {1.20, 0.0};
            pdet.poles[1].valid = true; pdet.poles[1].center_bg = {2.10, 0.0};
            pdet.poles[2].valid = true; pdet.poles[2].center_bg = {3.00, 0.0};
            PoleSlalomFsmOutput fout{};
            // Feed 2 frames so P0..P2 get confirmed and L locks
            pdet.sim_time_s = 0.02;
            check(fsm.step(0.02, od, 0.0, qz, &pdet, fout) == Status::kOk, "tight fsm step 1");
            pdet.sim_time_s = 0.04;
            check(fsm.step(0.04, od, 0.0, qz, &pdet, fout) == Status::kOk, "tight fsm step 2");
            check(fout.state == BridgeFsmState::kCross && fout.approaching_a,
                  "tight fsm locks L and enters approaching_a pre-turn path");
            check(fsm.has_active_path() && !fsm.active_path().speed_profile_m_s.empty(),
                  "tight entry path carries coupled speed_profile_m_s");

            // At Circle A with 0 deg heading (not yet pre-turned), FSM must gate launch & rotate in place
            od.pos_odom = {2.85, -2.00, 0.30};
            check(fsm.step(0.06, od, 0.0, qz, nullptr, fout) == Status::kOk, "tight fsm gate at A");
            check(fout.approaching_a && !fout.circle_a_reached && fout.wz_cmd > 0.5,
                  "tight fsm gates launch at A when heading misaligned (0 deg vs ~53 deg)");

            // Align heading to ~53.13 deg -> launches onto tight internal-bitangent slalom curve
            const double psi_a = std::atan2(0.36, 0.27);
            od.quat_odom_body_wxyz = {std::cos(0.5 * psi_a), 0.0, 0.0, std::sin(0.5 * psi_a)};
            check(fsm.step(0.08, od, 0.0, qz, nullptr, fout) == Status::kOk, "tight fsm launch at A");
            check(!fout.approaching_a && fout.circle_a_reached,
                  "tight fsm launches cleanly once pre-turned within <= 5 deg");
            const Path2D& sp = fsm.active_path();
            check(sp.points.size() > 50 && sp.speed_profile_m_s.size() == sp.points.size(),
                  "tight slalom path built with coupled speed profile");
            // Check endpoint clears P5 by >= 0.62 m and re-aligns to +90 deg
            const auto& end_pt = sp.points.back();
            const double dist_end_p5 = std::hypot(end_pt.x - 6.0, end_pt.y - (-0.2));
            check(dist_end_p5 >= 0.62, "tight exit goal clears P5 by >= 0.62 m before realign");
            check(std::abs(end_pt.heading_yaw - 1.57079632679) < 0.05,
                  "tight exit goal smoothly realigns to short_arm_yaw after clearing P5");

            // C ABI v10 default writer + mission_manager_get_pole_slalom_output check
            qnc_pole_slalom_fsm_config_t pfc{};
            qnc_default_pole_slalom_fsm_config(&pfc);
            check(pfc.struct_size == sizeof(pfc) && pfc.curve_mode == 0 &&
                  std::abs(pfc.tight_pole_radius_m - 0.36) < 1e-9 &&
                  std::abs(pfc.tight_corner_radius_m - 0.39) < 1e-9,
                  "ABI v10 pole_slalom_fsm default config exposes legacy_wide default + consensus tight params");
        }
    }
#endif
}

void test_stage7_relay_and_anticrowd() {
    namespace rr = quad_nav_core::relay;
    using namespace quad_nav_core;
    constexpr double deg = 3.141592653589793 / 180.;
    auto xy = [](double yaw) { return rr::XY(std::cos(yaw), std::sin(yaw)); };
    for (double sign : {1., -1.}) {
        rr::Pose p{rr::XY(2., 1.), sign * 179. * deg};
        const auto d = rr::bearing(p, p.xy + xy(-sign * 179. * deg));
        check(std::abs(d - sign * 2. * deg) < 1e-8, "Stage7 shortest turn across yaw wrap");
        rr::Coverage seen;
        seen.record(p.yaw, 44. * deg);
        int count = seen.count();
        seen.record(p.yaw, 44. * deg);
        check(count > 15 && seen.count() == count, "Stage7 stationary samples never inflate scan angle");
        const auto look = seen.next(p.yaw, 44. * deg, static_cast<int>(sign));
        check(rr::wrap(look - p.yaw) * sign > 0., "Stage7 nearest unseen sector respects initial bearing");
    }

    // 7.2 Corner localization + counterexamples (1-pitch shift, reversed orientation, collinear ambiguity)
    rr::Route route;
    route.pitch = 0.9;
    route.uncertainty = 0.06;
    route.bounds = {-3.5, -5.0, 10.5, 1.0};
    for (int i = 0; i < 6; ++i) {
        route.poles[static_cast<std::size_t>(i)] = {0.9 * std::min(i, 3), 0.9 * std::max(0, i - 3)};
    }
    rr::Pose map{{-.15, .04}, .025};
    std::vector<rr::XY> points;
    for (const auto& x : route.poles) points.push_back(map.to_local(x));
    auto found = rr::match_corner(route, {}, points);
    check(found && (found->map_odom.xy - map.xy).norm() < 1e-6, "Stage7 landmark fit and pose direction");
    check(!rr::match_corner(route, {{.9, 0.}, 0.}, points), "Stage7 one-pitch shift rejected");
    check(!rr::match_corner(route, {{0., 0.}, 180. * deg}, points), "Stage7 reversed orientation rejected");
    points.resize(4);
    check(!rr::match_corner(route, {}, points), "Stage7 collinear row remains ambiguous");
    check(!rr::crossed_gate({{0., 0.}, -90. * deg}, {.55, -.06}, .50, .02),
          "Stage7 side exit fails even beyond finish");
    check(rr::crossed_gate({{0., 0.}, -90. * deg}, {.46, -.06}, .50, .02),
          "Stage7 inside gate clears");
    rr::Floor floor;
    check(!floor.supports(1., rr::XY::Zero(), .43, -0.303), "Stage7 unknown floor blocks pivot");

    // 7.4 Anti-crowd Gate 1: tall uncapped human-leg cylinder (0.85 m) MUST NOT be detected as a 0.10 m pole,
    // while genuine capped 0.10 m slalom poles at 0.90 m pitch ARE cleanly detected.
    {
        const auto intr = make_d435i_default_intrinsics(424, 240, 58.0);
        std::array<double, 16> T_bc{};
        check(extrinsics_to_T_body_optical(make_d435i_default_extrinsics(), T_bc) == Status::kOk,
              "Stage7 anticrowd T_bc");
        const std::array<double, 4> q_id = {1.0, 0.0, 0.0, 0.0};
        const double z_ground = -0.303;
        std::vector<float> depth;
        std::vector<uint8_t> mask;
        PoleSlalomDetector pdet;
        DepthFrameView fv{};
        fv.intrinsics = intr;
        fv.T_body_optical = T_bc;

        // Render two tall human-leg-like columns (0.10 m wide, 0.85 m tall, 0.90 m apart)
        const SynthBox leg_a{1.35, -0.35, z_ground + 0.85, 0.045, 0.045, 0.0};
        const SynthBox leg_b{2.25, -0.35, z_ground + 0.85, 0.045, 0.045, 0.0};
        render_synthetic_scene(intr, T_bc, z_ground, {leg_a, leg_b}, false, false, depth, mask);
        fv.sim_time_s = 1.00;
        fv.step_index = 1;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        PoleSlalomDetectionResult res_legs{};
        check(pdet.detect(fv, q_id, res_legs) == Status::kOk, "Stage7 anticrowd detect ok");
        check(res_legs.num_poles == 0 && res_legs.verdict != EvidenceStatus::kPass,
              "Stage7 tall uncapped human-leg columns must be rejected by height/top-cap gate");
    }

    // 7.5 Static-exclusion 2D bypass planner: plans rounded-corner collision-free flat-ground route
    {
        rr::Route br{};
        br.bounds = {-3.5, -5.0, 10.5, 1.0};
        br.uncertainty = 0.06;
        br.pitch = 0.90;
        for (int i = 0; i < 6; ++i) {
            br.poles[static_cast<std::size_t>(i)] = {6.80 + 0.90 * std::min(i, 3), -4.0 + 0.90 * std::max(0, i - 3)};
        }
        br.occupied.push_back({4.66, -0.40, 4.74, 0.40});    // high_wall
        br.occupied.push_back({4.06, -4.46, 4.94, -3.54});   // limit_frame
        br.occupied.push_back({0.10, -4.70, 3.20, -3.30});   // tire_array
        br.no_turn.push_back({-0.10, -0.30, 3.04, 0.30});
        const rr::XY start(3.69, 0.0);
        const rr::XY goal(6.68, -2.46);
        const auto wps = rr::plan_static_bypass_route(br, start, goal, 0.46);
        check(wps.size() >= 2 && (wps.front() - start).norm() < 1e-6 && (wps.back() - goal).norm() < 1e-6,
              "Stage7 static bypass planner finds valid start->goal path");
        for (std::size_t i = 0; i + 1 < wps.size(); ++i) {
            const double seg = (wps[i + 1] - wps[i]).norm();
            check(seg <= 3.01, "Stage7 bypass segment length bounded");
            for (double t = 0.0; t <= seg; t += 0.05) {
                const rr::XY q = wps[i] + (wps[i + 1] - wps[i]) * (t / std::max(seg, 1e-6));
                check(br.open(q, 0.40, false), "Stage7 bypass path strictly clears static exclusion boxes");
            }
        }

        // Runtime Route::parse() wiring: auto_plan_bypass replans when a mode: bypass box blocks observation_route
        const std::string blocked_json = R"({
            "frame":"bridge_entrance_x_forward_y_left",
            "start":[-0.8,0,0],
            "layout_error_m":0.06,
            "bounds":[-3.5,-5.0,10.5,1.0],
            "steps":[
                {"id":"deck","type":"narrow_bridge","next":"weave","direction":1,
                 "entry":[0,0,0],"exit":[3,0,0],"width":0.4,"height":0.1},
                {"id":"weave","type":"l_piles_slalom","next":null,"direction":1,
                 "entry":[6.35,-4.0,0],"exit":[9.50,-1.75,90],"pitch":0.9,"diameter":0.1,"height":0.1}
            ],
            "observation_route":[[3.69,0.0],[3.95,-1.54],[5.92,-1.93],[6.68,-2.46]],
            "staging_distance_m":0.59,
            "auto_plan_bypass":true,
            "bypassed_stages":[{"type":"custom_bypass","reason":"gait_capability_gap","status":"BYPASSED"}],
            "occupied":[
                {"type":"high_wall","rect":[4.66,-0.4,4.74,0.4],"reason":"ACTION_JUMP"},
                {"type":"custom_bypass","rect":[4.50,-2.10,5.30,-1.30],"reason":"gait_capability_gap"}
            ],
            "no_turn":[[-0.1,-0.3,3.04,0.3]],
            "budget":{"timeout_s":180,"search_s":12,"scan_deg":225,"retries":2,"relocations":3}
        })";
        const rr::Route replanned = rr::Route::parse(blocked_json);
        check(replanned.bypass_replanned, "Stage7 Route::parse auto-replans around blocking mode:bypass box");
        check(replanned.bypassed_stages.size() == 1 && replanned.bypassed_stages[0].status == "BYPASSED",
              "Stage7 Route::parse preserves BYPASSED metadata");
        check(replanned.stations.size() >= 2, "Stage7 replanned bypass stations non-empty");
        for (const auto& st_pt : replanned.stations) {
            check(replanned.open(st_pt, 0.43, true), "Stage7 replanned bypass station clears exclusion boxes");
        }

        // F2: Reject active-stage bypass conflicts (bypassed_stages or occupied overlapping bridge/poles)
        auto expect_route_throw = [&](const std::string& bad_json, const char* msg) {
            bool threw = false;
            try {
                (void)rr::Route::parse(bad_json);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, msg);
        };
        const std::string base_ok = R"({
            "frame":"bridge_entrance_x_forward_y_left",
            "start":[-0.8,0,0],
            "layout_error_m":0.06,
            "bounds":[-3.5,-5.0,10.5,1.0],
            "steps":[
                {"id":"deck","type":"narrow_bridge","next":"weave","direction":1,
                 "entry":[0,0,0],"exit":[3,0,0],"width":0.4,"height":0.1},
                {"id":"weave","type":"l_piles_slalom","next":null,"direction":1,
                 "entry":[6.35,-4.0,0],"exit":[9.50,-1.75,90],"pitch":0.9,"diameter":0.1,"height":0.1}
            ],
            "observation_route":[[3.69,0.0],[3.95,-1.54],[5.92,-1.93],[6.68,-2.46]],
            "staging_distance_m":0.59,
            "occupied":[{"type":"high_wall","rect":[4.66,-0.4,4.74,0.4],"reason":"ACTION_JUMP"}],
            "no_turn":[[-0.1,-0.3,3.04,0.3]],
            "budget":{"timeout_s":180,"search_s":12,"scan_deg":225,"retries":2,"relocations":3}
        })";
        {
            std::string j_bp_bridge = base_ok;
            j_bp_bridge.insert(j_bp_bridge.rfind('}'),
                R"(,"bypassed_stages":[{"type":"narrow_bridge","reason":"gait_capability_gap","status":"BYPASSED"}])");
            expect_route_throw(j_bp_bridge, "F2 Route::parse rejects narrow_bridge in bypassed_stages");
        }
        {
            std::string j_bp_slalom = base_ok;
            j_bp_slalom.insert(j_bp_slalom.rfind('}'),
                R"(,"bypassed_stages":[{"type":"l_piles_slalom","reason":"gait_capability_gap","status":"BYPASSED"}])");
            expect_route_throw(j_bp_slalom, "F2 Route::parse rejects l_piles_slalom in bypassed_stages");
        }
        {
            std::string j_occ_deck = base_ok;
            const auto pos = j_occ_deck.find(R"("occupied":[)");
            j_occ_deck.insert(pos + 12, R"({"type":"extra_box","rect":[0.0,-0.20,2.50,0.20],"reason":"overlap"},)");
            expect_route_throw(j_occ_deck, "F2 Route::parse rejects occupied box overlapping active bridge deck");
        }
        {
            std::string j_occ_arm = base_ok;
            const auto pos = j_occ_arm.find(R"("occupied":[)");
            j_occ_arm.insert(pos + 12, R"({"type":"extra_box","rect":[6.70,-4.10,9.60,-3.90],"reason":"overlap"},)");
            expect_route_throw(j_occ_arm, "F2 Route::parse rejects occupied box overlapping active slalom poles");
        }
        // F2 variant: non-active exclusion box cutting across L long-arm gap, short-arm gap, or bridge corridor
        {
            std::string j_long_gap = base_ok;
            const auto pos = j_long_gap.find(R"("occupied":[)");
            j_long_gap.insert(pos + 12, R"({"type":"tire_array","rect":[7.03,-4.50,7.47,-3.50],"reason":"gap_x"},)");
            expect_route_throw(j_long_gap, "F2v Route::parse rejects non-active box intruding on L long-arm corridor");
        }
        {
            std::string j_short_gap = base_ok;
            const auto pos = j_short_gap.find(R"("occupied":[)");
            j_short_gap.insert(pos + 12, R"({"type":"tire_array","rect":[9.20,-2.80,9.80,-2.50],"reason":"gap_y"},)");
            expect_route_throw(j_short_gap, "F2v Route::parse rejects non-active box intruding on L short-arm corridor");
        }
        {
            std::string j_bridge_app = base_ok;
            const auto pos = j_bridge_app.find(R"("occupied":[)");
            j_bridge_app.insert(pos + 12, R"({"type":"tire_array","rect":[-0.50,-0.25,-0.15,0.25],"reason":"app"},)");
            expect_route_throw(j_bridge_app, "F2v Route::parse rejects non-active box intruding on bridge approach corridor");
        }

        // F1v-C (Codex 4f75229): single-tick DEGRADED / AIRBORNE during unmoved Phase::Approach
        // must immediately roll back the unverified lock to Phase::Observe (restoring pre-lock
        // map->odom and applied_=false), blocking vanished/moving decoys from ever translating
        // while allowing genuine full static L-poles to cleanly re-lock and translate.
        {
            const auto intr = make_d435i_default_intrinsics(424, 240, 58.0);
            std::array<double, 16> T_bc{};
            check(extrinsics_to_T_body_optical(make_d435i_default_extrinsics(), T_bc) == Status::kOk,
                  "Stage7 F1v-C T_bc");
            const std::array<double, 4> q_id = {1.0, 0.0, 0.0, 0.0};
            const std::array<double, 12> stand_q = {
                0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
            const double z_ground = -0.303;
            std::vector<float> flat_depth, dyn_depth;
            std::vector<uint8_t> flat_mask, dyn_mask;
            render_synthetic_scene(intr, T_bc, z_ground, {}, false, false, flat_depth, flat_mask);

            auto mk_odom = [&](double t, double x, double y, double yaw,
                               double vx, double vy, double wz,
                               LegOdomHealth health, int stance, double conf) {
                LegOdomState o{};
                o.sim_time_s = t;
                o.initialized = true;
                o.health = health;
                o.confidence = conf;
                o.active_stance_legs = stance;
                o.pos_odom = {x, y, 0.303};
                o.quat_odom_body_wxyz = euler_zyx_to_quat_wxyz(0.0, 0.0, yaw);
                o.vel_body = {vx, vy, 0.0};
                o.ang_vel_body = {0.0, 0.0, wz};
                const double sp = stance > 0 ? 0.95 : 0.0;
                o.stance_prob = {sp, sp, sp, sp};
                return o;
            };
            auto mk_df = [&](double t, int idx, const std::vector<float>& d, const std::vector<uint8_t>& m) {
                DepthFrameView dv{};
                dv.sim_time_s = t;
                dv.step_index = idx;
                dv.depth_m = d.data();
                dv.valid_mask = m.data();
                dv.intrinsics = intr;
                dv.T_body_optical = T_bc;
                return dv;
            };

            // Compact valid 2.0 m bridge -> close observation station [2.60, 0.0] -> L-entry [1.80, -1.60, 0]
            // so C++ CTest exercises the full Relay state machine quickly even under Debug -O0 UBSan.
            const std::string compact_route = R"({
                "frame":"bridge_entrance_x_forward_y_left",
                "start":[-0.8,0,0],
                "layout_error_m":0.06,
                "bounds":[-2.0,-4.0,7.0,2.0],
                "steps":[
                    {"id":"deck","type":"narrow_bridge","next":"weave","direction":1,
                     "entry":[0,0,0],"exit":[2.0,0,0],"width":0.4,"height":0.1},
                    {"id":"weave","type":"l_piles_slalom","next":null,"direction":1,
                     "entry":[2.50,-2.00,0],"exit":[5.65,0.25,90],"pitch":0.9,"diameter":0.1,"height":0.1}
                ],
                "observation_route":[[2.65,0.0],[2.95,-0.55]],
                "staging_distance_m":0.59,
                "occupied":[],
                "no_turn":[[-0.1,-0.3,2.04,0.3]],
                "budget":{"timeout_s":180,"search_s":12,"scan_deg":225,"retries":2,"relocations":3}
            })";
            rr::Manager base_mgr(compact_route, 2);
            double t_obs = 0.0, x_obs = 0.0, y_obs = 0.0, yaw_obs = 0.0;
            {
                double vx = 0.0, vy = 0.0, wz = 0.0;
                MissionOutput out{};
                double prev_bx = -1e9;
                for (int k = 1; k <= 800; ++k) {
                    t_obs = 0.02 * k;
                    const double bx = -0.80 + x_obs;
                    const bool on_deck = (bx >= 0.02 && bx <= 1.98);
                    const double z_low = on_deck ? -0.403 : -0.303;
                    const double z_deck = on_deck ? -0.303 : -0.203;
                    DepthFrameView dv{};
                    const DepthFrameView* df = nullptr;
                    if (k % 4 == 0) {
                        if (std::abs(bx - prev_bx) > 1e-5) {
                            const SynthBox deck{1.00 - bx, -y_obs, z_deck, 1.00, 0.20, 0.0};
                            render_synthetic_scene(intr, T_bc, z_low, {deck}, false, false, dyn_depth, dyn_mask);
                            prev_bx = bx;
                        }
                        dv = mk_df(t_obs, k, dyn_depth, dyn_mask);
                        df = &dv;
                    }
                    auto od = mk_odom(t_obs, x_obs, y_obs, yaw_obs, vx, vy, wz, LegOdomHealth::kHealthy, 4, 0.92);
                    od.pos_odom[2] = on_deck ? 0.403 : 0.303;
                    check(base_mgr.step(t_obs, od, 0.0, stand_q, df, &q_id, out) == Status::kOk, "F1v-C bridge step");
                    vx = out.vx_cmd; vy = out.vy_cmd; wz = out.wz_cmd;
                    if (base_mgr.report().find(R"("phase":"TRANSIT")") != std::string::npos) break;
                    x_obs += 0.02 * vx;
                }
                check(base_mgr.report().find(R"("phase":"TRANSIT")") != std::string::npos, "F1v-C reached TRANSIT");
                for (int k = 1; k <= 600; ++k) {
                    t_obs += 0.02;
                    DepthFrameView dv = mk_df(t_obs, 2000 + k, flat_depth, flat_mask);
                    const DepthFrameView* df = (k % 4 == 0) ? &dv : nullptr;
                    const auto od = mk_odom(t_obs, x_obs, y_obs, yaw_obs, vx, vy, wz, LegOdomHealth::kHealthy, 4, 0.92);
                    check(base_mgr.step(t_obs, od, 0.0, stand_q, df, &q_id, out) == Status::kOk, "F1v-C transit step");
                    vx = out.vx_cmd; vy = out.vy_cmd; wz = out.wz_cmd;
                    if (base_mgr.report().find(R"("phase":"OBSERVE")") != std::string::npos) break;
                    const double cy = std::cos(yaw_obs), sy = std::sin(yaw_obs);
                    x_obs += 0.02 * (cy * vx - sy * vy);
                    y_obs += 0.02 * (sy * vx + cy * vy);
                    yaw_obs = rr::wrap(yaw_obs + 0.02 * wz);
                }
                check(base_mgr.report().find(R"("phase":"OBSERVE")") != std::string::npos, "F1v-C reached OBSERVE");
                const rr::Pose pre_map = base_mgr.transform();
                const rr::Pose body_now{pre_map.to_parent({x_obs, y_obs}), rr::wrap(pre_map.yaw + yaw_obs)};
                const double turn = rr::wrap(std::atan2(-1.60 - body_now.xy.y(), 4.75 - body_now.xy.x()) - body_now.yaw);
                const int turn_steps = std::max(1, static_cast<int>(std::abs(turn) / 0.012) + 1);
                for (int i = 0; i < turn_steps + 5; ++i) {
                    t_obs += 0.02;
                    const double step_wz = (i < turn_steps) ? (turn / (0.02 * turn_steps)) : 0.0;
                    if (i < turn_steps) yaw_obs = rr::wrap(yaw_obs + turn / turn_steps);
                    DepthFrameView dv = mk_df(t_obs, 6700 + i, flat_depth, flat_mask);
                    const DepthFrameView* df = (i % 4 == 0) ? &dv : nullptr;
                    const auto od = mk_odom(t_obs, x_obs, y_obs, yaw_obs, 0.0, 0.0, step_wz, LegOdomHealth::kHealthy, 4, 0.92);
                    check(base_mgr.step(t_obs, od, 0.0, stand_q, df, &q_id, out) == Status::kOk, "F1v-C face corner");
                }
            }
            const rr::Pose pre_map = base_mgr.transform();

            auto run_pause_case = [&](int mode, LegOdomHealth fault_h) {
                // mode: 0 = decoy vanishes after fault, 1 = decoy runs 0.50 m/s after fault, 2 = genuine static full L
                rr::Manager mgr = base_mgr;
                double t = t_obs, x = x_obs, y = y_obs, yaw = yaw_obs;
                double vx = 0.0, vy = 0.0, wz = 0.0;
                MissionOutput out{};
                const double x0 = x, y0 = y;
                bool saw_lock = false, rolled_back_on_fault = false, saw_translation = false;
                int lock_i = -1;
                std::vector<SynthBox> prev_boxes;
                bool has_prev_render = false;
                const int max_i = (mode == 2) ? 280 : 120;
                for (int i = 1; i <= max_i; ++i) {
                    t += 0.02;
                    const rr::XY cur_b = pre_map.to_parent({x, y});
                    const double cur_a = rr::wrap(pre_map.yaw + yaw);
                    const double ca = std::cos(cur_a), sa = std::sin(cur_a);
                    DepthFrameView dv{};
                    const DepthFrameView* df = nullptr;
                    if (i % 2 == 0) {
                        const int j = i / 2 - 1;
                        std::vector<rr::XY> posts = {{2.95, -2.00}, {3.85, -2.00}, {4.75, -2.00}, {5.65, -2.00}};
                        if (mode == 2) {
                            posts.push_back({5.65, -1.10});
                            posts.push_back({5.65, -0.20});
                        } else if (mode == 0) {
                            if (j < 17) posts.push_back({5.65, -1.10});
                        } else {
                            posts.push_back({5.65, -1.10 + 0.50 * 0.04 * std::max(0, j - 17)});
                        }
                        std::vector<SynthBox> boxes;
                        for (const auto& p : posts) {
                            const double lx = ca * (p.x() - cur_b.x()) + sa * (p.y() - cur_b.y());
                            const double ly = -sa * (p.x() - cur_b.x()) + ca * (p.y() - cur_b.y());
                            if (lx > 0.25) boxes.push_back({lx, ly, z_ground + 0.10, 0.045, 0.045, 0.0});
                        }
                        bool same_scene = has_prev_render && boxes.size() == prev_boxes.size();
                        for (std::size_t bi = 0; same_scene && bi < boxes.size(); ++bi) {
                            if (std::abs(boxes[bi].cx - prev_boxes[bi].cx) > 1e-6 ||
                                std::abs(boxes[bi].cy - prev_boxes[bi].cy) > 1e-6) {
                                same_scene = false;
                            }
                        }
                        if (!same_scene) {
                            render_synthetic_scene(intr, T_bc, z_ground, boxes, false, false, dyn_depth, dyn_mask);
                            prev_boxes = boxes;
                            has_prev_render = true;
                        }
                        dv = mk_df(t, 9000 + i, dyn_depth, dyn_mask);
                        df = &dv;
                    }
                    const bool inject = (lock_i > 0 && i == lock_i + 3);
                    const LegOdomHealth h_use = inject ? fault_h : LegOdomHealth::kHealthy;
                    const int st_use = inject ? (fault_h == LegOdomHealth::kAirborne ? 0 : 1) : 4;
                    const double cf_use = inject ? 0.30 : 0.92;
                    const auto od = mk_odom(t, x, y, yaw, vx, vy, wz, h_use, st_use, cf_use);
                    check(mgr.step(t, od, 0.0, stand_q, df, &q_id, out) == Status::kOk, "F1v-C observe/approach step");
                    vx = out.vx_cmd; vy = out.vy_cmd; wz = out.wz_cmd;
                    const std::string rep = mgr.report();
                    if (!saw_lock && rep.find(R"("phase":"APPROACH")") != std::string::npos) {
                        saw_lock = true;
                        lock_i = i;
                    }
                    if (inject) {
                        const bool back_obs = rep.find(R"("phase":"OBSERVE")") != std::string::npos;
                        const bool tf_restored = (mgr.transform().xy - pre_map.xy).norm() < 1e-9 &&
                                                 std::abs(rr::wrap(mgr.transform().yaw - pre_map.yaw)) < 1e-9;
                        rolled_back_on_fault = back_obs && tf_restored;
                    }
                    if (std::abs(vx) > 1e-9 || std::abs(vy) > 1e-9) saw_translation = true;
                    const double cy = std::cos(yaw), sy = std::sin(yaw);
                    x += 0.02 * (cy * vx - sy * vy);
                    y += 0.02 * (sy * vx + cy * vy);
                    yaw = rr::wrap(yaw + 0.02 * wz);
                    if (mode == 2 && rolled_back_on_fault && saw_translation && std::hypot(x - x0, y - y0) > 0.20) {
                        break;
                    }
                }
                const double net_d = std::hypot(x - x0, y - y0);
                check(saw_lock, "F1v-C entered APPROACH before fault");
                check(rolled_back_on_fault, "F1v-C single-tick fault in unmoved APPROACH rolled back to OBSERVE & pre_lock_map");
                if (mode == 2) {
                    check(saw_translation && net_d > 0.20, "F1v-C genuine static L re-locks & translates after single-tick fault");
                } else {
                    check(!saw_translation && net_d < 1e-9, "F1v-C vanished/moving decoy after single-tick fault emits 0 translation");
                }
            };
            run_pause_case(0, LegOdomHealth::kDegraded);
            run_pause_case(0, LegOdomHealth::kAirborne);
            run_pause_case(1, LegOdomHealth::kDegraded);
            run_pause_case(2, LegOdomHealth::kDegraded);
        }
    }

    // Stage 6 Codex final-acceptance regressions:
    // 1) RampStairsSkillFSM separate roll guard (stops before side-edge roll-over while allowing 20-deg pitch)
    {
        RampStairsFsmConfig rcfg{};
        rcfg.target_type = ObstacleType::kRamp;
        RampStairsSkillFSM rfsm(rcfg);
        LegOdomState od{};
        od.sim_time_s = 0.02;
        od.initialized = true;
        od.health = LegOdomHealth::kHealthy;
        od.confidence = 0.92;
        od.active_stance_legs = 4;
        od.stance_prob = {0.95, 0.95, 0.95, 0.95};
        const std::array<double, 12> stand_q = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        // Pure 20-deg pitch (0.35 rad) is allowed on ramp
        const double half_p = 0.5 * 0.35;
        od.quat_odom_body_wxyz = {std::cos(half_p), 0.0, std::sin(half_p), 0.0};
        RampStairsFsmOutput rout{};
        check(rfsm.step(0.02, od, 0.0, stand_q, nullptr, rout) == Status::kOk &&
              rout.state != BridgeFsmState::kHold,
              "Stage6 RampStairsSkillFSM allows 20-deg longitudinal pitch on ramp");
        // Pure 23-deg roll (0.40 rad < 0.68 rad total tilt!) MUST trigger kTiltExceeded
        const double half_r = 0.5 * 0.40;
        od.sim_time_s = 0.04;
        od.quat_odom_body_wxyz = {std::cos(half_r), std::sin(half_r), 0.0, 0.0};
        check(rfsm.step(0.04, od, 0.0, stand_q, nullptr, rout) == Status::kOk &&
              rout.state == BridgeFsmState::kHold &&
              rout.hold_reason == BridgeHoldReason::kTiltExceeded,
              "Stage6 RampStairsSkillFSM roll guard stops side-edge roll > 0.36 rad");
    }

    // 2) ExtObstacleDetector gap threshold honesty: 10 real drop points never fabricate high thresholds (35/99)
    {
        CameraIntrinsics intr = make_d435i_default_intrinsics(424, 240, 58.0);
        CameraExtrinsics ext = make_d435i_default_extrinsics();
        std::array<double, 16> T_bc{};
        check(extrinsics_to_T_body_optical(ext, T_bc) == Status::kOk, "Stage6 gap honesty extrinsics");
        const int32_t W = intr.width, H = intr.height;
        std::vector<float> depth(static_cast<std::size_t>(W * H), std::numeric_limits<float>::quiet_NaN());
        std::vector<uint8_t> mask(static_cast<std::size_t>(W * H), 0U);
        const std::array<double, 4> tilt = {1.0, 0.0, 0.0, 0.0};
        const double cam_x = ext.mount_pos_body_m[0], cam_z = ext.mount_pos_body_m[2];
        const double pitch_rad = ext.pitch_down_deg * (3.14159265358979323846 / 180.0);
        const double cp = std::cos(pitch_rad), sp = std::sin(pitch_rad);
        int32_t injected_gap_pts = 0;
        for (int32_t v = 0; v < H; ++v) {
            for (int32_t u = 0; u < W; ++u) {
                const double yc = (static_cast<double>(v) - intr.cy) / intr.fy;
                const double xc = (static_cast<double>(u) - intr.cx) / intr.fx;
                const double dx = -sp * yc + cp;
                const double dy = -xc;
                const double dz = -cp * yc - sp;
                if (dz >= -1e-4) continue;
                const double t_deck = (-0.303 - cam_z) / dz;
                const double px_d = cam_x + t_deck * dx;
                const double py_d = t_deck * dy;
                double t_hit = -1.0;
                if (t_deck >= 0.28 && t_deck <= 3.50 && px_d >= 0.85 && px_d <= 1.80 && std::abs(py_d) <= 0.40) {
                    t_hit = t_deck;
                } else {
                    const double t_low = (-0.663 - cam_z) / dz;
                    const double px_l = cam_x + t_low * dx;
                    const double py_l = t_low * dy;
                    if (t_low >= 0.28 && t_low <= 3.50) {
                        if (px_l >= 0.52 && px_l <= 0.84 && std::abs(py_l) <= 0.25) {
                            if (injected_gap_pts < 10 && (u % 11 == 0) && (v % 3 == 0)) {
                                t_hit = t_low;
                                ++injected_gap_pts;
                            }
                        } else if (px_l > 1.85 || std::abs(py_l) > 0.45) {
                            t_hit = t_low;
                        }
                    }
                }
                if (t_hit > 0.0) {
                    const std::size_t idx = static_cast<std::size_t>(v * W + u);
                    depth[idx] = static_cast<float>(t_hit);
                    mask[idx] = 1U;
                }
            }
        }
        DepthFrameView fv{};
        fv.sim_time_s = 1.0;
        fv.step_index = 1;
        fv.depth_m = depth.data();
        fv.valid_mask = mask.data();
        fv.intrinsics = intr;
        fv.T_body_optical = T_bc;
        ExtObstacleDetectorConfig ecfg3{};
        ecfg3.gap_min_pierce_rays = 3;
        ExtObstacleDetector det3(ecfg3);
        ExtObstacleDetectionResult res3{};
        check(det3.detect(ObstacleType::kPlatformGap, fv, tilt, res3) == Status::kOk,
              "Stage6 gap honesty det3 ok");
        check(res3.verdict == EvidenceStatus::kPass && res3.positive_ray_count <= 10,
              "Stage6 gap honesty passes default threshold 3 with honest ray count <= 10");

        ExtObstacleDetectorConfig ecfg35{};
        ecfg35.gap_min_pierce_rays = 35;
        ExtObstacleDetector det35(ecfg35);
        ExtObstacleDetectionResult res35{};
        check(det35.detect(ObstacleType::kPlatformGap, fv, tilt, res35) == Status::kOk,
              "Stage6 gap honesty det35 ok");
        check(res35.verdict == EvidenceStatus::kReject && res35.positive_ray_count < 35,
              "Stage6 gap honesty rejects threshold 35 without fabricating positive_ray_count=35");
    }
}

void test_obstacle_relocalizer_observable_dofs_and_gates() {
    using namespace quad_nav_core;
    constexpr double kDeg = 3.14159265358979323846 / 180.0;

    auto make_healthy_odom = [](double ox, double oy, double oyaw, double vx = 0.0, double wz = 0.0,
                                double pitch = 0.0) {
        LegOdomState od{};
        od.sim_time_s = 1.0;
        od.initialized = true;
        od.health = LegOdomHealth::kHealthy;
        od.confidence = 0.95;
        od.active_stance_legs = 4;
        od.pos_odom = {ox, oy, 0.306};
        const double cy = std::cos(0.5 * oyaw), sy = std::sin(0.5 * oyaw);
        const double cp = std::cos(0.5 * pitch), sp = std::sin(0.5 * pitch);
        od.quat_odom_body_wxyz = {cy * cp, -sy * sp, cy * sp, sy * cp};
        od.vel_body = {vx, 0.0, 0.0};
        od.ang_vel_body = {0.0, 0.0, wz};
        return od;
    };

    // 1. Full 3-DOF relocalization pulls back large drift (+25 cm, -18 cm, +16 deg) in 3 consistent frames
    {
        ObstacleRelocalizer reloc;
        reloc.reset(Pose2D{0.55, 2.00, 180.0 * kDeg});
        const double drift_yaw = 16.0 * kDeg;
        LegOdomState od = make_healthy_odom(0.25, -0.18, drift_yaw);
        const double c = std::cos(drift_yaw), s = std::sin(drift_yaw);
        const Pose2D feat_o{0.25 + c * 1.05, -0.18 + s * 1.05, drift_yaw};
        const Pose2D prior_m{-0.50, 2.00, 180.0 * kDeg};

        ObstacleRelocResult res{};
        for (int k = 0; k < 3; ++k) {
            ObstacleRelocObservation obs{};
            obs.sim_time_s = 1.00 + 0.04 * k;
            od.sim_time_s = obs.sim_time_s;
            obs.landmark_id = 1;
            obs.dof_mode = RelocDofMode::kFull3Dof;
            obs.feature_odom = feat_o;
            obs.prior_map = prior_m;
            obs.det_confidence = 0.92;
            obs.fit_rms_m = 0.008;
            check(reloc.observe(obs, od, res) == Status::kOk, "Reloc 3-DOF observe ok");
            if (k < 2) {
                check(!res.applied && res.status == RelocStatus::kVoting,
                      "Reloc 3-DOF waits for 3 consistent frames before committing");
            }
        }
        check(res.applied && res.status == RelocStatus::kAccepted,
              "Reloc 3-DOF accepts on 3rd consistent healthy low-speed frame");
        check(std::hypot(res.map_body.x - 0.55, res.map_body.y - 2.00) < 1e-6,
              "Reloc 3-DOF recovers exact true robot XY under +25cm/-18cm/+16deg drift");
        const double yaw_err = std::abs(std::atan2(std::sin(res.map_body.yaw - 180.0 * kDeg),
                                                   std::cos(res.map_body.yaw - 180.0 * kDeg)));
        check(yaw_err < 1e-6, "Reloc 3-DOF recovers exact true robot yaw under +16deg drift");
    }

    // 2. Strict Observable 2-DOF Projection (longitudinal + yaw): unobserved transverse axis MUST NOT move!
    {
        ObstacleRelocalizer reloc;
        reloc.reset(Pose2D{2.35, 2.15, 192.0 * kDeg});
        LegOdomState od = make_healthy_odom(0.0, 0.0, 0.0);
        const Pose2D feat_o{0.96, 0.18, 0.0};
        const Pose2D prior_m{1.24, 2.00, 180.0 * kDeg};

        ObstacleRelocResult res{};
        for (int k = 0; k < 3; ++k) {
            ObstacleRelocObservation obs{};
            obs.sim_time_s = 2.00 + 0.04 * k;
            od.sim_time_s = obs.sim_time_s;
            obs.landmark_id = 6;
            obs.dof_mode = RelocDofMode::kLonAndYaw2Dof;
            obs.feature_odom = feat_o;
            obs.prior_map = prior_m;
            obs.det_confidence = 0.85;
            check(reloc.observe(obs, od, res) == Status::kOk, "Reloc 2-DOF observe ok");
        }
        check(res.applied && res.dof_mode == RelocDofMode::kLonAndYaw2Dof,
              "Reloc 2-DOF applied cleanly");
        check(std::abs(res.map_body.x - 2.20) < 1e-6,
              "Reloc 2-DOF corrects longitudinal normal distance exactly to x=2.20m");
        check(std::abs(res.map_body.y - 2.15) < 1e-9,
              "Reloc 2-DOF preserves unobserved transverse coordinate y=2.15m verbatim (zero fabrication!)");
        const double yaw_err = std::abs(std::atan2(std::sin(res.map_body.yaw - 180.0 * kDeg),
                                                   std::cos(res.map_body.yaw - 180.0 * kDeg)));
        check(yaw_err < 1e-6, "Reloc 2-DOF corrects yaw exactly to 180 deg");
    }

    // 3. Negative safety gates: degraded odom, high speed, high tilt, jittering frames, wrong sector
    {
        ObstacleRelocalizer reloc;
        reloc.reset(Pose2D{0.55, 2.00, 180.0 * kDeg});
        const Pose2D prior_m{-0.50, 2.00, 180.0 * kDeg};
        ObstacleRelocObservation obs{};
        obs.sim_time_s = 3.00;
        obs.landmark_id = 1;
        obs.dof_mode = RelocDofMode::kFull3Dof;
        obs.feature_odom = {1.15, 0.05, 5.0 * kDeg};
        obs.prior_map = prior_m;
        obs.det_confidence = 0.90;

        ObstacleRelocResult res{};
        LegOdomState od_deg = make_healthy_odom(0.0, 0.0, 0.0);
        od_deg.sim_time_s = obs.sim_time_s;
        od_deg.health = LegOdomHealth::kDegraded;
        check(reloc.observe(obs, od_deg, res) == Status::kOk &&
                  res.status == RelocStatus::kRejectedOdomUnhealthy && !res.applied,
              "Reloc strictly rejects kDegraded odom");

        LegOdomState od_fast = make_healthy_odom(0.0, 0.0, 0.0, 0.45, 0.0);
        obs.sim_time_s = 3.04;
        od_fast.sim_time_s = obs.sim_time_s;
        check(reloc.observe(obs, od_fast, res) == Status::kOk &&
                  res.status == RelocStatus::kRejectedHighSpeed && !res.applied,
              "Reloc strictly rejects high linear speed");

        LegOdomState od_tilt = make_healthy_odom(0.0, 0.0, 0.0, 0.0, 0.0, 0.35);
        obs.sim_time_s = 3.08;
        od_tilt.sim_time_s = obs.sim_time_s;
        check(reloc.observe(obs, od_tilt, res) == Status::kOk &&
                  res.status == RelocStatus::kRejectedHighTilt && !res.applied,
              "Reloc strictly rejects high body tilt");

        LegOdomState od_ok = make_healthy_odom(0.0, 0.0, 0.0);
        ObstacleRelocObservation obs_rev = obs;
        obs_rev.sim_time_s = 3.12;
        od_ok.sim_time_s = obs_rev.sim_time_s;
        obs_rev.feature_odom = {1.05, 0.0, 35.0 * kDeg};
        check(reloc.observe(obs_rev, od_ok, res) == Status::kOk &&
                  res.status == RelocStatus::kRejectedPriorSector && !res.applied,
              "Reloc strictly rejects >22 deg wrong-sector obstacle");

        // Future timestamp (synthetic t + 10ms ahead of odom) MUST be rejected!
        {
            ObstacleRelocObservation obs_fut = obs;
            obs_fut.sim_time_s = od_ok.sim_time_s + 0.01;
            obs_fut.feature_odom = {1.05, 0.0, 0.0};
            check(reloc.observe(obs_fut, od_ok, res) == Status::kOk &&
                      res.status == RelocStatus::kRejectedDuplicateStamp && !res.applied,
                  "Reloc strictly rejects synthetic future observation timestamp");
        }

        // Gate 0 strict clock validation: zero, negative, NaN, and +Inf odom/obs timestamps MUST all be rejected!
        {
            const double bad_clocks[] = {
                0.0,
                -1.0,
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::infinity(),
            };
            for (double bad_t : bad_clocks) {
                ObstacleRelocalizer r_bad;
                r_bad.reset(Pose2D{0.0, 0.0, 0.0});
                ObstacleRelocResult rb{};
                for (int k = 1; k <= 3; ++k) {
                    LegOdomState od_bad = make_healthy_odom(0.0, 0.0, 0.0);
                    od_bad.sim_time_s = bad_t;
                    ObstacleRelocObservation ob{};
                    ob.sim_time_s = 0.01 * k;
                    ob.landmark_id = 2;
                    ob.dof_mode = RelocDofMode::kFull3Dof;
                    ob.feature_odom = Pose2D{0.80, 0.0, 0.0};
                    ob.prior_map = Pose2D{1.00, 0.0, 0.0};
                    ob.det_confidence = 0.95;
                    check(r_bad.observe(ob, od_bad, rb) == Status::kOk &&
                              rb.status == RelocStatus::kRejectedOdomUnhealthy && !rb.applied,
                          "Reloc Gate 0 rejects zero/negative/non-finite odom timestamp");
                }
                check(r_bad.applied_count() == 0 && std::abs(r_bad.T_map_odom().x) < 1e-12,
                      "Reloc Gate 0 bad odom clock leaves applied_count and T_map_odom unchanged");

                // Bad observation timestamp with valid positive odom clock
                r_bad.reset(Pose2D{0.0, 0.0, 0.0});
                LegOdomState od_pos = make_healthy_odom(0.0, 0.0, 0.0);
                od_pos.sim_time_s = 1.0;
                ObstacleRelocObservation ob_bad{};
                ob_bad.sim_time_s = bad_t;
                ob_bad.landmark_id = 2;
                ob_bad.dof_mode = RelocDofMode::kFull3Dof;
                ob_bad.feature_odom = Pose2D{0.80, 0.0, 0.0};
                ob_bad.prior_map = Pose2D{1.00, 0.0, 0.0};
                ob_bad.det_confidence = 0.95;
                check(r_bad.observe(ob_bad, od_pos, rb) == Status::kOk &&
                          rb.status == RelocStatus::kRejectedDuplicateStamp && !rb.applied,
                      "Reloc Gate 0 rejects zero/negative/non-finite observation timestamp");
                check(r_bad.applied_count() == 0 && std::abs(r_bad.T_map_odom().x) < 1e-12,
                      "Reloc Gate 0 bad obs clock leaves applied_count and T_map_odom unchanged");
            }

            // Gate 0 strict zero-tolerance future & sub-millisecond / same-odom-tick multi-vote rejection
            {
                const double future_deltas[] = {1e-2, 1.01e-6, 1e-6, 2e-7};
                for (double dt_f : future_deltas) {
                    ObstacleRelocalizer r_fut;
                    r_fut.reset(Pose2D{0.08, -0.02, 0.0});
                    ObstacleRelocResult rf{};
                    for (int k = 1; k <= 3; ++k) {
                        const double od_t = 1.0 + 0.04 * k;
                        LegOdomState od_f = make_healthy_odom(0.0, 0.0, 0.0);
                        od_f.sim_time_s = od_t;
                        ObstacleRelocObservation ob_f{};
                        ob_f.sim_time_s = od_t + dt_f;
                        ob_f.landmark_id = 3;
                        ob_f.dof_mode = RelocDofMode::kFull3Dof;
                        ob_f.feature_odom = Pose2D{0.80, 0.0, 0.0};
                        ob_f.prior_map = Pose2D{1.08, -0.02, 0.0};
                        ob_f.det_confidence = 0.95;
                        check(r_fut.observe(ob_f, od_f, rf) == Status::kOk &&
                                  rf.status == RelocStatus::kRejectedDuplicateStamp && !rf.applied,
                              "Reloc Gate 0 strictly rejects sub-microsecond future observation stamp");
                    }
                    check(r_fut.applied_count() == 0 && std::abs(r_fut.T_map_odom().x - 0.08) < 1e-12,
                          "Reloc Gate 0 future obs leaves applied_count and T_map_odom unchanged");
                }

                // Fixed odom tick t=1.0 with sub-microsecond future stamps (1.00000025/50/75) AND
                // sub-millisecond non-future stamps (0.99999925/50/75) must both yield 0 commits.
                const double same_odom_sets[2][3] = {
                    {1.00000025, 1.00000050, 1.00000075},
                    {0.99999925, 0.99999950, 0.99999975},
                };
                for (int si = 0; si < 2; ++si) {
                    ObstacleRelocalizer r_so;
                    r_so.reset(Pose2D{0.08, -0.02, 0.0});
                    ObstacleRelocResult rso{};
                    LegOdomState od_so = make_healthy_odom(0.0, 0.0, 0.0);
                    od_so.sim_time_s = 1.0;
                    for (int k = 0; k < 3; ++k) {
                        ObstacleRelocObservation ob_so{};
                        ob_so.sim_time_s = same_odom_sets[si][k];
                        ob_so.landmark_id = 3;
                        ob_so.dof_mode = RelocDofMode::kFull3Dof;
                        ob_so.feature_odom = Pose2D{0.80, 0.0, 0.0};
                        ob_so.prior_map = Pose2D{1.08, -0.02, 0.0};
                        ob_so.det_confidence = 0.95;
                        check(r_so.observe(ob_so, od_so, rso) == Status::kOk && !rso.applied,
                              "Reloc Gate 0 rejects same-odom-tick sub-ms multi-votes");
                    }
                    check(r_so.applied_count() == 0 && std::abs(r_so.T_map_odom().x - 0.08) < 1e-12,
                          "Reloc Gate 0 same-odom-tick multi-vote leaves T_map_odom unchanged");
                }
            }
        }

        for (int k = 0; k < 5; ++k) {
            ObstacleRelocObservation oj = obs;
            oj.sim_time_s = 3.20 + 0.04 * k;
            od_ok.sim_time_s = oj.sim_time_s;
            oj.feature_odom = {1.05 + (k % 2 == 0 ? 0.0 : 0.12), 0.0, 0.0};
            check(reloc.observe(oj, od_ok, res) == Status::kOk && !res.applied,
                  "Reloc strictly rejects jittering inconsistent frames");
        }
    }

    // 3b. Strict 2-DOF multi-frame commit under robot motion + yaw jitter MUST keep 0.000 mm transverse leak!
    {
        ObstacleRelocalizer reloc;
        reloc.reset(Pose2D{2.35, 2.15, 192.0 * kDeg});
        const Pose2D prior_m{1.24, 2.00, 180.0 * kDeg};
        ObstacleRelocResult res{};
        LegOdomState od_last{};
        Pose2D body_before_last{};
        for (int k = 0; k < 3; ++k) {
            const double t_s = 5.0 + 0.60 * k;
            const double ox = 0.09 * k;
            const double oy = 0.03 * k;
            const double oyaw = (k == 1 ? 1.5 : (k == 2 ? -1.0 : 0.0)) * kDeg;
            LegOdomState od = make_healthy_odom(ox, oy, oyaw, 0.15, 0.0);
            od.sim_time_s = t_s;
            od_last = od;
            // Compute body_old at this odom pose before commit
            const Pose2D Tcur = reloc.T_map_odom();
            const double c = std::cos(Tcur.yaw), s = std::sin(Tcur.yaw);
            body_before_last = Pose2D{Tcur.x + c * ox - s * oy, Tcur.y + s * ox + c * oy, Tcur.yaw + oyaw};

            ObstacleRelocObservation obs{};
            obs.sim_time_s = t_s;
            obs.landmark_id = 6;
            obs.dof_mode = RelocDofMode::kLonAndYaw2Dof;
            obs.feature_odom = Pose2D{0.96, 0.18 + 0.04 * k, 0.0};
            obs.prior_map = prior_m;
            obs.det_confidence = 0.88;
            check(reloc.observe(obs, od, res) == Status::kOk, "Reloc 2-DOF moving observe ok");
        }
        check(res.applied && res.dof_mode == RelocDofMode::kLonAndYaw2Dof,
              "Reloc 2-DOF moving commits on 3rd frame");
        check(std::abs(res.map_body.y - body_before_last.y) < 1e-9,
              "Reloc 2-DOF moving commit has exact 0.000 mm transverse leak");
        (void)od_last;
    }

#ifdef QUAD_NAV_CORE_HAS_C_API
    // 4. C API round-trip & struct_size validation
    {
        check(quad_nav_obstacle_reloc_config_size() == sizeof(qnc_obstacle_reloc_config_t),
              "C API reloc config size");
        check(quad_nav_obstacle_reloc_obs_size() == sizeof(qnc_obstacle_reloc_obs_t),
              "C API reloc obs size");
        check(quad_nav_obstacle_reloc_result_size() == sizeof(qnc_obstacle_reloc_result_t),
              "C API reloc result size");
        qnc_obstacle_reloc_config_t cfg{};
        qnc_default_obstacle_reloc_config(&cfg);
        qnc_obstacle_relocalizer_t* h = qnc_obstacle_relocalizer_create(&cfg);
        check(h != nullptr, "C API reloc create ok");
        qnc_obstacle_relocalizer_reset(h, 0.55, 2.00, 180.0 * kDeg);

        qnc_leg_odom_state_t od{};
        od.struct_size = static_cast<uint32_t>(sizeof(qnc_leg_odom_state_t));
        od.sim_time_s = 1.0;
        od.initialized = 1;
        od.health = static_cast<int32_t>(LegOdomHealth::kHealthy);
        od.confidence = 0.95;
        od.active_stance_legs = 4;
        od.pos_odom[0] = 0.15;
        od.pos_odom[1] = -0.10;
        od.pos_odom[2] = 0.306;
        const double dy = 12.0 * kDeg;
        od.quat_odom_body_wxyz[0] = std::cos(0.5 * dy);
        od.quat_odom_body_wxyz[3] = std::sin(0.5 * dy);

        qnc_obstacle_reloc_obs_t obs{};
        obs.struct_size = static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_obs_t));
        obs.landmark_id = 1;
        obs.dof_mode = 0;
        obs.feature_odom[0] = 0.15 + std::cos(dy) * 1.05;
        obs.feature_odom[1] = -0.10 + std::sin(dy) * 1.05;
        obs.feature_odom[2] = dy;
        obs.prior_map[0] = -0.50;
        obs.prior_map[1] = 2.00;
        obs.prior_map[2] = 180.0 * kDeg;
        obs.det_confidence = 0.92;
        obs.fit_rms_m = 0.005;

        qnc_obstacle_reloc_result_t res{};
        res.struct_size = static_cast<uint32_t>(sizeof(qnc_obstacle_reloc_result_t));
        for (int k = 0; k < 3; ++k) {
            obs.sim_time_s = 1.0 + 0.04 * k;
            od.sim_time_s = obs.sim_time_s;
            check(qnc_obstacle_relocalizer_observe(h, &obs, &od, &res) == static_cast<int32_t>(Status::kOk),
                  "C API reloc observe ok");
        }
        check(res.applied == 1 && std::hypot(res.map_body[0] - 0.55, res.map_body[1] - 2.00) < 1e-6,
              "C API reloc commits 3-DOF fix cleanly");
        qnc_obstacle_relocalizer_destroy(h);
    }
#endif
}

void test_v3_hardening_regressions() {
    // 1. PoleSlalomSkillFSM monotone Bezier short-entry clamp guard (0.08 < L < 0.08889 m)
    // Previously caused std::clamp(0.38*L, 0.04, 0.45*L) lo > hi UB (SIGABRT with _GLIBCXX_ASSERTIONS).
    {
        const std::array<std::pair<double, double>, 3> cases = {{
            {0.085, 0.050},
            {0.081, 0.080},
            {0.0805, -0.060},
        }};
        for (const auto& c : cases) {
            PoleSlalomFsmConfig cfg{};
            cfg.curve_mode = PoleSlalomCurveMode::kTightTangent;
            cfg.tight_monotone_entry = true;
            cfg.tight_circle_a_ecc_m = 0.085;
            cfg.tight_circle_b_ecc_m = 0.085;
            cfg.tight_pole_radius_m = 0.404;
            cfg.tight_corner_radius_m = 0.415;
            cfg.tight_exit_realign_enabled = false;
            PoleSlalomSkillFSM fsm;
            check(fsm.configure(cfg) == Status::kOk, "V3 short-entry pole FSM configure ok");

            LegOdomState odom{};
            odom.initialized = true;
            odom.health = LegOdomHealth::kHealthy;
            odom.confidence = 0.95;
            odom.active_stance_legs = 4;
            odom.pos_odom = {-c.first, c.second, 0.30};
            odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};

            PoleSlalomDetectionResult det{};
            det.verdict = EvidenceStatus::kPass;
            det.num_poles = 4;
            det.l_graph_valid = true;
            det.confidence = 0.95;
            const std::array<double, 4> px_map = {0.45, 1.35, 2.25, 3.15};
            for (int i = 0; i < 4; ++i) {
                auto& pole = det.poles[static_cast<std::size_t>(i)];
                pole.valid = true;
                pole.center_bg = {px_map[static_cast<std::size_t>(i)] + c.first, -c.second};
                pole.radius_m = 0.05;
                pole.height_m = 0.25;
            }
            const std::array<double, kNumJoints> q_stand = {
                0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
            PoleSlalomFsmOutput out{};
            for (int k = 0; k < 2; ++k) {
                const double t_s = 0.02 * static_cast<double>(k + 1);
                odom.sim_time_s = t_s;
                det.sim_time_s = t_s;
                det.is_duplicate_frame = false;
                check(fsm.step(t_s, odom, 0.0, q_stand, &det, out) == Status::kOk,
                      "V3 short-entry monotone Bezier step succeeds without clamp UB");
            }
            check(out.state == BridgeFsmState::kCross && fsm.has_active_path() &&
                      fsm.active_path().points.size() >= 10,
                  "V3 short-entry builds valid monotone cross path");
            check(std::isfinite(out.vx_cmd) && std::isfinite(out.vy_cmd) && std::isfinite(out.wz_cmd),
                  "V3 short-entry outputs finite commands");
        }
    }

    // 2. RampStairsSkillFSM elevated deck-end overshoot guard (prevents creeping off platform_09 edge
    // when crest_leveled_ latches late after upstream drift).
    {
        RampStairsFsmConfig rcfg{};
        rcfg.target_type = ObstacleType::kRamp;
        rcfg.expect_descending = false;
        rcfg.min_lock_votes = 2;
        rcfg.nominal_length_m = 1.60;
        rcfg.exit_clear_extra_m = 0.52;
        RampStairsSkillFSM rfsm;
        check(rfsm.configure(rcfg) == Status::kOk, "V3 ramp deck-end guard configure ok");

        const std::array<double, kNumJoints> q_stand = {
            0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44};
        LegOdomState odom{};
        odom.initialized = true;
        odom.health = LegOdomHealth::kHealthy;
        odom.confidence = 0.95;
        odom.active_stance_legs = 4;
        odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};

        RampStairsDetectionResult det{};
        det.verdict = EvidenceStatus::kPass;
        det.detected_type = ObstacleType::kRamp;
        det.is_descending = false;
        det.confidence = 0.95;
        det.slope_deg = 20.0;
        det.axis_yaw_bg = 0.0;
        det.entrance_bg = {0.55, 0.0, 0.0};
        det.visible_length_m = 1.60;

        RampStairsFsmOutput out{};
        double t_s = 0.02;
        // Lock ramp at x=0.0
        for (int k = 0; k < 2; ++k) {
            odom.sim_time_s = t_s;
            odom.pos_odom = {0.0, 0.0, 0.30};
            det.sim_time_s = t_s;
            det.is_duplicate_frame = false;
            check(rfsm.step(t_s, odom, 0.0, q_stand, &det, out) == Status::kOk, "V3 ramp lock step ok");
            t_s += 0.02;
        }
        // Advance through approach/align into climbing ramp (nose up => pitch = -0.25 rad)
        const double pitch_up = -0.25;
        for (int k = 0; k < 30; ++k) {
            odom.sim_time_s = t_s;
            const double x = 0.25 + 0.07 * static_cast<double>(k);
            odom.pos_odom = {x, 0.0, 0.30 + std::max(0.0, x - 0.55) * 0.32};
            if (x > 0.70 && x < 2.10) {
                odom.quat_odom_body_wxyz = {std::cos(0.5 * pitch_up), 0.0, std::sin(0.5 * pitch_up), 0.0};
            } else {
                odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
            }
            check(rfsm.step(t_s, odom, 0.0, q_stand, nullptr, out) == Status::kOk, "V3 ramp climb step ok");
            t_s += 0.02;
            if (out.state == BridgeFsmState::kCross && x >= 2.05) {
                break;
            }
        }
        // Level out at crest (x=2.45) so crest_leveled_ latches, then advance 0.28 m flat on deck
        // (past V2 0.27 m post-crest threshold): must command exact zero velocity and settle safely.
        odom.quat_odom_body_wxyz = {1.0, 0.0, 0.0, 0.0};
        odom.vel_body = {0.20, 0.0, 0.0};
        odom.pos_odom = {2.45, 0.0, 0.90};
        for (int k = 0; k < 3; ++k) {
            odom.sim_time_s = t_s;
            check(rfsm.step(t_s, odom, 0.0, q_stand, nullptr, out) == Status::kOk, "V3 ramp crest level ok");
            t_s += 0.02;
        }
        odom.vel_body = {0.0, 0.0, 0.0};
        odom.pos_odom = {2.73, 0.0, 0.90};  // +0.28 m past crest_level_s_ (>= 0.27 m V2 stop)
        for (int k = 0; k < 8; ++k) {
            odom.sim_time_s = t_s;
            check(rfsm.step(t_s, odom, 0.0, q_stand, nullptr, out) == Status::kOk, "V3 ramp deck stop step ok");
            t_s += 0.02;
        }
        check(out.vx_cmd == 0.0 && out.vy_cmd == 0.0 && out.wz_cmd == 0.0,
              "V3 ramp post-crest V2 stop commands zero velocity before cliff");
        check(out.skill_completed, "V3 ramp post-crest V2 stop completes safely on elevated deck");
    }
}

}  // namespace

int main() {
    test_v3_hardening_regressions();
    test_stage7_relay_and_anticrowd();
    test_obstacle_relocalizer_observable_dofs_and_gates();
    test_validation_and_stream_monotonicity();
    test_gravity_alignment_yaw_invariance();
    test_voxel_overflow_and_lower_bound();
    test_synthetic_flat_ground_and_blind_zone();
    test_stage2_kinematics_and_finite_diff();
    test_stage2_leg_odom_static_airborne_and_faults();
    test_stage3_path_generator_and_tracker();
    test_stage3_support_and_input_safety();
    test_stage4_bridge_detector_and_track_bank();
    test_stage5_bridge_fsm_and_c_abi_v6();
    test_codex_hardening_regressions();
    test_stage6_detectors_skills_mission_and_abi_v8();

    if (g_failures == 0) {
        std::cout << "[PASS] All quad_nav_core C++ unit tests passed!\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "[FAIL] " << g_failures << " assertion(s) failed.\n";
    return EXIT_FAILURE;
}
