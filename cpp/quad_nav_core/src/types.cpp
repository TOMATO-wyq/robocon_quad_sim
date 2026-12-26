#include "quad_nav_core/types.hpp"

#include <algorithm>
#include <cmath>

namespace quad_nav_core {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

inline bool is_finite_double(double v) noexcept { return std::isfinite(v); }
inline bool is_finite_float(float v) noexcept { return std::isfinite(v); }

template <std::size_t N>
inline bool all_finite(const std::array<double, N>& arr) noexcept {
    for (double v : arr) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

template <std::size_t N>
inline bool all_finite(const std::array<float, N>& arr) noexcept {
    for (float v : arr) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

}  // namespace

const char* status_to_string(Status status) noexcept {
    switch (status) {
        case Status::kOk:
            return "OK";
        case Status::kInvalidArgument:
            return "INVALID_ARGUMENT";
        case Status::kNonFiniteValue:
            return "NON_FINITE_VALUE";
        case Status::kInvalidQuaternion:
            return "INVALID_QUATERNION";
        case Status::kInvalidTransform:
            return "INVALID_TRANSFORM";
        case Status::kInvalidIntrinsics:
            return "INVALID_INTRINSICS";
        case Status::kNonMonotonicTimestamp:
            return "NON_MONOTONIC_TIMESTAMP";
        case Status::kTimestampMismatch:
            return "TIMESTAMP_MISMATCH";
        case Status::kDuplicateDepthTimestamp:
            return "DUPLICATE_DEPTH_TIMESTAMP";
        case Status::kInvalidJointData:
            return "INVALID_JOINT_DATA";
        case Status::kInvalidDepthBuffer:
            return "INVALID_DEPTH_BUFFER";
        case Status::kOutputBufferTooSmall:
            return "OUTPUT_BUFFER_TOO_SMALL";
        default:
            return "UNKNOWN_STATUS";
    }
}

CameraIntrinsics make_d435i_default_intrinsics(
    int32_t width, int32_t height, double fovy_deg) noexcept {
    CameraIntrinsics intr{};
    intr.width = width;
    intr.height = height;
    const double fovy_rad = fovy_deg * kDegToRad;
    const double fy = (static_cast<double>(height) * 0.5) / std::tan(fovy_rad * 0.5);
    intr.fx = fy;
    intr.fy = fy;
    intr.cx = static_cast<double>(width - 1) * 0.5;
    intr.cy = static_cast<double>(height - 1) * 0.5;
    return intr;
}

CameraExtrinsics make_d435i_default_extrinsics() noexcept {
    CameraExtrinsics ext{};
    ext.mount_pos_body_m = {0.2800, 0.0, 0.1050};
    ext.roll_deg = 0.0;
    ext.pitch_down_deg = 20.0;
    ext.yaw_deg = 0.0;
    return ext;
}

Status extrinsics_to_T_body_optical(
    const CameraExtrinsics& ext,
    std::array<double, 16>& T_body_optical_out) noexcept {
    if (!all_finite(ext.mount_pos_body_m) ||
        !is_finite_double(ext.roll_deg) ||
        !is_finite_double(ext.pitch_down_deg) ||
        !is_finite_double(ext.yaw_deg)) {
        return Status::kNonFiniteValue;
    }

    const double r = ext.roll_deg * kDegToRad;
    const double p = ext.pitch_down_deg * kDegToRad;
    const double y = ext.yaw_deg * kDegToRad;

    const double cr = std::cos(r), sr = std::sin(r);
    const double cp = std::cos(p), sp = std::sin(p);
    const double cy = std::cos(y), sy = std::sin(y);

    // R_body_mount = Rz(yaw) * Ry(pitch_down) * Rx(roll)
    const double r00 = cy * cp;
    const double r01 = cy * sp * sr - sy * cr;
    const double r02 = cy * sp * cr + sy * sr;

    const double r10 = sy * cp;
    const double r11 = sy * sp * sr + cy * cr;
    const double r12 = sy * sp * cr - cy * sr;

    const double r20 = -sp;
    const double r21 = cp * sr;
    const double r22 = cp * cr;

    // R_mount_from_optical = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    // R_body_optical = R_body_mount * R_mount_from_optical
    // col0 = -col1(R_bm), col1 = -col2(R_bm), col2 = col0(R_bm)
    T_body_optical_out = {
        -r01, -r02, r00, ext.mount_pos_body_m[0],
        -r11, -r12, r10, ext.mount_pos_body_m[1],
        -r21, -r22, r20, ext.mount_pos_body_m[2],
         0.0,  0.0, 0.0, 1.0,
    };
    return Status::kOk;
}

Status rotation_matrix_to_quat_xyzw(
    const std::array<double, 9>& R,
    std::array<double, 4>& quat_xyzw_out) noexcept {
    if (!all_finite(R)) {
        return Status::kNonFiniteValue;
    }
    const double m00 = R[0], m01 = R[1], m02 = R[2];
    const double m10 = R[3], m11 = R[4], m12 = R[5];
    const double m20 = R[6], m21 = R[7], m22 = R[8];
    const double trace = m00 + m11 + m22;

    double w = 1.0, x = 0.0, y = 0.0, z = 0.0;
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        w = 0.25 * s;
        x = (m21 - m12) / s;
        y = (m02 - m20) / s;
        z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        w = (m21 - m12) / s;
        x = 0.25 * s;
        y = (m01 + m10) / s;
        z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        w = (m02 - m20) / s;
        x = (m01 + m10) / s;
        y = 0.25 * s;
        z = (m12 + m21) / s;
    } else {
        const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        w = (m10 - m01) / s;
        x = (m02 + m20) / s;
        y = (m12 + m21) / s;
        z = 0.25 * s;
    }
    const double norm = std::sqrt(w * w + x * x + y * y + z * z);
    if (!std::isfinite(norm) || norm < 1e-12) {
        return Status::kInvalidQuaternion;
    }
    const double inv = 1.0 / norm;
    quat_xyzw_out = {x * inv, y * inv, z * inv, w * inv};
    return Status::kOk;
}

Status validate_imu(const ImuData& imu) noexcept {
    if (!is_finite_double(imu.sim_time_s) || imu.step_index < 0) {
        return Status::kInvalidArgument;
    }
    if (!all_finite(imu.ang_vel_body) ||
        !all_finite(imu.lin_acc_body) ||
        !all_finite(imu.quat_wxyz) ||
        !all_finite(imu.projected_gravity_body)) {
        return Status::kNonFiniteValue;
    }
    const double qn = std::sqrt(
        imu.quat_wxyz[0] * imu.quat_wxyz[0] +
        imu.quat_wxyz[1] * imu.quat_wxyz[1] +
        imu.quat_wxyz[2] * imu.quat_wxyz[2] +
        imu.quat_wxyz[3] * imu.quat_wxyz[3]);
    if (!std::isfinite(qn) || qn < 1e-9) {
        return Status::kInvalidQuaternion;
    }
    return Status::kOk;
}

Status validate_joint_state(const JointStateData& joints) noexcept {
    if (!is_finite_double(joints.sim_time_s) || joints.step_index < 0) {
        return Status::kInvalidJointData;
    }
    if (!all_finite(joints.q) || !all_finite(joints.dq)) {
        return Status::kNonFiniteValue;
    }
    return Status::kOk;
}

Status validate_intrinsics(const CameraIntrinsics& intr) noexcept {
    if (intr.width <= 0 || intr.height <= 0) {
        return Status::kInvalidIntrinsics;
    }
    if (!is_finite_double(intr.fx) || !is_finite_double(intr.fy) ||
        !is_finite_double(intr.cx) || !is_finite_double(intr.cy)) {
        return Status::kNonFiniteValue;
    }
    if (intr.fx <= 0.0 || intr.fy <= 0.0) {
        return Status::kInvalidIntrinsics;
    }
    return Status::kOk;
}

Status validate_intrinsics_matrix_3x3(
    const double K_row_major[9],
    int32_t width,
    int32_t height,
    CameraIntrinsics& out_intr) noexcept {
    if (K_row_major == nullptr) {
        return Status::kInvalidIntrinsics;
    }
    for (int i = 0; i < 9; ++i) {
        if (!is_finite_double(K_row_major[i])) {
            return Status::kNonFiniteValue;
        }
    }
    constexpr double kTol = 1e-6;
    if (std::abs(K_row_major[1]) > kTol ||
        std::abs(K_row_major[3]) > kTol ||
        std::abs(K_row_major[6]) > kTol ||
        std::abs(K_row_major[7]) > kTol ||
        std::abs(K_row_major[8] - 1.0) > kTol) {
        return Status::kInvalidIntrinsics;
    }
    CameraIntrinsics intr{};
    intr.width = width;
    intr.height = height;
    intr.fx = K_row_major[0];
    intr.fy = K_row_major[4];
    intr.cx = K_row_major[2];
    intr.cy = K_row_major[5];
    const Status st = validate_intrinsics(intr);
    if (st != Status::kOk) {
        return st;
    }
    out_intr = intr;
    return Status::kOk;
}

Status validate_transform_se3(const std::array<double, 16>& T) noexcept {
    if (!all_finite(T)) {
        return Status::kNonFiniteValue;
    }
    if (std::abs(T[12]) > 1e-6 || std::abs(T[13]) > 1e-6 ||
        std::abs(T[14]) > 1e-6 || std::abs(T[15] - 1.0) > 1e-6) {
        return Status::kInvalidTransform;
    }
    // Check orthonormality R^T * R = I and det(R) = +1
    const double r00 = T[0], r01 = T[1], r02 = T[2];
    const double r10 = T[4], r11 = T[5], r12 = T[6];
    const double r20 = T[8], r21 = T[9], r22 = T[10];

    const double c00 = r00 * r00 + r10 * r10 + r20 * r20;
    const double c11 = r01 * r01 + r11 * r11 + r21 * r21;
    const double c22 = r02 * r02 + r12 * r12 + r22 * r22;
    const double c01 = r00 * r01 + r10 * r11 + r20 * r21;
    const double c02 = r00 * r02 + r10 * r12 + r20 * r22;
    const double c12 = r01 * r02 + r11 * r12 + r21 * r22;

    constexpr double kTol = 1e-3;
    if (std::abs(c00 - 1.0) > kTol || std::abs(c11 - 1.0) > kTol || std::abs(c22 - 1.0) > kTol ||
        std::abs(c01) > kTol || std::abs(c02) > kTol || std::abs(c12) > kTol) {
        return Status::kInvalidTransform;
    }
    const double det =
        r00 * (r11 * r22 - r12 * r21) -
        r01 * (r10 * r22 - r12 * r20) +
        r02 * (r10 * r21 - r11 * r20);
    if (std::abs(det - 1.0) > kTol) {
        return Status::kInvalidTransform;
    }
    return Status::kOk;
}

Status validate_pointcloud_config(const PointCloudConfig& cfg) noexcept {
    if (!is_finite_float(cfg.min_depth_m) || !is_finite_float(cfg.max_depth_m)) {
        return Status::kNonFiniteValue;
    }
    if (!(cfg.min_depth_m > 0.0f && cfg.min_depth_m < cfg.max_depth_m)) {
        return Status::kInvalidArgument;
    }
    if (cfg.stride < 1) {
        return Status::kInvalidArgument;
    }
    if (cfg.enable_roi_crop) {
        if (!all_finite(cfg.roi_min) || !all_finite(cfg.roi_max)) {
            return Status::kNonFiniteValue;
        }
        for (int i = 0; i < 3; ++i) {
            if (!(cfg.roi_min[i] < cfg.roi_max[i])) {
                return Status::kInvalidArgument;
            }
        }
    }
    if (cfg.enable_self_mask) {
        if (!all_finite(cfg.self_mask_min) || !all_finite(cfg.self_mask_max)) {
            return Status::kNonFiniteValue;
        }
        for (int i = 0; i < 3; ++i) {
            if (!(cfg.self_mask_min[i] < cfg.self_mask_max[i])) {
                return Status::kInvalidArgument;
            }
        }
    }
    if (cfg.enable_voxel_downsample) {
        if (!is_finite_double(cfg.voxel_size_m) || cfg.voxel_size_m < kMinVoxelSizeM) {
            return Status::kInvalidArgument;
        }
    }
    return Status::kOk;
}

namespace {

// Extract unique (roll, pitch) from body-frame unit gravity vector g_body = R_wb^T * [0, 0, -1]^T
// such that R_align = Ry(pitch) * Rx(roll) satisfies R_align * g_body == [0, 0, -1]^T and Euler yaw == 0.
// Strictly invariant to world yaw across all of SO(3), with canonical roll = 0 at pitch = +/-90 deg.
Status extract_gravity_roll_pitch(
    const std::array<double, 4>& quat_wxyz,
    double& roll_out,
    double& pitch_out) noexcept {
    if (!all_finite(quat_wxyz)) {
        return Status::kNonFiniteValue;
    }
    const double norm = std::sqrt(
        quat_wxyz[0] * quat_wxyz[0] +
        quat_wxyz[1] * quat_wxyz[1] +
        quat_wxyz[2] * quat_wxyz[2] +
        quat_wxyz[3] * quat_wxyz[3]);
    if (!std::isfinite(norm) || norm < 1e-9) {
        return Status::kInvalidQuaternion;
    }
    const double inv = 1.0 / norm;
    const double w = quat_wxyz[0] * inv;
    const double x = quat_wxyz[1] * inv;
    const double y = quat_wxyz[2] * inv;
    const double z = quat_wxyz[3] * inv;

    // g_body = R_wb^T * [0, 0, -1]^T = -row2(R_wb)
    double gx = -2.0 * (x * z - w * y);
    double gy = -2.0 * (y * z + w * x);
    double gz = -(1.0 - 2.0 * (x * x + y * y));
    const double gnorm = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (!std::isfinite(gnorm) || gnorm < 1e-12) {
        return Status::kInvalidQuaternion;
    }
    gx /= gnorm;
    gy /= gnorm;
    gz /= gnorm;

    // For R_align = Ry(pitch) * Rx(roll), R_align^T * [0, 0, -1]^T = [sin(pitch), -cos(pitch)*sin(roll), -cos(pitch)*cos(roll)]^T.
    pitch_out = std::asin(std::clamp(gx, -1.0, 1.0));
    if (std::hypot(gy, gz) <= 1e-9) {
        // Canonical resolution at pitch = +/-90 deg singularity
        roll_out = 0.0;
    } else {
        // Avoid -0.0 sign flip at exact inverted boundary (gy == 0, gz > 0 -> roll = +pi)
        const double neg_gy = (std::abs(gy) <= 1e-15) ? 0.0 : -gy;
        roll_out = std::atan2(neg_gy, -gz);
    }
    return Status::kOk;
}

}  // namespace

Status compute_gravity_alignment_rotation(
    const std::array<double, 4>& quat_wxyz,
    std::array<double, 9>& R_bg_b_out,
    double* roll_rad_out,
    double* pitch_rad_out) noexcept {
    double roll = 0.0;
    double pitch = 0.0;
    const Status st = extract_gravity_roll_pitch(quat_wxyz, roll, pitch);
    if (st != Status::kOk) {
        return st;
    }

    const double cr = std::cos(roll), sr = std::sin(roll);
    const double cp = std::cos(pitch), sp = std::sin(pitch);

    // R_bg_b = Ry(pitch) * Rx(roll): exact ZYX Euler yaw == 0, maps g_body -> [0, 0, -1]
    R_bg_b_out = {
         cp,  sp * sr,  sp * cr,
         0.0,      cr,      -sr,
        -sp,  cp * sr,  cp * cr,
    };

    if (roll_rad_out != nullptr) {
        *roll_rad_out = roll;
    }
    if (pitch_rad_out != nullptr) {
        *pitch_rad_out = pitch;
    }
    return Status::kOk;
}

Status strip_yaw_from_quat_wxyz(
    const std::array<double, 4>& quat_wxyz,
    std::array<double, 4>& tilt_quat_wxyz_out) noexcept {
    double roll = 0.0;
    double pitch = 0.0;
    const Status st = extract_gravity_roll_pitch(quat_wxyz, roll, pitch);
    if (st != Status::kOk) {
        return st;
    }

    const double cr2 = std::cos(0.5 * roll), sr2 = std::sin(0.5 * roll);
    const double cp2 = std::cos(0.5 * pitch), sp2 = std::sin(0.5 * pitch);
    // q_tilt = q_y(pitch) * q_x(roll): represents R_bg_b = Ry(pitch) * Rx(roll) with ZYX Euler yaw == 0
    double tw = cp2 * cr2;
    double tx = cp2 * sr2;
    double ty = sp2 * cr2;
    double tz = -sp2 * sr2;
    const double tn = std::sqrt(tw * tw + tx * tx + ty * ty + tz * tz);
    tw /= tn;
    tx /= tn;
    ty /= tn;
    tz /= tn;

    // Canonicalize quaternion sign hemisphere (w > 0, or first non-zero component > 0)
    bool negate = false;
    if (tw < -1e-15) {
        negate = true;
    } else if (std::abs(tw) <= 1e-15) {
        if (tx < -1e-15) {
            negate = true;
        } else if (std::abs(tx) <= 1e-15) {
            if (ty < -1e-15) {
                negate = true;
            } else if (std::abs(ty) <= 1e-15 && tz < -1e-15) {
                negate = true;
            }
        }
    }
    if (negate) {
        tw = -tw;
        tx = -tx;
        ty = -ty;
        tz = -tz;
    }
    tilt_quat_wxyz_out = {tw, tx, ty, tz};
    return Status::kOk;
}

void SensorStreamValidator::reset() noexcept {
    has_last_step_ = false;
    last_packet_time_s_ = 0.0;
    last_control_step_ = -1;
    last_physics_step_ = -1;
    has_last_depth_ = false;
    last_depth_time_s_ = 0.0;
    last_depth_step_index_ = -1;
    total_steps_ = 0;
    total_depth_frames_ = 0;
}

Status SensorStreamValidator::validate_step(
    double packet_time_s,
    int64_t control_step,
    const ImuData& imu,
    const JointStateData& joints,
    bool has_depth,
    double depth_time_s,
    int64_t depth_step_index) noexcept {
    if (!is_finite_double(packet_time_s) || control_step < 0) {
        return Status::kInvalidArgument;
    }
    Status st = validate_imu(imu);
    if (st != Status::kOk) {
        return st;
    }
    st = validate_joint_state(joints);
    if (st != Status::kOk) {
        return st;
    }

    constexpr double kTimeEps = 1e-12;
    if (std::abs(imu.sim_time_s - packet_time_s) > kTimeEps ||
        std::abs(joints.sim_time_s - packet_time_s) > kTimeEps ||
        imu.step_index != joints.step_index) {
        return Status::kTimestampMismatch;
    }

    if (has_last_step_) {
        if (!(packet_time_s > last_packet_time_s_) ||
            !(control_step > last_control_step_) ||
            !(imu.step_index > last_physics_step_)) {
            return Status::kNonMonotonicTimestamp;
        }
    }

    if (has_depth) {
        if (!is_finite_double(depth_time_s) || depth_step_index < 0) {
            return Status::kInvalidArgument;
        }
        if (std::abs(depth_time_s - packet_time_s) > kTimeEps ||
            depth_step_index != imu.step_index) {
            return Status::kTimestampMismatch;
        }
        if (has_last_depth_) {
            if (!(depth_time_s > last_depth_time_s_) ||
                !(depth_step_index > last_depth_step_index_)) {
                return Status::kDuplicateDepthTimestamp;
            }
        }
        has_last_depth_ = true;
        last_depth_time_s_ = depth_time_s;
        last_depth_step_index_ = depth_step_index;
        ++total_depth_frames_;
    }

    has_last_step_ = true;
    last_packet_time_s_ = packet_time_s;
    last_control_step_ = control_step;
    last_physics_step_ = imu.step_index;
    ++total_steps_;
    return Status::kOk;
}

}  // namespace quad_nav_core
