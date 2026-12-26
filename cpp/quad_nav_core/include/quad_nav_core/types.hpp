#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace quad_nav_core {

constexpr std::size_t kNumJoints = 12;

constexpr std::array<const char*, kNumJoints> kCanonicalJointNames = {
    "FL_hip_joint",   "FL_thigh_joint", "FL_shank_joint",
    "FR_hip_joint",   "FR_thigh_joint", "FR_shank_joint",
    "RR_hip_joint",   "RR_thigh_joint", "RR_shank_joint",
    "RL_hip_joint",   "RL_thigh_joint", "RL_shank_joint",
};

enum class Status : int32_t {
    kOk = 0,
    kInvalidArgument = 1,
    kNonFiniteValue = 2,
    kInvalidQuaternion = 3,
    kInvalidTransform = 4,
    kInvalidIntrinsics = 5,
    kNonMonotonicTimestamp = 6,
    kTimestampMismatch = 7,
    kDuplicateDepthTimestamp = 8,
    kInvalidJointData = 9,
    kInvalidDepthBuffer = 10,
    kOutputBufferTooSmall = 11,
};

const char* status_to_string(Status status) noexcept;

struct ImuData {
    double sim_time_s = 0.0;
    int64_t step_index = 0;
    std::array<double, 3> ang_vel_body = {0.0, 0.0, 0.0};
    std::array<double, 3> lin_acc_body = {0.0, 0.0, 0.0};
    std::array<double, 4> quat_wxyz = {1.0, 0.0, 0.0, 0.0};
    std::array<double, 3> projected_gravity_body = {0.0, 0.0, -1.0};
};

struct JointStateData {
    double sim_time_s = 0.0;
    int64_t step_index = 0;
    std::array<double, kNumJoints> q = {};
    std::array<double, kNumJoints> dq = {};
};

struct CameraIntrinsics {
    int32_t width = 0;
    int32_t height = 0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
};

struct CameraExtrinsics {
    std::array<double, 3> mount_pos_body_m = {0.2800, 0.0, 0.1050};
    double roll_deg = 0.0;
    double pitch_down_deg = 20.0;
    double yaw_deg = 0.0;
};

struct DepthFrameView {
    double sim_time_s = 0.0;
    int64_t step_index = 0;
    const float* depth_m = nullptr;       // row-major [height, width], meters, invalid is NaN
    const uint8_t* valid_mask = nullptr;  // optional row-major [height, width], 0/1
    CameraIntrinsics intrinsics = {};
    std::array<double, 16> T_body_optical = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
};

struct Point3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

static_assert(sizeof(Point3f) == 12, "Point3f must be tightly packed 3xfloat32");

struct PointCloudConfig {
    float min_depth_m = 0.28f;
    float max_depth_m = 3.50f;
    int32_t stride = 1;

    bool enable_roi_crop = false;
    std::array<float, 3> roi_min = {-0.5f, -2.5f, -1.0f};
    std::array<float, 3> roi_max = {3.5f, 2.5f, 1.5f};

    bool enable_self_mask = false;
    std::array<float, 3> self_mask_min = {-0.30f, -0.22f, -0.35f};
    std::array<float, 3> self_mask_max = {0.26f, 0.22f, 0.14f};

    bool enable_voxel_downsample = false;
    double voxel_size_m = 0.01;
};

constexpr double kMinVoxelSizeM = 1e-4;  // 0.1 mm lower bound to prevent voxel index overflow

// Configuration helpers matching accepted c91e3a5 D435i defaults (never hardcoded in projection algorithms)
CameraIntrinsics make_d435i_default_intrinsics(
    int32_t width = 424,
    int32_t height = 240,
    double fovy_deg = 58.0) noexcept;

CameraExtrinsics make_d435i_default_extrinsics() noexcept;

Status extrinsics_to_T_body_optical(
    const CameraExtrinsics& ext,
    std::array<double, 16>& T_body_optical_out) noexcept;

Status rotation_matrix_to_quat_xyzw(
    const std::array<double, 9>& R_row_major,
    std::array<double, 4>& quat_xyzw_out) noexcept;

// Validation & orientation utilities
Status validate_imu(const ImuData& imu) noexcept;
Status validate_joint_state(const JointStateData& joints) noexcept;
Status validate_intrinsics(const CameraIntrinsics& intr) noexcept;
Status validate_intrinsics_matrix_3x3(
    const double K_row_major[9],
    int32_t width,
    int32_t height,
    CameraIntrinsics& out_intr) noexcept;
Status validate_transform_se3(const std::array<double, 16>& T_row_major) noexcept;
Status validate_pointcloud_config(const PointCloudConfig& cfg) noexcept;

// Extract roll & pitch only (discarding yaw) and return R_bg_b = Ry(pitch) * Rx(roll) (row-major 3x3)
Status compute_gravity_alignment_rotation(
    const std::array<double, 4>& quat_wxyz,
    std::array<double, 9>& R_bg_b_out,
    double* roll_rad_out = nullptr,
    double* pitch_rad_out = nullptr) noexcept;

// Strip world yaw from quaternion -> tilt-only quaternion representing R_bg_b (yaw = 0)
Status strip_yaw_from_quat_wxyz(
    const std::array<double, 4>& quat_wxyz,
    std::array<double, 4>& tilt_quat_wxyz_out) noexcept;

class SensorStreamValidator {
public:
    void reset() noexcept;

    Status validate_step(
        double packet_time_s,
        int64_t control_step,
        const ImuData& imu,
        const JointStateData& joints,
        bool has_depth,
        double depth_time_s,
        int64_t depth_step_index) noexcept;

    int64_t total_steps() const noexcept { return total_steps_; }
    int64_t total_depth_frames() const noexcept { return total_depth_frames_; }

private:
    bool has_last_step_ = false;
    double last_packet_time_s_ = 0.0;
    int64_t last_control_step_ = -1;
    int64_t last_physics_step_ = -1;

    bool has_last_depth_ = false;
    double last_depth_time_s_ = 0.0;
    int64_t last_depth_step_index_ = -1;

    int64_t total_steps_ = 0;
    int64_t total_depth_frames_ = 0;
};

}  // namespace quad_nav_core
