#include "quad_nav_ros2/depth_pointcloud_node.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace quad_nav_ros2 {

namespace {

std::array<float, 3> vec3_to_float_array(const std::vector<double>& v, const std::array<float, 3>& def) {
    if (v.size() != 3) {
        return def;
    }
    return {static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
}

// Validate ROS 2 header stamp without invoking rclcpp::Time (which throws on negative sec).
// Rejects negative sec, nanosec >= 1e9, and unset zero timestamps (0, 0).
bool parse_valid_stamp_ns(const builtin_interfaces::msg::Time& stamp, int64_t& stamp_ns_out) noexcept {
    if (stamp.sec < 0 || stamp.nanosec >= 1000000000U) {
        return false;
    }
    if (stamp.sec == 0 && stamp.nanosec == 0U) {
        return false;
    }
    stamp_ns_out = static_cast<int64_t>(stamp.sec) * 1000000000LL + static_cast<int64_t>(stamp.nanosec);
    return true;
}

inline bool is_host_big_endian() noexcept {
    const uint16_t probe = 0x0102U;
    uint8_t bytes[2] = {0, 0};
    std::memcpy(bytes, &probe, sizeof(probe));
    return bytes[0] == 0x01U;
}

inline uint16_t bswap16(uint16_t v) noexcept {
    return static_cast<uint16_t>((v >> 8U) | (v << 8U));
}

inline uint32_t bswap32(uint32_t v) noexcept {
    return ((v & 0x000000FFU) << 24U) |
           ((v & 0x0000FF00U) << 8U) |
           ((v & 0x00FF0000U) >> 8U) |
           ((v & 0xFF000000U) >> 24U);
}

}  // namespace

DepthPointCloudNode::DepthPointCloudNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("depth_pointcloud_node", options) {
    const auto def_ext = quad_nav_core::make_d435i_default_extrinsics();
    const quad_nav_core::PointCloudConfig def_cfg{};

    const auto depth_topic = this->declare_parameter<std::string>("depth_topic", "/camera/depth/image_rect_raw");
    const auto cam_info_topic = this->declare_parameter<std::string>("camera_info_topic", "/camera/depth/camera_info");
    const auto imu_topic = this->declare_parameter<std::string>("imu_topic", "/imu/data");
    const auto pc_bl_topic = this->declare_parameter<std::string>("points_base_link_topic", "/quad_nav/points_base_link");
    const auto pc_bg_topic = this->declare_parameter<std::string>("points_base_gravity_topic", "/quad_nav/points_base_gravity");

    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");
    gravity_frame_id_ = this->declare_parameter<std::string>("gravity_frame_id", "base_gravity");
    camera_optical_frame_id_ = this->declare_parameter<std::string>("camera_optical_frame_id", "camera_color_optical_frame");
    publish_static_tf_ = this->declare_parameter<bool>("publish_static_tf", true);
    publish_gravity_tf_ = this->declare_parameter<bool>("publish_gravity_tf", true);
    allow_identity_imu_fallback_ = this->declare_parameter<bool>("allow_identity_imu_fallback", false);
    max_imu_age_sec_ = this->declare_parameter<double>("max_imu_age_sec", 0.20);
    if (!std::isfinite(max_imu_age_sec_) || max_imu_age_sec_ <= 0.0) {
        throw std::invalid_argument("max_imu_age_sec must be a finite positive number");
    }
    max_imu_age_ns_ = static_cast<int64_t>(std::llround(max_imu_age_sec_ * 1e9));

    const auto mount_pos = this->declare_parameter<std::vector<double>>(
        "mount_pos_body_m",
        {def_ext.mount_pos_body_m[0], def_ext.mount_pos_body_m[1], def_ext.mount_pos_body_m[2]});
    const auto mount_rpy_deg = this->declare_parameter<std::vector<double>>(
        "mount_rpy_deg",
        {def_ext.roll_deg, def_ext.pitch_down_deg, def_ext.yaw_deg});

    if (mount_pos.size() != 3 || mount_rpy_deg.size() != 3) {
        throw std::invalid_argument("mount_pos_body_m and mount_rpy_deg must each have 3 elements");
    }
    extrinsics_.mount_pos_body_m = {mount_pos[0], mount_pos[1], mount_pos[2]};
    extrinsics_.roll_deg = mount_rpy_deg[0];
    extrinsics_.pitch_down_deg = mount_rpy_deg[1];
    extrinsics_.yaw_deg = mount_rpy_deg[2];

    const auto ext_st = quad_nav_core::extrinsics_to_T_body_optical(extrinsics_, T_body_optical_);
    if (ext_st != quad_nav_core::Status::kOk) {
        throw std::invalid_argument(
            std::string("Invalid camera extrinsics: ") + quad_nav_core::status_to_string(ext_st));
    }

    pc_cfg_.min_depth_m = static_cast<float>(this->declare_parameter<double>("min_depth_m", def_cfg.min_depth_m));
    pc_cfg_.max_depth_m = static_cast<float>(this->declare_parameter<double>("max_depth_m", def_cfg.max_depth_m));
    pc_cfg_.stride = static_cast<int32_t>(this->declare_parameter<int64_t>("stride", def_cfg.stride));
    pc_cfg_.enable_roi_crop = this->declare_parameter<bool>("enable_roi_crop", def_cfg.enable_roi_crop);
    pc_cfg_.roi_min = vec3_to_float_array(
        this->declare_parameter<std::vector<double>>("roi_min", {def_cfg.roi_min[0], def_cfg.roi_min[1], def_cfg.roi_min[2]}),
        def_cfg.roi_min);
    pc_cfg_.roi_max = vec3_to_float_array(
        this->declare_parameter<std::vector<double>>("roi_max", {def_cfg.roi_max[0], def_cfg.roi_max[1], def_cfg.roi_max[2]}),
        def_cfg.roi_max);
    pc_cfg_.enable_self_mask = this->declare_parameter<bool>("enable_self_mask", def_cfg.enable_self_mask);
    pc_cfg_.self_mask_min = vec3_to_float_array(
        this->declare_parameter<std::vector<double>>(
            "self_mask_min", {def_cfg.self_mask_min[0], def_cfg.self_mask_min[1], def_cfg.self_mask_min[2]}),
        def_cfg.self_mask_min);
    pc_cfg_.self_mask_max = vec3_to_float_array(
        this->declare_parameter<std::vector<double>>(
            "self_mask_max", {def_cfg.self_mask_max[0], def_cfg.self_mask_max[1], def_cfg.self_mask_max[2]}),
        def_cfg.self_mask_max);
    pc_cfg_.enable_voxel_downsample = this->declare_parameter<bool>("enable_voxel_downsample", def_cfg.enable_voxel_downsample);
    pc_cfg_.voxel_size_m = this->declare_parameter<double>("voxel_size_m", def_cfg.voxel_size_m);

    const auto cfg_st = quad_nav_core::validate_pointcloud_config(pc_cfg_);
    if (cfg_st != quad_nav_core::Status::kOk) {
        throw std::invalid_argument(
            std::string("Invalid pointcloud config: ") + quad_nav_core::status_to_string(cfg_st));
    }

    auto sensor_qos = rclcpp::SensorDataQoS();
    auto reliable_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();

    pc_base_link_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(pc_bl_topic, reliable_qos);
    pc_base_gravity_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(pc_bg_topic, reliable_qos);

    cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        cam_info_topic, reliable_qos,
        std::bind(&DepthPointCloudNode::on_camera_info, this, std::placeholders::_1));
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, sensor_qos,
        std::bind(&DepthPointCloudNode::on_imu, this, std::placeholders::_1));
    depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        depth_topic, sensor_qos,
        std::bind(&DepthPointCloudNode::on_depth_image, this, std::placeholders::_1));

    if (publish_static_tf_) {
        static_tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
        publish_static_camera_tf();
    }
    if (publish_gravity_tf_) {
        tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    }

    RCLCPP_INFO(
        this->get_logger(),
        "depth_pointcloud_node started | depth=%s info=%s imu=%s | range=[%.2f, %.2f]m | max_imu_age=%.3fs | mount=(%.4f, %.4f, %.4f) pitch=%.1fdeg",
        depth_topic.c_str(), cam_info_topic.c_str(), imu_topic.c_str(),
        pc_cfg_.min_depth_m, pc_cfg_.max_depth_m, max_imu_age_sec_,
        extrinsics_.mount_pos_body_m[0], extrinsics_.mount_pos_body_m[1], extrinsics_.mount_pos_body_m[2],
        extrinsics_.pitch_down_deg);
}

void DepthPointCloudNode::publish_static_camera_tf() {
    std::array<double, 9> R_bc = {
        T_body_optical_[0], T_body_optical_[1], T_body_optical_[2],
        T_body_optical_[4], T_body_optical_[5], T_body_optical_[6],
        T_body_optical_[8], T_body_optical_[9], T_body_optical_[10],
    };
    std::array<double, 4> q_xyzw{};
    const auto st = quad_nav_core::rotation_matrix_to_quat_xyzw(R_bc, q_xyzw);
    if (st != quad_nav_core::Status::kOk) {
        RCLCPP_ERROR(this->get_logger(), "Failed to compute static TF quaternion: %s",
                     quad_nav_core::status_to_string(st));
        return;
    }

    geometry_msgs::msg::TransformStamped tf_msg;
    tf_msg.header.stamp = this->now();
    tf_msg.header.frame_id = base_frame_id_;
    tf_msg.child_frame_id = camera_optical_frame_id_;
    tf_msg.transform.translation.x = T_body_optical_[3];
    tf_msg.transform.translation.y = T_body_optical_[7];
    tf_msg.transform.translation.z = T_body_optical_[11];
    tf_msg.transform.rotation.x = q_xyzw[0];
    tf_msg.transform.rotation.y = q_xyzw[1];
    tf_msg.transform.rotation.z = q_xyzw[2];
    tf_msg.transform.rotation.w = q_xyzw[3];
    static_tf_broadcaster_->sendTransform(tf_msg);
}

void DepthPointCloudNode::publish_gravity_tf(
    const builtin_interfaces::msg::Time& stamp,
    const std::array<double, 4>& quat_wxyz) {
    if (!tf_broadcaster_) {
        return;
    }
    std::array<double, 4> tilt_wxyz{};
    if (quad_nav_core::strip_yaw_from_quat_wxyz(quat_wxyz, tilt_wxyz) != quad_nav_core::Status::kOk) {
        return;
    }
    // Publish base_link -> base_gravity (strict single-parent TF tree: odom -> base_link -> base_gravity).
    // Since tilt_wxyz represents R_{bg<-b}, its inverse R_{b<-bg} = R_{bg<-b}^T is the conjugate quaternion.
    geometry_msgs::msg::TransformStamped tf_msg;
    tf_msg.header.stamp = stamp;
    tf_msg.header.frame_id = base_frame_id_;
    tf_msg.child_frame_id = gravity_frame_id_;
    tf_msg.transform.translation.x = 0.0;
    tf_msg.transform.translation.y = 0.0;
    tf_msg.transform.translation.z = 0.0;
    tf_msg.transform.rotation.w = tilt_wxyz[0];
    tf_msg.transform.rotation.x = -tilt_wxyz[1];
    tf_msg.transform.rotation.y = -tilt_wxyz[2];
    tf_msg.transform.rotation.z = -tilt_wxyz[3];
    tf_broadcaster_->sendTransform(tf_msg);
}

void DepthPointCloudNode::on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    quad_nav_core::CameraIntrinsics intr{};
    const auto st = quad_nav_core::validate_intrinsics_matrix_3x3(
        msg->k.data(),
        static_cast<int32_t>(msg->width),
        static_cast<int32_t>(msg->height),
        intr);
    if (st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "Ignoring invalid CameraInfo: %s", quad_nav_core::status_to_string(st));
        return;
    }
    intrinsics_ = intr;
    has_camera_info_ = true;
}

void DepthPointCloudNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    // 1. Validate IMU timestamp (reject negative/zero/invalid/out-of-order/duplicate stamps)
    int64_t imu_stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, imu_stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring IMU with invalid timestamp (sec=%d, nanosec=%u).",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
        return;
    }
    if (has_imu_ && imu_stamp_ns <= last_imu_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring non-monotonic or duplicate IMU timestamp.");
        return;
    }

    // 2. Per ROS 2 sensor_msgs/Imu contract, orientation_covariance[0] == -1 (< 0) means no orientation.
    for (double cov : msg->orientation_covariance) {
        if (!std::isfinite(cov)) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Ignoring IMU with non-finite orientation_covariance.");
            return;
        }
    }
    if (msg->orientation_covariance[0] < 0.0 ||
        msg->orientation_covariance[4] < 0.0 ||
        msg->orientation_covariance[8] < 0.0) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring IMU without valid orientation estimate (orientation_covariance[0]=%.2f).",
            msg->orientation_covariance[0]);
        return;
    }

    // 3. Validate quaternion and strip yaw
    const std::array<double, 4> q_wxyz = {
        msg->orientation.w,
        msg->orientation.x,
        msg->orientation.y,
        msg->orientation.z,
    };
    std::array<double, 4> tilt_wxyz{};
    const auto st = quad_nav_core::strip_yaw_from_quat_wxyz(q_wxyz, tilt_wxyz);
    if (st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring invalid IMU quaternion: %s", quad_nav_core::status_to_string(st));
        return;
    }

    latest_imu_quat_wxyz_ = tilt_wxyz;
    last_imu_stamp_ns_ = imu_stamp_ns;
    has_imu_ = true;
}

sensor_msgs::msg::PointCloud2 DepthPointCloudNode::build_pointcloud2(
    const std_msgs::msg::Header& header,
    const std::string& frame_id,
    const std::vector<quad_nav_core::Point3f>& points) {
    sensor_msgs::msg::PointCloud2 msg;
    msg.header = header;
    msg.header.frame_id = frame_id;
    msg.height = 1;
    msg.width = static_cast<uint32_t>(points.size());
    msg.is_bigendian = is_host_big_endian();
    msg.is_dense = true;

    msg.fields.resize(3);
    const char* names[3] = {"x", "y", "z"};
    for (uint32_t i = 0; i < 3; ++i) {
        msg.fields[i].name = names[i];
        msg.fields[i].offset = i * sizeof(float);
        msg.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
        msg.fields[i].count = 1;
    }
    msg.point_step = sizeof(quad_nav_core::Point3f);
    msg.row_step = msg.point_step * msg.width;
    msg.data.resize(msg.row_step);
    if (!points.empty()) {
        std::memcpy(msg.data.data(), points.data(), msg.row_step);
    }
    return msg;
}

void DepthPointCloudNode::on_depth_image(const sensor_msgs::msg::Image::SharedPtr msg) {
    if (!has_camera_info_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "Waiting for CameraInfo before projecting depth images.");
        return;
    }

    // 1. Safe integer timestamp validation (never throws on negative sec, rejects zero/duplicate/regressing)
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Dropping depth frame with invalid timestamp (sec=%d, nanosec=%u).",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
        return;
    }
    if (has_last_depth_stamp_ && stamp_ns <= last_depth_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Dropping non-monotonic or duplicate depth frame timestamp.");
        return;
    }

    const int32_t w = static_cast<int32_t>(msg->width);
    const int32_t h = static_cast<int32_t>(msg->height);
    if (w <= 0 || h <= 0 || w != intrinsics_.width || h != intrinsics_.height) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "Depth image size (%dx%d) mismatches CameraInfo (%dx%d).",
            w, h, intrinsics_.width, intrinsics_.height);
        return;
    }

    const std::size_t n_pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    depth_m_scratch_.resize(n_pixels);
    valid_mask_scratch_.resize(n_pixels);

    const bool need_swap = ((msg->is_bigendian != 0U) != is_host_big_endian());

    if (msg->encoding == "32FC1") {
        if (msg->step < static_cast<uint32_t>(w) * sizeof(float) ||
            msg->data.size() < static_cast<std::size_t>(msg->step) * static_cast<std::size_t>(h)) {
            RCLCPP_WARN(this->get_logger(), "Malformed 32FC1 depth image buffer.");
            return;
        }
        for (int32_t r = 0; r < h; ++r) {
            const uint8_t* row_bytes = msg->data.data() + static_cast<std::size_t>(r) * msg->step;
            float* dst_row = depth_m_scratch_.data() + static_cast<std::size_t>(r) * w;
            if (!need_swap) {
                std::memcpy(dst_row, row_bytes, static_cast<std::size_t>(w) * sizeof(float));
            } else {
                for (int32_t c = 0; c < w; ++c) {
                    uint32_t raw = 0;
                    std::memcpy(&raw, row_bytes + static_cast<std::size_t>(c) * sizeof(uint32_t), sizeof(uint32_t));
                    raw = bswap32(raw);
                    std::memcpy(&dst_row[c], &raw, sizeof(float));
                }
            }
        }
    } else if (msg->encoding == "16UC1") {
        if (msg->step < static_cast<uint32_t>(w) * sizeof(uint16_t) ||
            msg->data.size() < static_cast<std::size_t>(msg->step) * static_cast<std::size_t>(h)) {
            RCLCPP_WARN(this->get_logger(), "Malformed 16UC1 depth image buffer.");
            return;
        }
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int32_t r = 0; r < h; ++r) {
            const uint8_t* row_bytes = msg->data.data() + static_cast<std::size_t>(r) * msg->step;
            float* dst_row = depth_m_scratch_.data() + static_cast<std::size_t>(r) * w;
            for (int32_t c = 0; c < w; ++c) {
                uint16_t mm = 0;
                std::memcpy(&mm, row_bytes + static_cast<std::size_t>(c) * sizeof(uint16_t), sizeof(uint16_t));
                if (need_swap) {
                    mm = bswap16(mm);
                }
                dst_row[c] = (mm == 0U) ? qnan : static_cast<float>(static_cast<double>(mm) * 1e-3);
            }
        }
    } else {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "Unsupported depth image encoding: %s (expected 32FC1 or 16UC1)", msg->encoding.c_str());
        return;
    }

    for (std::size_t i = 0; i < n_pixels; ++i) {
        const float z = depth_m_scratch_[i];
        valid_mask_scratch_[i] =
            (std::isfinite(z) && z >= pc_cfg_.min_depth_m && z <= pc_cfg_.max_depth_m) ? 1 : 0;
    }

    // 2. Enforce IMU freshness: never reuse stale attitude beyond max_imu_age_sec
    const bool imu_fresh = has_imu_ && (std::llabs(stamp_ns - last_imu_stamp_ns_) <= max_imu_age_ns_);
    if (!imu_fresh && !allow_identity_imu_fallback_) {
        const double age_s = has_imu_ ? static_cast<double>(std::llabs(stamp_ns - last_imu_stamp_ns_)) * 1e-9 : -1.0;
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Skipping points_base_gravity: valid IMU missing or stale (age=%.3fs > max_imu_age_sec=%.3fs); publishing points_base_link only.",
            age_s, max_imu_age_sec_);
    }

    const bool compute_bg = imu_fresh || allow_identity_imu_fallback_;
    const std::array<double, 4> quat = imu_fresh
        ? latest_imu_quat_wxyz_
        : std::array<double, 4>{1.0, 0.0, 0.0, 0.0};

    quad_nav_core::DepthFrameView view{};
    view.sim_time_s = static_cast<double>(stamp_ns) * 1e-9;
    view.step_index = frame_counter_++;
    view.depth_m = depth_m_scratch_.data();
    view.valid_mask = valid_mask_scratch_.data();
    view.intrinsics = intrinsics_;
    view.T_body_optical = T_body_optical_;

    const auto st = quad_nav_core::project_depth_to_pointclouds(
        view, quat, pc_cfg_, true, compute_bg, projection_out_);
    if (st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "quad_nav_core projection failed: %s", quad_nav_core::status_to_string(st));
        return;
    }

    has_last_depth_stamp_ = true;
    last_depth_stamp_ns_ = stamp_ns;

    pc_base_link_pub_->publish(
        build_pointcloud2(msg->header, base_frame_id_, projection_out_.points_base_link));
    if (compute_bg) {
        pc_base_gravity_pub_->publish(
            build_pointcloud2(msg->header, gravity_frame_id_, projection_out_.points_base_gravity));
        publish_gravity_tf(msg->header.stamp, quat);
    }
}

}  // namespace quad_nav_ros2
