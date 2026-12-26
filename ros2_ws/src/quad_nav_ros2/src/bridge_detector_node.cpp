#include "quad_nav_ros2/bridge_detector_node.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace quad_nav_ros2 {

namespace {

// Pure integer nanosecond timestamp validation (never throws on negative sec, rejects zero/invalid).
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

geometry_msgs::msg::Point make_pt(double x, double y, double z) {
    geometry_msgs::msg::Point p;
    p.x = x;
    p.y = y;
    p.z = z;
    return p;
}

}  // namespace

BridgeDetectorNode::BridgeDetectorNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("bridge_detector_node", options) {
    const auto def_ext = quad_nav_core::make_d435i_default_extrinsics();
    const quad_nav_core::BridgeDetectorConfig def_det{};
    const quad_nav_core::ObstacleTrackConfig def_tr{};

    const auto depth_topic = this->declare_parameter<std::string>("depth_topic", "/camera/depth/image_rect_raw");
    const auto cam_info_topic = this->declare_parameter<std::string>("camera_info_topic", "/camera/depth/camera_info");
    const auto imu_topic = this->declare_parameter<std::string>("imu_topic", "/imu/data");
    const auto odom_topic = this->declare_parameter<std::string>("odom_topic", "/quad_nav/odom");
    const auto odom_status_topic = this->declare_parameter<std::string>("odom_status_topic", "/quad_nav/odom_status");
    const auto markers_topic = this->declare_parameter<std::string>("bridge_markers_topic", "/quad_nav/bridge_markers");
    const auto track_topic = this->declare_parameter<std::string>("bridge_track_topic", "/quad_nav/bridge_track");
    const auto status_topic = this->declare_parameter<std::string>("bridge_status_topic", "/quad_nav/bridge_status");

    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");

    max_imu_age_sec_ = this->declare_parameter<double>("max_imu_age_sec", 0.20);
    if (!std::isfinite(max_imu_age_sec_) || max_imu_age_sec_ <= 0.0) {
        throw std::invalid_argument("max_imu_age_sec must be finite and > 0");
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

    quad_nav_core::BridgeDetectorConfig det_cfg = def_det;
    det_cfg.support.min_depth_m = static_cast<float>(this->declare_parameter<double>("min_depth_m", def_det.support.min_depth_m));
    det_cfg.support.max_depth_m = static_cast<float>(this->declare_parameter<double>("max_depth_m", def_det.support.max_depth_m));
    det_cfg.width_min_m = this->declare_parameter<double>("width_min_m", def_det.width_min_m);
    det_cfg.width_max_m = this->declare_parameter<double>("width_max_m", def_det.width_max_m);
    det_cfg.height_min_m = this->declare_parameter<double>("height_min_m", def_det.height_min_m);
    det_cfg.height_max_m = this->declare_parameter<double>("height_max_m", def_det.height_max_m);
    det_cfg.roi_x_min_m = this->declare_parameter<double>("roi_x_min_m", def_det.roi_x_min_m);
    det_cfg.roi_x_max_m = this->declare_parameter<double>("roi_x_max_m", def_det.roi_x_max_m);
    det_cfg.roi_y_abs_max_m = this->declare_parameter<double>("roi_y_abs_max_m", def_det.roi_y_abs_max_m);
    if (detector_.configure(det_cfg) != quad_nav_core::Status::kOk) {
        throw std::invalid_argument("Invalid BridgeDetectorConfig parameters");
    }

    quad_nav_core::ObstacleTrackConfig tr_cfg = def_tr;
    tr_cfg.window_size = static_cast<int32_t>(this->declare_parameter<int64_t>("track_window_size", def_tr.window_size));
    tr_cfg.min_consistent_votes = static_cast<int32_t>(this->declare_parameter<int64_t>("track_min_votes", def_tr.min_consistent_votes));
    tr_cfg.max_pos_innov_m = this->declare_parameter<double>("track_max_pos_innov_m", def_tr.max_pos_innov_m);
    tr_cfg.max_yaw_innov_deg = this->declare_parameter<double>("track_max_yaw_innov_deg", def_tr.max_yaw_innov_deg);
    tr_cfg.approach_offset_a_m = this->declare_parameter<double>("approach_offset_a_m", def_tr.approach_offset_a_m);
    max_odom_pos_var_m2_ = tr_cfg.max_odom_pos_var_m2;
    if (track_bank_.configure(tr_cfg) != quad_nav_core::Status::kOk) {
        throw std::invalid_argument("Invalid ObstacleTrackConfig parameters");
    }

    auto sensor_qos = rclcpp::SensorDataQoS();
    auto reliable_qos = rclcpp::QoS(rclcpp::KeepLast(20)).reliable();

    markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(markers_topic, reliable_qos);
    track_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(track_topic, reliable_qos);
    status_pub_ = this->create_publisher<std_msgs::msg::String>(status_topic, reliable_qos);

    cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        cam_info_topic, reliable_qos,
        std::bind(&BridgeDetectorNode::on_camera_info, this, std::placeholders::_1));
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, sensor_qos,
        std::bind(&BridgeDetectorNode::on_imu, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, reliable_qos,
        std::bind(&BridgeDetectorNode::on_odom, this, std::placeholders::_1));
    odom_status_sub_ = this->create_subscription<geometry_msgs::msg::Vector3Stamped>(
        odom_status_topic, reliable_qos,
        std::bind(&BridgeDetectorNode::on_odom_status, this, std::placeholders::_1));
    depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        depth_topic, sensor_qos,
        std::bind(&BridgeDetectorNode::on_depth_image, this, std::placeholders::_1));

    RCLCPP_INFO(
        this->get_logger(),
        "bridge_detector_node started | depth=%s info=%s imu=%s odom=%s -> markers=%s track=%s",
        depth_topic.c_str(), cam_info_topic.c_str(), imu_topic.c_str(), odom_topic.c_str(),
        markers_topic.c_str(), track_topic.c_str());
}

void BridgeDetectorNode::on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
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

BridgeDetectorNode::PendingOdomSample& BridgeDetectorNode::get_or_create_pending_odom(int64_t stamp_ns) {
    for (auto& item : pending_odom_buf_) {
        if (item.stamp_ns == stamp_ns) {
            return item;
        }
    }
    PendingOdomSample fresh{};
    fresh.stamp_ns = stamp_ns;
    pending_odom_buf_.push_back(fresh);
    while (pending_odom_buf_.size() > kMaxPendingBuf) {
        pending_odom_buf_.pop_front();
    }
    return pending_odom_buf_.back();
}

void BridgeDetectorNode::try_commit_paired_odom(int64_t stamp_ns) {
    for (auto it = pending_odom_buf_.begin(); it != pending_odom_buf_.end(); ++it) {
        if (it->stamp_ns != stamp_ns) {
            continue;
        }
        if (!it->has_odom || !it->has_status) {
            return;
        }
        const PendingOdomSample pair = *it;
        pending_odom_buf_.erase(pending_odom_buf_.begin(), it + 1);

        if (!pair.odom_valid || !pair.status_valid) {
            has_fault_odom_stamp_ = true;
            last_fault_odom_stamp_ns_ = stamp_ns;
            if (pair.odom_valid && (!has_odom_ || stamp_ns > last_odom_stamp_ns_)) {
                quad_nav_core::LegOdomState fault_ost = pair.odom;
                fault_ost.health = quad_nav_core::LegOdomHealth::kFault;
                fault_ost.confidence = 0.0;
                fault_ost.active_stance_legs = 0;
                if (track_bank_.push_odom(fault_ost) == quad_nav_core::Status::kOk) {
                    has_odom_ = true;
                    last_odom_stamp_ns_ = stamp_ns;
                }
            }
            return;
        }
        if (has_odom_ && stamp_ns <= last_odom_stamp_ns_) {
            return;
        }

        quad_nav_core::LegOdomState ost = pair.odom;
        ost.health = pair.health;
        ost.confidence = pair.confidence;
        ost.active_stance_legs = pair.stance_legs;
        const double max_xy_var = std::max(ost.pose_cov_6x6[0], ost.pose_cov_6x6[7]);
        if (max_xy_var > max_odom_pos_var_m2_) {
            ost.health = quad_nav_core::LegOdomHealth::kDegraded;
            ost.confidence = std::min(ost.confidence, 0.10);
        }
        if (track_bank_.push_odom(ost) == quad_nav_core::Status::kOk) {
            has_odom_ = true;
            last_odom_stamp_ns_ = stamp_ns;
        }
        return;
    }
}

bool BridgeDetectorNode::has_unpaired_or_invalid_odom_near(int64_t depth_stamp_ns) const noexcept {
    constexpr int64_t kGuardWindowNs = 100000000LL;
    if (has_fault_odom_stamp_ &&
        last_fault_odom_stamp_ns_ >= last_odom_stamp_ns_ &&
        std::llabs(depth_stamp_ns - last_fault_odom_stamp_ns_) <= kGuardWindowNs) {
        return true;
    }
    for (const auto& item : pending_odom_buf_) {
        if (item.stamp_ns <= depth_stamp_ns + 5000000LL &&
            std::llabs(depth_stamp_ns - item.stamp_ns) <= kGuardWindowNs) {
            if (!item.has_odom || !item.has_status || !item.odom_valid || !item.status_valid) {
                return true;
            }
        }
    }
    return false;
}

void BridgeDetectorNode::on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (msg->header.frame_id != odom_frame_id_) {
        return;
    }
    if (has_seen_status_stamp_ && stamp_ns <= last_seen_status_stamp_ns_) {
        return;
    }
    has_seen_status_stamp_ = true;
    last_seen_status_stamp_ns_ = stamp_ns;

    auto& pending = get_or_create_pending_odom(stamp_ns);
    pending.has_status = true;

    if (!std::isfinite(msg->vector.x) || !std::isfinite(msg->vector.y) || !std::isfinite(msg->vector.z) ||
        msg->vector.y < 0.0 || msg->vector.y > 1.0) {
        pending.status_valid = false;
        has_fault_odom_stamp_ = true;
        last_fault_odom_stamp_ns_ = stamp_ns;
        try_commit_paired_odom(stamp_ns);
        return;
    }
    const long long iv = std::llround(msg->vector.x);
    if (iv < 0 || iv > 4 || std::abs(msg->vector.x - static_cast<double>(iv)) > 1e-3) {
        pending.status_valid = false;
        has_fault_odom_stamp_ = true;
        last_fault_odom_stamp_ns_ = stamp_ns;
        try_commit_paired_odom(stamp_ns);
        return;
    }

    pending.status_valid = true;
    pending.health = static_cast<quad_nav_core::LegOdomHealth>(iv);
    pending.confidence = msg->vector.y;
    pending.stance_legs = static_cast<int32_t>(std::llround(msg->vector.z));
    try_commit_paired_odom(stamp_ns);
}

void BridgeDetectorNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring IMU with invalid timestamp.");
        return;
    }
    if (has_imu_ && stamp_ns <= last_imu_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring duplicate or regressing IMU timestamp.");
        return;
    }
    for (double cov : msg->orientation_covariance) {
        if (!std::isfinite(cov)) {
            return;
        }
    }
    if (msg->orientation_covariance[0] < 0.0 ||
        msg->orientation_covariance[4] < 0.0 ||
        msg->orientation_covariance[8] < 0.0) {
        return;
    }
    const std::array<double, 4> q_wxyz = {
        msg->orientation.w,
        msg->orientation.x,
        msg->orientation.y,
        msg->orientation.z,
    };
    std::array<double, 4> tilt_wxyz{};
    if (quad_nav_core::strip_yaw_from_quat_wxyz(q_wxyz, tilt_wxyz) != quad_nav_core::Status::kOk) {
        return;
    }
    latest_imu_quat_wxyz_ = tilt_wxyz;
    last_imu_stamp_ns_ = stamp_ns;
    has_imu_ = true;
}

void BridgeDetectorNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring Odometry with invalid timestamp.");
        return;
    }
    if (msg->header.frame_id != odom_frame_id_ || msg->child_frame_id != base_frame_id_) {
        return;
    }
    if (has_seen_odom_stamp_ && stamp_ns <= last_seen_odom_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring duplicate or regressing Odometry timestamp.");
        return;
    }
    has_seen_odom_stamp_ = true;
    last_seen_odom_stamp_ns_ = stamp_ns;

    auto& pending = get_or_create_pending_odom(stamp_ns);
    pending.has_odom = true;
    pending.odom_valid = false;

    const auto& pos = msg->pose.pose.position;
    const auto& ori = msg->pose.pose.orientation;
    const auto& lin = msg->twist.twist.linear;
    const auto& ang = msg->twist.twist.angular;
    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) ||
        !std::isfinite(ori.w) || !std::isfinite(ori.x) || !std::isfinite(ori.y) || !std::isfinite(ori.z) ||
        !std::isfinite(lin.x) || !std::isfinite(lin.y) || !std::isfinite(lin.z) ||
        !std::isfinite(ang.x) || !std::isfinite(ang.y) || !std::isfinite(ang.z)) {
        has_fault_odom_stamp_ = true;
        last_fault_odom_stamp_ns_ = stamp_ns;
        try_commit_paired_odom(stamp_ns);
        return;
    }
    const double qn = std::sqrt(ori.w * ori.w + ori.x * ori.x + ori.y * ori.y + ori.z * ori.z);
    if (!std::isfinite(qn) || qn < 1e-6) {
        has_fault_odom_stamp_ = true;
        last_fault_odom_stamp_ns_ = stamp_ns;
        try_commit_paired_odom(stamp_ns);
        return;
    }
    for (double c : msg->pose.covariance) {
        if (!std::isfinite(c)) {
            has_fault_odom_stamp_ = true;
            last_fault_odom_stamp_ns_ = stamp_ns;
            try_commit_paired_odom(stamp_ns);
            return;
        }
    }
    for (double c : msg->twist.covariance) {
        if (!std::isfinite(c)) {
            has_fault_odom_stamp_ = true;
            last_fault_odom_stamp_ns_ = stamp_ns;
            try_commit_paired_odom(stamp_ns);
            return;
        }
    }
    if (msg->pose.covariance[0] < 0.0 || msg->pose.covariance[7] < 0.0 ||
        msg->pose.covariance[14] < 0.0 || msg->pose.covariance[35] < 0.0) {
        has_fault_odom_stamp_ = true;
        last_fault_odom_stamp_ns_ = stamp_ns;
        try_commit_paired_odom(stamp_ns);
        return;
    }

    quad_nav_core::LegOdomState ost{};
    ost.sim_time_s = static_cast<double>(stamp_ns) * 1e-9;
    ost.initialized = true;
    ost.pos_odom = {pos.x, pos.y, pos.z};
    ost.quat_odom_body_wxyz = {ori.w / qn, ori.x / qn, ori.y / qn, ori.z / qn};
    ost.vel_body = {lin.x, lin.y, lin.z};
    ost.ang_vel_body = {ang.x, ang.y, ang.z};
    for (std::size_t i = 0; i < 36; ++i) {
        ost.pose_cov_6x6[i] = msg->pose.covariance[i];
        ost.twist_cov_6x6[i] = msg->twist.covariance[i];
    }

    pending.odom_valid = true;
    pending.odom = ost;
    try_commit_paired_odom(stamp_ns);
}

void BridgeDetectorNode::publish_markers(
    const builtin_interfaces::msg::Time& stamp,
    const quad_nav_core::BridgeDetectionResult& det,
    const quad_nav_core::BridgeTrackState& track) {
    visualization_msgs::msg::MarkerArray ma;

    visualization_msgs::msg::Marker del_all;
    del_all.header.stamp = stamp;
    del_all.header.frame_id = odom_frame_id_;
    del_all.ns = "quad_nav_bridge";
    del_all.id = 0;
    del_all.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(del_all);

    if (track.state == quad_nav_core::TrackState::kNone ||
        track.state == quad_nav_core::TrackState::kLost) {
        markers_pub_->publish(ma);
        return;
    }

    const double ex = track.entrance_odom[0];
    const double ey = track.entrance_odom[1];
    const double ez = track.entrance_odom[2];
    const double yaw = track.axis_yaw_odom;
    const double ca = std::cos(yaw);
    const double sa = std::sin(yaw);
    const double nx = -sa;
    const double ny = ca;
    const double hw = 0.5 * std::max(0.10, track.width_m);
    const double vis_len = (track.length_known && std::isfinite(track.length_m))
        ? track.length_m
        : std::max(0.60, det.covisible_length_m);

    // 1. Bridge outline & parallel left/right edges (LINE_LIST)
    visualization_msgs::msg::Marker edges;
    edges.header.stamp = stamp;
    edges.header.frame_id = odom_frame_id_;
    edges.ns = "quad_nav_bridge";
    edges.id = 1;
    edges.type = visualization_msgs::msg::Marker::LINE_LIST;
    edges.action = visualization_msgs::msg::Marker::ADD;
    edges.scale.x = 0.025;
    edges.color.r = track.is_locked ? 0.1f : 1.0f;
    edges.color.g = track.is_locked ? 0.95f : 0.85f;
    edges.color.b = track.is_locked ? 0.25f : 0.1f;
    edges.color.a = 0.95f;

    const auto p_el = make_pt(ex + hw * nx, ey + hw * ny, ez);
    const auto p_er = make_pt(ex - hw * nx, ey - hw * ny, ez);
    const auto p_fl = make_pt(ex + vis_len * ca + hw * nx, ey + vis_len * sa + hw * ny, ez);
    const auto p_fr = make_pt(ex + vis_len * ca - hw * nx, ey + vis_len * sa - hw * ny, ez);
    // Left edge, right edge, far visible cap
    edges.points.push_back(p_el); edges.points.push_back(p_fl);
    edges.points.push_back(p_er); edges.points.push_back(p_fr);
    edges.points.push_back(p_fl); edges.points.push_back(p_fr);
    ma.markers.push_back(edges);

    // 2. Entrance transverse edge (bold magenta line)
    visualization_msgs::msg::Marker entry_line;
    entry_line.header.stamp = stamp;
    entry_line.header.frame_id = odom_frame_id_;
    entry_line.ns = "quad_nav_bridge";
    entry_line.id = 2;
    entry_line.type = visualization_msgs::msg::Marker::LINE_STRIP;
    entry_line.action = visualization_msgs::msg::Marker::ADD;
    entry_line.scale.x = 0.035;
    entry_line.color.r = 1.0f;
    entry_line.color.g = 0.15f;
    entry_line.color.b = 0.75f;
    entry_line.color.a = 1.0f;
    entry_line.points.push_back(p_el);
    entry_line.points.push_back(p_er);
    ma.markers.push_back(entry_line);

    // 3. Centerline axis arrow from P2
    visualization_msgs::msg::Marker arrow;
    arrow.header.stamp = stamp;
    arrow.header.frame_id = odom_frame_id_;
    arrow.ns = "quad_nav_bridge";
    arrow.id = 3;
    arrow.type = visualization_msgs::msg::Marker::ARROW;
    arrow.action = visualization_msgs::msg::Marker::ADD;
    arrow.points.push_back(make_pt(ex, ey, ez + 0.03));
    arrow.points.push_back(make_pt(ex + 0.70 * ca, ey + 0.70 * sa, ez + 0.03));
    arrow.scale.x = 0.03;
    arrow.scale.y = 0.06;
    arrow.scale.z = 0.08;
    arrow.color.r = 0.1f;
    arrow.color.g = 0.85f;
    arrow.color.b = 1.0f;
    arrow.color.a = 1.0f;
    ma.markers.push_back(arrow);

    // 4. H-frame anchors P1, P2, (and P3, P4 ONLY when length_known == true!)
    visualization_msgs::msg::Marker anchors;
    anchors.header.stamp = stamp;
    anchors.header.frame_id = odom_frame_id_;
    anchors.ns = "quad_nav_bridge";
    anchors.id = 4;
    anchors.type = visualization_msgs::msg::Marker::SPHERE_LIST;
    anchors.action = visualization_msgs::msg::Marker::ADD;
    anchors.scale.x = 0.07;
    anchors.scale.y = 0.07;
    anchors.scale.z = 0.07;
    anchors.color.r = 1.0f;
    anchors.color.g = 0.35f;
    anchors.color.b = 0.1f;
    anchors.color.a = 1.0f;
    if (track.anchors.p1_valid) {
        anchors.points.push_back(make_pt(track.anchors.p1_odom[0], track.anchors.p1_odom[1], track.anchors.p1_odom[2] + 0.04));
    }
    if (track.anchors.p2_valid) {
        anchors.points.push_back(make_pt(track.anchors.p2_odom[0], track.anchors.p2_odom[1], track.anchors.p2_odom[2] + 0.04));
    }
    if (track.anchors.p3_valid) {
        anchors.points.push_back(make_pt(track.anchors.p3_odom[0], track.anchors.p3_odom[1], track.anchors.p3_odom[2] + 0.04));
    }
    if (track.anchors.p4_valid) {
        anchors.points.push_back(make_pt(track.anchors.p4_odom[0], track.anchors.p4_odom[1], track.anchors.p4_odom[2] + 0.04));
    }
    ma.markers.push_back(anchors);

    // 5. Floating lock status text
    visualization_msgs::msg::Marker txt;
    txt.header.stamp = stamp;
    txt.header.frame_id = odom_frame_id_;
    txt.ns = "quad_nav_bridge";
    txt.id = 5;
    txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    txt.action = visualization_msgs::msg::Marker::ADD;
    txt.pose.position = make_pt(ex, ey, ez + 0.28);
    txt.pose.orientation.w = 1.0;
    txt.scale.z = 0.09;
    txt.color.r = 1.0f;
    txt.color.g = 1.0f;
    txt.color.b = 1.0f;
    txt.color.a = 1.0f;
    std::ostringstream oss;
    oss << quad_nav_core::track_state_to_string(track.state)
        << " (" << track.consistent_votes << "/" << track.window_count << ")"
        << " W=" << std::fixed << std::setprecision(2) << track.width_m << "m"
        << " H=" << track.height_m << "m";
    if (track.length_known && std::isfinite(track.length_m)) {
        oss << " L=" << track.length_m << "m";
    } else {
        oss << " L=UNKNOWN";
    }
    txt.text = oss.str();
    ma.markers.push_back(txt);

    markers_pub_->publish(ma);
}

void BridgeDetectorNode::publish_status_json(
    const quad_nav_core::BridgeDetectionResult& det,
    const quad_nav_core::BridgeTrackState& track,
    bool vision_valid) {
    std_msgs::msg::String msg;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5);
    oss << "{"
        << "\"sim_time_s\":" << det.sim_time_s << ","
        << "\"vision_valid\":" << (vision_valid ? "true" : "false") << ","
        << "\"verdict\":\"" << quad_nav_core::evidence_status_to_string(det.verdict) << "\","
        << "\"reject_reason\":\"" << quad_nav_core::bridge_reject_reason_to_string(det.reject_reason) << "\","
        << "\"track_state\":\"" << quad_nav_core::track_state_to_string(track.state) << "\","
        << "\"is_locked\":" << (track.is_locked ? "true" : "false") << ","
        << "\"consistent_votes\":" << track.consistent_votes << ","
        << "\"window_count\":" << track.window_count << ","
        << "\"width_m\":" << track.width_m << ","
        << "\"height_m\":" << track.height_m << ","
        << "\"length_known\":" << (track.length_known ? "true" : "false") << ","
        << "\"length_m\":";
    if (track.length_known && std::isfinite(track.length_m)) {
        oss << track.length_m;
    } else {
        oss << "null";
    }
    oss << ","
        << "\"entrance_odom\":[" << track.entrance_odom[0] << "," << track.entrance_odom[1] << "," << track.entrance_odom[2] << "],"
        << "\"axis_yaw_odom\":" << track.axis_yaw_odom << ","
        << "\"p1_valid\":" << (track.anchors.p1_valid ? "true" : "false") << ","
        << "\"p2_valid\":" << (track.anchors.p2_valid ? "true" : "false") << ","
        << "\"p3_valid\":" << (track.anchors.p3_valid ? "true" : "false") << ","
        << "\"p4_valid\":" << (track.anchors.p4_valid ? "true" : "false")
        << "}";
    msg.data = oss.str();
    status_pub_->publish(msg);
}

void BridgeDetectorNode::on_depth_image(const sensor_msgs::msg::Image::SharedPtr msg) {
    if (!has_camera_info_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "Waiting for CameraInfo before running bridge detection.");
        return;
    }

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
            "Dropping duplicate or non-monotonic depth timestamp (never votes).");
        return;
    }

    const int32_t w = static_cast<int32_t>(msg->width);
    const int32_t h = static_cast<int32_t>(msg->height);
    if (w <= 0 || h <= 0 || w != intrinsics_.width || h != intrinsics_.height) {
        return;
    }

    // Require fresh IMU and available odom
    const bool imu_fresh = has_imu_ && (std::llabs(stamp_ns - last_imu_stamp_ns_) <= max_imu_age_ns_);
    if (!imu_fresh || !has_odom_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Skipping bridge detection: waiting for fresh IMU and /quad_nav/odom.");
        return;
    }

    const std::size_t n_pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    depth_m_scratch_.resize(n_pixels);
    valid_mask_scratch_.resize(n_pixels);

    const bool need_swap = ((msg->is_bigendian != 0U) != is_host_big_endian());
    const float min_d = detector_.config().support.min_depth_m;
    const float max_d = detector_.config().support.max_depth_m;

    if (msg->encoding == "32FC1") {
        if (msg->step < static_cast<uint32_t>(w) * sizeof(float) ||
            msg->data.size() < static_cast<std::size_t>(msg->step) * static_cast<std::size_t>(h)) {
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
        return;
    }

    std::size_t valid_pixel_count = 0;
    for (std::size_t i = 0; i < n_pixels; ++i) {
        const float z = depth_m_scratch_[i];
        const bool ok = (std::isfinite(z) && z >= min_d && z <= max_d);
        valid_mask_scratch_[i] = ok ? 1U : 0U;
        if (ok) {
            ++valid_pixel_count;
        }
    }
    const double valid_ratio = (n_pixels > 0U)
        ? (static_cast<double>(valid_pixel_count) / static_cast<double>(n_pixels))
        : 0.0;
    const bool vision_valid = (valid_ratio >= 0.05);

    quad_nav_core::DepthFrameView view{};
    view.sim_time_s = static_cast<double>(stamp_ns) * 1e-9;
    view.step_index = frame_counter_++;
    view.depth_m = depth_m_scratch_.data();
    view.valid_mask = valid_mask_scratch_.data();
    view.intrinsics = intrinsics_;
    view.T_body_optical = T_body_optical_;

    quad_nav_core::BridgeDetectionResult det_res{};
    const auto det_st = detector_.detect(view, latest_imu_quat_wxyz_, det_res);
    if (det_st != quad_nav_core::Status::kOk) {
        return;
    }

    if (has_unpaired_or_invalid_odom_near(stamp_ns)) {
        det_res.verdict = quad_nav_core::EvidenceStatus::kReject;
    }

    quad_nav_core::BridgeTrackState track_st{};
    const auto tr_st = track_bank_.update_from_buffer(det_res, track_st);
    if (tr_st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Skipping track update: %s", quad_nav_core::status_to_string(tr_st));
        return;
    }

    has_last_depth_stamp_ = true;
    last_depth_stamp_ns_ = stamp_ns;

    publish_markers(msg->header.stamp, det_res, track_st);
    publish_status_json(det_res, track_st, vision_valid);

    if (track_st.is_locked) {
        geometry_msgs::msg::PoseStamped pose_msg;
        pose_msg.header.stamp = msg->header.stamp;
        pose_msg.header.frame_id = odom_frame_id_;
        pose_msg.pose.position.x = track_st.entrance_odom[0];
        pose_msg.pose.position.y = track_st.entrance_odom[1];
        pose_msg.pose.position.z = track_st.entrance_odom[2];
        pose_msg.pose.orientation.w = std::cos(0.5 * track_st.axis_yaw_odom);
        pose_msg.pose.orientation.x = 0.0;
        pose_msg.pose.orientation.y = 0.0;
        pose_msg.pose.orientation.z = std::sin(0.5 * track_st.axis_yaw_odom);
        track_pose_pub_->publish(pose_msg);
    }
}

}  // namespace quad_nav_ros2
