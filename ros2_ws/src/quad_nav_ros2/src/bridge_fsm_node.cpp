#include "quad_nav_ros2/bridge_fsm_node.hpp"

#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "quad_nav_core/depth_projection.hpp"

namespace quad_nav_ros2 {

namespace {

// Pure integer nanosecond timestamp validation (never calls rclcpp::Time, which throws on negative sec).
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

inline double wrap_angle_local(double a) noexcept {
    while (a > M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

bool quat_to_yaw(double w, double x, double y, double z, double& yaw_out) noexcept {
    if (!std::isfinite(w) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return false;
    }
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    if (!std::isfinite(n) || n < 1e-6) {
        return false;
    }
    w /= n;
    x /= n;
    y /= n;
    z /= n;
    yaw_out = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    return std::isfinite(yaw_out);
}

bool extract_json_number(const std::string& json, const std::string& key, double& val_out) noexcept {
    const std::string needle = "\"" + key + "\":";
    const std::size_t pos = json.find(needle);
    if (pos == std::string::npos) {
        return false;
    }
    std::size_t i = pos + needle.size();
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) {
        ++i;
    }
    if (i >= json.size() || json.compare(i, 4, "null") == 0) {
        return false;
    }
    try {
        std::size_t consumed = 0;
        const double v = std::stod(json.substr(i), &consumed);
        if (consumed > 0 && std::isfinite(v)) {
            val_out = v;
            return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

bool extract_json_bool(const std::string& json, const std::string& key, bool& val_out) noexcept {
    const std::string needle = "\"" + key + "\":";
    const std::size_t pos = json.find(needle);
    if (pos == std::string::npos) {
        return false;
    }
    std::size_t i = pos + needle.size();
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) {
        ++i;
    }
    if (json.compare(i, 4, "true") == 0) {
        val_out = true;
        return true;
    }
    if (json.compare(i, 5, "false") == 0) {
        val_out = false;
        return true;
    }
    return false;
}

geometry_msgs::msg::Point make_pt(double x, double y, double z) {
    geometry_msgs::msg::Point p;
    p.x = x;
    p.y = y;
    p.z = z;
    return p;
}

}  // namespace

BridgeFsmNode::BridgeFsmNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("bridge_fsm_node", options) {
    const auto depth_topic = this->declare_parameter<std::string>("depth_topic", "/camera/depth/image_rect_raw");
    const auto cam_info_topic = this->declare_parameter<std::string>("camera_info_topic", "/camera/depth/camera_info");
    const auto odom_topic = this->declare_parameter<std::string>("odom_topic", "/quad_nav/odom");
    const auto odom_status_topic = this->declare_parameter<std::string>("odom_status_topic", "/quad_nav/odom_status");
    const auto track_topic = this->declare_parameter<std::string>("bridge_track_topic", "/quad_nav/bridge_track");
    const auto status_topic = this->declare_parameter<std::string>("bridge_status_topic", "/quad_nav/bridge_status");
    const auto joint_topic = this->declare_parameter<std::string>("joint_states_topic", "/joint_states");
    const auto imu_topic = this->declare_parameter<std::string>("imu_topic", "/imu/data");

    const auto cmd_topic = this->declare_parameter<std::string>("fsm_cmd_vel_topic", "/quad_nav/fsm_cmd_vel");
    const auto state_topic = this->declare_parameter<std::string>("fsm_state_topic", "/quad_nav/fsm_state");
    const auto markers_topic = this->declare_parameter<std::string>("fsm_markers_topic", "/quad_nav/fsm_markers");

    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");

    control_rate_hz_ = this->declare_parameter<double>("control_rate_hz", 50.0);
    if (!std::isfinite(control_rate_hz_) || control_rate_hz_ <= 0.0 || control_rate_hz_ > 500.0) {
        throw std::invalid_argument("control_rate_hz must be finite in (0, 500]");
    }
    control_dt_s_ = 1.0 / control_rate_hz_;

    odom_timeout_sec_ = this->declare_parameter<double>("odom_timeout_sec", 0.15);
    if (!std::isfinite(odom_timeout_sec_) || odom_timeout_sec_ <= 0.0) {
        throw std::invalid_argument("odom_timeout_sec must be finite and > 0");
    }
    joint_timeout_sec_ = this->declare_parameter<double>("joint_timeout_sec", 0.25);
    if (!std::isfinite(joint_timeout_sec_) || joint_timeout_sec_ <= 0.0) {
        throw std::invalid_argument("joint_timeout_sec must be finite and > 0");
    }
    max_pos_var_m2_ = this->declare_parameter<double>("max_pos_var_m2", 0.50);
    if (!std::isfinite(max_pos_var_m2_) || max_pos_var_m2_ <= 0.0) {
        throw std::invalid_argument("max_pos_var_m2 must be finite and > 0");
    }

    const auto def_ext = quad_nav_core::make_d435i_default_extrinsics();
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
    if (quad_nav_core::extrinsics_to_T_body_optical(extrinsics_, T_body_optical_) != quad_nav_core::Status::kOk) {
        throw std::invalid_argument("Invalid camera extrinsics");
    }

    quad_nav_core::BridgeFsmConfig cfg{};
    cfg.default_bridge_width_m = this->declare_parameter<double>("default_bridge_width_m", cfg.default_bridge_width_m);
    cfg.default_bridge_length_m = this->declare_parameter<double>("default_bridge_length_m", cfg.default_bridge_length_m);
    cfg.approach_offset_a_m = this->declare_parameter<double>("approach_offset_a_m", cfg.approach_offset_a_m);
    cfg.max_align_time_s = this->declare_parameter<double>("max_align_time_s", cfg.max_align_time_s);
    cfg.cross_speed_m_s = this->declare_parameter<double>("cross_speed_m_s", cfg.cross_speed_m_s);
    cfg.verify_speed_m_s = this->declare_parameter<double>("verify_speed_m_s", cfg.verify_speed_m_s);
    cfg.max_early_vision_loss_frames = static_cast<int32_t>(
        this->declare_parameter<int64_t>("max_early_vision_loss_frames", cfg.max_early_vision_loss_frames));
    cfg.early_vision_timeout_s = this->declare_parameter<double>("early_vision_timeout_s", cfg.early_vision_timeout_s);
    cfg.max_blind_dist_m = this->declare_parameter<double>("max_blind_dist_m", cfg.max_blind_dist_m);
    cfg.max_blind_time_s = this->declare_parameter<double>("max_blind_time_s", cfg.max_blind_time_s);
    cfg.rear_foot_clear_margin_m = this->declare_parameter<double>(
        "rear_foot_clear_margin_m", cfg.rear_foot_clear_margin_m);
    cfg.odom_timeout_s = odom_timeout_sec_;

    status_width_m_ = cfg.default_bridge_width_m;
    status_length_m_ = cfg.default_bridge_length_m;

    const auto cfg_st = fsm_.configure(cfg);
    if (cfg_st != quad_nav_core::Status::kOk) {
        throw std::invalid_argument(
            std::string("Invalid BridgeFsmConfig: ") + quad_nav_core::status_to_string(cfg_st));
    }

    for (std::size_t i = 0; i < quad_nav_core::kNumJoints; ++i) {
        canonical_joint_index_[quad_nav_core::kCanonicalJointNames[i]] = i;
    }

    auto sensor_qos = rclcpp::SensorDataQoS();
    auto reliable_qos = rclcpp::QoS(rclcpp::KeepLast(20)).reliable();

    cmd_pub_ = this->create_publisher<geometry_msgs::msg::TwistStamped>(cmd_topic, reliable_qos);
    state_pub_ = this->create_publisher<std_msgs::msg::String>(state_topic, reliable_qos);
    markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(markers_topic, reliable_qos);

    cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        cam_info_topic, reliable_qos,
        std::bind(&BridgeFsmNode::on_camera_info, this, std::placeholders::_1));
    depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        depth_topic, sensor_qos,
        std::bind(&BridgeFsmNode::on_depth_image, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, reliable_qos,
        std::bind(&BridgeFsmNode::on_odom, this, std::placeholders::_1));
    odom_status_sub_ = this->create_subscription<geometry_msgs::msg::Vector3Stamped>(
        odom_status_topic, reliable_qos,
        std::bind(&BridgeFsmNode::on_odom_status, this, std::placeholders::_1));
    track_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        track_topic, reliable_qos,
        std::bind(&BridgeFsmNode::on_bridge_track, this, std::placeholders::_1));
    status_sub_ = this->create_subscription<std_msgs::msg::String>(
        status_topic, reliable_qos,
        std::bind(&BridgeFsmNode::on_bridge_status, this, std::placeholders::_1));
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        joint_topic, sensor_qos,
        std::bind(&BridgeFsmNode::on_joint_states, this, std::placeholders::_1));
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, sensor_qos,
        std::bind(&BridgeFsmNode::on_imu, this, std::placeholders::_1));

    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(control_dt_s_));
    timer_ = this->create_wall_timer(period, std::bind(&BridgeFsmNode::on_timer, this));

    RCLCPP_INFO(
        this->get_logger(),
        "bridge_fsm_node started | odom=%s track=%s joints=%s imu=%s -> cmd=%s state=%s markers=%s (%.1fHz)",
        odom_topic.c_str(), track_topic.c_str(), joint_topic.c_str(), imu_topic.c_str(),
        cmd_topic.c_str(), state_topic.c_str(), markers_topic.c_str(), control_rate_hz_);
}

void BridgeFsmNode::on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    quad_nav_core::CameraIntrinsics intr{};
    const auto st = quad_nav_core::validate_intrinsics_matrix_3x3(
        msg->k.data(),
        static_cast<int32_t>(msg->width),
        static_cast<int32_t>(msg->height),
        intr);
    if (st != quad_nav_core::Status::kOk) {
        return;
    }
    cam_intrinsics_ = intr;
    cam_frame_id_ = msg->header.frame_id;
    has_cam_info_ = true;
}

void BridgeFsmNode::on_depth_image(const sensor_msgs::msg::Image::SharedPtr msg) {
    if (!has_cam_info_ || !has_imu_) {
        return;
    }
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (last_depth_stamp_ns_ > 0 && stamp_ns <= last_depth_stamp_ns_) {
        return;
    }
    if (!cam_frame_id_.empty() && msg->header.frame_id != cam_frame_id_) {
        return;
    }
    const int32_t W = static_cast<int32_t>(msg->width);
    const int32_t H = static_cast<int32_t>(msg->height);
    if (W != cam_intrinsics_.width || H != cam_intrinsics_.height || W <= 0 || H <= 0) {
        return;
    }
    const bool is_32f = (msg->encoding == "32FC1");
    const bool is_16u = (msg->encoding == "16UC1");
    if (!is_32f && !is_16u) {
        return;
    }
    const std::size_t elem_sz = is_32f ? 4U : 2U;
    const std::size_t row_bytes = static_cast<std::size_t>(W) * elem_sz;
    if (msg->step < row_bytes || msg->data.size() < static_cast<std::size_t>(H) * msg->step) {
        return;
    }
    const bool swap_bytes = ((msg->is_bigendian != 0U) != is_host_big_endian());
    const std::size_t n_pix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    pending_depth_buf_.resize(n_pix);
    pending_mask_buf_.resize(n_pix);
    std::size_t valid_cnt = 0;

    for (int32_t v = 0; v < H; ++v) {
        const uint8_t* row_ptr = msg->data.data() + static_cast<std::size_t>(v) * msg->step;
        const std::size_t dst_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(W);
        for (int32_t u = 0; u < W; ++u) {
            float d_m = std::numeric_limits<float>::quiet_NaN();
            if (is_32f) {
                uint32_t raw = 0;
                std::memcpy(&raw, row_ptr + static_cast<std::size_t>(u) * 4U, 4U);
                if (swap_bytes) raw = bswap32(raw);
                std::memcpy(&d_m, &raw, 4U);
            } else {
                uint16_t raw = 0;
                std::memcpy(&raw, row_ptr + static_cast<std::size_t>(u) * 2U, 2U);
                if (swap_bytes) raw = bswap16(raw);
                if (raw > 0U) d_m = static_cast<float>(raw) * 1e-3f;
            }
            const bool ok = std::isfinite(d_m) && d_m >= 0.28f && d_m <= 3.50f;
            pending_depth_buf_[dst_off + static_cast<std::size_t>(u)] = ok ? d_m : std::numeric_limits<float>::quiet_NaN();
            pending_mask_buf_[dst_off + static_cast<std::size_t>(u)] = ok ? 1U : 0U;
            if (ok) ++valid_cnt;
        }
    }

    last_depth_stamp_ns_ = stamp_ns;
    ++depth_frame_counter_;
    pending_depth_time_s_ = static_cast<double>(stamp_ns) * 1e-9;
    pending_depth_valid_ratio_ = (n_pix > 0U)
        ? (static_cast<double>(valid_cnt) / static_cast<double>(n_pix)) : 0.0;
    pending_depth_imu_wxyz_ = latest_imu_tilt_wxyz_;
    pending_depth_ = true;
}

BridgeFsmNode::PendingOdomSample& BridgeFsmNode::get_or_create_pending_odom(int64_t stamp_ns) {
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

void BridgeFsmNode::try_commit_paired_odom(int64_t stamp_ns) {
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
            if (has_odom_) {
                latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
                latest_odom_.confidence = 0.0;
                publish_cmd(0.0, 0.0, 0.0);
            }
            return;
        }
        if (has_odom_ && stamp_ns <= last_odom_stamp_ns_) {
            return;
        }

        quad_nav_core::LegOdomState st = pair.odom;
        const double xy_var = st.pose_cov_6x6[0] + st.pose_cov_6x6[7];
        if (xy_var > max_pos_var_m2_) {
            st.health = quad_nav_core::LegOdomHealth::kDegraded;
            st.confidence = 0.0;
        } else {
            st.health = pair.health;
            st.confidence = pair.confidence;
        }
        st.active_stance_legs = pair.stance_legs;

        has_odom_ = true;
        last_odom_stamp_ns_ = stamp_ns;
        last_odom_rx_steady_ = std::chrono::steady_clock::now();
        latest_odom_ = st;

        if (st.health != quad_nav_core::LegOdomHealth::kHealthy) {
            publish_cmd(0.0, 0.0, 0.0);
        }
        return;
    }
}

void BridgeFsmNode::on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg) {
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
        if (has_odom_) {
            latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
            latest_odom_.confidence = 0.0;
            publish_cmd(0.0, 0.0, 0.0);
        }
        return;
    }
    const long long iv = std::llround(msg->vector.x);
    if (iv < 0 || iv > 4 || std::abs(msg->vector.x - static_cast<double>(iv)) > 1e-3) {
        pending.status_valid = false;
        if (has_odom_) {
            latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
            latest_odom_.confidence = 0.0;
            publish_cmd(0.0, 0.0, 0.0);
        }
        return;
    }

    pending.status_valid = true;
    pending.health = static_cast<quad_nav_core::LegOdomHealth>(iv);
    pending.confidence = msg->vector.y;
    pending.stance_legs = static_cast<int32_t>(std::llround(msg->vector.z));

    if (pending.health != quad_nav_core::LegOdomHealth::kHealthy ||
        pending.confidence < fsm_.config().min_odom_confidence_cross) {
        if (has_odom_ && stamp_ns >= last_odom_stamp_ns_) {
            latest_odom_.health = pending.health;
            latest_odom_.confidence = pending.confidence;
            latest_odom_.active_stance_legs = pending.stance_legs;
        }
        publish_cmd(0.0, 0.0, 0.0);
    }

    try_commit_paired_odom(stamp_ns);
}

void BridgeFsmNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (msg->header.frame_id != odom_frame_id_ || msg->child_frame_id != base_frame_id_) {
        return;
    }
    if (has_seen_odom_stamp_ && stamp_ns <= last_seen_odom_stamp_ns_) {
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
        if (has_odom_) {
            latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
            latest_odom_.confidence = 0.0;
            publish_cmd(0.0, 0.0, 0.0);
        }
        return;
    }
    const double qn = std::sqrt(ori.w * ori.w + ori.x * ori.x + ori.y * ori.y + ori.z * ori.z);
    if (!std::isfinite(qn) || qn < 1e-6) {
        if (has_odom_) {
            latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
            latest_odom_.confidence = 0.0;
            publish_cmd(0.0, 0.0, 0.0);
        }
        return;
    }
    for (double c : msg->pose.covariance) {
        if (!std::isfinite(c)) {
            if (has_odom_) {
                latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
                latest_odom_.confidence = 0.0;
                publish_cmd(0.0, 0.0, 0.0);
            }
            return;
        }
    }
    for (double c : msg->twist.covariance) {
        if (!std::isfinite(c)) {
            if (has_odom_) {
                latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
                latest_odom_.confidence = 0.0;
                publish_cmd(0.0, 0.0, 0.0);
            }
            return;
        }
    }
    if (msg->pose.covariance[0] < 0.0 || msg->pose.covariance[7] < 0.0 ||
        msg->pose.covariance[14] < 0.0 || msg->pose.covariance[35] < 0.0) {
        if (has_odom_) {
            latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
            latest_odom_.confidence = 0.0;
            publish_cmd(0.0, 0.0, 0.0);
        }
        return;
    }

    const Eigen::Quaterniond q_ob(ori.w / qn, ori.x / qn, ori.y / qn, ori.z / qn);
    const Eigen::Vector3d v_body(lin.x, lin.y, lin.z);
    const Eigen::Vector3d v_odom = q_ob.toRotationMatrix() * v_body;

    quad_nav_core::LegOdomState st{};
    st.sim_time_s = static_cast<double>(stamp_ns) * 1e-9;
    st.initialized = true;
    st.pos_odom = {pos.x, pos.y, pos.z};
    st.quat_odom_body_wxyz = {q_ob.w(), q_ob.x(), q_ob.y(), q_ob.z()};
    st.vel_body = {v_body.x(), v_body.y(), v_body.z()};
    st.vel_odom = {v_odom.x(), v_odom.y(), v_odom.z()};
    st.ang_vel_body = {ang.x, ang.y, ang.z};
    for (std::size_t i = 0; i < 36; ++i) {
        st.pose_cov_6x6[i] = msg->pose.covariance[i];
        st.twist_cov_6x6[i] = msg->twist.covariance[i];
    }

    pending.odom_valid = true;
    pending.odom = st;
    try_commit_paired_odom(stamp_ns);

    if (has_odom_ && (stamp_ns - last_odom_stamp_ns_) > 45000000LL) {
        latest_odom_.health = quad_nav_core::LegOdomHealth::kFault;
        latest_odom_.confidence = 0.0;
        publish_cmd(0.0, 0.0, 0.0);
    }
}

void BridgeFsmNode::on_bridge_track(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (msg->header.frame_id != odom_frame_id_) {
        return;
    }
    if (has_track_ && stamp_ns <= last_track_stamp_ns_) {
        return;
    }
    const auto& p = msg->pose.position;
    const auto& o = msg->pose.orientation;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        return;
    }
    double yaw = 0.0;
    if (!quat_to_yaw(o.w, o.x, o.y, o.z, yaw)) {
        return;
    }

    quad_nav_core::BridgeTrackState tr{};
    tr.track_id = 1;
    tr.state = quad_nav_core::TrackState::kLocked;
    tr.is_locked = true;
    tr.last_update_time_s = static_cast<double>(stamp_ns) * 1e-9;
    tr.entrance_odom = {p.x, p.y, p.z};
    tr.axis_yaw_odom = yaw;
    tr.width_m = status_width_m_;
    tr.height_m = status_height_m_;
    tr.length_known = status_length_known_;
    tr.length_m = status_length_known_ ? status_length_m_ : std::numeric_limits<double>::quiet_NaN();
    tr.consistent_votes = 4;
    tr.window_count = 6;
    tr.confidence = 0.90;

    has_track_ = true;
    last_track_stamp_ns_ = stamp_ns;
    latest_track_ = tr;
    pending_new_vision_ = true;
    pending_vision_valid_ = true;
}

void BridgeFsmNode::on_bridge_status(const std_msgs::msg::String::SharedPtr msg) {
    const std::string& s = msg->data;
    double w = 0.0, h = 0.0, L = 0.0;
    bool len_known = false;
    bool is_locked = false;
    bool vis_valid = true;

    if (extract_json_number(s, "width_m", w) && w > 0.10 && w < 2.0) {
        status_width_m_ = w;
    }
    if (extract_json_number(s, "height_m", h) && h > 0.01 && h < 0.8) {
        status_height_m_ = h;
    }
    if (extract_json_bool(s, "length_known", len_known)) {
        status_length_known_ = len_known;
        if (len_known && extract_json_number(s, "length_m", L) && L > 0.30 && L < 8.0) {
            status_length_m_ = L;
        }
    }
    if (extract_json_bool(s, "vision_valid", vis_valid)) {
        pending_new_vision_ = true;
        pending_vision_valid_ = vis_valid;
        if (!vis_valid) {
            latest_track_.is_locked = false;
        }
    } else if (extract_json_bool(s, "is_locked", is_locked)) {
        if (!is_locked) {
            latest_track_.is_locked = false;
        }
    }
    has_status_msg_ = true;
}

void BridgeFsmNode::on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (has_joints_ && stamp_ns <= last_joint_stamp_ns_) {
        return;
    }
    if (msg->name.size() != msg->position.size() ||
        (!msg->velocity.empty() && msg->velocity.size() != msg->name.size()) ||
        (!msg->effort.empty() && msg->effort.size() != msg->name.size()) ||
        msg->name.size() < quad_nav_core::kNumJoints ||
        msg->name.size() > 64U) {
        return;
    }
    for (double v : msg->velocity) {
        if (!std::isfinite(v)) {
            return;
        }
    }

    std::array<double, quad_nav_core::kNumJoints> q_mapped{};
    std::array<bool, quad_nav_core::kNumJoints> seen{};
    std::size_t matched = 0;
    for (std::size_t i = 0; i < msg->name.size(); ++i) {
        const auto it = canonical_joint_index_.find(msg->name[i]);
        if (it == canonical_joint_index_.end()) {
            continue;
        }
        const double val = msg->position[i];
        if (!std::isfinite(val)) {
            return;
        }
        const std::size_t idx = it->second;
        if (seen[idx]) {
            return;  // Reject duplicate canonical joint names!
        }
        seen[idx] = true;
        q_mapped[idx] = val;
        ++matched;
    }
    if (matched != quad_nav_core::kNumJoints) {
        return;
    }
    latest_q_ = q_mapped;
    last_joint_stamp_ns_ = stamp_ns;
    last_joint_rx_steady_ = std::chrono::steady_clock::now();
    has_joints_ = true;
}

void BridgeFsmNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (has_imu_ && stamp_ns <= last_imu_stamp_ns_) {
        return;
    }
    for (double c : msg->orientation_covariance) {
        if (!std::isfinite(c)) {
            return;
        }
    }
    if (msg->orientation_covariance[0] < 0.0 ||
        msg->orientation_covariance[4] < 0.0 ||
        msg->orientation_covariance[8] < 0.0) {
        return;
    }
    const std::array<double, 4> q_wxyz = {
        msg->orientation.w, msg->orientation.x, msg->orientation.y, msg->orientation.z};
    std::array<double, 4> tilt_wxyz{};
    if (quad_nav_core::strip_yaw_from_quat_wxyz(q_wxyz, tilt_wxyz) != quad_nav_core::Status::kOk) {
        return;
    }
    latest_imu_tilt_wxyz_ = tilt_wxyz;
    last_imu_stamp_ns_ = stamp_ns;
    has_imu_ = true;
}

void BridgeFsmNode::on_timer() {
    if (!has_odom_ || !has_joints_) {
        publish_cmd(0.0, 0.0, 0.0);
        return;
    }

    const auto now_steady = std::chrono::steady_clock::now();
    const double odom_age_s = std::chrono::duration<double>(now_steady - last_odom_rx_steady_).count();
    const double joint_age_s = std::chrono::duration<double>(now_steady - last_joint_rx_steady_).count();
    if (joint_age_s > joint_timeout_sec_) {
        publish_cmd(0.0, 0.0, 0.0);
        return;
    }

    // Advance strictly monotonic FSM clock aligned with odom or wall dt
    const double cand_t = latest_odom_.sim_time_s;
    if (cand_t > fsm_sim_time_s_ + 1e-6) {
        fsm_sim_time_s_ = cand_t;
    } else {
        fsm_sim_time_s_ += control_dt_s_;
    }

    const quad_nav_core::BridgeTrackState* tr_ptr =
        (has_track_ && latest_track_.is_locked) ? &latest_track_ : nullptr;
    bool new_vis = pending_new_vision_;
    bool vis_valid = pending_vision_valid_;
    pending_new_vision_ = false;

    // On-deck visual observer during CROSS / ALIGN when live depth stream is subscribed!
    quad_nav_core::BridgeDeckAheadObs deck_obs{};
    const quad_nav_core::BridgeDeckAheadObs* deck_obs_ptr = nullptr;
    if (pending_depth_ && has_cam_info_) {
        const bool depth_valid = (pending_depth_valid_ratio_ >= 0.05);
        const auto st_cur = fsm_.state();
        if (st_cur == quad_nav_core::BridgeFsmState::kCross ||
            st_cur == quad_nav_core::BridgeFsmState::kAlign) {
            double ryaw = 0.0;
            quat_to_yaw(
                latest_odom_.quat_odom_body_wxyz[0],
                latest_odom_.quat_odom_body_wxyz[1],
                latest_odom_.quat_odom_body_wxyz[2],
                latest_odom_.quat_odom_body_wxyz[3],
                ryaw);
            const double expected_w = (last_fsm_out_.bridge_width_m > 0.15)
                ? last_fsm_out_.bridge_width_m : status_width_m_;
            const double expected_h = status_height_m_;
            const double expected_yaw_bg = wrap_angle_local(last_fsm_out_.bridge_axis_yaw_odom - ryaw);
            const double expected_lat_bg = -last_fsm_out_.robot_y_in_h_m;

            quad_nav_core::DepthFrameView dv{};
            dv.sim_time_s = pending_depth_time_s_;
            dv.step_index = depth_frame_counter_;
            dv.depth_m = pending_depth_buf_.data();
            dv.valid_mask = pending_mask_buf_.data();
            dv.intrinsics = cam_intrinsics_;
            dv.T_body_optical = T_body_optical_;
            if (quad_nav_core::observe_bridge_deck_ahead(
                    dv, pending_depth_imu_wxyz_, expected_w, expected_h,
                    expected_yaw_bg, expected_lat_bg, deck_obs) == quad_nav_core::Status::kOk) {
                deck_obs_ptr = &deck_obs;
                new_vis = true;
                vis_valid = deck_obs.valid_frame && depth_valid;
            }
        }
        pending_depth_ = false;
    }

    quad_nav_core::BridgeFsmOutput out{};
    const auto st = fsm_.step(
        fsm_sim_time_s_,
        latest_odom_,
        odom_age_s,
        latest_q_,
        tr_ptr,
        new_vis,
        vis_valid,
        deck_obs_ptr,
        out);
    last_fsm_out_ = out;

    if (st != quad_nav_core::Status::kOk ||
        !std::isfinite(out.vx_cmd) || !std::isfinite(out.vy_cmd) || !std::isfinite(out.wz_cmd)) {
        publish_cmd(0.0, 0.0, 0.0);
    } else {
        publish_cmd(out.vx_cmd, out.vy_cmd, out.wz_cmd);
    }
    publish_state_json(out);
    publish_markers(out);
}

void BridgeFsmNode::publish_cmd(double vx, double vy, double wz) {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = this->get_clock()->now();
    msg.header.frame_id = base_frame_id_;
    msg.twist.linear.x = vx;
    msg.twist.linear.y = vy;
    msg.twist.linear.z = 0.0;
    msg.twist.angular.x = 0.0;
    msg.twist.angular.y = 0.0;
    msg.twist.angular.z = wz;
    cmd_pub_->publish(msg);
}

void BridgeFsmNode::publish_state_json(const quad_nav_core::BridgeFsmOutput& out) {
    auto fmt_num = [](double v) -> std::string {
        if (!std::isfinite(v)) {
            return "null";
        }
        std::ostringstream s;
        s << std::fixed << std::setprecision(4) << v;
        return s.str();
    };
    std::ostringstream oss;
    oss << "{"
        << "\"state\":\"" << quad_nav_core::fsm_state_to_string(out.state) << "\","
        << "\"hold_reason\":\"" << quad_nav_core::hold_reason_to_string(out.hold_reason) << "\","
        << "\"vx_cmd\":" << fmt_num(out.vx_cmd) << ","
        << "\"vy_cmd\":" << fmt_num(out.vy_cmd) << ","
        << "\"wz_cmd\":" << fmt_num(out.wz_cmd) << ","
        << "\"entrance_frozen\":" << (out.entrance_frozen ? "true" : "false") << ","
        << "\"exit_locked\":" << (out.exit_locked ? "true" : "false") << ","
        << "\"exit_frozen\":" << (out.exit_frozen ? "true" : "false") << ","
        << "\"blind_mode_active\":" << (out.blind_mode_active ? "true" : "false") << ","
        << "\"clearance_gate_passed\":" << (out.clearance_gate_passed ? "true" : "false") << ","
        << "\"all_feet_cleared_exit\":" << (out.all_feet_cleared_exit ? "true" : "false") << ","
        << "\"skill_completed\":" << (out.skill_completed ? "true" : "false") << ","
        << "\"plan_version\":" << out.plan_version << ","
        << "\"bridge_width_m\":" << fmt_num(out.bridge_width_m) << ","
        << "\"bridge_length_m\":" << fmt_num(out.bridge_length_m) << ","
        << "\"robot_x_in_h_m\":" << fmt_num(out.robot_x_in_h_m) << ","
        << "\"robot_y_in_h_m\":" << fmt_num(out.robot_y_in_h_m) << ","
        << "\"clearance_margin_m\":" << fmt_num(out.clearance_margin_m) << ","
        << "\"blind_dist_m\":" << fmt_num(out.blind_dist_m) << ","
        << "\"rear_foot_min_s_past_exit_m\":" << fmt_num(out.rear_foot_min_s_past_exit_m)
        << "}";
    std_msgs::msg::String msg;
    msg.data = oss.str();
    state_pub_->publish(msg);
}

void BridgeFsmNode::publish_markers(const quad_nav_core::BridgeFsmOutput& out) {
    visualization_msgs::msg::MarkerArray arr;
    const auto stamp = this->get_clock()->now();
    int32_t mid = 0;

    // 1. State HUD text above robot
    {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = odom_frame_id_;
        m.ns = "fsm_hud";
        m.id = mid++;
        m.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = latest_odom_.pos_odom[0];
        m.pose.position.y = latest_odom_.pos_odom[1];
        m.pose.position.z = latest_odom_.pos_odom[2] + 0.55;
        m.pose.orientation.w = 1.0;
        m.scale.z = 0.12;
        m.color.a = 1.0f;
        if (out.state == quad_nav_core::BridgeFsmState::kHold) {
            m.color.r = 1.0f; m.color.g = 0.25f; m.color.b = 0.25f;
        } else if (out.state == quad_nav_core::BridgeFsmState::kNext) {
            m.color.r = 0.2f; m.color.g = 1.0f; m.color.b = 0.4f;
        } else if (out.blind_mode_active) {
            m.color.r = 1.0f; m.color.g = 0.65f; m.color.b = 0.1f;
        } else {
            m.color.r = 0.2f; m.color.g = 0.9f; m.color.b = 1.0f;
        }
        std::ostringstream txt;
        txt << quad_nav_core::fsm_state_to_string(out.state);
        if (out.hold_reason != quad_nav_core::BridgeHoldReason::kNone) {
            txt << " [" << quad_nav_core::hold_reason_to_string(out.hold_reason) << "]";
        }
        if (out.blind_mode_active) {
            txt << " (BLIND)";
        }
        m.text = txt.str();
        arr.markers.push_back(std::move(m));
    }

    // 2. Planned active path (S-curve alignment or straight crossing path)
    if (fsm_.has_active_path() && fsm_.active_path().points.size() >= 2) {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = odom_frame_id_;
        m.ns = "fsm_path";
        m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_STRIP;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.03;
        m.color.a = 0.95f;
        m.color.r = 0.15f; m.color.g = 0.85f; m.color.b = 1.0f;
        for (const auto& pt : fsm_.active_path().points) {
            m.points.push_back(make_pt(pt.x, pt.y, -0.20));
        }
        arr.markers.push_back(std::move(m));
    }

    // 3. Four-foot FK(q) envelope spheres & polygon in odom
    {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = odom_frame_id_;
        m.ns = "fk_feet";
        m.id = mid++;
        m.type = visualization_msgs::msg::Marker::SPHERE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.05; m.scale.y = 0.05; m.scale.z = 0.05;
        m.color.a = 0.95f;
        m.color.r = 1.0f; m.color.g = 0.85f; m.color.b = 0.1f;
        for (std::size_t leg = 0; leg < 4; ++leg) {
            m.points.push_back(make_pt(
                out.foot_pos_odom[leg][0], out.foot_pos_odom[leg][1], out.foot_pos_odom[leg][2]));
        }
        arr.markers.push_back(std::move(m));
    }

    // 4. Frozen entrance edge P2, exit edge P4, and clearance safety corridor
    if (out.bridge_width_m > 0.10 &&
        (out.state != quad_nav_core::BridgeFsmState::kSearch || out.entrance_frozen)) {
        const double ca = std::cos(out.bridge_axis_yaw_odom);
        const double sa = std::sin(out.bridge_axis_yaw_odom);
        const double hw = 0.5 * out.bridge_width_m;
        const double z_d = out.p2_odom[2];

        auto edge_line = [&](const std::array<double, 3>& center, float r, float g, float b, const char* ns) {
            visualization_msgs::msg::Marker m;
            m.header.stamp = stamp;
            m.header.frame_id = odom_frame_id_;
            m.ns = ns;
            m.id = mid++;
            m.type = visualization_msgs::msg::Marker::LINE_STRIP;
            m.action = visualization_msgs::msg::Marker::ADD;
            m.pose.orientation.w = 1.0;
            m.scale.x = 0.035;
            m.color.a = 1.0f; m.color.r = r; m.color.g = g; m.color.b = b;
            m.points.push_back(make_pt(center[0] - sa * hw, center[1] + ca * hw, z_d));
            m.points.push_back(make_pt(center[0] + sa * hw, center[1] - ca * hw, z_d));
            arr.markers.push_back(std::move(m));
        };

        // Entrance edge P2 (magenta, bright orange when frozen)
        if (out.entrance_frozen) {
            edge_line(out.p2_odom, 1.0f, 0.45f, 0.05f, "frozen_entrance_edge");
        } else {
            edge_line(out.p2_odom, 1.0f, 0.15f, 0.85f, "entrance_edge");
        }
        // Exit edge P4 (green when frozen/locked)
        edge_line(out.p4_odom, 0.15f, 1.0f, 0.45f, "exit_edge");

        // Clearance safety corridor box
        visualization_msgs::msg::Marker band;
        band.header.stamp = stamp;
        band.header.frame_id = odom_frame_id_;
        band.ns = "clearance_corridor";
        band.id = mid++;
        band.type = visualization_msgs::msg::Marker::LINE_STRIP;
        band.action = visualization_msgs::msg::Marker::ADD;
        band.pose.orientation.w = 1.0;
        band.scale.x = 0.02;
        band.color.a = 0.85f;
        band.color.r = out.clearance_gate_passed ? 0.2f : 1.0f;
        band.color.g = out.clearance_gate_passed ? 0.95f : 0.25f;
        band.color.b = 0.25f;
        band.points.push_back(make_pt(out.p2_odom[0] - sa * hw, out.p2_odom[1] + ca * hw, z_d));
        band.points.push_back(make_pt(out.p4_odom[0] - sa * hw, out.p4_odom[1] + ca * hw, z_d));
        band.points.push_back(make_pt(out.p4_odom[0] + sa * hw, out.p4_odom[1] - ca * hw, z_d));
        band.points.push_back(make_pt(out.p2_odom[0] + sa * hw, out.p2_odom[1] - ca * hw, z_d));
        band.points.push_back(make_pt(out.p2_odom[0] - sa * hw, out.p2_odom[1] + ca * hw, z_d));
        arr.markers.push_back(std::move(band));
    }

    markers_pub_->publish(arr);
}

}  // namespace quad_nav_ros2
