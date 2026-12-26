#include "quad_nav_ros2/mission_manager_node.hpp"

#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace quad_nav_ros2 {

namespace {

// Strict integer nanosecond timestamp validation (never calls rclcpp::Time on invalid sec/nanosec).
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

quad_nav_core::ObstacleType parse_obstacle_type_name(const std::string& name) {
    if (name == "narrow_bridge") return quad_nav_core::ObstacleType::kNarrowBridge;
    if (name == "l_piles_slalom" || name == "pole_slalom") return quad_nav_core::ObstacleType::kPoleSlalom;
    if (name == "ramp") return quad_nav_core::ObstacleType::kRamp;
    if (name == "stairs") return quad_nav_core::ObstacleType::kStairs;
    if (name == "rough_pit") return quad_nav_core::ObstacleType::kRoughPit;
    if (name == "high_wall") return quad_nav_core::ObstacleType::kHighWall;
    if (name == "limit_frame") return quad_nav_core::ObstacleType::kLimitFrame;
    if (name == "platform_gap") return quad_nav_core::ObstacleType::kPlatformGap;
    if (name == "stepping_stones") return quad_nav_core::ObstacleType::kSteppingStones;
    if (name == "tire_array") return quad_nav_core::ObstacleType::kTireArray;
    throw std::invalid_argument("Unsupported obstacle_type in course_stages: " + name);
}

geometry_msgs::msg::Point make_pt(double x, double y, double z) {
    geometry_msgs::msg::Point p;
    p.x = x;
    p.y = y;
    p.z = z;
    return p;
}

}  // namespace

MissionManagerNode::MissionManagerNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("mission_manager_node", options) {
    const auto depth_topic = this->declare_parameter<std::string>("depth_topic", "/camera/depth/image_rect_raw");
    const auto cam_info_topic = this->declare_parameter<std::string>("camera_info_topic", "/camera/depth/camera_info");
    const auto imu_topic = this->declare_parameter<std::string>("imu_topic", "/imu/data");
    const auto odom_topic = this->declare_parameter<std::string>("odom_topic", "/quad_nav/odom");
    const auto odom_status_topic = this->declare_parameter<std::string>("odom_status_topic", "/quad_nav/odom_status");
    const auto joint_topic = this->declare_parameter<std::string>("joint_states_topic", "/joint_states");

    const auto cmd_topic = this->declare_parameter<std::string>("mission_cmd_vel_topic", "/quad_nav/mission_cmd_vel");
    const auto state_topic = this->declare_parameter<std::string>("mission_state_topic", "/quad_nav/mission_state");
    const auto action_req_topic = this->declare_parameter<std::string>("action_request_topic", "/quad_nav/action_request");
    const auto action_fb_topic = this->declare_parameter<std::string>("action_feedback_topic", "/quad_nav/action_feedback");
    const auto markers_topic = this->declare_parameter<std::string>("mission_markers_topic", "/quad_nav/mission_markers");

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

    // Configurable pre-race course sequence (defaults to narrow_bridge -> ramp -> l_piles_slalom)
    const auto stage_names = this->declare_parameter<std::vector<std::string>>(
        "course_stages", {"narrow_bridge", "ramp", "l_piles_slalom"});
    const auto stage_lengths = this->declare_parameter<std::vector<double>>(
        "course_stage_lengths", std::vector<double>{});
    if (stage_names.empty() || stage_names.size() > quad_nav_core::kMaxMissionStages) {
        throw std::invalid_argument("course_stages must have 1..16 entries");
    }

    quad_nav_core::MissionCourseConfig mcfg{};
    mcfg.num_stages = static_cast<int32_t>(stage_names.size());
    mcfg.odom_timeout_s = odom_timeout_sec_;
    mcfg.ramp_fsm.target_type = quad_nav_core::ObstacleType::kRamp;
    mcfg.stairs_fsm.target_type = quad_nav_core::ObstacleType::kStairs;
    for (std::size_t i = 0; i < stage_names.size(); ++i) {
        auto& sp = mcfg.stages[i];
        sp.obstacle_type = parse_obstacle_type_name(stage_names[i]);
        if (i < stage_lengths.size() && std::isfinite(stage_lengths[i]) && stage_lengths[i] > 0.2) {
            sp.nominal_length_m = stage_lengths[i];
        } else if (sp.obstacle_type == quad_nav_core::ObstacleType::kNarrowBridge) {
            sp.nominal_length_m = 3.00;
            sp.nominal_width_m = 0.40;
        } else if (sp.obstacle_type == quad_nav_core::ObstacleType::kRamp) {
            sp.nominal_length_m = 1.00;
            sp.nominal_width_m = 0.80;
        } else if (sp.obstacle_type == quad_nav_core::ObstacleType::kStairs) {
            sp.nominal_length_m = 0.80;
            sp.nominal_width_m = 0.80;
        } else if (sp.obstacle_type == quad_nav_core::ObstacleType::kRoughPit) {
            sp.nominal_length_m = 1.50;
            sp.nominal_width_m = 0.95;
        } else {
            sp.nominal_length_m = 2.00;
        }
        if (sp.obstacle_type == quad_nav_core::ObstacleType::kHighWall ||
            sp.obstacle_type == quad_nav_core::ObstacleType::kLimitFrame ||
            sp.obstacle_type == quad_nav_core::ObstacleType::kPlatformGap ||
            sp.obstacle_type == quad_nav_core::ObstacleType::kSteppingStones ||
            sp.obstacle_type == quad_nav_core::ObstacleType::kTireArray) {
            sp.capability_enabled = false;
        }
    }
    const auto cfg_st = mgr_.configure(mcfg);
    if (cfg_st != quad_nav_core::Status::kOk) {
        throw std::invalid_argument(
            std::string("Invalid MissionCourseConfig: ") + quad_nav_core::status_to_string(cfg_st));
    }

    for (std::size_t i = 0; i < quad_nav_core::kNumJoints; ++i) {
        canonical_joint_index_[quad_nav_core::kCanonicalJointNames[i]] = i;
    }

    auto sensor_qos = rclcpp::SensorDataQoS();
    auto reliable_qos = rclcpp::QoS(rclcpp::KeepLast(20)).reliable();

    cmd_pub_ = this->create_publisher<geometry_msgs::msg::TwistStamped>(cmd_topic, reliable_qos);
    state_pub_ = this->create_publisher<std_msgs::msg::String>(state_topic, reliable_qos);
    action_req_pub_ = this->create_publisher<std_msgs::msg::String>(action_req_topic, reliable_qos);
    markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(markers_topic, reliable_qos);

    cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        cam_info_topic, reliable_qos,
        std::bind(&MissionManagerNode::on_camera_info, this, std::placeholders::_1));
    depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        depth_topic, sensor_qos,
        std::bind(&MissionManagerNode::on_depth_image, this, std::placeholders::_1));
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, sensor_qos,
        std::bind(&MissionManagerNode::on_imu, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, reliable_qos,
        std::bind(&MissionManagerNode::on_odom, this, std::placeholders::_1));
    odom_status_sub_ = this->create_subscription<geometry_msgs::msg::Vector3Stamped>(
        odom_status_topic, reliable_qos,
        std::bind(&MissionManagerNode::on_odom_status, this, std::placeholders::_1));
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        joint_topic, sensor_qos,
        std::bind(&MissionManagerNode::on_joint_states, this, std::placeholders::_1));
    action_fb_sub_ = this->create_subscription<std_msgs::msg::String>(
        action_fb_topic, reliable_qos,
        std::bind(&MissionManagerNode::on_action_feedback, this, std::placeholders::_1));

    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(control_dt_s_));
    timer_ = this->create_wall_timer(period, std::bind(&MissionManagerNode::on_timer, this));

    RCLCPP_INFO(
        this->get_logger(),
        "mission_manager_node started | stages=%d -> cmd=%s state=%s markers=%s (%.1fHz)",
        mcfg.num_stages, cmd_topic.c_str(), state_topic.c_str(), markers_topic.c_str(), control_rate_hz_);
}

void MissionManagerNode::on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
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

void MissionManagerNode::on_depth_image(const sensor_msgs::msg::Image::SharedPtr msg) {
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
        }
    }

    last_depth_stamp_ns_ = stamp_ns;
    ++depth_frame_counter_;
    pending_depth_time_s_ = static_cast<double>(stamp_ns) * 1e-9;
    pending_depth_w_ = W;
    pending_depth_h_ = H;
    pending_depth_imu_wxyz_ = latest_imu_tilt_wxyz_;
    pending_depth_ = true;
}

void MissionManagerNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (has_imu_ && stamp_ns <= last_imu_stamp_ns_) {
        return;
    }
    for (double c : msg->orientation_covariance) {
        if (!std::isfinite(c)) return;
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

MissionManagerNode::PendingOdomSample& MissionManagerNode::get_or_create_pending_odom(int64_t stamp_ns) {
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

void MissionManagerNode::try_commit_paired_odom(int64_t stamp_ns) {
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

void MissionManagerNode::on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg) {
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
        pending.confidence < mgr_.config().min_odom_confidence) {
        if (has_odom_ && stamp_ns >= last_odom_stamp_ns_) {
            latest_odom_.health = pending.health;
            latest_odom_.confidence = pending.confidence;
            latest_odom_.active_stance_legs = pending.stance_legs;
        }
        publish_cmd(0.0, 0.0, 0.0);
    }

    try_commit_paired_odom(stamp_ns);
}

void MissionManagerNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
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

void MissionManagerNode::on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg) {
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
        if (!std::isfinite(v)) return;
    }
    std::array<double, quad_nav_core::kNumJoints> q_mapped{};
    std::array<bool, quad_nav_core::kNumJoints> seen{};
    std::size_t matched = 0;
    for (std::size_t i = 0; i < msg->name.size(); ++i) {
        const auto it = canonical_joint_index_.find(msg->name[i]);
        if (it == canonical_joint_index_.end()) continue;
        const double val = msg->position[i];
        if (!std::isfinite(val)) return;
        const std::size_t idx = it->second;
        if (seen[idx]) return;  // Reject duplicate canonical joint names!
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

void MissionManagerNode::on_action_feedback(const std_msgs::msg::String::SharedPtr msg) {
    // Lightweight strict boolean JSON key extractor (no external JSON dependency required)
    const std::string& s = msg->data;
    auto parse_bool_field = [&](const char* key) -> bool {
        const std::string pat = std::string("\"") + key + "\"";
        const auto pos = s.find(pat);
        if (pos == std::string::npos) return false;
        const auto colon = s.find(':', pos + pat.size());
        if (colon == std::string::npos) return false;
        const auto next_true = s.find("true", colon + 1);
        const auto next_false = s.find("false", colon + 1);
        const auto next_comma = s.find_first_of(",}", colon + 1);
        if (next_true != std::string::npos &&
            (next_comma == std::string::npos || next_true < next_comma) &&
            (next_false == std::string::npos || next_true < next_false)) {
            return true;
        }
        return false;
    };
    quad_nav_core::ActionFeedback fb{};
    fb.active = parse_bool_field("active");
    fb.completed = parse_bool_field("completed");
    fb.failed = parse_bool_field("failed");
    fb.suppress_airborne_estop = parse_bool_field("suppress_airborne_estop");
    mgr_.set_action_feedback(fb);
}

void MissionManagerNode::on_timer() {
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

    const double cand_t = latest_odom_.sim_time_s;
    if (cand_t > mission_sim_time_s_ + 1e-6) {
        mission_sim_time_s_ = cand_t;
    } else {
        mission_sim_time_s_ += control_dt_s_;
    }

    quad_nav_core::DepthFrameView dv{};
    const quad_nav_core::DepthFrameView* dv_ptr = nullptr;
    const std::array<double, 4>* imu_ptr = nullptr;
    if (pending_depth_ && has_cam_info_) {
        dv.sim_time_s = pending_depth_time_s_;
        dv.step_index = depth_frame_counter_;
        dv.depth_m = pending_depth_buf_.data();
        dv.valid_mask = pending_mask_buf_.data();
        dv.intrinsics = cam_intrinsics_;
        dv.T_body_optical = T_body_optical_;
        dv_ptr = &dv;
        imu_ptr = &pending_depth_imu_wxyz_;
        pending_depth_ = false;
    }

    quad_nav_core::MissionOutput out{};
    const auto st = mgr_.step(
        mission_sim_time_s_, latest_odom_, odom_age_s, latest_q_, dv_ptr, imu_ptr, out);

    if (st != quad_nav_core::Status::kOk ||
        !std::isfinite(out.vx_cmd) || !std::isfinite(out.vy_cmd) || !std::isfinite(out.wz_cmd)) {
        publish_cmd(0.0, 0.0, 0.0);
    } else {
        publish_cmd(out.vx_cmd, out.vy_cmd, out.wz_cmd);
    }
    publish_state_json(out);
    publish_action_request_json();
    publish_markers(out);
}

void MissionManagerNode::publish_cmd(double vx, double vy, double wz) {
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

void MissionManagerNode::publish_state_json(const quad_nav_core::MissionOutput& out) {
    auto fmt_num = [](double v) -> std::string {
        if (!std::isfinite(v)) return "null";
        std::ostringstream s;
        s << std::fixed << std::setprecision(4) << v;
        return s.str();
    };
    std::ostringstream oss;
    oss << "{"
        << "\"mission_state\":\"" << quad_nav_core::mission_state_to_string(out.mission_state) << "\","
        << "\"active_skill_state\":\"" << quad_nav_core::fsm_state_to_string(out.active_skill_state) << "\","
        << "\"hold_reason\":\"" << quad_nav_core::hold_reason_to_string(out.hold_reason) << "\","
        << "\"action_gate\":\"" << quad_nav_core::action_gate_label_to_string(out.action_gate) << "\","
        << "\"failure_attribution\":\"" << quad_nav_core::mission_failure_attribution_to_string(out.failure_attribution) << "\","
        << "\"active_stage_index\":" << out.active_stage_index << ","
        << "\"num_stages\":" << out.num_stages << ","
        << "\"completed_stages\":" << out.completed_stages << ","
        << "\"active_obstacle_type\":\"" << quad_nav_core::obstacle_type_to_string(out.active_obstacle_type) << "\","
        << "\"mission_completed\":" << (out.mission_completed ? "true" : "false") << ","
        << "\"active_target_locked\":" << (out.active_target_locked ? "true" : "false") << ","
        << "\"vx_cmd\":" << fmt_num(out.vx_cmd) << ","
        << "\"vy_cmd\":" << fmt_num(out.vy_cmd) << ","
        << "\"wz_cmd\":" << fmt_num(out.wz_cmd) << ","
        << "\"active_stage_elapsed_s\":" << fmt_num(out.active_stage_elapsed_s) << ","
        << "\"rel_odom_pos_std_m\":" << fmt_num(out.rel_odom_pos_std_m) << ","
        << "\"rel_odom_yaw_std_rad\":" << fmt_num(out.rel_odom_yaw_std_rad) << ","
        << "\"trigger_ready\":" << (out.trigger_ready ? "true" : "false") << ","
        << "\"cliff_guard_active\":" << (out.cliff_guard_active ? "true" : "false")
        << "}";
    std_msgs::msg::String msg;
    msg.data = oss.str();
    state_pub_->publish(msg);
}

void MissionManagerNode::publish_action_request_json() {
    const auto& req = mgr_.active_action_request();
    if (!req.valid) {
        return;
    }
    auto fmt_num = [](double v) -> std::string {
        if (!std::isfinite(v)) return "null";
        std::ostringstream s;
        s << std::fixed << std::setprecision(4) << v;
        return s.str();
    };
    std::ostringstream oss;
    oss << "{"
        << "\"valid\":true,"
        << "\"trigger_ready\":" << (req.trigger_ready ? "true" : "false") << ","
        << "\"stage_index\":" << req.stage_index << ","
        << "\"obstacle_type\":\"" << quad_nav_core::obstacle_type_to_string(req.obstacle_type) << "\","
        << "\"action_gate\":\"" << quad_nav_core::action_gate_label_to_string(req.action_gate) << "\","
        << "\"trigger_odom\":[" << fmt_num(req.trigger_odom[0]) << "," << fmt_num(req.trigger_odom[1]) << "," << fmt_num(req.trigger_odom[2]) << "],"
        << "\"axis_yaw_odom\":" << fmt_num(req.axis_yaw_odom) << ","
        << "\"standoff_m\":" << fmt_num(req.standoff_m) << ","
        << "\"width_m\":" << fmt_num(req.width_m) << ","
        << "\"height_m\":" << fmt_num(req.height_m) << ","
        << "\"gap_or_pitch_m\":" << fmt_num(req.gap_or_pitch_m) << ","
        << "\"exit_odom\":[" << fmt_num(req.exit_odom[0]) << "," << fmt_num(req.exit_odom[1]) << "," << fmt_num(req.exit_odom[2]) << "],"
        << "\"num_footholds\":" << req.num_footholds
        << "}";
    std_msgs::msg::String msg;
    msg.data = oss.str();
    action_req_pub_->publish(msg);
}

void MissionManagerNode::publish_markers(const quad_nav_core::MissionOutput& out) {
    visualization_msgs::msg::MarkerArray arr;
    const auto stamp = this->get_clock()->now();
    int32_t mid = 0;

    // 1. Mission HUD above robot
    {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = odom_frame_id_;
        m.ns = "mission_hud";
        m.id = mid++;
        m.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = latest_odom_.pos_odom[0];
        m.pose.position.y = latest_odom_.pos_odom[1];
        m.pose.position.z = latest_odom_.pos_odom[2] + 0.60;
        m.pose.orientation.w = 1.0;
        m.scale.z = 0.13;
        m.color.a = 1.0f;
        if (out.mission_state == quad_nav_core::MissionState::kMissionComplete) {
            m.color.r = 0.2f; m.color.g = 1.0f; m.color.b = 0.4f;
        } else if (out.mission_state == quad_nav_core::MissionState::kCapabilityHold) {
            m.color.r = 1.0f; m.color.g = 0.65f; m.color.b = 0.1f;
        } else if (out.mission_state == quad_nav_core::MissionState::kSafetyHold) {
            m.color.r = 1.0f; m.color.g = 0.2f; m.color.b = 0.2f;
        } else {
            m.color.r = 0.2f; m.color.g = 0.9f; m.color.b = 1.0f;
        }
        std::ostringstream txt;
        txt << "[" << (out.active_stage_index + 1) << "/" << out.num_stages << "] "
            << quad_nav_core::obstacle_type_to_string(out.active_obstacle_type)
            << " | " << quad_nav_core::mission_state_to_string(out.mission_state)
            << " (" << quad_nav_core::action_gate_label_to_string(out.action_gate) << ")";
        m.text = txt.str();
        arr.markers.push_back(std::move(m));
    }

    // 2. Active planned path (slalom spline, bridge crossing, ramp/pit path)
    if (mgr_.has_active_path() && mgr_.active_path().points.size() >= 2) {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = odom_frame_id_;
        m.ns = "mission_path";
        m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_STRIP;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.032;
        m.color.a = 0.95f;
        m.color.r = 0.15f; m.color.g = 0.9f; m.color.b = 1.0f;
        for (const auto& pt : mgr_.active_path().points) {
            m.points.push_back(make_pt(pt.x, pt.y, -0.20));
        }
        arr.markers.push_back(std::move(m));
    }

    // 3. Locked obstacle anchor sphere
    if (out.active_target_locked) {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = odom_frame_id_;
        m.ns = "mission_anchor";
        m.id = mid++;
        m.type = visualization_msgs::msg::Marker::SPHERE;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = out.active_anchor_odom[0];
        m.pose.position.y = out.active_anchor_odom[1];
        m.pose.position.z = out.active_anchor_odom[2];
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.14; m.scale.y = 0.14; m.scale.z = 0.14;
        m.color.a = 0.95f;
        m.color.r = 1.0f; m.color.g = 0.85f; m.color.b = 0.15f;
        arr.markers.push_back(std::move(m));
    }

    markers_pub_->publish(arr);
}

}  // namespace quad_nav_ros2
