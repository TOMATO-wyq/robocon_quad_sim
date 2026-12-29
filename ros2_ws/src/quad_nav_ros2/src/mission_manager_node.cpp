#include "quad_nav_ros2/mission_manager_node.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>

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

struct CourseBypassEntry {
    std::string obstacle_type;
    std::string mode;
    std::string reason;
    bool has_exclusion_box = false;
    std::array<double, 4> exclusion_box{};
};

quad_nav_core::MissionCourseConfig read_course(
    const std::string& path,
    bool apply_bypass,
    std::vector<CourseBypassEntry>* bypass_out = nullptr) {
    const auto course = YAML::LoadFile(path);
    const auto stages = course["stages"];
    if (!stages.IsSequence() || stages.size() == 0 || stages.size() > quad_nav_core::kMaxMissionStages) {
        throw std::invalid_argument("course.yaml must contain 1..16 stages");
    }
    quad_nav_core::MissionCourseConfig cfg{};
    cfg.min_odom_confidence = course["min_odom_confidence"].as<double>(cfg.min_odom_confidence);
    cfg.odom_timeout_s = course["odom_timeout_s"].as<double>(cfg.odom_timeout_s);
    cfg.max_tilt_stop_rad = course["max_tilt_stop_rad"].as<double>(cfg.max_tilt_stop_rad);
    cfg.transition_turn_speed_rad_s = course["transition_turn_speed_rad_s"].as<double>(cfg.transition_turn_speed_rad_s);
    int32_t out_idx = 0;
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto s = stages[i];
        const std::string otype_name = s["obstacle_type"].as<std::string>();
        const bool cap_en = s["capability_enabled"].as<bool>(true);
        const std::string mode = s["mode"].as<std::string>(cap_en ? "traverse" : "bypass");
        const std::string fallback = s["fallback"].as<std::string>("");
        const bool is_bypass = (mode == "bypass") || (!cap_en && fallback == "bypass");
        if (bypass_out != nullptr) {
            CourseBypassEntry entry{};
            entry.obstacle_type = otype_name;
            entry.mode = is_bypass ? "bypass" : "traverse";
            entry.reason = s["reason"].as<std::string>("gait_capability_gap");
            const auto ebox = s["exclusion_box"];
            if (ebox && ebox.IsSequence() && ebox.size() == 4) {
                entry.has_exclusion_box = true;
                for (std::size_t k = 0; k < 4; ++k) {
                    entry.exclusion_box[k] = ebox[k].as<double>();
                }
            }
            bypass_out->push_back(entry);
        }
        if (apply_bypass && is_bypass) {
            continue;
        }
        auto& sp = cfg.stages[static_cast<std::size_t>(out_idx++)];
        sp.obstacle_type = parse_obstacle_type_name(otype_name);
        sp.nominal_length_m = s["nominal_length_m"].as<double>(sp.nominal_length_m);
        sp.nominal_width_m = s["nominal_width_m"].as<double>(sp.nominal_width_m);
        sp.arm2_length_m = s["arm2_length_m"].as<double>(sp.arm2_length_m);
        sp.l_turn_deg = s["l_turn_deg"].as<double>(sp.l_turn_deg);
        sp.expect_descending = s["expect_descending"].as<bool>(sp.expect_descending);
        sp.capability_enabled = cap_en;
        sp.timeout_s = s["timeout_s"].as<double>(sp.timeout_s);
        sp.post_stage_turn_deg = s["post_stage_turn_deg"].as<double>(sp.post_stage_turn_deg);
        const auto hint = s["transition_hint"];
        if (!hint) continue;
        auto& h = sp.transition_hint;
        h.transit_fwd_m = hint["transit_fwd_m"].as<double>(h.transit_fwd_m);
        h.transit_lat_m = hint["transit_lat_m"].as<double>(h.transit_lat_m);
        h.transit_turn_deg = hint["transit_turn_deg"].as<double>(h.transit_turn_deg);
        h.search_yaw_half_deg = hint["search_yaw_half_deg"].as<double>(h.search_yaw_half_deg);
        h.expect_lock_dist_min_m = hint["expect_lock_dist_min_m"].as<double>(h.expect_lock_dist_min_m);
        h.expect_lock_dist_max_m = hint["expect_lock_dist_max_m"].as<double>(h.expect_lock_dist_max_m);
        h.max_safe_advance_m = hint["max_safe_advance_m"].as<double>(h.max_safe_advance_m);
    }
    if (out_idx <= 0) {
        throw std::invalid_argument("course.yaml must have at least 1 active traverse stage");
    }
    cfg.num_stages = out_idx;
    return cfg;
}

std::string merge_course_bypass_into_relay_json(
    const std::string& raw_relay_json,
    const std::vector<CourseBypassEntry>& entries) {
    auto j = nlohmann::json::parse(raw_relay_json);
    if (!j.contains("occupied") || !j["occupied"].is_array()) {
        j["occupied"] = nlohmann::json::array();
    }
    auto is_active_relay_type = [&](const std::string& otype) -> bool {
        if (j.contains("steps") && j["steps"].is_array()) {
            for (const auto& step : j["steps"]) {
                if (!step.is_object()) continue;
                const std::string st = step.value("type", "");
                if (otype == st || (st == "l_piles_slalom" && otype == "pole_slalom")) {
                    return true;
                }
            }
        }
        return false;
    };
    auto bypassed_arr = nlohmann::json::array();
    for (const auto& e : entries) {
        auto& occ = j["occupied"];
        if (e.mode == "bypass") {
            if (is_active_relay_type(e.obstacle_type)) {
                throw std::invalid_argument(
                    "Active relay stage cannot be configured as bypass: " + e.obstacle_type);
            }
            bypassed_arr.push_back({
                {"type", e.obstacle_type},
                {"reason", e.reason},
                {"status", "BYPASSED"},
            });
            if (e.has_exclusion_box) {
                bool updated = false;
                for (auto& item : occ) {
                    if (item.is_object() && item.value("type", "") == e.obstacle_type) {
                        item["rect"] = e.exclusion_box;
                        item["reason"] = e.reason;
                        updated = true;
                        break;
                    }
                }
                if (!updated) {
                    occ.push_back({
                        {"type", e.obstacle_type},
                        {"rect", e.exclusion_box},
                        {"reason", e.reason},
                    });
                }
            }
        } else {
            // Stage configured as mode: traverse -> remove any stale bypass exclusion box for it.
            for (auto it = occ.begin(); it != occ.end();) {
                if (it->is_object() && it->value("type", "") == e.obstacle_type) {
                    it = occ.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    j["bypassed_stages"] = bypassed_arr;
    j["auto_plan_bypass"] = true;
    return j.dump();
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
    if (odom_frame_id_.empty() || base_frame_id_.empty()) {
        throw std::invalid_argument("odom_frame_id and base_frame_id must not be empty");
    }

    control_rate_hz_ = this->declare_parameter<double>("control_rate_hz", 50.0);
    if (!std::isfinite(control_rate_hz_) || control_rate_hz_ <= 0.0 || control_rate_hz_ > 500.0) {
        throw std::invalid_argument("control_rate_hz must be finite in (0, 500]");
    }
    control_dt_s_ = 1.0 / control_rate_hz_;

    const auto stage_names = this->declare_parameter<std::vector<std::string>>(
        "course_stages", std::vector<std::string>{});
    const auto course_path = this->declare_parameter<std::string>("course_yaml",
        ament_index_cpp::get_package_share_directory("quad_nav_ros2") + "/configs/course.yaml");
    const bool apply_course_bypass = this->declare_parameter<bool>("apply_course_bypass", false);
    std::vector<CourseBypassEntry> course_entries;
    auto mcfg = stage_names.empty()
        ? read_course(course_path, apply_course_bypass, &course_entries)
        : quad_nav_core::MissionCourseConfig{};
    for (const auto& e : course_entries) {
        if (e.mode == "bypass") {
            bypassed_stages_.push_back(BypassedStageInfo{e.obstacle_type, e.reason, "BYPASSED"});
        }
    }
    odom_timeout_sec_ = this->declare_parameter<double>("odom_timeout_sec", mcfg.odom_timeout_s);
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

    // Explicit stage lists remain available for synthetic loopbacks and custom orders.
    const auto stage_lengths = this->declare_parameter<std::vector<double>>(
        "course_stage_lengths", std::vector<double>{});
    if (stage_names.size() > quad_nav_core::kMaxMissionStages || stage_lengths.size() > stage_names.size()) {
        throw std::invalid_argument("course_stages must have 1..16 entries");
    }

    if (!stage_names.empty()) mcfg.num_stages = static_cast<int32_t>(stage_names.size());
    mcfg.odom_timeout_s = odom_timeout_sec_;
    mcfg.ramp_fsm.target_type = quad_nav_core::ObstacleType::kRamp;
    mcfg.stairs_fsm.target_type = quad_nav_core::ObstacleType::kStairs;
    for (std::size_t i = 0; i < stage_names.size(); ++i) {
        auto& sp = mcfg.stages[i];
        sp.obstacle_type = parse_obstacle_type_name(stage_names[i]);
        if (sp.obstacle_type == quad_nav_core::ObstacleType::kNarrowBridge) {
            sp.nominal_length_m = 3.00;
            sp.nominal_width_m = 0.40;
        } else if (sp.obstacle_type == quad_nav_core::ObstacleType::kRamp) {
            sp.nominal_length_m = 1.00;
            sp.nominal_width_m = 0.80;
        } else if (sp.obstacle_type == quad_nav_core::ObstacleType::kStairs) {
            sp.nominal_length_m = 0.64;
            sp.nominal_width_m = 0.80;
        } else if (sp.obstacle_type == quad_nav_core::ObstacleType::kRoughPit) {
            sp.nominal_length_m = 1.50;
            sp.nominal_width_m = 0.95;
        } else {
            sp.nominal_length_m = 2.00;
        }
        if (i < stage_lengths.size()) {
            if (!std::isfinite(stage_lengths[i]) || stage_lengths[i] <= 0.0) {
                throw std::invalid_argument("course_stage_lengths must be finite and positive");
            }
            sp.nominal_length_m = stage_lengths[i];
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

    const auto route = this->declare_parameter<std::string>("relay_route", "");
    if (!route.empty()) {
        if (!stage_names.empty() || odom_frame_id_ == "map" || base_frame_id_ == "map") {
            throw std::invalid_argument("Relay requires its own route and a distinct map frame");
        }
        std::ifstream stream(route);
        if (!stream) {
            throw std::invalid_argument("Cannot open relay route");
        }
        std::ostringstream json;
        json << stream.rdbuf();
        const std::string route_json = apply_course_bypass && !course_entries.empty()
            ? merge_course_bypass_into_relay_json(json.str(), course_entries)
            : json.str();
        relay_ = std::make_unique<quad_nav_core::relay::Manager>(route_json, 2);
        map_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        rear_sub_ = this->create_subscription<geometry_msgs::msg::Vector3Stamped>(
            this->declare_parameter<std::string>("rear_stance_topic", "/quad_nav/rear_stance"),
            reliable_qos, [this](geometry_msgs::msg::Vector3Stamped::SharedPtr m) {
                int64_t ns = 0;
                if (m->header.frame_id != odom_frame_id_ || !parse_valid_stamp_ns(m->header.stamp, ns)) {
                    return;
                }
                const auto& v = m->vector;
                if (!(v.x >= 0 && v.x <= 1 && v.y >= 0 && v.y <= 1 &&
                      v.z >= 0 && v.z <= 4 && std::trunc(v.z) == v.z)) {
                    return;
                }
                rear_stance_.emplace(ns, std::array<double, 3>{v.x, v.y, v.z});
                while (rear_stance_.size() > 12) {
                    rear_stance_.erase(rear_stance_.begin());
                }
            });
    }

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
    if (intr.width != cam_intrinsics_.width || intr.height != cam_intrinsics_.height ||
        cam_frame_id_ != msg->header.frame_id) {
        pending_depth_ = false;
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
    if (std::llabs(stamp_ns - last_imu_stamp_ns_) > (relay_ ? 5000000LL : 200000000LL) ||
        stamp_ns <= last_depth_stamp_ns_) {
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
    pending_depth_stamp_ns_ = stamp_ns;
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

void MissionManagerNode::on_odom_status(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg) {
    int64_t ns = 0;
    if (msg->header.frame_id != odom_frame_id_ || !parse_valid_stamp_ns(msg->header.stamp, ns)) return;
    handle_odom_event(pairs_.status(ns, *msg, mgr_.config().min_odom_confidence, std::min(odom_timeout_sec_, 0.10), true));
}

void MissionManagerNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
    int64_t ns = 0;
    if (msg->header.frame_id != odom_frame_id_ || msg->child_frame_id != base_frame_id_ ||
        !parse_valid_stamp_ns(msg->header.stamp, ns)) return;
    handle_odom_event(pairs_.odom(ns, *msg, max_pos_var_m2_, std::min(odom_timeout_sec_, 0.10)));
}

double MissionManagerNode::relay_rel_time_s(int64_t stamp_ns) noexcept {
    if (!has_relay_origin_) {
        relay_origin_ns_ = stamp_ns;
        has_relay_origin_ = true;
    }
    // Offset by +10.0 s so even an earlier depth capture near startup remains strictly positive
    // while retaining full sub-nanosecond IEEE-754 double precision for ~1.79e9 s Unix epochs.
    return 10.0 + static_cast<double>(stamp_ns - relay_origin_ns_) * 1e-9;
}

void MissionManagerNode::handle_odom_event(OdomPairBuffer::Event event) {
    if (event == OdomPairBuffer::Event::kGap || event == OdomPairBuffer::Event::kFault) {
        mgr_.interrupt_observations();
        if (relay_ && latest_odom_stamp_ns_ > 0) {
            relay_->interrupt(relay_rel_time_s(latest_odom_stamp_ns_));
            rear_stance_.clear();
            joint_history_.clear();
        }
        has_odom_ = false;
    }
    if (event == OdomPairBuffer::Event::kReady) {
        latest_odom_ = pairs_.state();
        latest_odom_stamp_ns_ = pairs_.committed_ns();
        last_odom_rx_steady_ = pairs_.received();
        has_odom_ = true;
        if (latest_odom_.health == quad_nav_core::LegOdomHealth::kHealthy) return;
    } else if (event == OdomPairBuffer::Event::kWaiting) {
        if (has_odom_ && pairs_.skewed()) publish_cmd(0.0, 0.0, 0.0);
        return;
    } else {
        const bool valid_status = event == OdomPairBuffer::Event::kStopStatus;
        latest_odom_.health = valid_status ? pairs_.stop_health() : quad_nav_core::LegOdomHealth::kFault;
        latest_odom_.confidence = valid_status ? pairs_.stop_confidence() : 0.0;
        latest_odom_.active_stance_legs = valid_status ? pairs_.stop_stance_legs() : 0;
        if (valid_status && pairs_.stop_ns() > latest_odom_stamp_ns_) {
            latest_odom_stamp_ns_ = pairs_.stop_ns();
            latest_odom_.sim_time_s = static_cast<double>(latest_odom_stamp_ns_) * 1e-9;
            last_odom_rx_steady_ = std::chrono::steady_clock::now();
        }
    }
    const bool relay_degraded_stance = relay_ &&
        ((event == OdomPairBuffer::Event::kReady &&
          latest_odom_.health == quad_nav_core::LegOdomHealth::kDegraded &&
          latest_odom_.active_stance_legs >= 1) ||
         (event == OdomPairBuffer::Event::kStopStatus &&
          pairs_.stop_health() == quad_nav_core::LegOdomHealth::kDegraded &&
          pairs_.stop_stance_legs() >= 1));
    if (!relay_degraded_stance) {
        pending_depth_ = false;
    }
    // Do NOT pre-call relay_->invalidate() here for kAirborne/kDegraded: doing so advances
    // barrier_ to the current stamp before on_timer() runs relay_->step(), which would prevent
    // relay_->step() from counting sustained AIRBORNE ticks toward HOLD(lost_support).
    publish_cmd(0.0, 0.0, 0.0);
}

void MissionManagerNode::on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        return;
    }
    if (pairs_.joint_too_old(stamp_ns)) return;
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
    if (relay_) {
        joint_history_[stamp_ns] = latest_q_;
        while (joint_history_.size() > 12) {
            joint_history_.erase(joint_history_.begin());
        }
    }
    last_joint_rx_steady_ = std::chrono::steady_clock::now();
    has_joints_ = true;
}

void MissionManagerNode::on_action_feedback(const std_msgs::msg::String::SharedPtr msg) {
    const auto& req = mgr_.active_action_request();
    if (!req.valid || !req.trigger_ready) return;
    const auto data = nlohmann::json::parse(msg->data, nullptr, false);
    if (!data.is_object()) return;
    // Untagged legacy feedback is unambiguous only on courses with one action gate.
    if (data.contains("stage_index")) {
        if (!data["stage_index"].is_number_integer() || data["stage_index"] != req.stage_index) return;
    } else {
        int gates = 0;
        const auto& cfg = mgr_.config();
        for (int i = 0; i < cfg.num_stages; ++i) {
            if (!cfg.stages[i].capability_enabled) ++gates;
        }
        if (gates > 1) return;
    }
    for (const char* key : {"active", "completed", "failed", "suppress_airborne_estop"}) {
        if (data.contains(key) && !data[key].is_boolean()) return;
    }
    quad_nav_core::ActionFeedback fb{};
    fb.active = data.value("active", false);
    fb.completed = data.value("completed", false);
    fb.failed = data.value("failed", false);
    fb.suppress_airborne_estop = data.value("suppress_airborne_estop", false) &&
        req.action_gate == quad_nav_core::ActionGateLabel::kActionJump;
    mgr_.set_action_feedback(fb);
}

void MissionManagerNode::on_timer() {
    if (!has_odom_ || !has_joints_ ||
        (pairs_.skewed() && latest_odom_.health == quad_nav_core::LegOdomHealth::kHealthy)) {
        publish_cmd(0.0, 0.0, 0.0);
        return;
    }
    const auto now_steady = std::chrono::steady_clock::now();
    const double odom_age_s = std::chrono::duration<double>(now_steady - last_odom_rx_steady_).count();
    const double joint_age_s = std::chrono::duration<double>(now_steady - last_joint_rx_steady_).count();
    // Also guard the cached-command return below. AIRBORNE must still
    // reach the emergency monitor even when no new joints are available;
    // the final health gate always prohibits a command in that state.
    const bool airborne = latest_odom_.health == quad_nav_core::LegOdomHealth::kAirborne;
    if (joint_age_s > joint_timeout_sec_ ||
        (!airborne && !pairs_.joint_matches(last_joint_stamp_ns_))) {
        publish_cmd(0.0, 0.0, 0.0);
        return;
    }

    // Never count a second wall timer tick as a new capture. Slow camera
    // processing must not advance settle counters, ALIGN or the blind budget.
    const int64_t cand_ns = latest_odom_stamp_ns_;
    const double cand_t = relay_ ? relay_rel_time_s(cand_ns) : latest_odom_.sim_time_s;
    const bool healthy = (latest_odom_.health == quad_nav_core::LegOdomHealth::kHealthy);
    const bool odom_fresh = (odom_age_s <= odom_timeout_sec_);
    auto joints = latest_q_;
    quad_nav_core::LegOdomState step_odom = latest_odom_;
    if (relay_) {
        step_odom.sim_time_s = cand_t;
        const auto rear = rear_stance_.find(cand_ns);
        auto joint = joint_history_.upper_bound(cand_ns);
        const bool rear_ok =
            (rear != rear_stance_.end() &&
             rear->second[2] == static_cast<double>(step_odom.active_stance_legs));
        const bool joint_ok =
            (joint != joint_history_.begin() && cand_ns - std::prev(joint)->first <= 5000000LL);
        if (healthy && odom_fresh) {
            if (!rear_ok || !joint_ok) {
                publish_cmd(0.0, 0.0, 0.0);
                return;
            }
            joints = std::prev(joint)->second;
            step_odom.stance_prob[2] = rear->second[0];
            step_odom.stance_prob[3] = rear->second[1];
        } else {
            // Non-healthy / AIRBORNE / timed-out states MUST still reach relay_->step() so
            // sustained AIRBORNE (health=3, stance=0) latches HOLD(lost_support) and continues
            // publishing /quad_nav/mission_state while commands stay strictly clamped to zero.
            if (joint_ok) {
                joints = std::prev(joint)->second;
            }
            if (rear_ok) {
                step_odom.stance_prob[2] = rear->second[0];
                step_odom.stance_prob[3] = rear->second[1];
            } else if (step_odom.active_stance_legs == 0) {
                step_odom.stance_prob = {0.0, 0.0, 0.0, 0.0};
            }
        }
        const bool relay_degraded_stance =
            (latest_odom_.health == quad_nav_core::LegOdomHealth::kDegraded &&
             latest_odom_.active_stance_legs >= 1);
        if (cand_ns <= last_step_stamp_ns_ && odom_fresh &&
            (healthy || relay_degraded_stance)) {
            if (healthy) {
                publish_cmd(last_cmd_[0], last_cmd_[1], last_cmd_[2]);
            } else {
                publish_cmd(0.0, 0.0, 0.0);
            }
            return;
        }
        last_step_stamp_ns_ = cand_ns;
    } else if (cand_t <= mission_sim_time_s_ && odom_fresh && healthy) {
        publish_cmd(last_cmd_[0], last_cmd_[1], last_cmd_[2]);
        return;
    }
    // A fault can arrive without a new pose. Deliver the stop to the FSM too.
    mission_sim_time_s_ = std::max(cand_t, mission_sim_time_s_ + 1e-6);

    quad_nav_core::DepthFrameView dv{};
    const quad_nav_core::DepthFrameView* dv_ptr = nullptr;
    const std::array<double, 4>* imu_ptr = nullptr;
    const bool depth_capture_ok = relay_
        ? pairs_.valid_capture_for_relay(last_depth_stamp_ns_)
        : pairs_.valid_capture(last_depth_stamp_ns_);
    if (pending_depth_ && !depth_capture_ok) pending_depth_ = false;
    if (pending_depth_ && has_cam_info_) {
        dv.sim_time_s = relay_ ? relay_rel_time_s(pending_depth_stamp_ns_) : pending_depth_time_s_;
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
    const auto st = relay_
        ? relay_->step(mission_sim_time_s_, step_odom, odom_age_s, joints, dv_ptr, imu_ptr, out)
        : mgr_.step(mission_sim_time_s_, latest_odom_, odom_age_s, joints, dv_ptr, imu_ptr, out);
    if (relay_) {
        geometry_msgs::msg::TransformStamped tf;
        tf.header.frame_id = "map";
        tf.child_frame_id = odom_frame_id_;
        tf.header.stamp = rclcpp::Time(cand_ns);
        const auto& pose = relay_->transform();
        tf.transform.translation.x = pose.xy.x();
        tf.transform.translation.y = pose.xy.y();
        tf.transform.rotation.w = std::cos(pose.yaw * 0.5);
        tf.transform.rotation.z = std::sin(pose.yaw * 0.5);
        map_broadcaster_->sendTransform(tf);
    }

    if (st != quad_nav_core::Status::kOk || latest_odom_.health != quad_nav_core::LegOdomHealth::kHealthy ||
        !std::isfinite(out.vx_cmd) || !std::isfinite(out.vy_cmd) || !std::isfinite(out.wz_cmd)) {
        publish_cmd(0.0, 0.0, 0.0);
    } else {
        publish_cmd(out.vx_cmd, out.vy_cmd, out.wz_cmd);
    }
    publish_state_json(out);
    if (relay_) {
        return;
    }
    publish_action_request_json();
    publish_markers(out);
}

void MissionManagerNode::publish_cmd(double vx, double vy, double wz) {
    last_cmd_ = {vx, vy, wz};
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
    if (relay_) {
        msg.data.pop_back();
        msg.data += R"(,"relay":)" + relay_->report() + "}";
    } else if (!bypassed_stages_.empty()) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& b : bypassed_stages_) {
            arr.push_back({{"type", b.obstacle_type}, {"reason", b.reason}, {"status", b.status}});
        }
        msg.data.pop_back();
        msg.data += R"(,"bypassed_stages":)" + arr.dump() + "}";
    }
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
