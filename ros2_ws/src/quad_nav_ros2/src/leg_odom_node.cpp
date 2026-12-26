#include "quad_nav_ros2/leg_odom_node.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace quad_nav_ros2 {

namespace {

// Pure integer nanosecond timestamp validation (never calls rclcpp::Time, which throws on negative sec).
// Rejects negative sec, nanosec >= 1e9, and unset zero timestamp (0, 0).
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

bool valid_cov3x3(const std::array<double, 9>& cov) noexcept {
    for (double v : cov) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    // ROS 2 sensor_msgs/Imu contract: cov[0] == -1 (< 0) means measurement not available.
    if (cov[0] < 0.0 || cov[4] < 0.0 || cov[8] < 0.0) {
        return false;
    }
    return true;
}

}  // namespace

LegOdomNode::LegOdomNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("leg_odom_node", options) {
    const auto imu_topic = this->declare_parameter<std::string>("imu_topic", "/imu/data");
    const auto joint_topic = this->declare_parameter<std::string>("joint_states_topic", "/joint_states");
    const auto odom_topic = this->declare_parameter<std::string>("odom_topic", "/quad_nav/odom");
    const auto odom_status_topic = this->declare_parameter<std::string>("odom_status_topic", "/quad_nav/odom_status");
    const auto path_topic = this->declare_parameter<std::string>("odom_path_topic", "/quad_nav/odom_path");

    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");
    publish_tf_ = this->declare_parameter<bool>("publish_tf", true);
    publish_path_ = this->declare_parameter<bool>("publish_path", true);

    max_sync_diff_sec_ = this->declare_parameter<double>("max_sync_diff_sec", 0.005);
    if (!std::isfinite(max_sync_diff_sec_) || max_sync_diff_sec_ <= 0.0) {
        throw std::invalid_argument("max_sync_diff_sec must be a finite positive number");
    }
    max_sync_diff_ns_ = static_cast<int64_t>(std::llround(max_sync_diff_sec_ * 1e9));

    const int64_t max_path_param = this->declare_parameter<int64_t>("max_path_poses", 2000);
    if (max_path_param < 1) {
        throw std::invalid_argument("max_path_poses must be >= 1");
    }
    max_path_poses_ = static_cast<std::size_t>(max_path_param);

    for (std::size_t i = 0; i < quad_nav_core::kNumJoints; ++i) {
        canonical_joint_index_[quad_nav_core::kCanonicalJointNames[i]] = i;
    }

    auto sensor_qos = rclcpp::SensorDataQoS();
    auto reliable_qos = rclcpp::QoS(rclcpp::KeepLast(20)).reliable();

    odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>(odom_topic, reliable_qos);
    odom_status_pub_ = this->create_publisher<geometry_msgs::msg::Vector3Stamped>(odom_status_topic, reliable_qos);
    if (publish_path_) {
        path_pub_ = this->create_publisher<nav_msgs::msg::Path>(path_topic, reliable_qos);
    }
    if (publish_tf_) {
        tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    }

    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, sensor_qos,
        std::bind(&LegOdomNode::on_imu, this, std::placeholders::_1));
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        joint_topic, sensor_qos,
        std::bind(&LegOdomNode::on_joint_states, this, std::placeholders::_1));

    path_msg_.header.frame_id = odom_frame_id_;

    RCLCPP_INFO(
        this->get_logger(),
        "leg_odom_node started | imu=%s joints=%s -> odom=%s path=%s | frames=%s->%s | max_sync_diff=%.3fs",
        imu_topic.c_str(), joint_topic.c_str(), odom_topic.c_str(), path_topic.c_str(),
        odom_frame_id_.c_str(), base_frame_id_.c_str(), max_sync_diff_sec_);
}

void LegOdomNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring IMU with invalid timestamp (sec=%d, nanosec=%u).",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
        return;
    }
    if (has_last_imu_ && stamp_ns <= last_imu_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring non-monotonic or duplicate IMU timestamp.");
        return;
    }
    has_last_imu_ = true;
    last_imu_stamp_ns_ = stamp_ns;

    auto purge_stale_joints = [&]() {
        while (!joint_buffer_.empty() && joint_buffer_.front().stamp_ns < stamp_ns - max_sync_diff_ns_) {
            joint_buffer_.pop_front();
        }
    };

    if (!valid_cov3x3(msg->angular_velocity_covariance)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring IMU with invalid angular_velocity_covariance (cov[0]=%.2f).",
            msg->angular_velocity_covariance[0]);
        purge_stale_joints();
        return;
    }
    if (!valid_cov3x3(msg->linear_acceleration_covariance)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring IMU with invalid linear_acceleration_covariance (cov[0]=%.2f).",
            msg->linear_acceleration_covariance[0]);
        purge_stale_joints();
        return;
    }

    const std::array<double, 3> gyro = {
        msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z};
    const std::array<double, 3> acc = {
        msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z};
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(gyro[i]) || !std::isfinite(acc[i])) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Ignoring IMU with non-finite gyro or acceleration values.");
            purge_stale_joints();
            return;
        }
    }

    StampedImu item{};
    item.stamp_ns = stamp_ns;
    item.stamp_msg = msg->header.stamp;
    item.gyro_body = gyro;
    item.acc_body = acc;

    imu_buffer_.push_back(item);
    while (imu_buffer_.size() > kMaxBufferSize) {
        imu_buffer_.pop_front();
    }

    try_fuse_latest();
}

void LegOdomNode::on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg) {
    int64_t stamp_ns = 0;
    if (!parse_valid_stamp_ns(msg->header.stamp, stamp_ns)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring JointState with invalid timestamp (sec=%d, nanosec=%u).",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
        return;
    }
    if (has_last_joints_ && stamp_ns <= last_joints_stamp_ns_) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring non-monotonic or duplicate JointState timestamp.");
        return;
    }
    has_last_joints_ = true;
    last_joints_stamp_ns_ = stamp_ns;

    auto purge_stale_imu = [&]() {
        while (!imu_buffer_.empty() && imu_buffer_.front().stamp_ns < stamp_ns - max_sync_diff_ns_) {
            imu_buffer_.pop_front();
        }
    };

    const std::size_t n_names = msg->name.size();
    if (n_names < quad_nav_core::kNumJoints ||
        n_names > 64U ||
        msg->position.size() != n_names ||
        msg->velocity.size() != n_names ||
        (!msg->effort.empty() && msg->effort.size() != n_names)) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring malformed JointState (names=%zu, pos=%zu, vel=%zu, eff=%zu).",
            n_names, msg->position.size(), msg->velocity.size(), msg->effort.size());
        purge_stale_imu();
        return;
    }
    for (double v : msg->velocity) {
        if (!std::isfinite(v)) {
            purge_stale_imu();
            return;
        }
    }

    // Strict mapping by joint name (handles arbitrary shuffled order!)
    std::array<double, quad_nav_core::kNumJoints> q_mapped{};
    std::array<double, quad_nav_core::kNumJoints> dq_mapped{};
    std::array<bool, quad_nav_core::kNumJoints> seen{};
    std::size_t matched = 0;

    for (std::size_t i = 0; i < n_names; ++i) {
        const auto it = canonical_joint_index_.find(msg->name[i]);
        if (it == canonical_joint_index_.end()) {
            continue;
        }
        const std::size_t c_idx = it->second;
        if (seen[c_idx]) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Ignoring JointState with duplicate canonical joint '%s'.",
                msg->name[i].c_str());
            purge_stale_imu();
            return;
        }
        const double q_val = msg->position[i];
        const double dq_val = msg->velocity[i];
        if (!std::isfinite(q_val) || !std::isfinite(dq_val)) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 1000,
                "Ignoring JointState with non-finite q/dq for joint '%s'.",
                msg->name[i].c_str());
            purge_stale_imu();
            return;
        }
        q_mapped[c_idx] = q_val;
        dq_mapped[c_idx] = dq_val;
        seen[c_idx] = true;
        ++matched;
    }

    if (matched != quad_nav_core::kNumJoints) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Ignoring JointState missing canonical joints (%zu/%zu matched).",
            matched, quad_nav_core::kNumJoints);
        purge_stale_imu();
        return;
    }

    StampedJoints item{};
    item.stamp_ns = stamp_ns;
    item.stamp_msg = msg->header.stamp;
    item.q = q_mapped;
    item.dq = dq_mapped;

    joint_buffer_.push_back(item);
    while (joint_buffer_.size() > kMaxBufferSize) {
        joint_buffer_.pop_front();
    }

    try_fuse_latest();
}

void LegOdomNode::try_fuse_latest() {
    if (imu_buffer_.empty() || joint_buffer_.empty()) {
        return;
    }

    // Strict single-use pairing: each IMU sample and each JointState sample may be consumed AT MOST ONCE.
    // Never fuse a newly arrived JointState with an already-consumed IMU from the previous tick!
    const StampedJoints& latest_j = joint_buffer_.back();
    if (has_last_fused_joint_ && latest_j.stamp_ns <= last_fused_joint_stamp_ns_) {
        return;
    }

    const StampedImu* best_imu = nullptr;
    int64_t best_diff = max_sync_diff_ns_ + 1;

    for (auto it = imu_buffer_.rbegin(); it != imu_buffer_.rend(); ++it) {
        if (has_last_fused_imu_ && it->stamp_ns <= last_fused_imu_stamp_ns_) {
            break;  // imu_buffer_ is strictly monotonic, older entries are also already consumed
        }
        const int64_t diff = std::llabs(it->stamp_ns - latest_j.stamp_ns);
        if (diff < best_diff) {
            best_diff = diff;
            best_imu = &(*it);
        }
    }

    if (best_imu == nullptr || best_diff > max_sync_diff_ns_) {
        return;
    }

    // Use the newer of the two paired stamps (exact match when synced) and require strict monotonicity
    const int64_t pair_stamp_ns = std::max(latest_j.stamp_ns, best_imu->stamp_ns);
    const builtin_interfaces::msg::Time pair_stamp_msg =
        (latest_j.stamp_ns >= best_imu->stamp_ns) ? latest_j.stamp_msg : best_imu->stamp_msg;

    if (has_last_fused_ && pair_stamp_ns <= last_fused_stamp_ns_) {
        return;
    }

    quad_nav_core::ProprioPacket pkt{};
    pkt.sim_time_s = static_cast<double>(pair_stamp_ns) * 1e-9;
    pkt.gyro_body = best_imu->gyro_body;
    pkt.acc_body = best_imu->acc_body;
    pkt.q = latest_j.q;
    pkt.dq = latest_j.dq;

    quad_nav_core::LegOdomState state{};
    const auto st = estimator_.update(pkt, state);
    if (st != quad_nav_core::Status::kOk) {
        RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "quad_nav_core LegOdomEstimator::update failed: %s",
            quad_nav_core::status_to_string(st));
        return;
    }

    has_last_fused_ = true;
    last_fused_stamp_ns_ = pair_stamp_ns;
    has_last_fused_imu_ = true;
    last_fused_imu_stamp_ns_ = best_imu->stamp_ns;
    has_last_fused_joint_ = true;
    last_fused_joint_stamp_ns_ = latest_j.stamp_ns;
    publish_outputs(pair_stamp_msg, state);
}

void LegOdomNode::publish_outputs(
    const builtin_interfaces::msg::Time& stamp,
    const quad_nav_core::LegOdomState& state) {
    // 1a. /quad_nav/odom_status FIRST (exact same stamp as /quad_nav/odom: x=health, y=confidence, z=active_stance_legs)
    if (odom_status_pub_) {
        geometry_msgs::msg::Vector3Stamped status_msg;
        status_msg.header.stamp = stamp;
        status_msg.header.frame_id = odom_frame_id_;
        status_msg.vector.x = static_cast<double>(static_cast<int32_t>(state.health));
        status_msg.vector.y = state.confidence;
        status_msg.vector.z = static_cast<double>(state.active_stance_legs);
        odom_status_pub_->publish(status_msg);
    }

    // 1b. /quad_nav/odom
    nav_msgs::msg::Odometry odom_msg;
    odom_msg.header.stamp = stamp;
    odom_msg.header.frame_id = odom_frame_id_;
    odom_msg.child_frame_id = base_frame_id_;

    odom_msg.pose.pose.position.x = state.pos_odom[0];
    odom_msg.pose.pose.position.y = state.pos_odom[1];
    odom_msg.pose.pose.position.z = state.pos_odom[2];
    odom_msg.pose.pose.orientation.w = state.quat_odom_body_wxyz[0];
    odom_msg.pose.pose.orientation.x = state.quat_odom_body_wxyz[1];
    odom_msg.pose.pose.orientation.y = state.quat_odom_body_wxyz[2];
    odom_msg.pose.pose.orientation.z = state.quat_odom_body_wxyz[3];
    odom_msg.pose.covariance = state.pose_cov_6x6;

    odom_msg.twist.twist.linear.x = state.vel_body[0];
    odom_msg.twist.twist.linear.y = state.vel_body[1];
    odom_msg.twist.twist.linear.z = state.vel_body[2];
    odom_msg.twist.twist.angular.x = state.ang_vel_body[0];
    odom_msg.twist.twist.angular.y = state.ang_vel_body[1];
    odom_msg.twist.twist.angular.z = state.ang_vel_body[2];
    odom_msg.twist.covariance = state.twist_cov_6x6;

    odom_pub_->publish(odom_msg);

    // 2. /tf (odom -> base_link)
    if (tf_broadcaster_) {
        geometry_msgs::msg::TransformStamped tf_msg;
        tf_msg.header.stamp = stamp;
        tf_msg.header.frame_id = odom_frame_id_;
        tf_msg.child_frame_id = base_frame_id_;
        tf_msg.transform.translation.x = state.pos_odom[0];
        tf_msg.transform.translation.y = state.pos_odom[1];
        tf_msg.transform.translation.z = state.pos_odom[2];
        tf_msg.transform.rotation.w = state.quat_odom_body_wxyz[0];
        tf_msg.transform.rotation.x = state.quat_odom_body_wxyz[1];
        tf_msg.transform.rotation.y = state.quat_odom_body_wxyz[2];
        tf_msg.transform.rotation.z = state.quat_odom_body_wxyz[3];
        tf_broadcaster_->sendTransform(tf_msg);
    }

    // 3. /quad_nav/odom_path
    if (path_pub_) {
        geometry_msgs::msg::PoseStamped ps;
        ps.header.stamp = stamp;
        ps.header.frame_id = odom_frame_id_;
        ps.pose = odom_msg.pose.pose;

        path_msg_.header.stamp = stamp;
        path_msg_.header.frame_id = odom_frame_id_;
        path_msg_.poses.push_back(ps);
        if (path_msg_.poses.size() > max_path_poses_) {
            path_msg_.poses.erase(path_msg_.poses.begin());
        }
        path_pub_->publish(path_msg_);
    }
}

}  // namespace quad_nav_ros2
