#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>

#include "quad_nav_core/leg_odom.hpp"

namespace quad_nav_ros2 {

// Both topics use the same capture stamp. The first arrival starts the watchdog:
// a late counterpart must never renew an old sample. Call from one callback group.
class OdomPairBuffer {
public:
    using Clock = std::chrono::steady_clock;
    using Health = quad_nav_core::LegOdomHealth;
    enum class Event { kWaiting, kGap, kFault, kStopStatus, kReady };

    Event status(int64_t ns, const geometry_msgs::msg::Vector3Stamped& msg,
                 double min_confidence, double timeout_s, bool preserve_fsm_health = false) {
        const bool gap = expire_before(ns, timeout_s);
        if (ns <= status_ns_ || ns <= fault_ns_) return gap ? Event::kGap : Event::kWaiting;
        status_ns_ = ns;
        const auto& v = msg.vector;
        if (!valid_code(v.x) || !valid_code(v.z) || !std::isfinite(v.y) || v.y < 0.0 || v.y > 1.0) {
            return invalidate(ns);
        }
        const auto health = static_cast<Health>(static_cast<int>(v.x));
        if (preserve_fsm_health && (health == Health::kAirborne || health == Health::kDegraded)) {
            // Stop on receipt. Preserve valid transient states for the FSM and
            // jump handshake without authorizing walking or interpolation.
            fault_ns_ = ns;
            // Distinguish hard faults (AIRBORNE / zero stance / collapsed confidence) from
            // transient kDegraded with >=1 stance leg so Relay can still check camera liveness
            // during active bridge/slalom skills without falsely tripping camera_stale.
            const bool degraded_with_stance =
                (health == Health::kDegraded && static_cast<int>(v.z) >= 1 && v.y >= min_confidence);
            if (!degraded_with_stance) {
                hard_fault_ns_ = ns;
            }
            pending_.erase(pending_.begin(), pending_.lower_bound(ns));
            stop_health_ = health;
            stop_confidence_ = v.y;
            stop_stance_legs_ = static_cast<int>(v.z);
            stop_ns_ = ns;
        } else if (health != Health::kHealthy || v.y < min_confidence) {
            return invalidate(ns);
        }
        auto& sample = pending_[ns];
        sample.has_status = true;
        sample.state.health = health;
        sample.state.confidence = v.y;
        sample.state.active_stance_legs = static_cast<int>(v.z);
        if (gap) return Event::kGap;
        if (health != Health::kHealthy && !sample.state.initialized) return Event::kStopStatus;
        return commit(ns, timeout_s);
    }

    Event odom(int64_t ns, const nav_msgs::msg::Odometry& msg, double max_var,
               double timeout_s, bool use_max_axis = false) {
        const bool gap = expire_before(ns, timeout_s);
        if (ns <= odom_ns_ || ns < fault_ns_ || (ns == fault_ns_ && !pending_.count(ns))) {
            return gap ? Event::kGap : Event::kWaiting;
        }
        odom_ns_ = ns;
        auto& sample = pending_[ns];
        auto& state = sample.state;
        const auto& p = msg.pose.pose.position;
        const auto& q = msg.pose.pose.orientation;
        const auto& v = msg.twist.twist.linear;
        const auto& w = msg.twist.twist.angular;
        const auto& cov = msg.pose.covariance;
        Eigen::Quaterniond rot(q.w, q.x, q.y, q.z);
        const Eigen::Vector3d velocity(v.x, v.y, v.z);
        const double norm = rot.norm();
        const double variance = use_max_axis ? std::max(cov[0], cov[7]) : cov[0] + cov[7];
        if (!std::isfinite(norm) || norm < 1e-6 || !valid_cov(cov) || !valid_cov(msg.twist.covariance) ||
            variance > max_var || !Eigen::Vector3d(p.x, p.y, p.z).allFinite() ||
            !velocity.allFinite() || !Eigen::Vector3d(w.x, w.y, w.z).allFinite()) {
            return invalidate(ns);
        }
        rot.normalize();
        const Eigen::Vector3d world = rot * velocity;
        if (!world.allFinite()) return invalidate(ns);
        state.sim_time_s = static_cast<double>(ns) * 1e-9;
        state.initialized = true;
        state.pos_odom = {p.x, p.y, p.z};
        state.quat_odom_body_wxyz = {rot.w(), rot.x(), rot.y(), rot.z()};
        state.vel_body = {v.x, v.y, v.z};
        state.vel_odom = {world.x(), world.y(), world.z()};
        state.ang_vel_body = {w.x, w.y, w.z};
        state.pose_cov_6x6 = cov;
        state.twist_cov_6x6 = msg.twist.covariance;
        if (gap) return Event::kGap;
        return commit(ns, timeout_s);
    }

    const quad_nav_core::LegOdomState& state() const { return current_.state; }
    Health stop_health() const { return stop_health_; }
    double stop_confidence() const { return stop_confidence_; }
    int stop_stance_legs() const { return stop_stance_legs_; }
    int64_t committed_ns() const { return committed_ns_; }
    int64_t stop_ns() const { return stop_ns_; }
    Clock::time_point received() const { return current_.first_rx; }
    bool skewed() const { return newest() - committed_ns_ > kMaxSkewNs; }
    // FK must be contemporaneous with the pair. The wall watchdog alone
    // cannot tell a fresh joint state from a freshly delivered stale one.
    bool joint_too_old(int64_t ns) const {
        return committed_ns_ && ns < committed_ns_ - kMaxSkewNs;
    }
    bool joint_matches(int64_t ns) const {
        return committed_ns_ && ns >= valid_since_ns_ &&
               std::abs(ns - committed_ns_) <= kMaxSkewNs;
    }
    bool valid_capture(int64_t ns) const {
        // A depth between the fault and the first good pair would still interpolate
        // against pre-fault state. Do not allow it even after more pairs arrive.
        if (!committed_ns_ || committed_ns_ <= fault_ns_ || ns < valid_since_ns_ || skewed() ||
            std::abs(ns - committed_ns_) > 100000000LL ||
            std::chrono::duration<double>(Clock::now() - received()).count() > timeout_s_) return false;
        const auto it = pending_.lower_bound(ns - 100000000LL);
        return it == pending_.end() || it->first > ns + 5000000LL;
    }
    // Relay-specific capture check: keeps strict rejection on hard faults (AIRBORNE / FAULT /
    // zero stance / stream gap) while allowing valid depth frames captured during kDegraded
    // with >=1 stance leg to reach relay_->step() for camera-liveness (fresh_) refresh ONLY.
    bool valid_capture_for_relay(int64_t ns) const {
        if (!committed_ns_ || committed_ns_ <= hard_fault_ns_ || ns < hard_valid_since_ns_ || skewed() ||
            std::abs(ns - committed_ns_) > 100000000LL ||
            std::chrono::duration<double>(Clock::now() - received()).count() > timeout_s_) return false;
        const auto& st = current_.state;
        const bool state_ok = (st.health == Health::kHealthy) ||
            (st.health == Health::kDegraded && st.active_stance_legs >= 1);
        if (!state_ok) return false;
        const auto it = pending_.lower_bound(ns - 100000000LL);
        return it == pending_.end() || it->first > ns + 5000000LL;
    }

private:
    struct Sample {
        Clock::time_point first_rx = Clock::now();
        quad_nav_core::LegOdomState state{};
        bool has_status = false;
    };
    static constexpr int64_t kMaxSkewNs = 45000000LL;
    static bool valid_code(double v) {
        return std::isfinite(v) && v >= 0 && v <= 4 && v == std::trunc(v);
    }
    static bool valid_cov(const std::array<double, 36>& cov) {
        for (std::size_t i = 0; i < cov.size(); ++i) {
            if (!std::isfinite(cov[i]) || (i % 7 == 0 && cov[i] < 0.0)) return false;
        }
        return true;
    }
    int64_t newest() const { return std::max(odom_ns_, status_ns_); }
    // Check the last complete pair before either half can refresh the clock.
    // Simulated capture time can jump while wall time barely moves, or pause
    // while a DDS stream is missing. Neither case permits interpolation.
    bool expire_before(int64_t ns, double timeout_s) {
        if (!committed_ns_ || committed_ns_ <= fault_ns_) return false;
        if (std::chrono::duration<double>(Clock::now() - received()).count() <= timeout_s &&
            ns - committed_ns_ <= std::llround(timeout_s * 1e9)) return false;
        fault_ns_ = newest();
        hard_fault_ns_ = fault_ns_;
        pending_.clear();
        return true;
    }
    Event invalidate(int64_t ns) {
        fault_ns_ = ns;
        hard_fault_ns_ = ns;
        pending_.erase(pending_.begin(), pending_.upper_bound(ns));
        return Event::kFault;
    }
    Event commit(int64_t ns, double timeout_s) {
        auto& sample = pending_.at(ns);
        if (!sample.state.initialized || !sample.has_status) {
            if (pending_.size() > 64) pending_.erase(pending_.begin());
            return Event::kWaiting;
        }
        if (std::chrono::duration<double>(Clock::now() - sample.first_rx).count() > timeout_s ||
            newest() - ns > kMaxSkewNs) {
            return invalidate(ns);
        }
        if (committed_ns_ <= fault_ns_) valid_since_ns_ = ns;
        if (committed_ns_ <= hard_fault_ns_) hard_valid_since_ns_ = ns;
        timeout_s_ = timeout_s;
        current_ = sample;
        committed_ns_ = ns;
        pending_.erase(pending_.begin(), pending_.upper_bound(ns));
        return Event::kReady;
    }

    std::map<int64_t, Sample> pending_;
    Sample current_{};
    Health stop_health_ = Health::kFault;
    double stop_confidence_ = 0.0;
    int stop_stance_legs_ = 0;
    double timeout_s_ = 0.0;
    int64_t odom_ns_ = 0;
    int64_t status_ns_ = 0;
    int64_t fault_ns_ = 0;
    int64_t hard_fault_ns_ = 0;
    int64_t stop_ns_ = 0;
    int64_t committed_ns_ = 0;
    int64_t valid_since_ns_ = 0;
    int64_t hard_valid_since_ns_ = 0;
};

}  // namespace quad_nav_ros2
