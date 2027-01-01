#pragma once

#include <Eigen/Geometry>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "quad_nav_core/mission_fsm.hpp"

namespace quad_nav_core::relay {

using XY = Eigen::Vector2d;
struct Pose {
    XY xy = XY::Zero();
    double yaw = 0.;
    XY to_parent(const XY& pt) const;
    XY to_local(const XY& pt) const;
};
double wrap(double rad);
double bearing(const Pose& body, const XY& target);
bool crossed_gate(const Pose& gate, const XY& point, double half_width, double margin);

struct Box {
    double xmin, ymin, xmax, ymax;
    bool overlaps(XY centre, double radius) const;
};

struct BypassedStage {
    std::string type;
    std::string reason;
    std::string status = "BYPASSED";
};

struct Route {
    Pose start, entry, exit;
    XY bridge_end;
    double uncertainty = 0., pitch = 0., staging = 0.;
    double timeout = 0., search_seconds = 0., scan_limit = 0.;
    int retries = 0;
    Box bounds{};
    std::vector<Box> occupied, no_turn;
    std::vector<XY> stations;
    std::vector<BypassedStage> bypassed_stages;
    bool bypass_replanned = false;
    std::array<XY,6> poles;
    bool open(XY centre, double radius, bool turning) const;
    static Route parse(const std::string& json);
};

// All observations are in continuous odom, never expressed relative to a later pose.
struct Match {
    Pose map_odom;
    int inliers = 0;
    double rms = 0.;
};
std::optional<Match> match_corner(const Route& route, const Pose& prior,
                                 const std::vector<XY>& poles,
                                 const std::optional<XY>& observer_odom = std::nullopt);
// Deterministic 2D static-exclusion flat-ground bypass planner:
// Plans a collision-free waypoint chain around rounded-corner inflated static exclusion
// boxes (radius = body_half_envelope + margin, e.g. 0.46 m), keeping target entry whitelisted.
std::vector<XY> plan_static_bypass_route(
    const Route& route,
    const XY& start_xy,
    const XY& goal_xy,
    double clearance_radius_m = 0.46);
class Coverage {
public:
    void record(double measured_yaw, double half_fov);
    double next(double predicted, double half_fov, int preferred_sign) const;
    int count() const;
private:
    std::array<bool,72> seen_{};
};

class Floor {
public:
    void observe(double t, const Pose& pose, double body_z_odom, const ProjectedRayGrid& grid);
    bool supports(double now, const XY& centre, double radius, double ground_z_odom) const;
    bool has_hazard(double now, const XY& centre, double radius, double ground_z_odom) const;
private:
    struct Cell { double t = -100., min_z = 0., max_z = 0.; };
    std::map<std::pair<int,int>, Cell> cells_;
};

class Manager {
public:
    enum class Phase { Bridge, Verify, Transit, Observe, Approach, Align, Accept,
                       Weave, Recover, Done, Hold };
    explicit Manager(const std::string& route, int mode);
    Status step(double now, const LegOdomState& odom, double age,
                const std::array<double,12>& joints, const DepthFrameView* depth,
                const std::array<double,4>* imu, MissionOutput& output);
    std::string report() const;
    void reset();
    void invalidate(double stamp);
    void interrupt(double stamp);
    const Pose& transform() const { return map_; }
    const Path2D* active_path() const {
        if (phase_==Phase::Bridge && skill_.has_active_path()) return &skill_.active_path();
        if (phase_==Phase::Weave && slalom_.has_active_path()) return &slalom_.active_path();
        return nullptr;
    }
private:
    void change(Phase phase);
    void stop(const char* why);
    void recover(const char* why);
    void process_depth(const DepthFrameView& frame, const std::array<double,4>& tilt);
    void observe_poles(double stamp, const Pose& at);
    void run(const LegOdomState& odom, const std::array<double,12>& joints,
             const DepthFrameView* depth, const std::array<double,4>* imu, MissionOutput& out);
    bool safe(const XY& centre, bool turning, double radius);
    bool turn(double error, MissionOutput& out);
    bool move(const XY& target, MissionOutput& out, bool straight = false);
    bool rear_clear(const LegOdomState& odom, const std::array<double,12>& joints);
    void settle_bridge(const LegOdomState& odom, const std::array<double,12>& joints);
    bool aligned() const;
    void clear_observations();
    void clear_pending_lock();
    void rollback_unmoved_approach(const char* why);
    std::string config_;
    Route route_;
    int mode_;
    MissionManager skill_;
    ObstacleTrackBank history_;
    ProjectedRayGrid grid_;
    PoleSlalomDetector poles_;
    PoleSlalomSkillFSM slalom_;
    PoleSlalomDetectionResult current_posts_{};
    Floor floor_;
    Coverage coverage_;
    Phase phase_ = Phase::Bridge, resume_ = Phase::Bridge;
    const char *reason_ = "", *rejected_ = "";
    Pose map_, pose_, body_, bridge_map_, candidate_, pre_lock_map_;
    double now_ = -1., previous_ = -1., last_rx_stamp_ = -1., start_ = -1., since_ = -1., fresh_ = -1.;
    double last_depth_ = -1., barrier_ = -1., clear_time_ = -1., accept_time_ = -1.;
    double ground_z_ = -.303, half_fov_ = .77, first_good_ = -1., chosen_bearing_ = 0.;
    double target_yaw_ = 0., scan_start_ = 0., total_turn_ = 0., last_yaw_ = 0.;
    double speed_ = 0., rate_ = 0., confidence_ = 0., clearance_ = -1.;
    // Uncertainty accumulated since the last independently verified yaw.
    double yaw_var_at_lock_ = 0.;
    double last_match_ = -1., last_front_ = -1., rms_ = 0., correction_ = 0.;
    int station_ = 0, attempt_ = 0, settled_ = 0, matches_ = 0, seen_ = 0;
    int front_votes_ = 0, exit_votes_ = 0, support_count_ = 0, healthy_ = 0;
    int direction_ = 1, phase_count_ = 0, unsupported_ = 0, degraded_streak_ = 0;
    int dynamic_rejected_ = 0, prior_rejected_ = 0;
    double blocked_since_ = -1., degraded_since_ = -1.;
    bool bridge_fixed_ = false, stable_lock_ = false, scan_started_ = false;
    bool pending_lock_ = false;
    double pending_since_ = -1.;
    Pose pending_map_{};
    int pending_depth_frames_ = 0;
    std::vector<XY> pending_short_odom_;
    Pose entry_fit_;
    bool entry_refined_ = false;
    bool applied_ = false, ever_moved_ = false;
    bool approach_moved_ = false, approach_abort_ = false;
    XY approach_start_xy_ = XY::Zero();
    std::vector<XY> approach_short_odom_;
    bool blocked_ = false, corridor_safe_ = false, stopped_ = false;
    std::array<double,2> rear_seen_{{-1.,-1.}};
    struct PoleTrack {
        double first_t = -1.;
        double last_t = -1.;
        int hits = 0;
        int anchor_n = 0;
        int dyn_streak = 0;
        XY sum_xy = XY::Zero();
        XY anchor_xy = XY::Zero();
        XY robust_xy = XY::Zero();
        bool dynamic = false;
        bool confirmed_static = false;
        bool radial_drift_suspect = false;
        bool radial_ramp_suspect = false;
        bool base_frozen = false;
        XY base_xy = XY::Zero();
        double base_r_rms = 0.0;
        double base_lp_rms = 0.0;
        int osc_streak = 0;
        std::deque<std::pair<double,XY>> pts;
        std::deque<std::pair<double,XY>> osc_pts;
    };
    bool last_depth_healthy_ = false;
    std::vector<PoleTrack> pole_tracks_;
    std::deque<std::pair<double,std::vector<XY>>> views_;
    std::deque<Pose> bridge_votes_;
    XY staging_ = XY::Zero(), waypoint_ = XY::Zero();
};

} // namespace quad_nav_core::relay
