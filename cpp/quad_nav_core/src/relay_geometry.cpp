#include "quad_nav_core/relay.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace quad_nav_core::relay {
namespace {
using Json = nlohmann::json;
constexpr double pi = 3.141592653589793;
constexpr double bin = pi / 36.0;
constexpr double cell = 0.07;
void require(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid, disconnected or unsafe relay route");
}
double number(const Json& value) {
    require(value.is_number());
    double n = value.get<double>();
    require(std::isfinite(n));
    return n;
}
Pose read_pose(const Json& value) {
    require(value.is_array() && value.size() == 3);
    return {{number(value[0]),number(value[1])},number(value[2])*pi/180.};
}
Box box(const Json& a) {
    require(a.is_array() && a.size()==4);
    Box b{number(a[0]), number(a[1]), number(a[2]), number(a[3])};
    require(b.xmin < b.xmax && b.ymin < b.ymax);
    return b;
}
int index(double x) { return static_cast<int>(std::floor(x/cell)); }
}

double wrap(double a) { return std::atan2(std::sin(a),std::cos(a)); }
double bearing(const Pose& body, const XY& target) {
    XY d = target-body.xy;
    return wrap(std::atan2(d.y(),d.x())-body.yaw);
}
XY Pose::to_parent(const XY& p) const { return xy + Eigen::Rotation2Dd(yaw)*p; }
XY Pose::to_local(const XY& p) const { return Eigen::Rotation2Dd(-yaw)*(p-xy); }
bool crossed_gate(const Pose& gate, const XY& p, double half_width, double margin) {
    XY delta=gate.to_local(p);
    return delta.x()>=margin && std::abs(delta.y())<=half_width-margin;
}
bool Box::overlaps(XY p, double r) const {
    return std::hypot(p.x()-std::clamp(p.x(),xmin,xmax),
                      p.y()-std::clamp(p.y(),ymin,ymax))<=r;
}
bool Route::open(XY p, double radius, bool turning) const {
    if (!p.allFinite() || !(radius>0.)) return false;
    const double r=radius+uncertainty;
    if (p.x()<bounds.xmin+r || p.x()>bounds.xmax-r ||
        p.y()<bounds.ymin+r || p.y()>bounds.ymax-r) return false;
    for (const auto& b: occupied) if (b.overlaps(p,r)) return false;
    if (turning) for (const auto& b: no_turn) if (b.overlaps(p,r)) return false;
    for (const auto& post: poles) if ((post-p).norm()<=r+0.05) return false;
    return true;
}

Route Route::parse(const std::string& json) {
    auto j=Json::parse(json);
    const auto& a=j.at("steps");
    require(j.at("frame")=="bridge_entrance_x_forward_y_left" && a.is_array() && a.size()==2);
    const auto& b=a[0]; const auto& l=a[1];
    require(b.at("type")=="narrow_bridge" && l.at("type")=="l_piles_slalom" &&
            b.at("id").is_string() && l.at("id").is_string() && b.at("id")!=l.at("id") &&
            !b.at("id").get<std::string>().empty() && !l.at("id").get<std::string>().empty() &&
            b.at("next")==l.at("id") && l.at("next").is_null() &&
            b.at("direction")==1 && l.at("direction")==1);
    Route r{};
    r.start=read_pose(j.at("start"));
    r.entry=read_pose(l.at("entry")); r.exit=read_pose(l.at("exit"));
    auto start=read_pose(b.at("entry")), end=read_pose(b.at("exit"));
    r.bridge_end=end.xy;
    require(start.xy.isZero() && start.yaw==0 && end.yaw==0 && end.xy.y()==0 &&
            end.xy.x()>=2. && end.xy.x()<=3.1 && b.at("width")==.4 && b.at("height")==.1 &&
            l.at("diameter")==.1 && l.at("height")==.1 && l.at("pitch")==.9);
    r.pitch=number(l.at("pitch"));
    for (int n=0;n<6;++n) r.poles[n]=r.entry.to_parent({.45+std::min(n,3)*r.pitch,
                                                          std::max(n-3,0)*r.pitch});
    require((r.exit.xy-r.entry.to_parent({3.15,2.25})).norm()<.02 &&
            std::abs(wrap(r.exit.yaw-r.entry.yaw-pi/2))<.01);
    r.bounds=box(j.at("bounds"));
    r.uncertainty=number(j.at("layout_error_m"));
    r.staging=number(j.at("staging_distance_m"));
    require(r.uncertainty>=0. && r.uncertainty<=.15 && r.staging>=.48 && r.staging<=.8);
    require(j.at("occupied").is_array() && j.at("no_turn").is_array() && !j.at("no_turn").empty());
    const std::string bridge_id = b.at("id").get<std::string>();
    const std::string slalom_id = l.at("id").get<std::string>();
    auto is_active_stage = [&](const std::string& name) -> bool {
        return name == "narrow_bridge" || name == "l_piles_slalom" || name == "pole_slalom" ||
               name == bridge_id || name == slalom_id;
    };
    auto seg_hits_box = [](const Box& bx, const XY& p0, const XY& p1, double rad) -> bool {
        const double len = (p1 - p0).norm();
        const int steps = std::max(1, static_cast<int>(std::ceil(len / 0.05)));
        for (int k = 0; k <= steps; ++k) {
            const XY q = p0 + (p1 - p0) * (static_cast<double>(k) / static_cast<double>(steps));
            if (bx.overlaps(q, rad)) return true;
        }
        return false;
    };
    const double bridge_approach_r = 0.32 + r.uncertainty;
    const double bridge_deck_r = 0.36 + r.uncertainty;
    const double slalom_corridor_r = 0.34 + r.uncertainty;
    const double long_arm_end_x = 3.5 * r.pitch + 0.55;
    const double short_arm_x = 3.5 * r.pitch;
    const double short_arm_end_y = 2.5 * r.pitch + 0.15;
    for (const auto& item:j.at("occupied")) {
        const std::string otype = item.at("type").get<std::string>();
        require(!otype.empty() && !item.at("reason").get<std::string>().empty());
        require(!is_active_stage(otype));
        const Box occ_box = box(item.at("rect"));
        // Reject ANY exclusion box (regardless of stage name) that intrudes into the active
        // bridge approach/deck/exit corridor or the active L-slalom mandatory weave corridor
        // (staging -> Circle A -> long arm P0..P3 flanks -> Circle C -> short arm P3..P5 flanks -> Circle B).
        require(!seg_hits_box(occ_box, r.start.xy, XY(0.0, 0.0), bridge_approach_r));
        require(!seg_hits_box(occ_box, XY(0.0, 0.0), XY(r.bridge_end.x() + 0.45, 0.0), bridge_deck_r));
        for (const auto& post : r.poles) {
            require(!occ_box.overlaps(post, 0.05));
        }
        for (double y_off : {-0.55, 0.0, 0.55}) {
            const XY a = r.entry.to_parent({y_off == 0.0 ? -r.staging : 0.0, y_off});
            const XY c = r.entry.to_parent({long_arm_end_x, y_off});
            require(!seg_hits_box(occ_box, a, c, slalom_corridor_r));
        }
        for (double x_off : {-0.55, 0.0, 0.55}) {
            const XY a = r.entry.to_parent({short_arm_x + x_off, -0.55});
            const XY c = r.entry.to_parent({short_arm_x + x_off, short_arm_end_y});
            require(!seg_hits_box(occ_box, a, c, slalom_corridor_r));
        }
        r.occupied.push_back(occ_box);
    }
    for (const auto& zone:j.at("no_turn")) r.no_turn.push_back(box(zone));
    if (j.contains("bypassed_stages")) {
        require(j.at("bypassed_stages").is_array());
        for (const auto& bs : j.at("bypassed_stages")) {
            require(bs.is_object() && bs.at("type").is_string() && bs.at("reason").is_string());
            BypassedStage rec{};
            rec.type = bs.at("type").get<std::string>();
            rec.reason = bs.at("reason").get<std::string>();
            rec.status = bs.value("status", std::string("BYPASSED"));
            require(!rec.type.empty() && !rec.reason.empty());
            require(!is_active_stage(rec.type));
            r.bypassed_stages.push_back(std::move(rec));
        }
    }
    const bool auto_plan_bypass = j.value("auto_plan_bypass", false);
    const auto& budget=j.at("budget");
    r.timeout=number(budget.at("timeout_s")); r.search_seconds=number(budget.at("search_s"));
    r.scan_limit=number(budget.at("scan_deg"))*pi/180.;
    require(budget.at("retries").is_number_integer() && budget.at("relocations").is_number_integer());
    r.retries=budget.at("retries").get<int>();
    require(r.timeout>0 && r.timeout<=180 && r.search_seconds>0 && r.search_seconds<r.timeout &&
            r.scan_limit>0 && r.scan_limit<2*pi && r.retries>=0 && r.retries<=3);

    const XY staging_xy = r.entry.to_parent({-r.staging, 0.});
    auto seg_open = [&](const XY& a, const XY& b) -> bool {
        const double length = (b - a).norm();
        if (!(length > 0.1 && length <= 3.5)) return false;
        for (double t = 0.; t < length; t += 0.025) {
            if (!r.open(a + (b - a) * (t / length), 0.36, false)) return false;
        }
        return r.open(b, 0.43, true);
    };
    auto stations_valid = [&](const std::vector<XY>& st, std::size_t max_n, bool check_reloc) -> bool {
        if (st.empty() || st.size() > max_n) return false;
        if (check_reloc && budget.at("relocations").get<int>() < static_cast<int>(st.size()) - 1) return false;
        if (std::abs(st.front().y()) >= 0.03 || st.front().x() <= end.xy.x() + 0.52) return false;
        XY prev = end.xy;
        for (const auto& next : st) {
            if (!seg_open(prev, next)) return false;
            prev = next;
        }
        return seg_open(prev, staging_xy);
    };

    if (j.contains("observation_route")) {
        require(j.at("observation_route").is_array());
        for (const auto& p : j.at("observation_route")) {
            require(p.is_array() && p.size() == 2);
            r.stations.emplace_back(number(p[0]), number(p[1]));
        }
    } else {
        require(auto_plan_bypass);
    }

    if (auto_plan_bypass && !stations_valid(r.stations, 12, false)) {
        // Wire plan_static_bypass_route() directly into runtime Route construction:
        // replan around static exclusion boxes (rounded-corner inflated, target entry whitelisted)
        // whenever a mode: bypass box blocks the default observation route or no route was supplied.
        XY first_station(end.xy.x() + 0.69, 0.0);
        if (!r.stations.empty() && std::abs(r.stations.front().y()) < 0.03 &&
            r.stations.front().x() > end.xy.x() + 0.52 && seg_open(end.xy, r.stations.front())) {
            first_station = r.stations.front();
        }
        require(seg_open(end.xy, first_station));

        XY obs_goal = staging_xy;
        if (!r.stations.empty() && r.open(r.stations.back(), 0.43, true)) {
            obs_goal = r.stations.back();
        }
        std::vector<XY> planned = plan_static_bypass_route(r, first_station, obs_goal, 0.46);
        require(!planned.empty());
        if ((obs_goal - staging_xy).norm() > 0.12 && !seg_open(obs_goal, staging_xy)) {
            const std::vector<XY> tail = plan_static_bypass_route(r, obs_goal, staging_xy, 0.46);
            require(tail.size() >= 2);
            for (std::size_t ti = 1; ti + 1 < tail.size(); ++ti) {
                planned.push_back(tail[ti]);
            }
        } else if ((obs_goal - staging_xy).norm() <= 0.12 && planned.size() >= 2) {
            planned.pop_back();
        }
        r.stations = std::move(planned);
        r.bypass_replanned = true;
    }

    require(stations_valid(r.stations, auto_plan_bypass ? 12U : 8U, !auto_plan_bypass));
    return r;
}

// Fit an oriented L only when a real corner and points on BOTH arms are present.
// With a straight row all possible slot assignments remain unresolved.
std::optional<Match> match_corner(const Route& r, const Pose& prior,
                                 const std::vector<XY>& observed,
                                 const std::optional<XY>& observer_odom) {
    std::array<std::vector<XY>, 6> slot_pts{};
    for (const auto& p : observed) {
        const XY m = prior.to_parent(p);
        int best_slot = -1;
        double best_d = .33;
        for (int i = 0; i < 6; ++i) {
            const double d = (m - r.poles[i]).norm();
            if (d < best_d) {
                best_d = d;
                best_slot = i;
            }
        }
        if (best_slot >= 0) {
            slot_pts[static_cast<std::size_t>(best_slot)].push_back(p);
        }
    }
    auto median_val = [](std::vector<double>& v) -> double {
        const std::size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
        if ((v.size() & 1U) == 1U) return v[mid];
        const double hi = v[mid];
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid - 1),
                         v.begin() + static_cast<std::ptrdiff_t>(mid));
        return 0.5 * (v[mid - 1] + hi);
    };
    std::array<XY, 6> pts{};
    std::array<bool, 6> has{};
    for (int i = 0; i < 6; ++i) {
        const auto& sp = slot_pts[static_cast<std::size_t>(i)];
        if (sp.empty()) continue;
        has[static_cast<std::size_t>(i)] = true;
        if (sp.size() == 1) {
            pts[static_cast<std::size_t>(i)] = sp[0];
        } else {
            std::vector<double> xs, ys;
            xs.reserve(sp.size());
            ys.reserve(sp.size());
            for (const auto& q : sp) {
                xs.push_back(q.x());
                ys.push_back(q.y());
            }
            pts[static_cast<std::size_t>(i)] = XY(median_val(xs), median_val(ys));
        }
    }
    if (!has[3] || !has[2] || !has[4]) return {};
    auto long_arm = pts[3] - pts[2], short_arm = pts[4] - pts[3];
    if (std::abs(long_arm.norm() - r.pitch) > .065 || std::abs(short_arm.norm() - r.pitch) > .065 ||
        std::abs(long_arm.dot(short_arm)) > .08 ||
        long_arm.x() * short_arm.y() - long_arm.y() * short_arm.x() <= 0.) return {};
    XY x = XY::Zero(), y = XY::Zero();
    int n = 0;
    for (int i = 0; i < 6; ++i) if (has[static_cast<std::size_t>(i)]) { x += pts[i]; y += r.poles[i]; ++n; }
    if (n < 4) return {};
    x /= n; y /= n;
    double dot = 0., cross = 0.;
    for (int i = 0; i < 6; ++i) if (has[static_cast<std::size_t>(i)]) {
        XY a = pts[i] - x, b = r.poles[i] - y;
        dot += a.dot(b); cross += a.x() * b.y() - a.y() * b.x();
    }
    double yaw = std::atan2(cross, dot);
    if (std::abs(wrap(yaw - prior.yaw)) > .12) return {};
    Pose tr{y - Eigen::Rotation2Dd(yaw) * x, yaw};
    double err = 0.;
    double aniso_err = 0.;
    double tan_err = 0.;
    for (int i = 0; i < 6; ++i) {
        if (!has[static_cast<std::size_t>(i)]) continue;
        const XY e_map = tr.to_parent(pts[i]) - r.poles[i];
        err += e_map.squaredNorm();
        if (observer_odom.has_value()) {
            const XY e_odom = pts[i] - tr.to_local(r.poles[i]);
            const XY ray = pts[i] - *observer_odom;
            const double dist = ray.norm();
            const XY ur = (dist > 1e-4) ? (ray / dist) : XY(1.0, 0.0);
            const XY ut(-ur.y(), ur.x());
            const double er = e_odom.dot(ur);
            const double et = e_odom.dot(ut);
            if (std::abs(et) > 0.045) return {};
            const double r_scale = (dist <= 1.8) ? 1.0 : std::min(1.85, 1.0 + 0.50 * (dist - 1.8));
            const double er_norm = er / r_scale;
            aniso_err += er_norm * er_norm + et * et;
            tan_err += et * et;
        }
    }
    const double raw_rms = std::sqrt(err / n);
    if (observer_odom.has_value()) {
        if (tan_err / n > 0.030 * 0.030) return {};
        if (aniso_err / n > 0.035 * 0.035) return {};
        if (raw_rms > 0.055) return {};
    } else {
        if (err / n > .035 * .035) return {};
    }
    return Match{tr, n, raw_rms};
}

std::vector<XY> plan_static_bypass_route(
    const Route& route,
    const XY& start_xy,
    const XY& goal_xy,
    double clearance_radius_m) {
    // 2D A* over a coarse 0.15 m grid on static exclusion boxes inflated by rounded-corner radius,
    // followed by greedy line-of-sight shortcutting (verifying every 0.025 m sample via route.open()).
    constexpr double kStep = 0.15;
    const double r_safe = std::max(0.38, clearance_radius_m);
    const double xmin = route.bounds.xmin + r_safe;
    const double xmax = route.bounds.xmax - r_safe;
    const double ymin = route.bounds.ymin + r_safe;
    const double ymax = route.bounds.ymax - r_safe;
    if (!(xmin < xmax && ymin < ymax)) {
        return {};
    }
    const int nx = static_cast<int>(std::floor((xmax - xmin) / kStep)) + 1;
    const int ny = static_cast<int>(std::floor((ymax - ymin) / kStep)) + 1;
    if (nx <= 1 || ny <= 1 || nx * ny > 40000) {
        return {};
    }
    auto to_xy = [&](int ix, int iy) -> XY { return XY(xmin + ix * kStep, ymin + iy * kStep); };
    auto to_idx = [&](const XY& p) -> std::pair<int, int> {
        const int ix = std::clamp(static_cast<int>(std::lround((p.x() - xmin) / kStep)), 0, nx - 1);
        const int iy = std::clamp(static_cast<int>(std::lround((p.y() - ymin) / kStep)), 0, ny - 1);
        return {ix, iy};
    };
    auto seg_clear = [&](const XY& a, const XY& b) -> bool {
        const double len = (b - a).norm();
        const int n = std::max(1, static_cast<int>(std::ceil(len / 0.025)));
        const double seg_r = std::max(0.36, r_safe - 0.06);
        for (int k = 0; k <= n; ++k) {
            const XY p = a + (b - a) * (static_cast<double>(k) / static_cast<double>(n));
            if (!route.open(p, seg_r, false)) {
                return false;
            }
        }
        return true;
    };

    std::vector<uint8_t> free_cell(static_cast<std::size_t>(nx * ny), 0U);
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            if (route.open(to_xy(ix, iy), r_safe, true)) {
                free_cell[static_cast<std::size_t>(iy * nx + ix)] = 1U;
            }
        }
    }
    auto [sx, sy] = to_idx(start_xy);
    auto [gx, gy] = to_idx(goal_xy);
    // Allow start and goal cells if their exact continuous points are open
    if (!route.open(start_xy, r_safe - 0.06, false) || !route.open(goal_xy, r_safe - 0.06, false)) {
        return {};
    }
    free_cell[static_cast<std::size_t>(sy * nx + sx)] = 1U;
    free_cell[static_cast<std::size_t>(gy * nx + gx)] = 1U;

    const int total = nx * ny;
    const int s_id = sy * nx + sx;
    const int g_id = gy * nx + gx;
    std::vector<double> g_score(static_cast<std::size_t>(total), 1e18);
    std::vector<int> parent(static_cast<std::size_t>(total), -1);
    using Node = std::pair<double, int>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    g_score[static_cast<std::size_t>(s_id)] = 0.0;
    pq.push({(to_xy(sx, sy) - to_xy(gx, gy)).norm(), s_id});

    static constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static constexpr int kDy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    static constexpr double kCost[8] = {1.0, 1.0, 1.0, 1.0, 1.41421356, 1.41421356, 1.41421356, 1.41421356};

    while (!pq.empty()) {
        const auto [f_cur, u] = pq.top();
        pq.pop();
        if (u == g_id) {
            break;
        }
        const int ux = u % nx;
        const int uy = u / nx;
        const double gu = g_score[static_cast<std::size_t>(u)];
        if (f_cur > gu + (to_xy(ux, uy) - to_xy(gx, gy)).norm() + 1e-6) {
            continue;
        }
        for (int dir = 0; dir < 8; ++dir) {
            const int vx = ux + kDx[dir];
            const int vy = uy + kDy[dir];
            if (vx < 0 || vx >= nx || vy < 0 || vy >= ny) continue;
            const int v = vy * nx + vx;
            if (free_cell[static_cast<std::size_t>(v)] == 0U) continue;
            const double cand = gu + kCost[dir] * kStep;
            if (cand + 1e-9 < g_score[static_cast<std::size_t>(v)]) {
                g_score[static_cast<std::size_t>(v)] = cand;
                parent[static_cast<std::size_t>(v)] = u;
                pq.push({cand + (to_xy(vx, vy) - to_xy(gx, gy)).norm(), v});
            }
        }
    }
    if (parent[static_cast<std::size_t>(g_id)] < 0 && s_id != g_id) {
        return {};
    }
    std::vector<XY> dense;
    for (int cur = g_id; cur >= 0; cur = parent[static_cast<std::size_t>(cur)]) {
        dense.push_back(to_xy(cur % nx, cur / nx));
    }
    std::reverse(dense.begin(), dense.end());
    dense.front() = start_xy;
    dense.back() = goal_xy;

    // Greedy line-of-sight shortcutting (each segment <= 3.0 m and strictly collision-free)
    std::vector<XY> out;
    out.push_back(dense.front());
    std::size_t i = 0;
    while (i + 1 < dense.size()) {
        std::size_t best = i + 1;
        for (std::size_t j = dense.size() - 1; j > i + 1; --j) {
            const double dlen = (dense[j] - dense[i]).norm();
            if (dlen <= 3.0 && (j + 1 == dense.size() || dlen >= 0.12) && seg_clear(dense[i], dense[j])) {
                best = j;
                break;
            }
        }
        // Avoid tiny duplicate sub-10cm intermediate hops right next to start/goal
        if (best + 1 < dense.size() && (dense[best] - out.back()).norm() < 0.12) {
            i = best;
            continue;
        }
        out.push_back(dense[best]);
        i = best;
    }
    return out;
}

void Coverage::record(double yaw, double half) {
    for (int i=0;i<72;++i) if (std::abs(wrap(i*bin-yaw))<half) seen_[i]=true;
}
int Coverage::count() const { return static_cast<int>(std::count(seen_.begin(),seen_.end(),true)); }
double Coverage::next(double predicted,double half,int preferred) const {
    // Start with the nearest uncovered sector. Retain a quarter field of overlap.
    for (int k=0;k<36;++k) for (int s : {preferred,-preferred}) {
        const double a=wrap(predicted+s*k*bin);
        const int i=(static_cast<int>(std::lround(a/bin))+72)%72;
        if (!seen_[i]) return wrap(a+s*.50*half);
    }
    return predicted;
}

void Floor::observe(double t,const Pose& pose,double body_z_odom,const ProjectedRayGrid& g) {
    const double c=std::cos(pose.yaw),s=std::sin(pose.yaw);
    // Fixed odom tiles storing absolute odom elevation bounds from the latest observation frame.
    // Re-evaluating against calibrated ground_z_odom in supports() eliminates false hazards
    // caused by leg-odom vertical drift across the 0.10 m bridge step-up/step-down while still
    // catching every real obstacle or drop-off immediately.
    for (int v=0;v<g.height;v+=3) for (int u=0;u<g.width;u+=3) {
        const auto i=static_cast<std::size_t>(v*g.width+u);
        if (!g.valid[i] || g.px[i]>2.5f) continue;
        // Skip isolated single-pixel flying depth spikes (real obstacles have contiguous pixels).
        int cont_nb = 0;
        const float di = g.depth_m[i];
        const float pzi = g.pz[i];
        if (u > 0 && g.valid[i - 1] && (std::abs(g.depth_m[i - 1] - di) <= 0.06f || std::abs(g.pz[i - 1] - pzi) <= 0.04f)) ++cont_nb;
        if (u + 1 < g.width && g.valid[i + 1] && (std::abs(g.depth_m[i + 1] - di) <= 0.06f || std::abs(g.pz[i + 1] - pzi) <= 0.04f)) ++cont_nb;
        if (v > 0 && g.valid[i - static_cast<std::size_t>(g.width)] && (std::abs(g.depth_m[i - static_cast<std::size_t>(g.width)] - di) <= 0.06f || std::abs(g.pz[i - static_cast<std::size_t>(g.width)] - pzi) <= 0.04f)) ++cont_nb;
        if (v + 1 < g.height && g.valid[i + static_cast<std::size_t>(g.width)] && (std::abs(g.depth_m[i + static_cast<std::size_t>(g.width)] - di) <= 0.06f || std::abs(g.pz[i + static_cast<std::size_t>(g.width)] - pzi) <= 0.04f)) ++cont_nb;
        if (cont_nb == 0) continue;
        const double z_o=body_z_odom+g.pz[i];
        auto& tile=cells_[{index(pose.xy.x()+c*g.px[i]-s*g.py[i]),
                           index(pose.xy.y()+s*g.px[i]+c*g.py[i])}];
        if (t > tile.t + 1e-6) {
            tile.t = t;
            tile.min_z = z_o;
            tile.max_z = z_o;
        } else {
            tile.min_z = std::min(tile.min_z, z_o);
            tile.max_z = std::max(tile.max_z, z_o);
        }
    }
}
bool Floor::supports(double now,const XY& p,double radius,double ground_z_odom) const {
    for (int i=index(p.x()-radius);i<=index(p.x()+radius);++i)
        for (int j=index(p.y()-radius);j<=index(p.y()+radius);++j) {
            if ((XY((i+.5)*cell,(j+.5)*cell)-p).squaredNorm()>radius*radius) continue;
            auto it=cells_.find({i,j});
            if (it==cells_.end() || now-it->second.t>25.) return false;
            if (it->second.max_z - ground_z_odom > .075 ||
                it->second.min_z - ground_z_odom < -.085) return false;
        }
    return true;
}
bool Floor::has_hazard(double now,const XY& p,double radius,double ground_z_odom) const {
    for (int i=index(p.x()-radius);i<=index(p.x()+radius);++i)
        for (int j=index(p.y()-radius);j<=index(p.y()+radius);++j) {
            if ((XY((i+.5)*cell,(j+.5)*cell)-p).squaredNorm()>radius*radius) continue;
            auto it=cells_.find({i,j});
            if (it==cells_.end() || now-it->second.t>25.) continue;
            if (it->second.max_z - ground_z_odom > .075 ||
                it->second.min_z - ground_z_odom < -.085) return true;
        }
    return false;
}
} // namespace quad_nav_core::relay
