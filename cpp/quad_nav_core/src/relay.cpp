#include "quad_nav_core/relay.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace quad_nav_core::relay {
namespace {
using Phase = Manager::Phase;
constexpr const char* names[]={"BRIDGE","VERIFY_EXIT","TRANSIT","OBSERVE","APPROACH","ALIGN",
                              "ACCEPT","WEAVE","RECOVER","DONE","HOLD"};
Pose odom_pose(const LegOdomState& o) {
    const auto& q=o.quat_odom_body_wxyz;
    return {{o.pos_odom[0],o.pos_odom[1]},
            std::atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))};
}
Pose compose(const Pose& a,const Pose& b) {
    return {a.to_parent(b.xy),wrap(a.yaw+b.yaw)};
}
MissionCourseConfig one_stage(bool bridge,double length) {
    MissionCourseConfig c;
    c.num_stages=1;
    auto& s=c.stages[0];
    s.obstacle_type=bridge?ObstacleType::kNarrowBridge:ObstacleType::kPoleSlalom;
    s.nominal_length_m=bridge?length:2.7;
    s.nominal_width_m=bridge?.4:.9;
    s.timeout_s=bridge?35.:48.;
    return c;
}
template<class T> bool finite(const T& values) {
    return std::all_of(values.begin(),values.end(),[](double v){return std::isfinite(v);});
}
}

Manager::Manager(const std::string& json, int mode)
    : config_(json),route_(Route::parse(json)),mode_(mode),
      skill_(one_stage(true,route_.bridge_end.x())),map_(route_.start) {
    if (mode<0 || mode>2) throw std::invalid_argument("relay mode");
    for (const auto& bs : route_.bypassed_stages) {
        if (bs.type == "narrow_bridge" || bs.type == "l_piles_slalom" || bs.type == "pole_slalom") {
            throw std::invalid_argument("Active relay stage cannot be marked BYPASSED: " + bs.type);
        }
    }
    staging_=route_.entry.to_parent({-route_.staging,0.});
}
void Manager::reset() { *this=Manager(config_,mode_); }

void Manager::change(Phase phase) {
    phase_=phase;
    since_=now_;
    settled_=0;
    ++phase_count_;
}
void Manager::stop(const char* why) {
    if (phase_==Phase::Hold) return;
    reason_=why;
    change(Phase::Hold);
}
void Manager::clear_pending_lock() {
    pending_lock_=false;
    pending_since_=-1.;
    pending_depth_frames_=0;
    pending_short_odom_.clear();
}
void Manager::clear_observations() {
    current_posts_={};
    history_.reset(); views_.clear(); pole_tracks_.clear(); poles_.reset(); coverage_={};
    last_depth_healthy_=false;
    matches_=front_votes_=0;
    entry_refined_=false;
    stable_lock_=false;
    last_match_=last_front_=fresh_=-1.;
    first_good_=-1.;
    blocked_since_=-1.;
    healthy_=0;
    scan_started_=false;
    clear_pending_lock();
    approach_moved_=false;
    approach_abort_=false;
    approach_short_odom_.clear();
    bridge_votes_.clear();
    rear_seen_={{-1.,-1.}};
}
void Manager::rollback_unmoved_approach(const char* why) {
    if (phase_!=Phase::Approach || approach_moved_) return;
    map_=pre_lock_map_;
    body_=compose(map_,pose_);
    applied_=false;
    approach_short_odom_.clear();
    approach_abort_=false;
    rejected_=why;
    change(Phase::Observe);
    if (scan_start_>=0.) since_=scan_start_;
    scan_started_=false;
    target_yaw_=wrap(body_.yaw+bearing(body_,route_.entry.xy));
}
void Manager::recover(const char* why) {
    if (phase_==Phase::Done || phase_==Phase::Hold || phase_==Phase::Recover) return;
    if (phase_==Phase::Approach && !approach_moved_) {
        map_=pre_lock_map_;
        body_=compose(map_,pose_);
        applied_=false;
    }
    if (mode_<2 || attempt_>=route_.retries || phase_==Phase::Weave ||
        (phase_==Phase::Bridge && ever_moved_)) {
        stop(why);
        return;
    }
    // Never reverse a committed crossing or infer a safe retreat from a timeout.
    resume_=phase_==Phase::Accept ? Phase::Align : phase_;
    if (resume_==Phase::Approach) resume_=Phase::Observe;
    ++attempt_;
    rejected_=why;
    barrier_=std::max(barrier_,now_);
    clear_observations();
    if (resume_!=Phase::Verify) skill_.reset();
    slalom_.reset();
    change(Phase::Recover);
}
void Manager::interrupt(double stamp) {
    skill_.interrupt_observations();
    floor_=Floor{};
    invalidate(stamp);
    if (phase_==Phase::Bridge) {
        bridge_fixed_=false;
        exit_votes_=0;
        if (ever_moved_) stop("interrupted_crossing");
    } else if (phase_==Phase::Verify || phase_==Phase::Weave) {
        stop("unverified_progress");
    }
}
void Manager::invalidate(double stamp) {
    if (stamp<=barrier_) return;
    barrier_=std::max(stamp,now_);
    if (phase_==Phase::Approach && !approach_moved_) {
        map_=pre_lock_map_;
        body_=compose(map_,pose_);
        applied_=false;
    }
    clear_observations();
    // One degraded stance sample stops the current tick. Keep an already
    // committed skill and require a new healthy depth epoch before resuming.
    if (phase_!=Phase::Bridge && phase_!=Phase::Weave) recover("stale_or_fault");
}

void Manager::observe_poles(double stamp, const Pose& at) {
    SupportSegmentationResult seg{};
    if (segment_support_surfaces(grid_,poles_.config().support,seg)!=Status::kOk) return;
    PoleSlalomDetectionResult d;
    if (poles_.detect_from_grid(stamp,grid_,seg,d)!=Status::kOk) return;
    seen_=d.num_poles;
    while (!views_.empty() && stamp-views_.front().first>1.5) views_.pop_front();
    // Prune stale odom-frame pole tracks before 1-to-1 nearest-neighbor association.
    // Non-dynamic tracks expire after <= 0.16 s (4 depth frames) so a blinking decoy can never
    // stitch across a 0.28-0.32 s gap; dynamic tracks retain their tag slightly longer (0.45 s).
    pole_tracks_.erase(
        std::remove_if(pole_tracks_.begin(), pole_tracks_.end(),
            [&](const PoleTrack& tr) {
                const double max_ttl = tr.dynamic ? 0.45 : 0.16;
                return stamp < tr.last_t || stamp - tr.last_t > max_ttl;
            }),
        pole_tracks_.end());

    struct RawObs {
        int pole_idx = -1;
        XY xy = XY::Zero();
        int track_idx = -1;
    };
    std::vector<RawObs> raw_obs;
    raw_obs.reserve(static_cast<std::size_t>(std::max(0, d.num_poles)));
    for (int i=0;i<d.num_poles;++i) {
        const auto& p=d.poles[i];
        if (!p.valid) continue;
        raw_obs.push_back({i, at.to_parent({p.center_bg[0],p.center_bg[1]}), -1});
    }

    // 1-to-1 greedy nearest-neighbor matching between current raw pole detections and
    // continuous-odom PoleTracks so a walking distractor can never hijack a static post's track.
    struct AssocCand {
        double dist;
        std::size_t obs_i;
        std::size_t tr_i;
    };
    std::vector<AssocCand> cands;
    cands.reserve(raw_obs.size() * pole_tracks_.size());
    for (std::size_t oi = 0; oi < raw_obs.size(); ++oi) {
        for (std::size_t ti = 0; ti < pole_tracks_.size(); ++ti) {
            const double dt = stamp - pole_tracks_[ti].last_t;
            if (dt < 0.005 || pole_tracks_[ti].pts.empty()) continue;
            const double max_step = std::min(0.28, std::max(0.14, 3.0 * dt));
            const double dist = (raw_obs[oi].xy - pole_tracks_[ti].pts.back().second).norm();
            if (dist <= max_step) {
                cands.push_back({dist, oi, ti});
            }
        }
    }
    std::sort(cands.begin(), cands.end(),
        [](const AssocCand& a, const AssocCand& b) { return a.dist < b.dist; });
    std::vector<bool> obs_used(raw_obs.size(), false);
    std::vector<bool> tr_used(pole_tracks_.size(), false);

    auto retract_track = [&](const PoleTrack& tr) {
        bool purged = false;
        for (auto& view : views_) {
            auto& vec = view.second;
            const auto old_sz = vec.size();
            vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const XY& vp) {
                if ((vp - tr.anchor_xy).norm() <= 0.25) return true;
                for (const auto& pt : tr.pts) {
                    if ((vp - pt.second).norm() <= 0.25) return true;
                }
                return false;
            }), vec.end());
            if (vec.size() != old_sz) purged = true;
        }
        views_.erase(std::remove_if(views_.begin(), views_.end(),
            [](const auto& view) { return view.second.empty(); }), views_.end());
        if (purged) {
            matches_ = 0;
            stable_lock_ = false;
        }
    };

    auto median_dbl = [](std::vector<double>& v) -> double {
        const std::size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
        if ((v.size() & 1U) == 1U) return v[mid];
        const double hi = v[mid];
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid - 1),
                         v.begin() + static_cast<std::ptrdiff_t>(mid));
        return 0.5 * (v[mid - 1] + hi);
    };

    for (const auto& c : cands) {
        if (obs_used[c.obs_i] || tr_used[c.tr_i]) continue;
        obs_used[c.obs_i] = true;
        tr_used[c.tr_i] = true;
        auto& tr = pole_tracks_[c.tr_i];
        const XY& xy = raw_obs[c.obs_i].xy;
        tr.pts.emplace_back(stamp, xy);
        while (tr.pts.size() > 1 && stamp - tr.pts.front().first > 0.60) {
            tr.pts.pop_front();
        }
        tr.osc_pts.emplace_back(stamp, xy);
        while (tr.osc_pts.size() > 1 && stamp - tr.osc_pts.front().first > 1.05) {
            tr.osc_pts.pop_front();
        }
        tr.last_t = stamp;
        ++tr.hits;

        // Compute robust median center across recent window to suppress z^2 quantization jitter.
        {
            std::vector<double> xs, ys;
            xs.reserve(tr.pts.size());
            ys.reserve(tr.pts.size());
            for (const auto& pt : tr.pts) {
                xs.push_back(pt.second.x());
                ys.push_back(pt.second.y());
            }
            tr.robust_xy = XY(median_dbl(xs), median_dbl(ys));
        }

        // Decompose displacements into ray-radial (z^2 disparity uncertainty) and
        // ray-tangential (high angular accuracy) relative to the camera/observer at `at.xy`.
        const XY ray_vec = tr.robust_xy - at.xy;
        const double range_m = ray_vec.norm();
        const XY u_rad = (range_m > 1e-4) ? (ray_vec / range_m) : XY(1.0, 0.0);
        const XY u_tan(-u_rad.y(), u_rad.x());

        // D435i physical radial uncertainty scales as z^2/F; keep exact legacy 36/38/45 mm
        // thresholds for near range (<= 1.6 m) and adapt radial-only tolerance smoothly at 2-3.5 m.
        const double rad_excess = std::max(0.0, 0.0046 * range_m * range_m - 0.012);
        const double rad_static_tol = 0.036 + 2.4 * rad_excess;
        const double rad_dyn_disp   = 0.038 + 2.6 * rad_excess;
        const double rad_anchor_dyn = 0.045 + 2.6 * rad_excess;
        const double rad_dyn_spd    = std::max(0.18, rad_dyn_disp / 0.16);

        // Initialize anchor robustly over the first 3 stationary hits: guard tangential
        // displacement strictly against the immutable first point (tr.pts.front()) so a steady
        // walker can NEVER drag anchor_xy along with it!
        if (!tr.dynamic && tr.hits <= 3 && tr.anchor_n < 3) {
            const double dt_from_first = std::abs((xy - tr.pts.front().second).dot(u_tan));
            const double dr_from_first = std::abs((xy - tr.pts.front().second).dot(u_rad));
            if (dt_from_first <= 0.025 && dr_from_first <= rad_static_tol) {
                tr.sum_xy += xy;
                ++tr.anchor_n;
                tr.anchor_xy = tr.robust_xy;
            }
        }

        double max_disp_t = 0.0;
        double best_speed_t = 0.0;
        double max_disp_r = 0.0;
        double best_speed_r = 0.0;
        for (const auto& pt : tr.pts) {
            const XY dvec = xy - pt.second;
            const double d_t = std::abs(dvec.dot(u_tan));
            const double d_r = std::abs(dvec.dot(u_rad));
            if (d_t > max_disp_t) max_disp_t = d_t;
            if (d_r > max_disp_r) max_disp_r = d_r;
            const double dt_p = stamp - pt.first;
            if (dt_p >= 0.035) {
                if (d_t >= 0.038) {
                    const double spd_t = d_t / dt_p;
                    if (spd_t > best_speed_t) best_speed_t = spd_t;
                }
                if (d_r >= rad_dyn_disp) {
                    const double spd_r = d_r / dt_p;
                    if (spd_r > best_speed_r) best_speed_r = spd_r;
                }
            }
        }
        const XY a_vec = xy - tr.anchor_xy;
        const double anchor_disp_t = std::abs(a_vec.dot(u_tan));
        const double anchor_disp_r = std::abs(a_vec.dot(u_rad));
        const XY rob_a_vec = tr.robust_xy - tr.anchor_xy;
        const double rob_anchor_t = std::abs(rob_a_vec.dot(u_tan));
        const double rob_anchor_r = std::abs(rob_a_vec.dot(u_rad));

        // Sustained monotonic radial velocity & split-half median drift test:
        // prevents pure-radial movers (0.25-1.5 m/s along camera ray, steady OR delayed-start)
        // from hiding inside the distance-adaptive radial quantization envelope, while keeping
        // zero-mean / oscillatory D435i radial jitter on static 3 m posts cleanly confirmed.
        bool radial_sustained_mover = false;
        bool radial_drift_suspect = false;
        tr.radial_drift_suspect = false;
        tr.radial_ramp_suspect = false;
        const double span_t = stamp - tr.pts.front().first;
        if (tr.pts.size() >= 4 && span_t >= 0.115) {
            const std::size_t n_pts = tr.pts.size();
            const double t0 = tr.pts.front().first;
            std::vector<double> ts(n_pts), rs(n_pts);
            for (std::size_t k = 0; k < n_pts; ++k) {
                ts[k] = tr.pts[k].first - t0;
                rs[k] = (tr.pts[k].second - at.xy).dot(u_rad);
            }
            auto eval_radial_window = [&](std::size_t i0, std::size_t i1,
                                          double& out_span, double& out_vr,
                                          double& out_r2, double& out_rms,
                                          double& out_dr_end, double& out_dr_half) {
                const std::size_t m = i1 - i0;
                out_span = ts[i1 - 1] - ts[i0];
                out_dr_end = std::abs(rs[i1 - 1] - rs[i0]);
                double tm = 0.0, rm = 0.0;
                for (std::size_t k = i0; k < i1; ++k) {
                    tm += ts[k];
                    rm += rs[k];
                }
                tm /= static_cast<double>(m);
                rm /= static_cast<double>(m);
                double s_tt = 0.0, s_tr = 0.0, s_rr = 0.0;
                for (std::size_t k = i0; k < i1; ++k) {
                    const double dt_k = ts[k] - tm;
                    const double dr_k = rs[k] - rm;
                    s_tt += dt_k * dt_k;
                    s_tr += dt_k * dr_k;
                    s_rr += dr_k * dr_k;
                }
                out_vr = (s_tt > 1e-6) ? (s_tr / s_tt) : 0.0;
                out_r2 = (s_tt > 1e-6 && s_rr > 1e-9) ? std::clamp((s_tr * s_tr) / (s_tt * s_rr), 0.0, 1.0) : 0.0;
                double sse = 0.0;
                for (std::size_t k = i0; k < i1; ++k) {
                    const double pred = rm + out_vr * (ts[k] - tm);
                    const double err = rs[k] - pred;
                    sse += err * err;
                }
                out_rms = std::sqrt(sse / static_cast<double>(m));
                const std::size_t h_m = m / 2;
                std::vector<double> r_early(rs.begin() + static_cast<std::ptrdiff_t>(i0),
                                            rs.begin() + static_cast<std::ptrdiff_t>(i0 + h_m));
                std::vector<double> r_late(rs.begin() + static_cast<std::ptrdiff_t>(i0 + h_m),
                                           rs.begin() + static_cast<std::ptrdiff_t>(i1));
                out_dr_half = std::abs(median_dbl(r_late) - median_dbl(r_early));
            };

            // Freeze immutable initial static baseline (median, raw radial RMS, and 3-tap binomial
            // low-pass [0.25, 0.50, 0.25] RMS over first 7 frames). High-frequency +-12 mm jitter
            // (2.3 rad/fr) is attenuated 6x in amplitude (36x in power) by [0.25, 0.50, 0.25]
            // (12 mm -> 2.0 mm, RMS 1.4 mm), exposing genuine ramps & oscillations without ever
            // allowing initial motion to blow up the baseline threshold.
            if (!tr.base_frozen && tr.pts.size() >= 7) {
                std::vector<double> b_xs, b_ys;
                b_xs.reserve(7);
                b_ys.reserve(7);
                for (std::size_t k = 0; k < 7; ++k) {
                    b_xs.push_back(tr.pts[k].second.x());
                    b_ys.push_back(tr.pts[k].second.y());
                }
                tr.base_xy = XY(median_dbl(b_xs), median_dbl(b_ys));
                double b_r[7];
                double b_sq = 0.0;
                for (std::size_t k = 0; k < 7; ++k) {
                    b_r[k] = (tr.pts[k].second - tr.base_xy).dot(u_rad);
                    b_sq += b_r[k] * b_r[k];
                }
                tr.base_r_rms = std::sqrt(b_sq / 7.0);
                double lp_sq = 0.0;
                for (std::size_t k = 0; k < 5; ++k) {
                    const double lp_k = 0.25 * b_r[k] + 0.50 * b_r[k + 1] + 0.25 * b_r[k + 2];
                    lp_sq += lp_k * lp_k;
                }
                tr.base_lp_rms = std::sqrt(lp_sq / 5.0);
                tr.base_frozen = true;
            }

            // Layer 1 (non-poisoning pre-commit deferral via immutable initial baseline):
            // 1) Raw quiet-baseline 1-step change-point catches 0.54-0.55 s late onset (2.5-5 mm);
            // 2) Zero-phase 3-tap binomial low-pass [0.25, 0.50, 0.25] baseline departure catches
            //    0.48 s +-0.25 m/s late ramps AND 0.405/0.435 s T=160 ms oscillations even under
            //    6-12 mm high-frequency jitter (which attenuates to 1-2 mm in low-pass), while
            //    staying completely silent on +-12 mm static jitter, f1 rigid jitter, and D435i noise.
            if (n_pts >= 4) {
                double sp_4 = 0.0, vr_4 = 0.0, r2_4 = 0.0, rms_4 = 0.0, dr_end_4 = 0.0, dr_half_4 = 0.0;
                eval_radial_window(n_pts - 4, n_pts, sp_4, vr_4, r2_4, rms_4, dr_end_4, dr_half_4);
                const double r0 = rs[n_pts - 4];
                const double r1 = rs[n_pts - 3];
                const double r2v = rs[n_pts - 2];
                const double r3 = rs[n_pts - 1];
                const double sgn = (r3 >= r0) ? 1.0 : -1.0;
                const bool mono_3 = (sgn * (r1 - r0) > 0.002) &&
                                    (sgn * (r2v - r1) > 0.002) &&
                                    (sgn * (r3 - r2v) > 0.002);
                if (mono_3 && sp_4 >= 0.115 && std::abs(vr_4) >= 0.16 && dr_end_4 >= 0.016 &&
                    r2_4 >= 0.86 && rms_4 <= 0.008) {
                    tr.radial_ramp_suspect = true;
                }
            }
            if (n_pts >= 6) {
                double r_base = 0.0;
                double base_rms = 0.0;
                double base_lp_rms = 0.0;
                if (tr.base_frozen) {
                    r_base = (tr.base_xy - at.xy).dot(u_rad);
                    base_rms = tr.base_r_rms;
                    base_lp_rms = tr.base_lp_rms;
                } else {
                    const std::size_t base_n = std::min(n_pts - 2, std::size_t{7});
                    std::vector<double> r_base_v(rs.begin(), rs.begin() + static_cast<std::ptrdiff_t>(base_n));
                    r_base = median_dbl(r_base_v);
                    double b_sq = 0.0;
                    for (std::size_t k = 0; k < base_n; ++k) {
                        const double dv = rs[k] - r_base;
                        b_sq += dv * dv;
                    }
                    base_rms = std::sqrt(b_sq / static_cast<double>(base_n));
                    double lp_sq = 0.0;
                    const std::size_t lp_n = (base_n >= 3) ? (base_n - 2) : 0;
                    for (std::size_t k = 0; k < lp_n; ++k) {
                        const double lp_k = 0.25 * (rs[k] - r_base) + 0.50 * (rs[k + 1] - r_base) + 0.25 * (rs[k + 2] - r_base);
                        lp_sq += lp_k * lp_k;
                    }
                    base_lp_rms = (lp_n > 0) ? std::sqrt(lp_sq / static_cast<double>(lp_n)) : base_rms;
                }

                // Cap effective baseline noise so initial ongoing motion (e.g. d=45 ms) can NEVER
                // inflate thresholds unboundedly, while preserving true static +-12 mm jitter
                // (base_lp_rms ~ 1.4 mm) and D435i static poles (base_lp_rms ~ 8-10 mm).
                const double eff_base_rms = std::min(base_rms, 0.012);
                const double eff_base_lp_rms = std::min(base_lp_rms, 0.010);

                const double rm2 = rs[n_pts - 3];
                const double rm1 = rs[n_pts - 2];
                const double r0  = rs[n_pts - 1];
                const double dr1 = rm1 - rm2;
                const double dr2 = r0 - rm1;
                const double dep_base = std::abs(r0 - r_base);
                const double sgn2 = (r0 >= r_base) ? 1.0 : -1.0;

                // 1a) Adaptive low-noise 1-step raw change-point deferral (catches 0.54-0.55 s 2.5-5 mm onset)
                if (dep_base > std::max(0.0020, 3.0 * eff_base_rms + 0.0015) &&
                    std::abs(dr2) > std::max(0.0020, 2.5 * eff_base_rms)) {
                    tr.radial_ramp_suspect = true;
                }
                // 1b) 2-step same-sign raw departure from initial baseline
                if (sgn2 * dr1 >= 0.002 && sgn2 * dr2 >= 0.0045 &&
                    dep_base >= std::max(0.0080, 2.2 * eff_base_rms + 0.002)) {
                    tr.radial_ramp_suspect = true;
                }
                // 1c) Zero-phase [0.25, 0.50, 0.25] low-pass baseline departure & 6-frame tail surge
                //     (catches d=0.48 s +-0.25 m/s under 12 mm jitter AND d=0.405/0.435 s T=160 ms
                //      under 6-12 mm jitter, while silent on static +-12 mm jitter where |lp| <= 2.0 mm)
                const std::size_t n_lp = n_pts - 2;
                std::vector<double> lp_dep(n_lp);
                for (std::size_t k = 0; k < n_lp; ++k) {
                    lp_dep[k] = 0.25 * (rs[k] - r_base) + 0.50 * (rs[k + 1] - r_base) + 0.25 * (rs[k + 2] - r_base);
                }
                const double lp_last = std::abs(lp_dep[n_lp - 1]);
                if (lp_last >= std::max(0.0045, 3.0 * eff_base_lp_rms + 0.0015)) {
                    tr.radial_ramp_suspect = true;
                }
                const std::size_t t_len = std::min(n_lp, std::size_t{6});
                double tail_lp_max = 0.0;
                double tail_lp_sq = 0.0;
                for (std::size_t k = n_lp - t_len; k < n_lp; ++k) {
                    const double dk = std::abs(lp_dep[k]);
                    if (dk > tail_lp_max) tail_lp_max = dk;
                    tail_lp_sq += dk * dk;
                }
                const double tail_lp_rms = std::sqrt(tail_lp_sq / static_cast<double>(t_len));
                if (tail_lp_max >= std::max(0.0050, 3.0 * eff_base_lp_rms + 0.0020) &&
                    tail_lp_rms >= std::max(0.0030, 1.85 * eff_base_lp_rms)) {
                    tr.radial_ramp_suspect = true;
                }
            }

            // Layer 2 (exposure-phase-invariant, jitter-resistant multi-cycle low-pass harmonic OLS):
            // Applies zero-phase [0.25, 0.50, 0.25] binomial low-pass (H(f) = cos^2(pi*f*dt)), which
            // attenuates high-frequency 6-12 mm jitter by 36x in power while preserving 1.75-6.45 Hz
            // reciprocating motion. Compensates amplitude by 1/H(f) and evaluates scale-free R^2
            // (with NO small raw residual cap that would blind detection under 9-12 mm jitter):
            // requires >= 1.55 cycles, pp >= 15.5 mm, v_peak >= 225 mm/s, lp_r2 >= 0.80 with either
            // low-pass residual <= 3.8 mm (high-freq jitter) OR raw_r2 >= 0.72 (broadband/Gaussian
            // jitter), dominance over [6.85, 12.15] Hz by +0.15, and 3-frame persistence.
            // Active during stationary Observe and pre-translation Approach turns.
            if (phase_ != Phase::Weave && speed_ <= 0.12 && tr.osc_pts.size() >= 15) {
                const std::size_t n_osc = tr.osc_pts.size();
                std::vector<double> o_ts(n_osc), o_rs(n_osc);
                const double o_t0 = tr.osc_pts.front().first;
                for (std::size_t k = 0; k < n_osc; ++k) {
                    o_ts[k] = tr.osc_pts[k].first - o_t0;
                    o_rs[k] = (tr.osc_pts[k].second - at.xy).dot(u_rad);
                }

                auto fit_sin_vec = [&](const std::vector<double>& vt, const std::vector<double>& vr,
                                       std::size_t i0, std::size_t i1, double f_hz,
                                       double& out_r2, double& out_amp, double& out_rms) {
                    out_r2 = 0.0;
                    out_amp = 0.0;
                    out_rms = 1.0;
                    const std::size_t m = i1 - i0;
                    if (m < 8) return;
                    const double t_ref = vt[i0];
                    double r_mean = 0.0;
                    for (std::size_t k = i0; k < i1; ++k) r_mean += vr[k];
                    r_mean /= static_cast<double>(m);
                    double sst = 0.0;
                    for (std::size_t k = i0; k < i1; ++k) {
                        const double d = vr[k] - r_mean;
                        sst += d * d;
                    }
                    if (sst < 1e-10) return;

                    const double w = 2.0 * 3.14159265358979323846 * f_hz;
                    double sc = 0.0, ss = 0.0, scc = 0.0, sss = 0.0, scs = 0.0;
                    double sr = 0.0, src = 0.0, srs = 0.0;
                    for (std::size_t k = i0; k < i1; ++k) {
                        const double ang = w * (vt[k] - t_ref);
                        const double cv = std::cos(ang);
                        const double sv = std::sin(ang);
                        const double rv = vr[k] - r_mean;
                        sc += cv; ss += sv;
                        scc += cv * cv; sss += sv * sv; scs += cv * sv;
                        sr += rv; src += rv * cv; srs += rv * sv;
                    }
                    Eigen::Matrix3d A;
                    A << scc, scs, sc,
                         scs, sss, ss,
                         sc,  ss,  static_cast<double>(m);
                    Eigen::Vector3d b(src, srs, sr);
                    const double det = A.determinant();
                    if (std::abs(det) < 1e-12) return;
                    const Eigen::Vector3d coef = A.ldlt().solve(b);
                    double sse = 0.0;
                    for (std::size_t k = i0; k < i1; ++k) {
                        const double ang = w * (vt[k] - t_ref);
                        const double pred = coef(0) * std::cos(ang) + coef(1) * std::sin(ang) + coef(2);
                        const double err = (vr[k] - r_mean) - pred;
                        sse += err * err;
                    }
                    out_r2 = std::max(0.0, 1.0 - sse / sst);
                    out_amp = std::hypot(coef(0), coef(1));
                    out_rms = std::sqrt(sse / static_cast<double>(m));
                };

                const std::size_t n_lp = n_osc - 2;
                std::vector<double> lp_ts(n_lp), lp_rs(n_lp);
                for (std::size_t k = 0; k < n_lp; ++k) {
                    lp_ts[k] = o_ts[k + 1];
                    lp_rs[k] = 0.25 * o_rs[k] + 0.50 * o_rs[k + 1] + 0.25 * o_rs[k + 2];
                }

                bool harm_hit = false;
                constexpr double kWinLens[3] = {0.60, 0.76, 0.96};
                for (double win_s : kWinLens) {
                    std::size_t r0 = n_osc - 1;
                    while (r0 > 0 && (o_ts[n_osc - 1] - o_ts[r0 - 1]) <= win_s + 0.005) {
                        --r0;
                    }
                    if (n_osc - r0 < 15) continue;
                    const std::size_t l0 = r0;
                    const std::size_t l1 = n_osc - 2;
                    if (l1 <= l0 + 12) continue;
                    const double w_span = lp_ts[l1 - 1] - lp_ts[l0];
                    if (w_span < 0.475) continue;
                    const double dt_avg = w_span / static_cast<double>(l1 - l0 - 1);

                    double best_r2 = 0.0;
                    double best_rms = 1.0;
                    double best_f = 0.0;
                    double best_1c_r2 = 0.0;
                    double best_1c_rms = 1.0;
                    constexpr int kInSteps = 38;
                    for (int fi = 0; fi < kInSteps; ++fi) {
                        const double f_hz = 1.75 + (6.45 - 1.75) * (static_cast<double>(fi) / static_cast<double>(kInSteps - 1));
                        const double T_s = 1.0 / f_hz;
                        if (w_span < 1.00 * T_s) continue;
                        const double c_half = std::cos(3.14159265358979323846 * f_hz * dt_avg);
                        const double H_lp = std::max(0.35, c_half * c_half);
                        double r2 = 0.0, amp_lp = 0.0, frms = 1.0;
                        fit_sin_vec(lp_ts, lp_rs, l0, l1, f_hz, r2, amp_lp, frms);
                        const double amp_true = amp_lp / H_lp;
                        const double pp = 2.0 * amp_true;
                        const double vp = amp_true * 2.0 * 3.14159265358979323846 * f_hz;
                        if (w_span >= 1.55 * T_s && pp >= 0.0155 && vp >= 0.225 && r2 > best_r2) {
                            best_r2 = r2;
                            best_rms = frms;
                            best_f = f_hz;
                        }
                        if (pp >= 0.0165 && vp >= 0.225 && r2 > best_1c_r2) {
                            best_1c_r2 = r2;
                            best_1c_rms = frms;
                        }
                    }
                    double raw_r2 = 0.0;
                    if (best_r2 >= 0.80 && best_f > 0.0) {
                        double ramp = 0.0, rrms = 1.0;
                        fit_sin_vec(o_ts, o_rs, r0, n_osc, best_f, raw_r2, ramp, rrms);
                    }
                    const bool cand_15c = (best_r2 >= 0.80) && (best_rms <= 0.0038 || raw_r2 >= 0.72);
                    const bool cand_1c_defer = (best_1c_r2 >= 0.85 && best_1c_rms <= 0.0035);
                    if (cand_15c || cand_1c_defer) {
                        double hi_r2 = 0.0;
                        constexpr int kHiSteps = 18;
                        for (int hi = 0; hi < kHiSteps; ++hi) {
                            const double fh = 6.85 + (12.15 - 6.85) * (static_cast<double>(hi) / static_cast<double>(kHiSteps - 1));
                            double r2h = 0.0, amph = 0.0, frmsh = 1.0;
                            fit_sin_vec(lp_ts, lp_rs, l0, l1, fh, r2h, amph, frmsh);
                            if (r2h > hi_r2) hi_r2 = r2h;
                        }
                        if (cand_15c && best_r2 > hi_r2 + 0.15) {
                            harm_hit = true;
                            break;
                        }
                        if (cand_1c_defer && best_1c_r2 > hi_r2 + 0.15) {
                            tr.radial_ramp_suspect = true;
                        }
                    }
                }
                if (harm_hit) {
                    ++tr.osc_streak;
                    tr.radial_ramp_suspect = true;
                } else {
                    tr.osc_streak = 0;
                }
                if (tr.osc_streak >= 3) {
                    radial_sustained_mover = true;
                    radial_drift_suspect = true;
                }
            } else {
                tr.osc_streak = 0;
            }

            if (n_pts >= 6 && span_t >= 0.195) {
                double sp_f = 0.0, vr_f = 0.0, r2_f = 0.0, rms_f = 0.0, dr_end_f = 0.0, dr_half_f = 0.0;
                eval_radial_window(0, n_pts, sp_f, vr_f, r2_f, rms_f, dr_end_f, dr_half_f);
                const double dr_fit_f = std::abs(vr_f) * sp_f;
                if ((sp_f >= 0.35 && std::abs(vr_f) >= 0.20 && dr_half_f >= 0.042 &&
                     (r2_f >= 0.65 || dr_half_f >= (0.048 + 1.45 * rad_excess))) ||
                    (sp_f >= 0.275 && std::abs(vr_f) >= 0.22 && dr_fit_f >= 0.062 && r2_f >= 0.80)) {
                    radial_sustained_mover = true;
                }
                if (dr_half_f > (0.045 + 1.80 * rad_excess) ||
                    (sp_f >= 0.35 && std::abs(vr_f) >= 0.20 && dr_half_f >= 0.040 && r2_f >= 0.55) ||
                    (sp_f >= 0.235 && std::abs(vr_f) >= 0.20 && dr_fit_f >= 0.048 && r2_f >= 0.82 && rms_f <= 0.010)) {
                    radial_drift_suspect = true;
                }
            }

            // Recent-tail monotonic startup check (catches delayed radial takeoff after static dwell
            // before a candidate lock can ever commit map->odom or enter APPROACH).
            if (n_pts >= 5) {
                double sp_t = 0.0, vr_t = 0.0, r2_t = 0.0, rms_t = 0.0, dr_end_t = 0.0, dr_half_t = 0.0;
                eval_radial_window(n_pts - 5, n_pts, sp_t, vr_t, r2_t, rms_t, dr_end_t, dr_half_t);
                if (sp_t >= 0.155 && std::abs(vr_t) >= 0.19 && dr_end_t >= 0.035 &&
                    r2_t >= 0.85 && rms_t <= 0.009) {
                    radial_drift_suspect = true;
                }
            }
            if (n_pts >= 6) {
                double sp_t = 0.0, vr_t = 0.0, r2_t = 0.0, rms_t = 0.0, dr_end_t = 0.0, dr_half_t = 0.0;
                eval_radial_window(n_pts - 6, n_pts, sp_t, vr_t, r2_t, rms_t, dr_end_t, dr_half_t);
                if (sp_t >= 0.195 && std::abs(vr_t) >= 0.19 && dr_end_t >= 0.045 &&
                    r2_t >= 0.85 && rms_t <= 0.011) {
                    radial_sustained_mover = true;
                }
            }
        }
        tr.radial_drift_suspect = radial_drift_suspect;

        const bool was_dynamic = tr.dynamic;
        // Aligned static-confirmation and dynamic-revocation thresholds:
        // At <= 1.8 m, keep exact single-frame strictness.
        // At > 1.8 m (thin 7 px poles under D435i noise + gait sway), keep tight tangential
        // bounds (tiny +5 mm slack only at > 2.2 m) and require 2 consecutive departing frames
        // or a large jump (>= 62 mm at >= 0.35 m/s) before permanently latching tr.dynamic.
        const double far_tan_slack = std::clamp(0.008 * std::max(0.0, range_m - 2.2), 0.0, 0.008);
        const double tan_static_tol = 0.036 + far_tan_slack;
        const double tan_anchor_dyn = 0.045 + far_tan_slack;
        const bool dyn_tan =
            (tr.hits >= 2 && max_disp_t >= (0.038 + far_tan_slack) && best_speed_t >= 0.18) ||
            (tr.hits >= 3 && anchor_disp_t >= tan_anchor_dyn);
        const bool dyn_rad =
            (tr.hits >= 2 && max_disp_r >= rad_dyn_disp && best_speed_r >= rad_dyn_spd) ||
            (tr.hits >= 3 && anchor_disp_r >= rad_anchor_dyn) ||
            radial_sustained_mover;

        if (range_m <= 1.8) {
            if (dyn_tan || dyn_rad) {
                tr.dynamic = true;
                tr.confirmed_static = false;
            }
        } else {
            const bool cur_departing =
                (anchor_disp_t >= tan_static_tol) || (anchor_disp_r >= rad_anchor_dyn) ||
                dyn_tan || dyn_rad;
            if (cur_departing) {
                ++tr.dyn_streak;
            } else {
                tr.dyn_streak = 0;
            }
            const bool huge_jump =
                (tr.hits >= 2 && ((max_disp_t >= 0.062 && best_speed_t >= 0.35) ||
                                  anchor_disp_t >= 0.072 ||
                                  max_disp_r >= rad_dyn_disp * 1.8));
            if (radial_sustained_mover || huge_jump || tr.dyn_streak >= 2 ||
                (tr.hits >= 4 && rob_anchor_t >= tan_anchor_dyn)) {
                tr.dynamic = true;
                tr.confirmed_static = false;
            }
        }

        // Trimmed spread check for far static confirmation (tolerates 1 isolated glitch frame
        // inside a >= 7-frame window while keeping tight tangential consistency).
        double eff_spread_t = max_disp_t;
        double eff_spread_r = max_disp_r;
        if (range_m > 1.8 && tr.pts.size() >= 7) {
            std::vector<double> dev_t, dev_r;
            dev_t.reserve(tr.pts.size());
            dev_r.reserve(tr.pts.size());
            for (const auto& pt : tr.pts) {
                const XY dv = pt.second - tr.robust_xy;
                dev_t.push_back(std::abs(dv.dot(u_tan)));
                dev_r.push_back(std::abs(dv.dot(u_rad)));
            }
            std::sort(dev_t.begin(), dev_t.end());
            std::sort(dev_r.begin(), dev_r.end());
            const std::size_t q_idx = tr.pts.size() - 2;  // drop single worst outlier frame
            eff_spread_t = dev_t[q_idx];
            eff_spread_r = dev_r[q_idx];
        }

        const int req_static_hits = 7;
        const double req_static_span = 0.235;
        if (tr.dynamic) {
            if (!was_dynamic) {
                matches_ = 0;
                stable_lock_ = false;
            }
            retract_track(tr);
        } else if (tr.hits >= req_static_hits && (stamp - tr.first_t) >= req_static_span &&
                   tr.dyn_streak == 0 &&
                   eff_spread_t <= tan_static_tol && rob_anchor_t <= tan_static_tol &&
                   eff_spread_r <= rad_static_tol && rob_anchor_r <= rad_static_tol &&
                   !radial_drift_suspect) {
            tr.confirmed_static = true;
        } else {
            // Never coast on a stale confirmed_static flag once spread exceeds tolerance.
            tr.confirmed_static = false;
        }
        raw_obs[c.obs_i].track_idx = static_cast<int>(c.tr_i);
    }
    for (std::size_t oi = 0; oi < raw_obs.size(); ++oi) {
        if (obs_used[oi]) continue;
        PoleTrack tr{};
        tr.first_t = stamp;
        tr.last_t = stamp;
        tr.hits = 1;
        tr.anchor_n = 1;
        tr.sum_xy = raw_obs[oi].xy;
        tr.anchor_xy = raw_obs[oi].xy;
        tr.robust_xy = raw_obs[oi].xy;
        tr.pts.emplace_back(stamp, raw_obs[oi].xy);
        tr.osc_pts.emplace_back(stamp, raw_obs[oi].xy);
        raw_obs[oi].track_idx = static_cast<int>(pole_tracks_.size());
        pole_tracks_.push_back(std::move(tr));
    }

    // Evict historical points from views_ that fall inside the current reliable D435i FOV and
    // range yet have been absent for >= 2 consecutive depth frames (>= 0.06 s), preventing
    // vanished short-arm decoys from lingering in views_ and completing a stale corner lock.
    {
        bool evicted_missing = false;
        const double fov_margin = std::max(0.10, half_fov_ - 0.08);
        for (auto& view : views_) {
            auto& vec = view.second;
            const auto old_sz = vec.size();
            vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const XY& vp) {
                const XY loc = at.to_local(vp);
                if (loc.x() < 0.70 || loc.x() > 3.10) return false;
                if (std::abs(std::atan2(loc.y(), loc.x())) > fov_margin) return false;
                for (const auto& tr : pole_tracks_) {
                    if (tr.dynamic || tr.pts.empty()) continue;
                    if (stamp - tr.last_t <= 0.06 && (tr.pts.back().second - vp).norm() <= 0.20) {
                        return false;
                    }
                }
                return true;
            }), vec.end());
            if (vec.size() != old_sz) evicted_missing = true;
        }
        views_.erase(std::remove_if(views_.begin(), views_.end(),
            [](const auto& view) { return view.second.empty(); }), views_.end());
        if (evicted_missing) {
            matches_ = 0;
            stable_lock_ = false;
        }
    }

    std::vector<XY> measurements;
    bool first=false, second=false;
    XY a=XY::Zero(), b=XY::Zero();
    current_posts_=d;
    current_posts_.num_poles=0;
    if (d.verdict==EvidenceStatus::kPass) {
        for (const auto& ro : raw_obs) {
            const auto& p=d.poles[ro.pole_idx];
            const XY& obs=ro.xy;
            const auto& tr=pole_tracks_[static_cast<std::size_t>(ro.track_idx)];

            // Anti-crowd Gate 4 (prior spatial layout gating): an unexpected object in open
            // space far from all nominal route posts is NEVER used for map->odom localization.
            XY m=map_.to_parent(obs);
            const bool near_prior_post = std::any_of(route_.poles.begin(), route_.poles.end(),
                [&](const XY& ref){ return (ref - m).norm() <= 0.42; });
            if (!near_prior_post) {
                ++prior_rejected_;
                continue;
            }

            // Anti-crowd Gate 3 (odom-frame dynamic stripping + Static-before-Vote):
            // 1) Dynamic tracks are immediately stripped and retracted from views_.
            // 2) Before Phase::Weave, a pole candidate MUST pass multi-frame stationary dwell
            //    (>= 7 hits, >= 0.235 s span, <= 0.036 m max spread and <= 0.036 m anchor drift)
            //    before entering views_, match_corner(), or front_votes_, blocking single-frame
            //    flashes and movers (0.25-1.5 m/s) from ever locking a fake corner.
            if (tr.dynamic) {
                ++dynamic_rejected_;
                continue;
            }
            const bool allow_slalom_post = (phase_==Phase::Weave) || tr.confirmed_static;
            if (!allow_slalom_post) {
                continue;
            }

            if (tr.confirmed_static) {
                measurements.push_back(tr.robust_xy);
            }
            // At handoff the other posts in this same L are landmarks.
            // Admit only observed, associated posts, never predicted map points.
            const double assoc_r = (phase_==Phase::Weave) ? 0.28 : 0.14;
            if (applied_ && std::any_of(route_.poles.begin(),route_.poles.end(),
                    [&](const XY& ref){ return (ref-m).norm()<assoc_r; })) {
                auto& adjusted=current_posts_.poles[current_posts_.num_poles++];
                adjusted=p;
                const auto body_now=pose_.to_local(tr.confirmed_static ? tr.robust_xy : obs);
                adjusted.center_bg={body_now.x(),body_now.y()};
            }
            if (tr.confirmed_static) {
                const XY m_rob = map_.to_parent(tr.robust_xy);
                if ((m_rob-route_.poles[0]).norm()<.12) { first=true; a=tr.robust_xy; }
                if ((m_rob-route_.poles[1]).norm()<.12) { second=true; b=tr.robust_xy; }
            }
        }
    } else {
        // Even when the single-frame pitch graph rejects (e.g. a walking distractor momentarily
        // steps outside [0.78, 1.02] m from the nearest static pole), still record Gate 3 dynamic
        // rejections for active dynamic tracks inside a nominal route post's prior zone.
        for (const auto& ro : raw_obs) {
            const auto& tr = pole_tracks_[static_cast<std::size_t>(ro.track_idx)];
            if (!tr.dynamic) continue;
            const XY m = map_.to_parent(ro.xy);
            const bool near_prior_post = std::any_of(route_.poles.begin(), route_.poles.end(),
                [&](const XY& ref){ return (ref - m).norm() <= 0.42; });
            if (near_prior_post) {
                ++dynamic_rejected_;
            }
        }
    }
    // F1v-A: Synchronize clear-FOV absence eviction onto pole_tracks_ (after raw_obs indexing is
    // finished). Any non-dynamic track whose last observed point lies inside reliable D435i FOV
    // and range yet is absent for > 0.09 s (3 consecutive depth frames) is erased immediately
    // and its residual views_ points retracted, preventing zombie-track stitching across blinks
    // while still tolerating occasional 1-2 frame dropouts on thin 10 cm cylinders at 2.7-3.0 m.
    {
        const double fov_margin = std::max(0.10, half_fov_ - 0.08);
        bool evicted_track = false;
        pole_tracks_.erase(
            std::remove_if(pole_tracks_.begin(), pole_tracks_.end(),
                [&](const PoleTrack& tr) {
                    if (tr.dynamic || tr.pts.empty()) return false;
                    if (stamp - tr.last_t <= 0.09) return false;
                    const XY loc = at.to_local(tr.pts.back().second);
                    if (loc.x() < 0.70 || loc.x() > 3.10) return false;
                    if (std::abs(std::atan2(loc.y(), loc.x())) > fov_margin) return false;
                    retract_track(tr);
                    evicted_track = true;
                    return true;
                }),
            pole_tracks_.end());
        if (evicted_track) {
            matches_ = 0;
            stable_lock_ = false;
        }
    }
    // F1v-B: Before Phase::Approach begins any planar translation, continuously verify the locked
    // short-arm pole(s) while they remain inside the interior reliable FOV. If a locked short-arm
    // post starts moving (latches dynamic) or disappears inside interior FOV for >= 2 consecutive
    // frames (> 0.06 s), abort Approach before commanding any translation. Posts that legitimately
    // rotate outside the interior FOV during the in-place turn toward staging are NOT penalized.
    if (phase_ == Phase::Approach && !approach_moved_ && !approach_short_odom_.empty()) {
        const double interior_fov = std::max(0.10, half_fov_ - 0.14);
        for (const auto& sp : approach_short_odom_) {
            bool anchored_dynamic = false;
            for (const auto& tr : pole_tracks_) {
                if (tr.dynamic &&
                    ((tr.anchor_xy - sp).norm() <= 0.20 ||
                     (!tr.pts.empty() && (tr.pts.back().second - sp).norm() <= 0.20))) {
                    anchored_dynamic = true;
                    break;
                }
            }
            if (anchored_dynamic) {
                approach_abort_ = true;
                break;
            }
            const XY loc = at.to_local(sp);
            if (loc.x() < 0.70 || loc.x() > 3.10 ||
                std::abs(std::atan2(loc.y(), loc.x())) > interior_fov) {
                continue;
            }
            bool live_static = false;
            for (const auto& tr : pole_tracks_) {
                if (tr.dynamic || tr.pts.empty()) continue;
                if (stamp - tr.last_t <= 0.06 && (tr.pts.back().second - sp).norm() <= 0.22) {
                    live_static = true;
                    break;
                }
            }
            if (!live_static) {
                approach_abort_ = true;
                break;
            }
        }
    }
    if (phase_==Phase::Align || phase_==Phase::Accept) {
        if (first && second && applied_ && std::abs((b-a).norm()-route_.pitch)<.065) {
            const double yaw=wrap(route_.entry.yaw-std::atan2(b.y()-a.y(),b.x()-a.x()));
            const Pose proposal{route_.poles[0]-Eigen::Rotation2Dd(yaw)*a,yaw};
            if (std::abs(wrap(proposal.yaw-map_.yaw))>.08 ||
                (proposal.to_parent(pose_.xy)-body_.xy).norm()>.15) {
                front_votes_=0;
                rejected_="entry_conflict";
                return;
            }
            const auto discrepancy=(proposal.to_parent(pose_.xy)-entry_fit_.to_parent(pose_.xy)).norm();
            front_votes_=stamp-last_front_>.10 || discrepancy>.045 ? 1 : front_votes_+1;
            entry_fit_=proposal;
            last_front_=stamp;
        } else front_votes_=0;
    }
    if (phase_!=Phase::Observe && phase_!=Phase::Transit) return;
    if (measurements.empty()) { stable_lock_=false; matches_=0; return; }
    views_.emplace_back(stamp,measurements);
    std::vector<XY> all;
    for (const auto& v:views_) all.insert(all.end(),v.second.begin(),v.second.end());
    const auto match=match_corner(route_,map_,all,at.xy);
    if (!match) { stable_lock_=false; matches_=0; rejected_="ambiguous_or_conflicting_landmark"; return; }
    // Require live current-frame confirmed-static support on BOTH arms (at least one long-arm/
    // corner post P0..P3 AND at least one short-arm post P4..P5) so two collinear long-arm posts
    // can NEVER complete a corner lock using a vanished or departed short-arm history point.
    int agree=0, agree_long=0, agree_short=0;
    for (const auto& pt:measurements) {
        const XY ray = pt - at.xy;
        const double dist = ray.norm();
        const XY ur = (dist > 1e-4) ? (ray / dist) : XY(1.0, 0.0);
        const XY ut(-ur.y(), ur.x());
        const double rad_agree_tol = std::min(0.095, 0.055 + 0.025 * std::max(0.0, dist - 1.8));
        for (int idx=0; idx<6; ++idx) {
            const XY e_odom = pt - match->map_odom.to_local(route_.poles[static_cast<std::size_t>(idx)]);
            if (std::abs(e_odom.dot(ut)) < 0.055 && std::abs(e_odom.dot(ur)) < rad_agree_tol) {
                ++agree;
                if (idx < 4) ++agree_long;
                else ++agree_short;
                break;
            }
        }
    }
    if (agree<2 || agree_long<1 || agree_short<1) { stable_lock_=false; matches_=0; return; }
    const auto& tr=match->map_odom;
    const double delta=(tr.to_parent(pose_.xy)-body_.xy).norm();
    if (delta>.24 || std::abs(wrap(tr.yaw-map_.yaw))>.10) {
        stable_lock_=false; matches_=0; rejected_="layout_conflict"; return;
    }
    if (stamp-last_match_>.12 || (tr.to_parent(pose_.xy)-candidate_.to_parent(pose_.xy)).norm()>.06 ||
        std::abs(wrap(tr.yaw-candidate_.yaw))>.03) matches_=0;
    candidate_=tr;
    rms_=match->rms;
    last_match_=stamp;
    stable_lock_=++matches_>=3;
}
void Manager::process_depth(const DepthFrameView& f,const std::array<double,4>& tilt) {
    const double stamp=f.sim_time_s;
    if (!std::isfinite(stamp) || stamp<=last_depth_ || stamp<=barrier_ ||
        stamp<first_good_-1e-8 || stamp>now_+1e-8 || now_-stamp>.10 || !finite(tilt)) return;
    LegOdomState cap{};
    if (history_.interpolate_odom(stamp,cap)!=Status::kOk) return;
    const bool in_active_skill = (phase_==Phase::Bridge || phase_==Phase::Weave);
    const bool cap_healthy = (cap.health==LegOdomHealth::kHealthy);
    const bool cap_skill_ok = in_active_skill &&
        cap.health==LegOdomHealth::kDegraded && cap.active_stance_legs>=1;
    if (!cap_healthy && !cap_skill_ok) return;
    last_depth_=stamp;
    last_depth_healthy_=false;
    if (build_projected_ray_grid(f,tilt,poles_.config().support,grid_)!=Status::kOk ||
        grid_.valid_pixel_count < f.intrinsics.width*f.intrinsics.height/12) {
        fresh_=-1.; rejected_="depth_invalid"; return;
    }
    fresh_=stamp;
    // Strictly decouple camera liveness (fresh_) from map->odom evidence: during active skills,
    // kDegraded (>=1 stance leg) refreshes camera liveness only (preventing false camera_stale)
    // and NEVER updates Floor, Coverage, observe_poles, bridge_proposal, or exit_votes_.
    if (!cap_healthy) return;
    last_depth_healthy_=true;
    const Pose at=odom_pose(cap);
    half_fov_=std::atan(.5*f.intrinsics.width/f.intrinsics.fx);
    if (phase_==Phase::Observe || (phase_==Phase::Transit && station_==1)) coverage_.record(wrap(at.yaw+map_.yaw),half_fov_);
    floor_.observe(stamp,at,cap.pos_odom[2],grid_);
    if (phase_==Phase::Observe || (phase_==Phase::Approach && !approach_moved_) ||
        phase_==Phase::Accept || phase_==Phase::Align || phase_==Phase::Weave ||
        (phase_==Phase::Transit && (body_.xy-route_.entry.xy).norm()<3.6)) observe_poles(stamp,at);
}

bool Manager::safe(const XY& centre, bool turning, double radius) {
    if (!route_.open(centre,radius,turning)) {
        rejected_="map_exclusion"; return false;
    }
    if (!floor_.supports(now_,map_.to_local(centre),radius,ground_z_)) {
        rejected_="unseen_or_unsafe_floor"; return false;
    }
    return true;
}
bool Manager::turn(double error,MissionOutput& o) {
    if (std::abs(error)<.04) return std::abs(rate_)<.14;
    if (!safe(body_.xy,true,.43)) { blocked_=true; return false; }
    o.wz_cmd=std::clamp(1.75*error,-.65,.65);
    return false;
}

bool Manager::move(const XY& dst,MissionOutput& o,bool straight) {
    waypoint_=dst;
    XY delta=dst-body_.xy;
    const double dist=delta.norm();
    if (dist<.055) return speed_<.10;
    double err=bearing(body_,dst);
    if (!straight && std::abs(err)>.30 && dist>.12) {
        turn(err,o);
        return false;
    }
    XY advance=delta.normalized();
    if (straight) advance=XY(1.,0.);
    if (std::abs(err)>1.7 && straight) { stop("overshot_landing"); return false; }
    const XY aim=body_.xy+advance*std::min(.24,dist);
    // The short straight run-out is already supported at the rear by bridge FK.
    // Check both swept front corners in addition to the observed centreline, AND check a
    // longer unexpected-obstacle lookahead (0.58..0.74 m + 0.11 m radius = up to 0.85 m,
    // strictly inside open flat ground) so unexpected flat-ground blockages stop the robot
    // well outside D435i's ~0.60 m near ground blind zone and allow in-place auto-resume!
    XY sideways(-advance.y(),advance.x());
    bool path_blocked = false;
    for (double side:{-.18,0.,.18}) {
        if (!safe(aim+.13*advance+side*sideways,false,.13)) {
            path_blocked = true;
            break;
        }
    }
    if (!path_blocked && dist > 0.12) {
        for (double look : {0.58, 0.74}) {
            if (look > dist + 0.50) continue;
            for (double side : {-0.18, 0.0, 0.18}) {
                const XY probe = body_.xy + advance * look + side * sideways;
                if (route_.open(probe, 0.18, false) &&
                    floor_.has_hazard(now_, map_.to_local(probe), 0.11, ground_z_)) {
                    rejected_ = "unexpected_obstacle";
                    path_blocked = true;
                    break;
                }
            }
            if (path_blocked) break;
        }
    }
    if (path_blocked) {
        blocked_=true;
        if (blocked_since_<0.) blocked_since_=now_;
        // Unexpected close blockage on flat ground: brake to standstill & wait cleanly
        // rather than swerving; if blockage persists > 5.0 s, safely HOLD.
        if (now_-blocked_since_>5.0) stop("blocked_wait_timeout");
        return false;
    }
    blocked_since_=-1.;
    const double v=std::clamp(1.35*dist,.09,.43);
    o.vx_cmd=straight?v:std::clamp(v*std::cos(err),-.12,.43);
    o.vy_cmd=straight?0.:std::clamp(v*std::sin(err),-.20,.20);
    o.wz_cmd=straight?0.:std::clamp(err,-.30,.30);
    return false;
}
bool Manager::aligned() const {
    XY e=route_.entry.to_local(body_.xy);
    return std::abs(e.x()+route_.staging)<.11 && std::abs(e.y())<.10 &&
           std::abs(wrap(body_.yaw-route_.entry.yaw))<.065;
}
bool Manager::rear_clear(const LegOdomState& od,const std::array<double,12>& joints) {
    auto& b=skill_.bridge_evidence();
    const auto& q=od.quat_odom_body_wxyz;
    Eigen::Quaterniond rot(q[0],q[1],q[2],q[3]);
    Pose edge{{b.p4_odom[0],b.p4_odom[1]},b.bridge_axis_yaw_odom};
    clearance_=10.;
    for (int leg=2;leg<4;++leg) {
        Eigen::Vector3d foot;
        if (compute_foot_position_body(static_cast<LegId>(leg),
                Eigen::Map<const Eigen::Vector3d>(joints.data()+3*leg),foot)!=Status::kOk) return false;
        XY end=edge.to_local(pose_.xy+(rot*foot).head<2>());
        const double spare=end.x()-kXz2FootRadiusM-.035;
        clearance_=std::min(clearance_,spare);
        if (spare<0. || std::abs(end.y())>.25) return false;
        if (od.stance_prob[leg]>.5) rear_seen_[leg-2]=now_;
    }
    return now_-rear_seen_[0]<.14 && now_-rear_seen_[1]<.14;
}

void Manager::settle_bridge(const LegOdomState& od,const std::array<double,12>& joints) {
    const auto& b=skill_.bridge_evidence();
    if (!b.exit_locked || !b.exit_frozen || exit_votes_<2 || !bridge_fixed_) {
        stop("unconfirmed_exit_line"); return;
    }
    if (now_-since_>1.5) { stop("unconfirmed_rear_support"); return; }
    if (!rear_clear(od,joints) || speed_>.095 || std::abs(rate_)>.13 || support_count_<2) {
        settled_=0; return;
    }
    if (++settled_<3) return;
    const Pose after=compose(bridge_map_,pose_);
    if ((after.xy-body_.xy).norm()>.55 || std::abs(wrap(after.yaw-body_.yaw))>.20 ||
        !crossed_gate({route_.bridge_end,0.},after.xy,.20,.035) || after.xy.x()>route_.bridge_end.x()+.60) {
        stop("bridge_layout_conflict"); return;
    }
    if (mode_==0) { stop("shadow_only"); return; }
    yaw_var_at_lock_=od.pose_cov_6x6[35];
    map_=bridge_map_;
    body_=after;
    clear_time_=now_;
    ground_z_=od.pos_odom[2]-.303;
    change(Phase::Transit);
}
void Manager::run(const LegOdomState& od,const std::array<double,12>& q,
                  const DepthFrameView* depth,const std::array<double,4>* imu,MissionOutput& out) {
    const double elapsed=now_-since_;
    if (phase_==Phase::Bridge) {
        MissionOutput s;
        if (skill_.step(now_,od,0.,q,depth,imu,s)!=Status::kOk ||
            s.mission_state==MissionState::kSafetyHold) {
            stop("bridge_skill_hold"); return;
        }
        out=s;
        ever_moved_|=s.active_skill_state==BridgeFsmState::kCross;
        const auto& b=skill_.bridge_evidence();
        // Only frames whose capture AND step odometry are strictly kHealthy may propose or
        // vote on bridge_map_ / exit_votes_ for map->odom relocalization.
        const bool healthy_depth = (depth!=nullptr && last_depth_healthy_ && od.health==LegOdomHealth::kHealthy);
        if (s.active_target_locked && healthy_depth && !ever_moved_) {
            // Entrance is a measured end line. Never infer longitudinal progress
            // from a side edge alone. P2 is already in odom.
            const double angle=-b.bridge_axis_yaw_odom;
            Pose proposed{Eigen::Rotation2Dd(angle)*XY(-b.p2_odom[0],-b.p2_odom[1]),angle};
            const auto start_error=(proposed.xy-route_.start.xy).norm();
            if (start_error>.22 || std::abs(wrap(angle-route_.start.yaw))>.19) {
                stop("bridge_reversed_or_misplaced"); return;
            }
            if (!bridge_votes_.empty() && ((proposed.xy-bridge_votes_.back().xy).norm()>.06 ||
                std::abs(wrap(proposed.yaw-bridge_votes_.back().yaw))>.04)) bridge_votes_.clear();
            bridge_votes_.push_back(proposed);
            if (bridge_votes_.size()>5) bridge_votes_.pop_front();
            if (bridge_votes_.size()>=3) {
                bridge_fixed_=true;
                bridge_map_=proposed;
            }
        }
        if (b.exit_locked && b.exit_obs_votes>=2 && healthy_depth && b.bridge_length_m>0.) {
            ++exit_votes_;
            // Use the independently observed far edge for the final station.
            if (bridge_fixed_ && std::abs(b.bridge_length_m-route_.bridge_end.x())<.18 &&
                std::abs(wrap(b.bridge_axis_yaw_odom+bridge_map_.yaw))<.045) {
                bridge_map_.xy=route_.bridge_end-Eigen::Rotation2Dd(bridge_map_.yaw)*
                               XY(b.p4_odom[0],b.p4_odom[1]);
            }
        }
        if (s.mission_completed) {
            out={};
            change(Phase::Verify);
        }
        return;
    }
    if (phase_==Phase::Verify) { settle_bridge(od,q); return; }
    if (phase_==Phase::Recover) {
        if (elapsed>1.5) { stop("no_fresh_retry_evidence"); return; }
        if (speed_<.09 && healthy_>=5 && now_-fresh_<.09 && support_count_>=2) change(resume_);
        return;
    }
    if (phase_==Phase::Transit) {
        if (elapsed>14.) { recover("waypoint_timeout"); return; }
        const int n=static_cast<int>(route_.stations.size());
        if (station_==1 && !scan_started_ && mode_==2) {
            const double e=bearing(body_,route_.entry.xy);
            if (!direction_) direction_=e>=0.?1:-1;
            if (!turn(e,out)) return;
            scan_started_=true;
        }
        if (move(route_.stations.at(station_),out,station_==0)) {
            ++station_;
            if (station_==1) {
                chosen_bearing_=bearing(body_,route_.entry.xy);
                direction_=chosen_bearing_>=0.?1:-1;
            }
            if (station_==n) {
                // Clear transit-period pole tracks, views, and votes so Observe starts from a
                // clean stationary baseline and cannot inherit pre-warmed tracks from Transit.
                pole_tracks_.clear();
                views_.clear();
                matches_=0;
                stable_lock_=false;
                last_match_=-1.;
                clear_pending_lock();
                change(Phase::Observe);
                scan_started_=false;
                scan_start_=now_;
                target_yaw_=wrap(body_.yaw+bearing(body_,route_.entry.xy));
            } else change(Phase::Transit);
        }
        return;
    }
    if (phase_==Phase::Observe) {
        if (pending_lock_) {
            if (mode_==2 && (elapsed>route_.search_seconds || total_turn_>route_.scan_limit)) {
                clear_pending_lock();
                recover("search_budget");
                return;
            }
            if (speed_>.10 || std::abs(rate_)>.15) {
                clear_pending_lock();
                return;
            }
            if (depth!=nullptr && last_depth_healthy_) {
                const double d_stamp = depth->sim_time_s;
                bool any_dynamic_or_drift = false;
                bool any_ramp_suspect = false;
                bool any_unconfirmed_glitch = false;
                bool any_short_observed_now = false;
                std::vector<XY> live_short;
                live_short.reserve(pending_short_odom_.size());
                for (const auto& sp : pending_short_odom_) {
                    const PoleTrack* best_tr = nullptr;
                    double best_d = 0.22;
                    for (const auto& tr : pole_tracks_) {
                        if (tr.pts.empty()) continue;
                        if ((tr.dynamic || tr.radial_drift_suspect) &&
                            ((tr.anchor_xy - sp).norm() <= 0.22 || (tr.pts.back().second - sp).norm() <= 0.22)) {
                            any_dynamic_or_drift = true;
                            break;
                        }
                        // Strict <= 0.06 s liveness relative to current depth exposure stamp
                        // (2 consecutive missed frames immediately evict short-arm support)
                        if (!tr.dynamic && (d_stamp - tr.last_t) <= 0.06) {
                            const double d = (tr.pts.back().second - sp).norm();
                            if (d <= best_d) {
                                best_d = d;
                                best_tr = &tr;
                            }
                        }
                    }
                    if (any_dynamic_or_drift) break;
                    if (best_tr != nullptr) {
                        if (best_tr->radial_drift_suspect) {
                            any_dynamic_or_drift = true;
                            break;
                        }
                        if (best_tr->radial_ramp_suspect) {
                            any_ramp_suspect = true;
                        }
                        if (!best_tr->confirmed_static) {
                            any_unconfirmed_glitch = true;
                        }
                        if (std::abs(d_stamp - best_tr->last_t) <= 0.005) {
                            any_short_observed_now = true;
                        }
                        live_short.push_back(best_tr->robust_xy);
                    }
                }
                if (any_dynamic_or_drift || live_short.empty()) {
                    clear_pending_lock();
                    stable_lock_=false;
                    matches_=0;
                    last_match_=-1.;
                    return;
                }
                bool any_long_observed_now = false;
                for (const auto& tr : pole_tracks_) {
                    if (tr.dynamic || !tr.confirmed_static || tr.pts.empty()) continue;
                    if (std::abs(d_stamp - tr.last_t) > 0.005) continue;
                    const XY mp = pending_map_.to_parent(tr.robust_xy);
                    for (int li = 0; li < 4; ++li) {
                        if ((mp - route_.poles[static_cast<std::size_t>(li)]).norm() < 0.25) {
                            any_long_observed_now = true;
                            break;
                        }
                    }
                    if (any_long_observed_now) break;
                }
                const bool cur_frame_both_arms = any_short_observed_now && any_long_observed_now;
                ++pending_depth_frames_;
                // Refresh staged candidate with the latest consistent multi-frame fit (still unpublished)
                if (stable_lock_ && std::abs(d_stamp - last_match_) <= 0.005 &&
                    (candidate_.to_parent(pose_.xy) - pending_map_.to_parent(pose_.xy)).norm() <= 0.06 &&
                    std::abs(wrap(candidate_.yaw - pending_map_.yaw)) <= 0.03) {
                    pending_map_ = candidate_;
                }
                const double pending_elapsed = now_ - pending_since_;
                if (pending_elapsed >= 0.235 && pending_depth_frames_ >= 6) {
                    // Hard publication invariants: current depth exposure MUST observe live
                    // confirmed-static support on BOTH arms (short arm + long arm) with zero
                    // ramp/glitch/drift flags. Never publish from a stale track when P4 vanished!
                    if (!cur_frame_both_arms || any_ramp_suspect || any_unconfirmed_glitch) {
                        if (pending_elapsed >= 0.45) {
                            clear_pending_lock();
                            stable_lock_=false;
                            matches_=0;
                            last_match_=-1.;
                        }
                        return;
                    }
                    const double corr = (pending_map_.to_parent(pose_.xy) - body_.xy).norm();
                    if (corr > 0.24) {
                        clear_pending_lock();
                        stop("layout_conflict");
                        return;
                    }
                    const Pose cand_body = compose(pending_map_, pose_);
                    if (!route_.open(cand_body.xy, .43, true)) {
                        clear_pending_lock();
                        stop("unsafe_relocalization");
                        return;
                    }
                    // Atomic map->odom publication and Phase::Approach transition AFTER full pre-commit verification
                    pre_lock_map_ = map_;
                    yaw_var_at_lock_ = od.pose_cov_6x6[35];
                    correction_ = corr;
                    map_ = pending_map_;
                    body_ = cand_body;
                    applied_ = true;
                    approach_start_xy_ = body_.xy;
                    approach_moved_ = false;
                    approach_abort_ = false;
                    approach_short_odom_ = std::move(live_short);
                    clear_pending_lock();
                    change(Phase::Approach);
                    return;
                }
            }
            // Hold strictly stationary during pre-commit candidate verification (map_ untouched!)
            return;
        }
        if (stable_lock_ && now_-last_match_<.09) {
            if (speed_>.08 || std::abs(rate_)>.12) return;
            const double corr=(candidate_.to_parent(pose_.xy)-body_.xy).norm();
            if (corr>.24) { stop("layout_conflict"); return; }
            const Pose cand_body=compose(candidate_,pose_);
            if (!route_.open(cand_body.xy,.43,true)) { stop("unsafe_relocalization"); return; }
            std::vector<XY> cand_short;
            for (const auto& tr : pole_tracks_) {
                if (tr.dynamic || !tr.confirmed_static || tr.pts.empty()) continue;
                const XY mp = candidate_.to_parent(tr.robust_xy);
                if ((mp - route_.poles[4]).norm() < 0.25 || (mp - route_.poles[5]).norm() < 0.25) {
                    cand_short.push_back(tr.robust_xy);
                }
            }
            if (cand_short.empty()) {
                stable_lock_=false;
                matches_=0;
                return;
            }
            // Stage candidate without mutating map_ or entering Phase::Approach until 0.24 s pre-commit verification passes
            pending_lock_=true;
            pending_since_=now_;
            pending_map_=candidate_;
            pending_depth_frames_=0;
            pending_short_odom_=std::move(cand_short);
            return;
        }
        if (mode_!=2) {
            if (elapsed>1.) stop("no_direct_lock");
            return;
        }
        if (elapsed>route_.search_seconds || total_turn_>route_.scan_limit) {
            recover("search_budget"); return;
        }
        // The first look after the landing used the live bearing to the
        // entrance. At a side view look along the expected visible arm.
        const XY visible=route_.poles[2];
        double predicted=wrap(body_.yaw+bearing(body_,visible));
        if (!scan_started_) { target_yaw_=predicted; scan_started_=true; }
        if (turn(wrap(target_yaw_-body_.yaw),out)) {
            const int dwell_frames = (seen_>=2 || matches_>0) ? 16 : 4;
            if (depth && ++settled_>=dwell_frames) {
                target_yaw_=coverage_.next(predicted,half_fov_,direction_);
                settled_=0;
            }
        }
        return;
    }
    if (phase_==Phase::Approach) {
        if (elapsed>15.) { recover("approach_timeout"); return; }
        if (approach_abort_) {
            map_=pre_lock_map_;
            body_=compose(map_,pose_);
            applied_=false;
            approach_short_odom_.clear();
            approach_abort_=false;
            recover("approach_target_lost_or_dynamic");
            return;
        }
        // Hard invariant guard: never allow planar translation or latch approach_moved_
        // if an unmoved Approach lost its live short-arm verification evidence or lock.
        // Note: the 0.24 s stationary pre-motion hold already completed in Observe before
        // publishing map_ and entering Approach, so Approach begins its in-place turn toward
        // staging immediately while keeping unmoved-Approach rollback active until translation.
        if (!approach_moved_ && (!applied_ || approach_short_odom_.empty())) {
            rollback_unmoved_approach("approach_missing_short_arm_evidence");
            return;
        }
        // Brake short of staging along the incoming tangent. The final turn
        // advances the stance centre before the post pair can be observed.
        XY incoming=(route_.stations.back()-staging_).normalized();
        const bool arrived = move(staging_+.06*incoming,out);
        if (std::hypot(out.vx_cmd, out.vy_cmd) > 1e-4 ||
            (body_.xy - approach_start_xy_).norm() > 0.12) {
            approach_moved_ = true;
        }
        if (arrived) { front_votes_=0; change(Phase::Align); }
        return;
    }
    if (phase_==Phase::Align) {
        if (elapsed>8.) { recover("entry_not_reacquired"); return; }
        if ((body_.xy-staging_).norm()>.20) { recover("entry_drift"); return; }
        if (std::abs(wrap(route_.entry.yaw-body_.yaw))>(entry_refined_?.064:.04)) {
            turn(wrap(route_.entry.yaw-body_.yaw),out);
            return;
        }
        if (front_votes_<3 || now_-last_front_>.10) { settled_=0; return; }
        if (!entry_refined_ && speed_<.08 && std::abs(rate_)<.12) {
            map_=entry_fit_;
            body_=compose(map_,pose_);
            entry_refined_=true;
            front_votes_=0;
            settled_=0;
            return;
        }
        const auto error=pose_.to_local(map_.to_local(staging_));
        if (entry_refined_ && (std::abs(error.y())>.070 || std::abs(error.x())>.090)) {
            if (!safe(body_.xy,false,.32) || !safe(staging_,false,.32)) { blocked_=true; return; }
            out.vx_cmd=std::abs(error.x())>.09 ? std::clamp(1.2*error.x(),-.10,.10) : 0.;
            out.vy_cmd=std::clamp(1.2*error.y(),-.12,.12);
            settled_=0;
            return;
        }
        if (entry_refined_ && aligned() && speed_<.08 && std::abs(rate_)<.12 && ++settled_>=3) {
            slalom_.reset();
            change(Phase::Accept);
        }
        return;
    }
    if (phase_==Phase::Accept || phase_==Phase::Weave) {
        // Run the fresh skill on current data, suppress its SEARCH velocity.
        PoleSlalomFsmOutput s;
        const int min_posts = (phase_==Phase::Accept) ? 2 : 1;
        const auto* observed=depth && last_depth_healthy_ && od.health==LegOdomHealth::kHealthy &&
            current_posts_.num_poles>=min_posts &&
            current_posts_.sim_time_s==depth->sim_time_s ? &current_posts_ : nullptr;
        if (elapsed>48. || slalom_.step(now_,od,0.,q,observed,s)!=Status::kOk ||
            s.state==BridgeFsmState::kHold) {
            recover("slalom_skill_hold"); return;
        }
        if (phase_==Phase::Accept) {
            if (elapsed>1. || !aligned() || now_-last_front_>.16) { recover("handoff_declined"); return; }
            if (s.state!=BridgeFsmState::kCross || !slalom_.has_active_path()) return;
            const XY locked=map_.to_parent({s.circle_a_odom[0],s.circle_a_odom[1]});
            if ((locked-route_.entry.xy).norm()>.13) { recover("wrong_first_post"); return; }
            change(Phase::Weave);
            accept_time_=now_;
        }
        out.active_skill_state=s.state;
        out.active_target_locked=true;
        out.active_anchor_odom={s.circle_a_odom[0],s.circle_a_odom[1],od.pos_odom[2]};
        out.vx_cmd=s.vx_cmd;
        out.vy_cmd=s.vy_cmd;
        out.wz_cmd=s.wz_cmd;
        if (s.skill_completed) {
            const auto e=route_.exit.to_local(body_.xy);
            if (std::abs(e.y())>.34 || std::abs(e.x())>.34) stop("slalom_exit_conflict");
            else change(Phase::Done);
        }
    }
}

Status Manager::step(double now,const LegOdomState& od,double age,
                     const std::array<double,12>& joints,const DepthFrameView* f,
                     const std::array<double,4>* imu,MissionOutput& out) {
    out={};
    if (phase_!=Phase::Hold && phase_!=Phase::Done) {
        if (!std::isfinite(now) || !std::isfinite(age) || !std::isfinite(od.sim_time_s) ||
            !od.initialized || !finite(od.pos_odom) || !finite(od.quat_odom_body_wxyz) ||
            !finite(joints) || !finite(od.stance_prob) || !finite(od.pose_cov_6x6) ||
            !finite(od.vel_body) || !finite(od.ang_vel_body) || !std::isfinite(od.confidence) ||
            od.active_stance_legs<0 || od.active_stance_legs>4) {
            stop("invalid_input");
        } else if (od.health==LegOdomHealth::kFault || od.confidence<.04) {
            stop("lost_support");
        } else {
            // Detect genuine odom timestamp stream gaps (> 0.10 s) separately from brief
            // continuous 50 Hz kDegraded step-up/down ticks on the 0.10 m bridge ledge.
            const bool monotonic_rx = od.sim_time_s > last_rx_stamp_;
            if (monotonic_rx) {
                if (last_rx_stamp_ >= 0. && od.sim_time_s - last_rx_stamp_ > .100000001) {
                    interrupt(last_rx_stamp_);
                }
                last_rx_stamp_ = od.sim_time_s;
            }
            const bool in_active_skill = (phase_==Phase::Bridge || phase_==Phase::Weave);
            const bool health_ok = (od.health==LegOdomHealth::kHealthy) ||
                (in_active_skill && od.health==LegOdomHealth::kDegraded && od.active_stance_legs>=1);
            if (od.health==LegOdomHealth::kAirborne || od.active_stance_legs==0) {
                // Stop on the first sample (exact zero velocity). A single 20 ms trot flight
                // impact pauses without burning a recovery retry; persistent loss of support
                // triggers recover (>= 4 ticks) and latches HOLD (>= 8 ticks).
                if (od.sim_time_s>barrier_) {
                    ++degraded_streak_;
                    if (++unsupported_>=8) stop("lost_support");
                    else if (degraded_streak_>=4) invalidate(od.sim_time_s);
                    else {
                        barrier_=std::max(od.sim_time_s,now_);
                        const bool unmoved_approach=(phase_==Phase::Approach && !approach_moved_);
                        clear_observations();
                        if (unmoved_approach) rollback_unmoved_approach("approach_evidence_cleared");
                    }
                }
            } else if (age<0. || age>.15 || now-od.sim_time_s>.15 || od.sim_time_s>now+.001) {
                ++degraded_streak_;
                if (degraded_since_<0.) degraded_since_=now;
                if (now-degraded_since_>1.5 || (phase_==Phase::Recover && since_>=0. && now-since_>1.5)) {
                    now_=std::max(now_,now);
                    stop("no_fresh_retry_evidence");
                } else {
                    invalidate(od.sim_time_s);
                }
            } else if (!health_ok) {
                ++degraded_streak_;
                if (degraded_since_<0.) degraded_since_=now;
                if (now-degraded_since_>1.5 || (phase_==Phase::Recover && since_>=0. && now-since_>1.5) ||
                    degraded_streak_>=75) {
                    now_=std::max(now_,now);
                    stop("odom_degraded_timeout");
                } else if (degraded_streak_>=4) {
                    invalidate(od.sim_time_s);
                } else {
                    barrier_=std::max(od.sim_time_s,now_);
                    const bool unmoved_approach=(phase_==Phase::Approach && !approach_moved_);
                    clear_observations();
                    if (unmoved_approach) rollback_unmoved_approach("approach_evidence_cleared");
                }
            } else if (od.sim_time_s>previous_ && od.sim_time_s>barrier_) {
                previous_=od.sim_time_s;
                now_=now;
                if (start_<0.) since_=start_=now;
                if (first_good_<0.) first_good_=previous_;
                unsupported_=0;
                degraded_streak_=0;
                degraded_since_=-1.;
                if (od.health==LegOdomHealth::kHealthy) ++healthy_;
                pose_=odom_pose(od);
                body_=compose(map_,pose_);
                speed_=std::hypot(od.vel_body[0],od.vel_body[1]);
                rate_=od.ang_vel_body[2];
                confidence_=od.confidence;
                support_count_=od.active_stance_legs;
                if (phase_==Phase::Observe || (phase_==Phase::Transit && station_==1 && !scan_started_)) total_turn_+=std::abs(wrap(pose_.yaw-last_yaw_));
                last_yaw_=pose_.yaw;
                history_.push_odom(od);
                double prior=last_depth_;
                if (f && imu) process_depth(*f,*imu);
                if (last_depth_==prior || fresh_<0.) f=nullptr;
                const auto& q=od.quat_odom_body_wxyz;
                const double norm=Eigen::Map<const Eigen::Vector4d>(q.data()).norm();
                blocked_=false;
                if (phase_==Phase::Hold) {
                    // An interrupted committed crossing cannot be released by this packet.
                } else if (std::abs(norm-1.)>.02 || 1.-2*(q[1]*q[1]+q[2]*q[2])<std::cos(.68)) {
                    stop("tilt_or_attitude");
                } else if (now_-start_>route_.timeout) {
                    stop("task_timeout");
                // Same bias-dominated relative yaw model as MissionManager.
                // The accepted skill snapshots its own uncertainty at lock.
                } else if (od.pose_cov_6x6[0]>.5 || od.pose_cov_6x6[7]>.5 ||
                           od.pose_cov_6x6[35]<0. ||
                           (phase_!=Phase::Weave &&
                            std::sqrt(od.pose_cov_6x6[35])-std::sqrt(yaw_var_at_lock_)>.30)) {
                    stop("pose_uncertain");
                } else if (phase_!=Phase::Recover &&
                           (fresh_<0. || now_-fresh_>.12)) {
                    if (now_-first_good_>.15) recover("camera_stale");
                } else if (phase_==Phase::Bridge || phase_==Phase::Weave || support_count_>=2) {
                    run(od,joints,f,imu,out);
                }
            }
        }
    }
    out.num_stages=2;
    out.completed_stages=phase_==Phase::Done?2:(clear_time_>=0.?1:0);
    out.active_stage_index=out.completed_stages;
    out.active_obstacle_type=clear_time_<0.?ObstacleType::kNarrowBridge:ObstacleType::kPoleSlalom;
    out.mission_completed=phase_==Phase::Done;
    out.mission_state=phase_==Phase::Hold?MissionState::kSafetyHold:
        (phase_==Phase::Done?MissionState::kMissionComplete:
         (phase_==Phase::Bridge || phase_==Phase::Weave?MissionState::kRunningStage:MissionState::kTransitionSearch));
    if (phase_==Phase::Hold || phase_==Phase::Done || phase_==Phase::Recover || blocked_)
        out.vx_cmd=out.vy_cmd=out.wz_cmd=0.;
    out.cliff_guard_active=blocked_;
    return Status::kOk;
}

std::string Manager::report() const {
    auto pose=[](const Pose& p){ return std::array<double,3>{p.xy.x(),p.xy.y(),p.yaw}; };
    auto bypassed = nlohmann::json::array();
    for (const auto& b : route_.bypassed_stages) {
        bypassed.push_back({{"type", b.type}, {"reason", b.reason}, {"status", b.status}});
    }
    auto stations = nlohmann::json::array();
    for (const auto& s : route_.stations) {
        stations.push_back({s.x(), s.y()});
    }
    return nlohmann::json{
        {"entry_refined",entry_refined_},{"phase",names[static_cast<int>(phase_)]},{"reason",reason_},{"rejected",rejected_},
        {"attempt",attempt_},{"station",station_},{"now",now_},{"map_odom",pose(map_)},
        {"map_body",pose(body_)},{"bridge_proposal",pose(bridge_map_)},
        {"clear",clear_time_},{"handoff",accept_time_},{"rear_margin",clearance_},
        {"exit_votes",exit_votes_},{"matches",matches_},{"seen",seen_},{"entry_votes",front_votes_},
        {"rms",rms_},{"correction",correction_},{"covered",coverage_.count()},
        {"bearing",bearing(body_,route_.entry.xy)},{"first_bearing",chosen_bearing_},
        {"scan_rad",total_turn_},{"blocked",blocked_},{"fresh",fresh_},
        {"dynamic_rejected",dynamic_rejected_},{"prior_rejected",prior_rejected_},
        {"bypass_replanned",route_.bypass_replanned},{"bypassed_stages",bypassed},
        {"planned_stations",stations},
        {"target_yaw",target_yaw_},{"transitions",phase_count_}
    }.dump();
}
} // namespace quad_nav_core::relay
