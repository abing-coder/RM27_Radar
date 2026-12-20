#include "radar/blind_zone.hpp"
#include "radar/kalman.hpp"
#include "radar/tracker.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool near(double a, double b, double tol = 1e-3) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

bool check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main() {
  bool ok = true;

  // 1. PositionFilter NONE / SLIDING_WINDOW / KALMAN + velocity snapshot + duplicate/backwards guard
  {
    radar::WorldKalman f_none;
    f_none.configure(radar::PositionFilterType::NONE, 5);
    auto p1 = f_none.update({100.0, 200.0}, 1.0);
    auto p2 = f_none.update({150.0, 200.0}, 1.5);
    ok &= check(near(p1.x, 100.0) && near(p2.x, 150.0), "NONE returns raw position");
    ok &= check(near(f_none.last_velocity_snapshot().x, 100.0) && near(f_none.last_velocity_snapshot().y, 0.0),
                "NONE velocity snapshot from image dt");
    auto p_back = f_none.update({999.0, 999.0}, 1.2);
    ok &= check(near(p_back.x, 150.0), "NONE ignores backwards timestamp");

    radar::WorldKalman f_win;
    f_win.configure(radar::PositionFilterType::SLIDING_WINDOW, 3);
    f_win.update({0.0, 0.0}, 1.0);
    f_win.update({30.0, 0.0}, 1.1);
    auto pw = f_win.update({60.0, 0.0}, 1.2);
    ok &= check(near(pw.x, 30.0), "SLIDING_WINDOW averages last 3 points");
    f_win.reset_keep_config();
    ok &= check(!f_win.initialized() && f_win.filter_type() == radar::PositionFilterType::SLIDING_WINDOW &&
                f_win.window_size() == 3,
                "reset_keep_config clears state and keeps filter config");

    radar::WorldKalman f_kal;
    f_kal.configure(radar::PositionFilterType::KALMAN, 5);
    f_kal.update({100.0, 100.0}, 1.0);
    auto p_dup = f_kal.predict(1.0);
    ok &= check(p_dup.has_value() && near(p_dup->x, 100.0), "KALMAN duplicate timestamp does not advance");
    bool threw = false;
    try {
      radar::parse_position_filter_type("super_butterworth");
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    ok &= check(threw, "unknown position_filter.type throws");
  }

  // 2. BlindZone B0/B1/B2 guards (ambiguous, reverse, low speed, timeout, missing map, reappear)
  {
    radar::BlindZoneConfig bzc;
    bzc.enabled = true;
    bzc.mode = "pnx_fixed";
    bzc.roles = {1, 7};
    bzc.max_blind_seconds = 3.0;
    bzc.min_speed_cm_s = 20.0;
    bzc.min_heading_cos = 0.5;
    bzc.points["R1"] = {{500.0, 500.0}, {100.0, 500.0}};

    radar::BlindZoneTrackCache cache;
    // Role not allowed
    auto r_own = radar::predict_blind_zone("B1", 'B', bzc, {300, 500}, {100, 0}, 1.0, 1.5, 0.0, cache);
    ok &= check(!r_own.point_cm.has_value() && r_own.stop_reason == "role_not_allowed", "B1 rejects own team");
    // Low speed
    auto r_slow = radar::predict_blind_zone("R1", 'B', bzc, {300, 500}, {5, 0}, 1.0, 1.5, 0.0, cache);
    ok &= check(!r_slow.point_cm.has_value() && r_slow.stop_reason == "low_speed", "B1 stops on low speed");
    // Forward match
    auto r_ok = radar::predict_blind_zone("R1", 'B', bzc, {300, 500}, {100, 0}, 1.0, 1.5, 0.0, cache);
    ok &= check(r_ok.point_cm.has_value() && near(r_ok.point_cm->x, 500.0), "B1 picks forward fixed point");
    // Timeout
    auto r_to = radar::predict_blind_zone("R1", 'B', bzc, {300, 500}, {100, 0}, 1.0, 5.0, 0.0, cache);
    ok &= check(!r_to.point_cm.has_value() && r_to.stop_reason == "timeout", "B1 stops on timeout");
    // Reverse direction (no point in +y direction)
    cache.clear();
    auto r_rev = radar::predict_blind_zone("R1", 'B', bzc, {300, 500}, {0, 100}, 1.0, 1.5, 0.0, cache);
    ok &= check(!r_rev.point_cm.has_value() && r_rev.stop_reason == "reverse_direction", "B1 stops on reverse");

    // B2 route_2027: unique entry, ambiguous entry, reverse, route finished, missing map
    radar::BlindZoneConfig b2;
    b2.enabled = true;
    b2.mode = "route_2027";
    b2.roles = {1, 7};
    b2.max_blind_seconds = 5.0;
    radar::BlindZoneRoute rt1{"corridor_a", {{100, 100}, {500, 100}}, 80.0, 20.0, 0.8, 5.0};
    b2.interior_routes["R1"] = {rt1};
    cache.clear();
    auto m_miss = radar::predict_blind_zone("R7", 'B', b2, {100, 100}, {100, 0}, 1.0, 1.5, 0.0, cache);
    ok &= check(!m_miss.point_cm.has_value() && m_miss.stop_reason == "missing_map", "B2 missing_map guard");
    auto m_rev = radar::predict_blind_zone("R1", 'B', b2, {100, 100}, {-100, 0}, 1.0, 1.5, 0.0, cache);
    ok &= check(!m_rev.point_cm.has_value() && m_rev.stop_reason == "reverse_direction", "B2 reverse guard");
    auto m_ok1 = radar::predict_blind_zone("R1", 'B', b2, {100, 100}, {100, 0}, 1.0, 1.0, 0.0, cache);
    auto m_ok2 = radar::predict_blind_zone("R1", 'B', b2, {100, 100}, {100, 0}, 1.0, 2.5, 0.0, cache);
    ok &= check(m_ok1.point_cm.has_value() && near(m_ok1.point_cm->x, 100.0), "B2 starts at entry");
    ok &= check(m_ok2.point_cm.has_value() && near(m_ok2.point_cm->x, 250.0), "B2 advances along corridor");
    auto m_fin = radar::predict_blind_zone("R1", 'B', b2, {100, 100}, {100, 0}, 1.0, 5.5, 0.0, cache);
    ok &= check(!m_fin.point_cm.has_value() && m_fin.stop_reason == "route_finished", "B2 stops at route end");

    // Ambiguous double entry
    radar::BlindZoneRoute rt2{"corridor_b", {{110, 100}, {510, 100}}, 80.0, 20.0, 0.8, 5.0};
    b2.interior_routes["R1"] = {rt1, rt2};
    cache.clear();
    auto m_amb = radar::predict_blind_zone("R1", 'B', b2, {105, 100}, {100, 0}, 1.0, 1.5, 0.0, cache);
    ok &= check(!m_amb.point_cm.has_value() && m_amb.stop_reason == "ambiguous_entry", "B2 ambiguous entry guard");
  }

  // 3. PnX finite-history smoothing options (default 0 preserves I0; enabled prunes old votes & guards switch margin)
  {
    radar::IdentityOptions opts;
    opts.history_window_frames = 3;
    opts.switch_margin = 0.25;
    opts.stale_label_timeout_s = 1.0;
    radar::IdentityManager im({"R1", "R3"}, 0.9, 0.55, 0.10, 1, 1, opts);
    radar::VehicleTracker vt(0.3, 0.1, 1, 3.0);
    radar::CarDetection d;
    d.box = {10, 10, 50, 50};
    d.confidence = 0.9f;
    auto tracks = vt.update({d}, 0.0);
    int tid = tracks[0]->track_id;

    im.begin_frame({tid}, 1);
    radar::ArmorEvidence ev;
    ev.track_id = tid;
    ev.label = "R1";
    ev.confidence = 0.9;
    ev.color_committed = true;
    im.add_evidence(ev, 1, 0.0);
    auto a1 = im.assign(tracks, {{tid, {100, 100}}}, nullptr, nullptr, 0.0);
    ok &= check(a1.count("R1") == 1, "PnX window confirms R1 at t=0.0");

    // Stale timeout > 1.0s clears confirmed identity
    im.begin_frame({tid}, 2);
    auto a2 = im.assign(tracks, {{tid, {100, 100}}}, nullptr, nullptr, 1.5);
    ok &= check(a2.empty() && im.confirmed_label(tid).empty(), "stale_label_timeout_s clears stale identity");

    // Duplicate evidence within same frame retains highest once (no double vote)
    im.begin_frame({tid}, 10);
    ev.confidence = 0.4;
    im.add_evidence(ev, 10, 2.0);
    ev.confidence = 0.8;
    im.add_evidence(ev, 10, 2.0);
    auto a3 = im.assign(tracks, {{tid, {100, 100}}}, nullptr, nullptr, 2.0);
    ok &= check(a3.count("R1") == 1, "re-confirms R1 after fresh evidence");

    // Window pruning: after >3 frames with no R1 votes, single R3 vote dominates immediately
    im.begin_frame({tid}, 15);
    ev.label = "R3";
    ev.confidence = 0.9;
    im.add_evidence(ev, 15, 2.2);
    auto a4 = im.assign(tracks, {{tid, {100, 100}}}, nullptr, nullptr, 2.2);
    ok &= check(a4.count("R3") == 1 && a4.count("R1") == 0, "history_window_frames prunes old R1 votes");
  }

  if (!ok) return 1;
  std::cout << "test_m3_filter_and_blindzone_cpp PASSED\n";
  return 0;
}
