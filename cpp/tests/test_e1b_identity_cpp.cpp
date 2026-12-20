#include "radar/config.hpp"
#include "radar/telemetry.hpp"
#include "radar/tracker.hpp"
#include "radar/types.hpp"
#include "radar/vehicle_color.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const std::vector<std::string> kClassNames = {
    "B1", "B2", "B3", "B4", "B5", "B7", "R1", "R2", "R3", "R4", "R5", "R7"};

const std::set<std::string> kOfficialRoster = {
    "R1", "R2", "R3", "R4", "R6", "R7", "B1", "B2", "B3", "B4", "B6", "B7"};

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

radar::IdentityOptions make_e1b_full_options() {
  radar::IdentityOptions opts;
  opts.require_fresh_evidence_for_confirm = true;
  opts.min_total_evidence = 0.15;
  opts.max_evidence_age_frames = 30;
  opts.gate_color_conflict = true;
  opts.gate_motion_unreachable = true;
  opts.max_rebind_speed_cm_s = 450.0;
  opts.rebind_margin_cm = 180.0;
  opts.max_motion_gate_age_s = 3.0;
  opts.reset_filter_on_track_switch = true;
  opts.filter_reset_gap_s = 1.0;
  return opts;
}

radar::VehicleTrack make_track(int tid,
                               radar::TrackState st = radar::TrackState::CONFIRMED,
                               bool observed = true,
                               float x1 = 100.0f,
                               float y1 = 100.0f) {
  radar::VehicleTrack tr;
  tr.track_id = tid;
  tr.state = st;
  tr.observed = observed;
  tr.hits = 3;
  tr.last_detection_box = radar::Box{x1, y1, x1 + 60.0f, y1 + 60.0f};
  return tr;
}

// 1. Single valid evidence + 20 empty frames: I0 confirms wrongly, I1 rejects.
bool test_01_single_evidence_plus_20_empty() {
  // Verify I0 baseline reproduces legacy false confirmation
  {
    radar::IdentityManager id_i0({"R1", "R3", "B4"}, 0.85, 0.60, 0.15, 3, 5, radar::IdentityOptions{});
    auto t1 = make_track(1);
    bool i0_false_confirmed = false;
    for (int f = 1; f <= 5; ++f) {
      id_i0.begin_frame({1}, f);
      if (f == 1) id_i0.add_evidence({1, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
      auto r = id_i0.assign({&t1}, {{1, {600.0, 700.0}}}, nullptr, nullptr, f * 0.05);
      if (r.count("R3") > 0) i0_false_confirmed = true;
    }
    if (!check(i0_false_confirmed, "I0 baseline expected to false-confirm on single detection")) return false;
  }

  // Verify I1 refuses to confirm from 1 frame + 20 empty frames
  radar::IdentityOptions opts;
  opts.require_fresh_evidence_for_confirm = true;
  radar::IdentityManager id({"R1", "R3", "B4"}, 0.85, 0.60, 0.15, 3, 5, opts);
  auto t1 = make_track(1);
  for (int f = 1; f <= 21; ++f) {
    id.begin_frame({1}, f);
    if (f == 1) {
      id.add_evidence({1, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    }
    std::map<int, radar::IdentityAssignDebug> dbg;
    auto res = id.assign({&t1}, {{1, {600.0, 700.0}}}, &dbg, nullptr, f * 0.05);
    if (!check(res.count("R3") == 0, "I1 must never confirm from 1 evidence + empty frames")) return false;
    if (f >= 2 && !check(dbg[1].reject_reason == "no_fresh_evidence", "expected no_fresh_evidence reject reason")) {
      return false;
    }
  }
  return true;
}

// 2. Multiple armors in the same frame only count once per frame toward confirm_hits.
bool test_02_multiple_armors_same_frame() {
  radar::IdentityManager id({"R1", "R3", "B4"}, 0.85, 0.60, 0.15, 3, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  std::map<int, char> ccols{{1, 'R'}};

  // Frame 1: 3 armors on same track should NOT confirm in a single frame
  id.begin_frame({1}, 1);
  id.add_evidence({1, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, 1);
  id.add_evidence({1, "R3", 0.85, {}, 'R', 0.9, "pair", 2, true}, 1);
  id.add_evidence({1, "R1", 0.10, {}, 'R', 0.9, "pair", 2, true}, 1);
  auto r1 = id.assign({&t1}, {{1, {600.0, 700.0}}}, nullptr, &ccols, 0.05);
  if (!check(r1.empty(), "multiple armors in 1 frame must count as at most 1 confirmation hit")) return false;

  // Frame 2 + Frame 3 -> confirms on 3rd distinct frame
  for (int f = 2; f <= 3; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    auto r = id.assign({&t1}, {{1, {600.0, 700.0}}}, nullptr, &ccols, f * 0.05);
    if (f == 2 && !check(r.empty(), "must not confirm on 2nd frame when confirm_hits=3")) return false;
    if (f == 3 && !check(r.count("R3") == 1, "expected R3 confirmed on 3rd distinct frame")) return false;
  }
  return true;
}

// 3. Same-color crossing tracks preserve identities when spatial separation + priors separate them.
bool test_03_same_color_crossing() {
  radar::IdentityManager id(kClassNames, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  auto t2 = make_track(2);
  std::map<int, char> ccols{{1, 'R'}, {2, 'R'}};

  for (int f = 1; f <= 3; ++f) {
    id.begin_frame({1, 2}, f);
    id.add_evidence({1, "R1", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    id.add_evidence({2, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    auto r = id.assign({&t1, &t2}, {{1, {500.0, 500.0}}, {2, {900.0, 900.0}}}, nullptr, &ccols, f * 0.05);
    if (f >= 2) {
      if (!check(r.count("R1") == 1 && r["R1"]->track_id == 1, "R1 should bind T1")) return false;
      if (!check(r.count("R3") == 1 && r["R3"]->track_id == 2, "R3 should bind T2")) return false;
    }
    id.slots()["R1"].world_filter.update({500.0, 500.0}, f * 0.05);
    id.slots()["R1"].last_measured_time = f * 0.05;
    id.slots()["R3"].world_filter.update({900.0, 900.0}, f * 0.05);
    id.slots()["R3"].last_measured_time = f * 0.05;
  }

  // Crossing frame with brief noisy swap attempt -> established priors hold R1->T1, R3->T2
  id.begin_frame({1, 2}, 4);
  id.add_evidence({1, "R3", 0.25, {}, 'R', 0.9, "pair", 2, true}, 4);
  id.add_evidence({2, "R1", 0.25, {}, 'R', 0.9, "pair", 2, true}, 4);
  auto rc = id.assign({&t1, &t2}, {{1, {520.0, 510.0}}, {2, {880.0, 890.0}}}, nullptr, &ccols, 0.20);
  if (!check(rc["R1"]->track_id == 1 && rc["R3"]->track_id == 2,
             "same-color crossing noise must not flip confirmed R1/R3")) {
    return false;
  }
  return true;
}

// 4. Opposite-color crossing (R3/B4, R4/B3): I3a strictly blocks cross-color assignment.
bool test_04_opposite_color_crossing_color_gate() {
  radar::IdentityManager id(kClassNames, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto tr = make_track(1);
  auto tb = make_track(2);
  std::map<int, char> ccols{{1, 'R'}, {2, 'B'}};

  // Bind R3 -> T1 and B4 -> T2, then simulate T1 getting spurious B4 classification during overlap
  // while its committed color remains 'R'.
  for (int f = 1; f <= 3; ++f) {
    id.begin_frame({1, 2}, f);
    id.add_evidence({1, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    id.add_evidence({2, "B4", 0.90, {}, 'B', 0.9, "pair", 2, true}, f);
    id.assign({&tr, &tb}, {{1, {1100.0, 1000.0}}, {2, {1200.0, 1000.0}}}, nullptr, &ccols, f * 0.05);
  }
  // Suppose track 1 starts getting corrupted B4 scores (say without fresh armor override) ->
  // committed color 'R' must still block Hungarian from ever proposing 'B4' for T1!
  for (int f = 4; f <= 12; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "B4", 0.95, {}, 'B', 0.4, "model_only", 0, true}, f);
    std::map<int, radar::IdentityAssignDebug> dbg;
    auto res = id.assign({&tr}, {{1, {1150.0, 1000.0}}}, &dbg, &ccols, f * 0.05);
    if (!check(res.count("B4") == 0, "I3a color gate must forbid assigning Red-committed track to B4")) {
      return false;
    }
  }
  return true;
}

// 5. Short occlusion hold keeps confirmed identity for brief unobserved gap.
bool test_05_short_occlusion_hold() {
  radar::IdentityManager id(kClassNames, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  std::map<int, char> ccols{{1, 'R'}};

  for (int f = 1; f <= 3; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "R4", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    id.assign({&t1}, {{1, {1000.0, 500.0}}}, nullptr, &ccols, f * 0.05);
  }
  // 5 frames unobserved (age = 5 <= max_evidence_age_frames = 30)
  t1.observed = false;
  for (int f = 4; f <= 8; ++f) {
    id.begin_frame({1}, f);
    auto r = id.assign({&t1}, {}, nullptr, &ccols, f * 0.05);
    if (!check(r.count("R4") == 1, "short occlusion (5 frames) should keep R4 track association")) {
      return false;
    }
  }
  return true;
}

// 6. Long loss + stale evidence decay (I2) clears ancient decayed dust.
bool test_06_long_loss_and_stale_evidence() {
  radar::IdentityManager id({"R1", "R3", "B4"}, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  std::map<int, char> ccols{{1, 'R'}};

  for (int f = 1; f <= 40; ++f) {
    id.begin_frame({1}, f);
    if (f <= 3) {
      id.add_evidence({1, "R3", 0.85, {}, 'R', 0.9, "pair", 2, true}, f);
    }
    std::map<int, radar::IdentityAssignDebug> dbg;
    auto res = id.assign({&t1}, {{1, {600.0, 700.0}}}, &dbg, &ccols, f * 0.05);
    if (f <= 16) {
      if (f >= 2 && !check(res.count("R3") == 1, "expected R3 active before stale cutoff")) return false;
    } else if (f >= 35) {
      if (!check(res.count("R3") == 0, "I2 must evict stale identity once evidence decays / ages out")) {
        return false;
      }
      if (!check(dbg[1].reject_reason == "stale_evidence" ||
                     dbg[1].reject_reason == "insufficient_evidence",
                 "expected stale_evidence/insufficient_evidence reject reason")) {
        return false;
      }
    }
  }
  return true;
}

// 7. Scheduled refresh_skip preserves confirmed assignment cleanly without decaying skipped frames.
bool test_07_scheduled_refresh_skip() {
  radar::IdentityManager id({"R1", "R3", "B4"}, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  std::map<int, char> ccols{{1, 'R'}};

  for (int f = 1; f <= 2; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "R1", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    id.assign({&t1}, {{1, {500.0, 400.0}}}, nullptr, &ccols, f * 0.05);
  }
  for (int f = 3; f <= 10; ++f) {
    // Every 3rd frame queries armor; skipped frames omit tid=1 from decay_ids
    bool queried = (f % 3 == 0);
    id.begin_frame(queried ? std::vector<int>{1} : std::vector<int>{}, f);
    if (queried) {
      id.add_evidence({1, "R1", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    }
    auto res = id.assign({&t1}, {{1, {500.0, 400.0}}}, nullptr, &ccols, f * 0.05);
    if (!check(res.count("R1") == 1, "refresh_skip frames must preserve confirmed R1")) return false;
  }
  return true;
}

// 8. Car box observed with empty armor detections -> stays unassigned when unconfirmed.
bool test_08_car_box_empty_armors() {
  radar::IdentityManager id(kClassNames, 0.85, 0.60, 0.15, 3, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  for (int f = 1; f <= 25; ++f) {
    id.begin_frame({1}, f);
    std::map<int, radar::IdentityAssignDebug> dbg;
    auto res = id.assign({&t1}, {{1, {400.0, 400.0}}}, &dbg, nullptr, f * 0.05);
    if (!check(res.empty(), "car with zero armors must emit empty assignments")) return false;
    if (!check(!dbg[1].reject_reason.empty(), "expected non-empty reject reason")) return false;
  }
  return true;
}

// 9. Duplicate / zero-dt timestamp frames remain numerically finite and preserve tracking.
bool test_09_duplicate_zero_dt_frame() {
  radar::VehicleTracker vt(0.30, 0.10, 2, 3.0);
  radar::IdentityManager id({"R1", "R3"}, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  radar::CarDetection det{radar::Box{100.0f, 100.0f, 180.0f, 180.0f}, 0.90f};

  for (int f = 1; f <= 4; ++f) {
    double ts = (f == 4) ? 1.10 : (1.0 + 0.05 * (f - 1));  // frame 4 repeats exact timestamp 1.10 (zero dt)
    auto trs = vt.update({det}, ts);
    id.begin_frame({trs[0]->track_id}, f);
    id.add_evidence({trs[0]->track_id, "R1", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    auto r = id.assign(trs, {{trs[0]->track_id, {500.0, 500.0}}}, nullptr, nullptr, ts);
    if (f >= 3) {
      if (!check(r.count("R1") == 1, "zero-dt duplicate frame must stay bound to R1")) return false;
      auto kp = id.slots()["R1"].world_filter.update({500.0, 500.0}, ts);
      if (!check(std::isfinite(kp.x) && std::isfinite(kp.y), "WorldKalman must stay finite on zero-dt")) {
        return false;
      }
    }
  }
  return true;
}

// 10. Track recreation: I3b blocks 900cm/0.4s teleport, allows reachable 60cm/0.5s recreation.
bool test_10_track_recreation_and_motion_gate() {
  radar::IdentityManager id({"R1", "R3", "B4"}, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  for (int f = 1; f <= 2; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    id.assign({&t1}, {{1, {500.0, 500.0}}}, nullptr, nullptr, 9.95 + f * 0.05);
  }
  auto& slot = id.slots().at("R3");
  slot.world_filter.update({500.0, 500.0}, 10.0);
  slot.last_measured_time = 10.0;

  // Unreachable new track 900cm away within 0.4s -> blocked by motion_unreachable
  auto t_far = make_track(2, radar::TrackState::CONFIRMED, true, 900.0f, 100.0f);
  for (int f = 3; f <= 5; ++f) {
    id.begin_frame({2}, f);
    id.add_evidence({2, "R3", 0.90, {}, 'R', 0.9, "pair", 2, true}, f);
    std::map<int, radar::IdentityAssignDebug> dbg;
    auto res = id.assign({&t_far}, {{2, {1400.0, 500.0}}}, &dbg, nullptr, 10.4);
    if (!check(res.count("R3") == 0, "I3b must reject 900cm teleport in 0.4s")) return false;
    if (!check(dbg[2].reject_reason == "motion_unreachable", "expected motion_unreachable debug reason")) {
      return false;
    }
  }

  // Reachable recreated track 60cm away at t=10.5s -> allowed AND I4 resets filter cleanly
  auto t_near = make_track(3, radar::TrackState::CONFIRMED, true, 120.0f, 100.0f);
  for (int f = 6; f <= 7; ++f) {
    id.begin_frame({3}, f);
    id.add_evidence({3, "R3", 0.95, {}, 'R', 0.9, "pair", 2, true}, f);
    auto res = id.assign({&t_near}, {{3, {560.0, 500.0}}}, nullptr, nullptr, 10.5);
    if (f == 7 && !check(res.count("R3") == 1 && res["R3"]->track_id == 3,
                         "reachable recreated track should rebind R3")) {
      return false;
    }
  }
  return true;
}

// 11. Legitimate identity switch requires switch_hits fresh evidence frames & resets filter (I4).
bool test_11_identity_switch_and_filter_reset() {
  radar::IdentityManager id({"R1", "R3", "B4"}, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto& slot = id.slots().at("R3");
  slot.track_id = 1;
  slot.world_filter.update({500.0, 500.0}, 1.0);
  slot.world_filter.update({510.0, 500.0}, 1.1);
  slot.last_measured_time = 1.1;

  // T2 appears 300cm away (<500cm reset_distance of WorldKalman) at t=2.0s -> reachable (1.1->2.0 = 0.9s -> 450*0.9+180=585cm)
  // Confirming T2 on slot R3 under I4 must reset world_filter so filtered x snaps cleanly to 800.0!
  auto t2 = make_track(2, radar::TrackState::CONFIRMED, true, 400.0f, 100.0f);
  for (int f = 1; f <= 2; ++f) {
    id.begin_frame({2}, f);
    id.add_evidence({2, "R3", 0.95, {}, 'R', 0.9, "pair", 2, true}, f);
    id.assign({&t2}, {{2, {800.0, 500.0}}}, nullptr, nullptr, 2.0);
  }
  radar::Point2d filtered = slot.world_filter.update({800.0, 500.0}, 2.05);
  if (!check(std::abs(filtered.x - 800.0) < 1e-6,
             "I4 track switch must reset WorldKalman filter so new track does not blend with old")) {
    return false;
  }
  return true;
}

// 12. Camera drop (>max_evidence_age_frames) -> recovery re-confirms smoothly without stale hijack.
bool test_12_camera_drop_and_recovery() {
  radar::IdentityManager id({"R1", "R3"}, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  for (int f = 1; f <= 2; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "R1", 0.95, {}, 'R', 0.9, "pair", 2, true}, f);
    id.assign({&t1}, {{1, {500.0, 500.0}}}, nullptr, nullptr, f * 0.05);
  }
  // 35 empty frames simulating stream loss while tracker predicts
  for (int f = 3; f <= 37; ++f) {
    id.begin_frame({1}, f);
    auto r = id.assign({&t1}, {{1, {500.0, 500.0}}}, nullptr, nullptr, f * 0.05);
    if (f == 37 && !check(r.empty(), "after 35 frames drop old track should wait for fresh confirmation")) {
      return false;
    }
  }
  // Recovery: 2 fresh frames re-confirm cleanly
  for (int f = 38; f <= 39; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "R1", 0.95, {}, 'R', 0.9, "pair", 2, true}, f);
    auto r = id.assign({&t1}, {{1, {700.0, 500.0}}}, nullptr, nullptr, f * 0.05);
    if (f == 39 && !check(r.count("R1") == 1, "recovered track must re-confirm within 2 fresh frames")) {
      return false;
    }
  }
  return true;
}

// 13. Sim clock reset wipes all IdentityManager state cleanly.
bool test_13_sim_clock_reset() {
  radar::IdentityManager id({"R1", "R3"}, 0.85, 0.60, 0.15, 2, 5, make_e1b_full_options());
  auto t1 = make_track(1);
  for (int f = 1; f <= 2; ++f) {
    id.begin_frame({1}, f);
    id.add_evidence({1, "R1", 0.95, {}, 'R', 0.9, "pair", 2, true}, f);
    id.assign({&t1}, {{1, {500.0, 500.0}}}, nullptr, nullptr, f * 0.05);
  }
  if (!check(id.has_confirmed_identity(1), "expected track 1 confirmed before reset")) return false;
  id.reset();
  if (!check(!id.has_confirmed_identity(1), "reset() must clear confirmed identity")) return false;
  if (!check(!id.slots().at("R1").track_id.has_value(), "reset() must clear slot track_id")) return false;
  return true;
}

// =========================================================================
// Deterministic Offline Ablation Harness (Suite A Synthetic + Suite B Real)
// =========================================================================

struct AblationVariant {
  std::string name;
  radar::IdentityOptions opts;
};

std::vector<AblationVariant> make_ablation_variants() {
  radar::IdentityOptions o0;
  radar::IdentityOptions o0_i4 = o0;
  o0_i4.reset_filter_on_track_switch = true;

  radar::IdentityOptions o1 = o0;
  o1.require_fresh_evidence_for_confirm = true;

  radar::IdentityOptions o2 = o1;
  o2.min_total_evidence = 0.15;
  o2.max_evidence_age_frames = 30;

  radar::IdentityOptions o3a = o2;
  o3a.gate_color_conflict = true;

  radar::IdentityOptions o3a_i4 = o3a;
  o3a_i4.reset_filter_on_track_switch = true;

  radar::IdentityOptions o3b = o3a;
  o3b.gate_motion_unreachable = true;

  radar::IdentityOptions o4 = o3b;
  o4.reset_filter_on_track_switch = true;

  return {
      {"I0", o0},
      {"I0+I4", o0_i4},
      {"I1", o1},
      {"I1+I2", o2},
      {"I1+I2+I3a", o3a},
      {"I1+I2+I3a+I4", o3a_i4},
      {"I1+I2+I3a+I3b", o3b},
      {"I1+I2+I3a+I3b+I4", o4},
  };
}

struct ReplayArmorObs {
  std::string label;
  double conf = 0.0;
  char color = '\0';
  bool committed = true;
};

struct ReplayTrackObs {
  int track_id = -1;
  radar::TrackState state = radar::TrackState::CONFIRMED;
  bool observed = true;
  bool armor_queried = true;
  bool has_proj = false;
  radar::Point2d proj_xy;
  char committed_color = '\0';
  std::string true_label;
  bool occluded = false;
  bool unjudgeable = false;
  std::vector<ReplayArmorObs> armors;
};

struct ReplayFrame {
  int frame_idx = 0;
  double timestamp_s = 0.0;
  bool has_independent_labels = false;
  std::set<std::string> visible_true_targets;
  std::vector<ReplayTrackObs> tracks;
  std::map<std::string, radar::Point2d> gt_xy;  // ground truth by official/true target name
};

double quantile(std::vector<double> vals, double q) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  double idx = q * static_cast<double>(vals.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(idx));
  size_t hi = std::min(vals.size() - 1, lo + 1);
  double f = idx - static_cast<double>(lo);
  return vals[lo] * (1.0 - f) + vals[hi] * f;
}

nlohmann::json evaluate_variant_on_frames(const std::string& variant_name,
                                          const radar::IdentityOptions& opts,
                                          const std::vector<ReplayFrame>& frames,
                                          const std::vector<std::string>& eval_targets,
                                          double wrong_err_thresh_cm = 160.0) {
  const auto official_roster = radar::filter_official_roster_names(kClassNames);
  radar::IdentityManager id(official_roster, 0.85, 0.60, 0.15, 3, 5, opts);

  int expected_gt_slots = 0;
  int measured_official = 0;
  int matched_paired = 0;
  int pos_anom_ok = 0;
  int pos_anom_frames = 0;
  int raw_out_of_roster_armors = 0;
  int bound_illegal_frames = 0;
  std::vector<double> errors;
  std::vector<int> recovery_durations;
  std::map<std::string, int> loss_start_frame;

  // Independent-label evaluation accumulators
  bool any_independent_labels = false;
  int judgeable_measured_outputs = 0;
  int correct_measured_outputs = 0;
  int unjudgeable_measured_outputs = 0;
  int visible_opportunities = 0;
  int visible_correct = 0;
  int visible_wrong_bound = 0;
  int visible_undecided = 0;
  int visible_box_miss = 0;
  int wrong_id_frames = 0;
  double wrong_id_duration_s = 0.0;
  int wrong_id_events = 0;
  int first_bind_error_events = 0;
  int true_rebind_error_events = 0;

  struct SlotHistory {
    bool has_ever_bound = false;
    std::optional<int> last_tid;
    bool in_wrong_run = false;
  };
  std::map<std::string, SlotHistory> slot_hist;

  using Clock = std::chrono::steady_clock;
  double total_us = 0.0;

  for (size_t fi = 0; fi < frames.size(); ++fi) {
    const auto& fr = frames[fi];
    double dt_s = 0.05;
    if (fi > 0 && fr.timestamp_s > frames[fi - 1].timestamp_s) {
      dt_s = std::min(1.0, fr.timestamp_s - frames[fi - 1].timestamp_s);
    } else if (fi + 1 < frames.size() && frames[fi + 1].timestamp_s > fr.timestamp_s) {
      dt_s = std::min(1.0, frames[fi + 1].timestamp_s - fr.timestamp_s);
    }

    auto t0 = Clock::now();
    std::vector<radar::VehicleTrack> track_storage(fr.tracks.size());
    std::vector<radar::VehicleTrack*> track_ptrs;
    std::vector<int> decay_ids;
    std::map<int, radar::Point2d> world_positions;
    std::map<int, char> committed_colors;
    std::map<int, const ReplayTrackObs*> track_obs_by_tid;

    for (size_t i = 0; i < fr.tracks.size(); ++i) {
      const auto& rt = fr.tracks[i];
      track_obs_by_tid[rt.track_id] = &rt;
      auto& vt = track_storage[i];
      vt.track_id = rt.track_id;
      vt.state = rt.state;
      vt.observed = rt.observed;
      if (rt.has_proj) vt.world_measurement = rt.proj_xy;
      track_ptrs.push_back(&vt);
      if (rt.state == radar::TrackState::CONFIRMED && (!rt.observed || rt.armor_queried)) {
        decay_ids.push_back(rt.track_id);
      }
      if (rt.has_proj && rt.observed) {
        world_positions[rt.track_id] = rt.proj_xy;
      }
      if (rt.committed_color == 'R' || rt.committed_color == 'B') {
        committed_colors[rt.track_id] = rt.committed_color;
      }
    }

    id.begin_frame(decay_ids, fr.frame_idx);
    for (const auto& rt : fr.tracks) {
      for (const auto& arm : rt.armors) {
        if (!arm.label.empty() && !radar::is_official_roster_role(arm.label)) {
          ++raw_out_of_roster_armors;
          continue;
        }
        radar::ArmorEvidence ev;
        ev.track_id = rt.track_id;
        ev.label = arm.label;
        ev.confidence = arm.conf;
        ev.light_color = arm.color;
        ev.color_committed = arm.committed;
        id.add_evidence(ev, fr.frame_idx);
      }
    }

    auto assigned = id.assign(track_ptrs, world_positions, nullptr, &committed_colors, fr.timestamp_s);

    std::map<std::string, radar::Point2d> measured_out;
    std::map<std::string, int> measured_tid;
    std::map<int, std::string> bound_slot_by_tid;
    for (auto& [name, slot] : id.slots()) {
      radar::VehicleTrack* tr = nullptr;
      if (auto it = assigned.find(name); it != assigned.end()) tr = it->second;
      bool measured = (tr != nullptr && tr->observed && tr->world_measurement.has_value());
      if (measured) {
        if (!radar::is_official_roster_role(name)) {
          ++bound_illegal_frames;
          continue;
        }
        radar::Point2d pos = slot.world_filter.update(*tr->world_measurement, fr.timestamp_s);
        slot.last_measured_time = fr.timestamp_s;
        measured_out[name] = pos;
        measured_tid[name] = tr->track_id;
        bound_slot_by_tid[tr->track_id] = name;
      }
    }
    auto t1 = Clock::now();
    total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();

    // Spatial / position-anomaly diagnostic over paired GT slots (explicitly NOT identity accuracy)
    for (const auto& target : eval_targets) {
      auto gt_it = fr.gt_xy.find(target);
      if (gt_it == fr.gt_xy.end()) continue;
      ++expected_gt_slots;

      auto mit = measured_out.find(target);
      if (mit == measured_out.end()) {
        if (loss_start_frame.find(target) == loss_start_frame.end()) {
          loss_start_frame[target] = fr.frame_idx;
        }
        continue;
      }
      if (auto lit = loss_start_frame.find(target); lit != loss_start_frame.end()) {
        recovery_durations.push_back(fr.frame_idx - lit->second);
        loss_start_frame.erase(lit);
      }

      ++measured_official;
      ++matched_paired;
      double err = std::hypot(mit->second.x - gt_it->second.x, mit->second.y - gt_it->second.y);
      errors.push_back(err);

      std::string nearest_gt = target;
      double nearest_d = err;
      for (const auto& [gt_name, gxy] : fr.gt_xy) {
        double d = std::hypot(mit->second.x - gxy.x, mit->second.y - gxy.y);
        if (d < nearest_d) {
          nearest_d = d;
          nearest_gt = gt_name;
        }
      }
      bool is_pos_anom = (nearest_gt != target && err > wrong_err_thresh_cm && nearest_d < wrong_err_thresh_cm);
      if (is_pos_anom) {
        ++pos_anom_frames;
      } else {
        ++pos_anom_ok;
      }
    }

    // Independent-label identity evaluation (strictly when fr.has_independent_labels is true)
    if (fr.has_independent_labels) {
      any_independent_labels = true;
      for (const auto& [slot_name, tid] : measured_tid) {
        if (std::find(eval_targets.begin(), eval_targets.end(), slot_name) == eval_targets.end()) continue;
        auto tobs_it = track_obs_by_tid.find(tid);
        if (tobs_it == track_obs_by_tid.end() || tobs_it->second->unjudgeable ||
            tobs_it->second->occluded || tobs_it->second->true_label.empty()) {
          ++unjudgeable_measured_outputs;
          continue;
        }
        const std::string& tlabel = tobs_it->second->true_label;
        ++judgeable_measured_outputs;
        auto& h = slot_hist[slot_name];
        if (tlabel == slot_name) {
          ++correct_measured_outputs;
          h.in_wrong_run = false;
          h.has_ever_bound = true;
          h.last_tid = tid;
        } else {
          ++wrong_id_frames;
          wrong_id_duration_s += dt_s;
          bool new_wrong_event = !h.in_wrong_run || !h.last_tid.has_value() || (*h.last_tid != tid);
          if (new_wrong_event) {
            ++wrong_id_events;
            if (!h.has_ever_bound) {
              ++first_bind_error_events;
            } else {
              ++true_rebind_error_events;
            }
          }
          h.in_wrong_run = true;
          h.has_ever_bound = true;
          h.last_tid = tid;
        }
      }

      // Close wrong run when slot drops or unbinds cleanly
      for (const auto& target : eval_targets) {
        if (measured_tid.count(target) == 0 && slot_hist.count(target)) {
          slot_hist[target].in_wrong_run = false;
        }
      }

      // Visible judgeable target recall / undecided / box-miss accounting
      std::set<std::string> vis_targets = fr.visible_true_targets;
      if (vis_targets.empty()) {
        for (const auto& rt : fr.tracks) {
          if (rt.observed && !rt.occluded && !rt.unjudgeable &&
              radar::is_official_roster_role(rt.true_label) &&
              std::find(eval_targets.begin(), eval_targets.end(), rt.true_label) != eval_targets.end()) {
            vis_targets.insert(rt.true_label);
          }
        }
      }
      for (const auto& vt : vis_targets) {
        ++visible_opportunities;
        auto mit = measured_tid.find(vt);
        if (mit != measured_tid.end()) {
          auto it = track_obs_by_tid.find(mit->second);
          if (it != track_obs_by_tid.end() && !it->second->unjudgeable && it->second->true_label == vt) {
            ++visible_correct;
            continue;
          }
        }
        bool has_obs_track = false;
        bool bound_elsewhere = false;
        for (const auto& rt : fr.tracks) {
          if (rt.observed && !rt.unjudgeable && rt.true_label == vt) {
            has_obs_track = true;
            if (bound_slot_by_tid.count(rt.track_id) && bound_slot_by_tid[rt.track_id] != vt) {
              bound_elsewhere = true;
            }
          }
        }
        if (bound_elsewhere) ++visible_wrong_bound;
        else if (has_obs_track) ++visible_undecided;
        else ++visible_box_miss;
      }
    }
  }

  double mean_err = 0.0;
  int ge_160 = 0;
  for (double e : errors) {
    mean_err += e;
    if (e >= 160.0) ++ge_160;
  }
  if (!errors.empty()) mean_err /= static_cast<double>(errors.size());

  double mean_rec = 0.0;
  for (int d : recovery_durations) mean_rec += static_cast<double>(d);
  if (!recovery_durations.empty()) mean_rec /= static_cast<double>(recovery_durations.size());

  nlohmann::json true_id_acc = nullptr;
  if (any_independent_labels && judgeable_measured_outputs > 0) {
    true_id_acc = static_cast<double>(correct_measured_outputs) / judgeable_measured_outputs;
  }
  nlohmann::json vis_correct_rate = nullptr;
  if (any_independent_labels && visible_opportunities > 0) {
    vis_correct_rate = static_cast<double>(visible_correct) / visible_opportunities;
  }

  nlohmann::json pos_anom_rate =
      matched_paired > 0 ? nlohmann::json(static_cast<double>(pos_anom_ok) / matched_paired) : nlohmann::json(nullptr);

  return {
      {"variant", variant_name},
      {"expected_gt_slots", expected_gt_slots},
      {"measured_official", measured_official},
      {"coverage", expected_gt_slots > 0 ? static_cast<double>(measured_official) / expected_gt_slots : 0.0},
      {"miss_rate", expected_gt_slots > 0 ? 1.0 - static_cast<double>(measured_official) / expected_gt_slots : 0.0},
      {"has_independent_labels", any_independent_labels},
      {"true_identity_accuracy", true_id_acc},
      {"visible_target_correct_rate", vis_correct_rate},
      {"judgeable_measured_outputs", judgeable_measured_outputs},
      {"correct_measured_outputs", correct_measured_outputs},
      {"unjudgeable_measured_outputs", unjudgeable_measured_outputs},
      {"visible_target_opportunities", visible_opportunities},
      {"visible_correct", visible_correct},
      {"visible_wrong_bound", visible_wrong_bound},
      {"visible_undecided", visible_undecided},
      {"visible_box_miss", visible_box_miss},
      {"undecided_count", visible_undecided},
      {"miss_count", visible_undecided + visible_box_miss},
      {"wrong_id_frames", wrong_id_frames},
      {"wrong_id_duration_s", wrong_id_duration_s},
      {"wrong_id_events", wrong_id_events},
      {"first_bind_error_events", first_bind_error_events},
      {"true_rebind_error_events", true_rebind_error_events},
      {"position_anomaly_diag", {
          {"matched_paired", matched_paired},
          {"pos_anom_ok_frames", pos_anom_ok},
          {"pos_anom_frames", pos_anom_frames},
          {"pos_anom_ok_rate", pos_anom_rate},
      }},
      {"mean_recovery_frames", mean_rec},
      {"raw_out_of_roster_armors", raw_out_of_roster_armors},
      {"bound_illegal_frames", bound_illegal_frames},
      {"out_of_roster_frames", bound_illegal_frames},
      {"mean_err_cm", errors.empty() ? 0.0 : mean_err},
      {"p50_err_cm", quantile(errors, 0.50)},
      {"p95_err_cm", quantile(errors, 0.95)},
      {"ge_160_count", ge_160},
      {"avg_latency_us", frames.empty() ? 0.0 : total_us / static_cast<double>(frames.size())},
  };
}

// Controlled synthetic stress suite covering single-evidence noise, R3/B4 color leak,
// teleport hijack (<3s), and track-switch Kalman blending (<500cm), WITH independent GT labels.
std::vector<ReplayFrame> build_synthetic_stress_suite() {
  std::vector<ReplayFrame> frames;
  const int total_frames = 220;
  for (int f = 1; f <= total_frames; ++f) {
    ReplayFrame fr;
    fr.frame_idx = f;
    fr.timestamp_s = f * 0.05;
    fr.has_independent_labels = true;
    fr.visible_true_targets = {"R1", "R3", "B4"};

    // Ground truth vehicles: R1, R3, B4, plus transient decoy track
    radar::Point2d gt_r1{500.0 + 4.0 * std::min(f, 120), 450.0};
    radar::Point2d gt_r3{1100.0 + ((f > 110) ? 260.0 : 0.0), 1000.0};  // T12 jumps 260cm after occlusion
    radar::Point2d gt_b4{1600.0, 900.0};
    fr.gt_xy = {{"R1", gt_r1}, {"R3", gt_r3}, {"B4", gt_b4}};

    // 1. R1 (track 1): normal detections
    ReplayTrackObs r1_tr;
    r1_tr.track_id = 1;
    r1_tr.has_proj = true;
    r1_tr.proj_xy = gt_r1;
    r1_tr.committed_color = 'R';
    r1_tr.true_label = "R1";
    if (f <= 200) r1_tr.armors.push_back({"R1", 0.92, 'R', true});
    fr.tracks.push_back(r1_tr);

    // 2. Single-evidence decoy track 9 at frame 10 only -> empty afterwards (hijacks R3 under I0 when R3 occluded)
    if (f >= 10 && f <= 35) {
      ReplayTrackObs decoy;
      decoy.track_id = 9;
      decoy.has_proj = true;
      decoy.proj_xy = {2200.0, 300.0};
      decoy.committed_color = 'R';
      decoy.true_label = "reject";
      if (f == 10) decoy.armors.push_back({"R3", 0.90, 'R', true});
      fr.tracks.push_back(decoy);
    }

    // 3. R3 (track 2 frames 1..60, disappears frames 61..110, recreated as track 12 frames 111..220 at +260cm)
    if (f <= 60) {
      ReplayTrackObs r3_tr;
      r3_tr.track_id = 2;
      r3_tr.has_proj = true;
      r3_tr.proj_xy = gt_r3;
      r3_tr.committed_color = 'R';
      r3_tr.true_label = "R3";
      if (f <= 30) r3_tr.armors.push_back({"R3", 0.90, 'R', true});
      fr.tracks.push_back(r3_tr);
    } else if (f >= 111) {
      ReplayTrackObs r3_new;
      r3_new.track_id = 12;
      r3_new.has_proj = true;
      r3_new.proj_xy = gt_r3;
      r3_new.committed_color = 'R';
      r3_new.true_label = "R3";
      r3_new.armors.push_back({"R3", 0.95, 'R', true});
      fr.tracks.push_back(r3_new);
    }

    // 4. Opposite-color crossing (track 3 = B4 committed 'B', gets transient noisy R3 frames 70..85 -> I3a/I3b gate)
    ReplayTrackObs b4_tr;
    b4_tr.track_id = 3;
    b4_tr.has_proj = true;
    b4_tr.proj_xy = gt_b4;
    b4_tr.committed_color = 'B';
    b4_tr.true_label = "B4";
    if (f < 70 || f > 85) {
      b4_tr.armors.push_back({"B4", 0.90, 'B', true});
    } else {
      b4_tr.armors.push_back({"R3", 0.92, 'R', true});
    }
    fr.tracks.push_back(b4_tr);

    frames.push_back(std::move(fr));
  }
  return frames;
}

// 14. Fail-first contract check on E1b evaluation metrics & standalone I4 variants.
bool test_14_identity_eval_metrics_contract() {
  auto vars = make_ablation_variants();
  bool has_i0_i4 = false, has_i3a_i4 = false;
  for (const auto& v : vars) {
    if (v.name == "I0+I4") has_i0_i4 = true;
    if (v.name == "I1+I2+I3a+I4") has_i3a_i4 = true;
  }
  if (!check(has_i0_i4 && has_i3a_i4, "ablation matrix must include I0+I4 and I1+I2+I3a+I4 without I3b")) {
    return false;
  }

  // Case A: Near-car swap (<160cm apart): R1 GT=(500,500), R3 GT=(600,500) -> swapped!
  auto build_swap_frames = [](bool with_labels) {
    std::vector<ReplayFrame> swap_frames;
    for (int f = 1; f <= 10; ++f) {
      ReplayFrame fr;
      fr.frame_idx = f;
      fr.timestamp_s = f * 0.05;
      fr.has_independent_labels = with_labels;
      fr.gt_xy = {{"R1", {500.0, 500.0}}, {"R3", {600.0, 500.0}}};
      ReplayTrackObs t1;
      t1.track_id = 1;
      t1.has_proj = true;
      t1.proj_xy = {500.0, 500.0};
      t1.committed_color = 'R';
      if (with_labels) t1.true_label = "R1";
      t1.armors.push_back({"R3", 0.90, 'R', true});
      ReplayTrackObs t2;
      t2.track_id = 2;
      t2.has_proj = true;
      t2.proj_xy = {600.0, 500.0};
      t2.committed_color = 'R';
      if (with_labels) t2.true_label = "R3";
      t2.armors.push_back({"R1", 0.90, 'R', true});
      fr.tracks = {t1, t2};
      swap_frames.push_back(std::move(fr));
    }
    return swap_frames;
  };

  auto r_unlabeled = evaluate_variant_on_frames("I0", vars[0].opts, build_swap_frames(false), {"R1", "R3"});
  if (!check(!r_unlabeled.contains("identity_accuracy") &&
                 r_unlabeled.contains("position_anomaly_diag") &&
                 r_unlabeled.at("true_identity_accuracy").is_null(),
             "unlabeled sequence must never claim true identity_accuracy; must use position_anomaly_diag")) {
    return false;
  }

  auto r_labeled_swap = evaluate_variant_on_frames("I0", vars[0].opts, build_swap_frames(true), {"R1", "R3"});
  if (!check(std::abs(r_labeled_swap.at("true_identity_accuracy").get<double>() - 0.0) < 1e-6,
             "near-car swap with independent labels must report 0% true_identity_accuracy even when err < 160cm")) {
    return false;
  }
  if (!check(std::abs(r_labeled_swap.at("position_anomaly_diag").at("pos_anom_ok_rate").get<double>() - 1.0) < 1e-6,
             "position anomaly proxy misses <160cm swap, proving why independent labels are required")) {
    return false;
  }

  // Case B: Correct identity with large >=160cm geometric error -> 100% identity accuracy, ge_160_count > 0
  std::vector<ReplayFrame> big_geom_frames;
  for (int f = 1; f <= 10; ++f) {
    ReplayFrame fr;
    fr.frame_idx = f;
    fr.timestamp_s = f * 0.05;
    fr.has_independent_labels = true;
    fr.gt_xy = {{"R1", {500.0, 500.0}}};
    ReplayTrackObs t1;
    t1.track_id = 1;
    t1.has_proj = true;
    t1.proj_xy = {720.0, 500.0};  // 220cm error >= 160cm
    t1.committed_color = 'R';
    t1.true_label = "R1";
    t1.armors.push_back({"R1", 0.90, 'R', true});
    fr.tracks = {t1};
    big_geom_frames.push_back(std::move(fr));
  }
  auto r_geom = evaluate_variant_on_frames("I0", vars[0].opts, big_geom_frames, {"R1"});
  if (!check(std::abs(r_geom.at("true_identity_accuracy").get<double>() - 1.0) < 1e-6 &&
                 r_geom.at("wrong_id_frames").get<int>() == 0 &&
                 r_geom.at("ge_160_count").get<int>() > 0,
             "correct ID with large >=160cm geometry error must score 100% identity accuracy")) {
    return false;
  }

  // Case C: Sustained 10-frame wrong bind on one track -> wrong_id_frames=8 (after confirm_hits=3), wrong_id_events=1, first_bind=1, true_rebind=0
  std::vector<ReplayFrame> sustained_wrong;
  for (int f = 1; f <= 12; ++f) {
    ReplayFrame fr;
    fr.frame_idx = f;
    fr.timestamp_s = f * 0.05;
    fr.has_independent_labels = true;
    fr.visible_true_targets = {"R1", "R7"};
    fr.gt_xy = {{"R1", {500.0, 500.0}}, {"R7", {500.0, 1000.0}}};
    ReplayTrackObs t9;
    t9.track_id = 9;
    t9.has_proj = true;
    t9.proj_xy = {500.0, 1000.0};
    t9.committed_color = 'R';
    t9.true_label = "R7";
    t9.armors.push_back({"R1", 0.90, 'R', true});
    fr.tracks = {t9};
    sustained_wrong.push_back(std::move(fr));
  }
  auto r_sust = evaluate_variant_on_frames("I0", vars[0].opts, sustained_wrong, {"R1", "R7"});
  if (!check(r_sust.at("wrong_id_frames").get<int>() == 10 &&
                 r_sust.at("wrong_id_events").get<int>() == 1 &&
                 r_sust.at("first_bind_error_events").get<int>() == 1 &&
                 r_sust.at("true_rebind_error_events").get<int>() == 0,
             "10 sustained wrong frames on one track must count 1 event (first_bind=1, true_rebind=0)")) {
    return false;
  }

  // Case D: First-bind error followed by rebinding onto a second wrong track -> first_bind=1, true_rebind=1, wrong_id_events=2
  std::vector<ReplayFrame> first_plus_rebind = sustained_wrong;
  for (int f = 13; f <= 20; ++f) {
    ReplayFrame fr;
    fr.frame_idx = f;
    fr.timestamp_s = f * 0.05;
    fr.has_independent_labels = true;
    fr.visible_true_targets = {"R1", "R3"};
    fr.gt_xy = {{"R1", {500.0, 500.0}}, {"R3", {900.0, 900.0}}};
    ReplayTrackObs t10;
    t10.track_id = 10;
    t10.has_proj = true;
    t10.proj_xy = {900.0, 900.0};
    t10.committed_color = 'R';
    t10.true_label = "R3";
    t10.armors.push_back({"R1", 0.92, 'R', true});
    fr.tracks = {t10};
    first_plus_rebind.push_back(std::move(fr));
  }
  auto r_reb = evaluate_variant_on_frames("I0", vars[0].opts, first_plus_rebind, {"R1", "R3", "R7"});
  if (!check(r_reb.at("first_bind_error_events").get<int>() == 1 &&
                 r_reb.at("true_rebind_error_events").get<int>() == 1 &&
                 r_reb.at("wrong_id_events").get<int>() == 2,
             "first-bind error + subsequent wrong track rebind must separate first_bind=1, true_rebind=1, events=2")) {
    return false;
  }
  return true;
}

std::vector<ReplayFrame> load_real_diag_and_gt(const std::string& diag_path,
                                               const std::string& gt_path,
                                               const std::string& labels_path = "") {
  std::map<std::pair<int, int>, std::tuple<std::string, bool, bool>> track_labels;
  bool has_labels_file = false;
  if (!labels_path.empty() && fs::is_regular_file(labels_path)) {
    has_labels_file = true;
    std::ifstream lfh(labels_path);
    std::string line;
    while (std::getline(lfh, line)) {
      if (line.empty()) continue;
      auto j = nlohmann::json::parse(line);
      int pseq = j.value("proc_seq", -1);
      if (pseq >= 0 && j.contains("tracks") && j["tracks"].is_object()) {
        for (auto it = j["tracks"].begin(); it != j["tracks"].end(); ++it) {
          int tid = std::stoi(it.key());
          const auto& val = it.value();
          track_labels[{pseq, tid}] = {
              val.value("true_label", ""),
              val.value("occluded", false),
              val.value("unjudgeable", true),
          };
        }
      }
    }
  }
  // Load GT samples keyed by target -> vector<(stamp_ns, Point2d)>
  std::map<std::string, std::vector<std::pair<int64_t, radar::Point2d>>> gt_series;
  {
    std::ifstream gfh(gt_path);
    std::string line;
    while (std::getline(gfh, line)) {
      if (line.empty()) continue;
      auto j = nlohmann::json::parse(line);
      std::string tgt = j.value("target", "");
      int64_t sn = j.value("stamp_ns", int64_t{-1});
      double x = j.value("x_cm", 0.0);
      double y = j.value("y_cm", 0.0);
      if (!tgt.empty() && sn >= 0) {
        gt_series[tgt].emplace_back(sn, radar::Point2d{x, y});
      }
    }
  }
  for (auto& [t, vec] : gt_series) {
    std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  }

  auto lookup_nearest_gt = [&](const std::string& t, int64_t stamp_ns) -> std::optional<radar::Point2d> {
    auto it = gt_series.find(t);
    if (it == gt_series.end() || it->second.empty()) return std::nullopt;
    const auto& vec = it->second;
    auto lb = std::lower_bound(vec.begin(), vec.end(), stamp_ns,
                               [](const auto& item, int64_t val) { return item.first < val; });
    const std::pair<int64_t, radar::Point2d>* best = nullptr;
    int64_t best_dt = std::numeric_limits<int64_t>::max();
    if (lb != vec.end() && std::abs(lb->first - stamp_ns) < best_dt) {
      best = &(*lb);
      best_dt = std::abs(lb->first - stamp_ns);
    }
    if (lb != vec.begin()) {
      auto prev = std::prev(lb);
      if (std::abs(prev->first - stamp_ns) < best_dt) {
        best = &(*prev);
        best_dt = std::abs(prev->first - stamp_ns);
      }
    }
    if (!best || best_dt > 120000000LL) return std::nullopt;  // <= 120ms alignment
    return best->second;
  };

  std::vector<ReplayFrame> frames;
  std::ifstream dfh(diag_path);
  std::string line;
  int idx = 0;
  while (std::getline(dfh, line)) {
    if (line.empty()) continue;
    auto j = nlohmann::json::parse(line);
    ++idx;
    ReplayFrame fr;
    fr.frame_idx = idx;
    int64_t stamp_ns = j.value("image_stamp_ns", int64_t{0});
    fr.timestamp_s = static_cast<double>(stamp_ns) * 1e-9;
    for (const auto& [tgt, _] : gt_series) {
      if (auto gpt = lookup_nearest_gt(tgt, stamp_ns)) {
        fr.gt_xy[tgt] = *gpt;
      }
    }
    if (j.contains("tracks") && j["tracks"].is_array()) {
      int proc_seq = j.value("proc_seq", idx);
      fr.has_independent_labels = has_labels_file;
      for (const auto& jt : j["tracks"]) {
        ReplayTrackObs rt;
        rt.track_id = jt.value("track_id", -1);
        if (has_labels_file) {
          auto lit = track_labels.find({proc_seq, rt.track_id});
          if (lit != track_labels.end()) {
            rt.true_label = std::get<0>(lit->second);
            rt.occluded = std::get<1>(lit->second);
            rt.unjudgeable = std::get<2>(lit->second);
          } else {
            rt.unjudgeable = true;
          }
        }
        std::string st_str = jt.value("state", "confirmed");
        if (st_str == "tentative") rt.state = radar::TrackState::TENTATIVE;
        else if (st_str == "lost") rt.state = radar::TrackState::LOST;
        else rt.state = radar::TrackState::CONFIRMED;
        rt.observed = jt.value("observed", false);
        rt.armor_queried = jt.value("armor_queried", false);
        if (jt.contains("raw_proj_referee_xy") && jt["raw_proj_referee_xy"].is_array() &&
            jt["raw_proj_referee_xy"].size() == 2) {
          rt.has_proj = true;
          rt.proj_xy.x = jt["raw_proj_referee_xy"][0].get<double>();
          rt.proj_xy.y = jt["raw_proj_referee_xy"][1].get<double>();
        }
        if (jt.contains("armors") && jt["armors"].is_array()) {
          for (const auto& ja : jt["armors"]) {
            ReplayArmorObs ao;
            ao.label = ja.value("resolved_label", "");
            ao.conf = ja.value("confidence", 0.0);
            std::string lc = ja.value("light_color", "");
            ao.color = lc.empty() ? '\0' : lc[0];
            ao.committed = ja.value("color_committed", true);
            if (ja.value("color_committed", false) && !ao.label.empty()) {
              rt.committed_color = ao.label[0];
            }
            rt.armors.push_back(std::move(ao));
          }
        }
        fr.tracks.push_back(std::move(rt));
      }
    }
    frames.push_back(std::move(fr));
  }
  return frames;
}

int run_ablation(const std::string& diag_path,
                 const std::string& gt_path,
                 const std::string& out_json,
                 const std::string& out_md,
                 const std::string& labels_path = "") {
  const auto variants = make_ablation_variants();
  const auto synth_frames = build_synthetic_stress_suite();
  const auto real_frames = load_real_diag_and_gt(diag_path, gt_path, labels_path);

  nlohmann::json report;
  report["schema"] = "uprising.radar.e1b_ablation.v2";
  report["synthetic_frames"] = synth_frames.size();
  report["real_frames"] = real_frames.size();
  report["real_has_independent_labels"] = !real_frames.empty() && real_frames[0].has_independent_labels;

  nlohmann::json synth_arr = nlohmann::json::array();
  nlohmann::json real_arr = nlohmann::json::array();
  for (const auto& v : variants) {
    synth_arr.push_back(evaluate_variant_on_frames(v.name, v.opts, synth_frames, {"R1", "R3", "B4"}));
    real_arr.push_back(evaluate_variant_on_frames(
        v.name, v.opts, real_frames, {"R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7"}));
  }
  report["synthetic_stress"] = synth_arr;
  report["real_sequence"] = real_arr;

  fs::create_directories(fs::path(out_json).parent_path());
  {
    std::ofstream fh(out_json);
    fh << report.dump(2) << "\n";
  }

  std::ostringstream md;
  md << "# Stage 3 E1b Deterministic Offline Ablation Report (8 Variants incl. Standalone I4)\n\n";
  md << "Same per-frame detections, projections, committed colors, timestamps, and GT across all 8 variants (I3b off by default).\n\n";
  auto append_table = [&](const std::string& title, const nlohmann::json& rows) {
    md << "## " << title << "\n\n";
    md << "| Variant | True ID Acc | Vis Correct Rate | Coverage | Wrong Frames (Events / 1st / Rebind) | PosAnom OK Rate (>=160cm) | Raw OOR | Bound Illegal | Mean Err (cm) | P95 (cm) | Avg us |\n";
    md << "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|\n";
    auto fmt_opt = [](const nlohmann::json& j, int prec) -> std::string {
      if (j.is_null()) return "null";
      std::ostringstream s;
      s << std::fixed << std::setprecision(prec) << j.get<double>();
      return s.str();
    };
    for (const auto& r : rows) {
      std::ostringstream evs;
      evs << r["wrong_id_frames"].get<int>() << " ("
          << r["wrong_id_events"].get<int>() << " / "
          << r["first_bind_error_events"].get<int>() << " / "
          << r["true_rebind_error_events"].get<int>() << ")";
      md << "| " << r["variant"].get<std::string>()
         << " | " << fmt_opt(r["true_identity_accuracy"], 4)
         << " | " << fmt_opt(r["visible_target_correct_rate"], 4)
         << " | " << std::fixed << std::setprecision(4) << r["coverage"].get<double>()
         << " | " << evs.str()
         << " | " << fmt_opt(r["position_anomaly_diag"]["pos_anom_ok_rate"], 4)
         << " (" << r["ge_160_count"].get<int>() << ")"
         << " | " << r["raw_out_of_roster_armors"].get<int>()
         << " | " << r["bound_illegal_frames"].get<int>()
         << " | " << std::setprecision(2) << r["mean_err_cm"].get<double>()
         << " | " << std::setprecision(2) << r["p95_err_cm"].get<double>()
         << " | " << std::setprecision(2) << r["avg_latency_us"].get<double>() << " |\n";
    }
    md << "\n";
  };
  append_table("Suite A: Controlled Synthetic Stress (220 frames, Independent Labels)", synth_arr);
  append_table("Suite B: Real Patrol Sequence", real_arr);

  {
    std::ofstream fh(out_md);
    fh << md.str();
  }
  std::cout << md.str();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if ((argc == 6 || argc == 7) && std::string(argv[1]) == "--replay-ablation") {
    std::string labels = (argc == 7) ? argv[6] : "";
    return run_ablation(argv[2], argv[3], argv[4], argv[5], labels);
  }

  struct Case {
    const char* name;
    bool (*fn)();
  };
  const Case cases[] = {
      {"e1b_01_single_evidence_plus_20_empty", test_01_single_evidence_plus_20_empty},
      {"e1b_02_multiple_armors_same_frame", test_02_multiple_armors_same_frame},
      {"e1b_03_same_color_crossing", test_03_same_color_crossing},
      {"e1b_04_opposite_color_crossing_color_gate", test_04_opposite_color_crossing_color_gate},
      {"e1b_05_short_occlusion_hold", test_05_short_occlusion_hold},
      {"e1b_06_long_loss_and_stale_evidence", test_06_long_loss_and_stale_evidence},
      {"e1b_07_scheduled_refresh_skip", test_07_scheduled_refresh_skip},
      {"e1b_08_car_box_empty_armors", test_08_car_box_empty_armors},
      {"e1b_09_duplicate_zero_dt_frame", test_09_duplicate_zero_dt_frame},
      {"e1b_10_track_recreation_and_motion_gate", test_10_track_recreation_and_motion_gate},
      {"e1b_11_identity_switch_and_filter_reset", test_11_identity_switch_and_filter_reset},
      {"e1b_12_camera_drop_and_recovery", test_12_camera_drop_and_recovery},
      {"e1b_13_sim_clock_reset", test_13_sim_clock_reset},
      {"e1b_14_identity_eval_metrics_contract", test_14_identity_eval_metrics_contract},
  };

  std::string filter = (argc >= 2) ? argv[1] : "";
  int matched = 0;
  for (const auto& c : cases) {
    if (!filter.empty() && filter != c.name) continue;
    ++matched;
    if (!c.fn()) {
      std::cerr << "[E1b FAILED] " << c.name << "\n";
      return 1;
    }
    std::cout << "[E1b PASS] " << c.name << "\n";
  }
  if (matched == 0) {
    std::cerr << "Unknown test case: " << filter << "\n";
    return 1;
  }
  return 0;
}
