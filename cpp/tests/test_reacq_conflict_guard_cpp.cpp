// Pure-shared unit tests for algorithm.identity.reacq_conflict_guard and evidence accounting.
#include "radar/tracker.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace radar;

bool g_failed = false;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    g_failed = true;
  }
}

VehicleTrackerOptions make_vt_opts(double suspicious_gap = 0.0) {
  VehicleTrackerOptions opts;
  opts.suspicious_reacq_lost_seconds = suspicious_gap;
  return opts;
}

IdentityOptions make_id_opts(bool guard_enabled) {
  IdentityOptions opts;
  opts.per_label_freshness = true;
  opts.release_stale_on_challenger = true;
  opts.revoke_unverified_reacq = true;
  opts.reset_filter_on_track_switch = true;
  opts.reacq_conflict_guard = guard_enabled;
  return opts;
}

ArmorEvidence make_ev(int tid, const std::string& lbl, double conf, bool committed = true, char light = 'R') {
  ArmorEvidence ev{};
  ev.track_id = tid;
  ev.label = lbl;
  ev.confidence = conf;
  ev.light_color = light;
  ev.color_committed = committed;
  return ev;
}

struct ProbeCase {
  const char* name;
  int gap;
  float car_conf;
  const char* new_label;
  int uncommitted;
  bool expect_old;
  int second_gap = 0;
  std::string old_label = "R1";
};

bool run_probe_case(const ProbeCase& tc, bool guard_enabled) {
  VehicleTracker tracker(0.18, 0.08, 2, 3.0, make_vt_opts(0.0));
  const bool is_switch = (tc.new_label[0] != '\0' && std::string(tc.new_label) != tc.old_label);
  IdentityManager ids({tc.old_label, is_switch ? std::string(tc.new_label) : "R4"},
                      0.85, 0.55, 0.12, 2, 5, make_id_opts(guard_enabled));
  const int first = 12 + tc.gap + 1;
  int old_cnt = 0;
  int other_cnt = 0;
  int observed = 0;
  int first_usable_seq = -1;
  int post_usable_stale_err = 0;
  int first_correct_offset = -1;
  bool was_confirmed = false;
  bool saw_filter_reset = false;
  bool saw_unique_slots = true;
  bool track_alive_always = true;

  for (int i = 1; i < first + 12 + tc.second_gap; ++i) {
    const double ts = i * 0.1;
    const bool warm = (i <= 12);
    const bool paused = (i >= first + 2 && i < first + 2 + tc.second_gap);
    const bool seen = warm || (i >= first && !paused);
    std::vector<CarDetection> dets;
    if (seen) {
      CarDetection det{};
      det.box = {100, 100, 210, 200};
      det.confidence = warm ? 0.85f : tc.car_conf;
      dets.push_back(det);
    }
    auto tracks = tracker.update(dets, ts);
    std::vector<int> decay;
    std::map<int, Point2d> positions;
    for (auto* tr : tracks) {
      if (tr->state != TrackState::CONFIRMED) continue;
      decay.push_back(tr->track_id);
      if (tr->observed) positions[tr->track_id] = {600.0, 500.0};
    }
    ids.begin_frame(decay, i);
    const bool emit_new = !warm && tc.new_label[0] != '\0';
    const bool committed_now = warm || observed >= tc.uncommitted;
    for (const auto& [tid, pos] : positions) {
      (void)pos;
      if (!warm && !emit_new) continue;
      auto res = ids.add_evidence(make_ev(tid, warm ? tc.old_label : tc.new_label, 0.82, committed_now), i, ts);
      check(res.accepted == committed_now, std::string(tc.name) + " add_evidence accepted mismatch");
      if (!committed_now) {
        check(res.reject_reason == "uncommitted_color", std::string(tc.name) + " uncommitted reason mismatch");
      }
      if (emit_new && committed_now && first_usable_seq < 0) first_usable_seq = i;
    }
    std::map<int, IdentityAssignDebug> dbg;
    auto assigned = ids.assign(tracks, positions, &dbg, nullptr, ts);
    std::set<int> used_tids;
    for (const auto& [lbl, tr] : assigned) {
      (void)lbl;
      if (!used_tids.insert(tr->track_id).second) saw_unique_slots = false;
    }
    for (const auto& [tid, d] : dbg) {
      (void)tid;
      if (d.filter_reset_triggered) saw_filter_reset = true;
    }
    auto measured = [&](const std::string& name) {
      auto it = assigned.find(name);
      return it != assigned.end() && positions.count(it->second->track_id) != 0;
    };
    if (i == 12) was_confirmed = measured(tc.old_label);
    if (i < first) continue;
    if (seen && positions.empty()) track_alive_always = false;
    observed += !positions.empty();
    const bool m_old = measured(tc.old_label);
    const bool m_new = is_switch && measured(tc.new_label);
    old_cnt += m_old;
    other_cnt += m_new;
    if (first_usable_seq >= 0 && i >= first_usable_seq && !tc.expect_old && m_old) {
      ++post_usable_stale_err;
    }
    const bool correct_now = tc.expect_old ? m_old : (is_switch ? m_new : !m_old);
    if (correct_now && first_correct_offset < 0 && !positions.empty()) {
      first_correct_offset = i - first;
    }
  }
  const bool require_new = is_switch;
  const bool pass = was_confirmed && track_alive_always && saw_unique_slots && observed == 12 &&
                    (tc.expect_old ? old_cnt == 12 : old_cnt == 0) &&
                    (require_new ? (other_cnt > 0 && post_usable_stale_err == 0) : other_cnt == 0);
  (void)saw_filter_reset;
  std::cout << (guard_enabled ? "guard " : "ca_h1 ") << tc.name
            << " observed=" << observed
            << " old=" << old_cnt << " new=" << other_cnt
            << " post_first_usable_stale_err=" << post_usable_stale_err
            << " first_correct_off=" << first_correct_offset
            << (pass ? " PASS\n" : " FAIL\n");
  return pass;
}

void test_six_probe_scenarios(bool guard_enabled) {
  std::vector<ProbeCase> cases = {
      {"weak_without_plate", 20, 0.095f, "", 0, false},
      {"strong_changed_plate", 24, 0.81f, "R4", 2, false},
      {"strong_changed_twice_lost", 24, 0.81f, "R4", 2, false, 3},
      {"strong_delayed_same_plate", 24, 0.81f, "R1", 2, true},
      {"strong_same_plate", 24, 0.81f, "R1", 0, true},
      {"brief_gap", 2, 0.81f, "", 0, true},
  };
  for (const auto& tc : cases) {
    check(run_probe_case(tc, guard_enabled), std::string("probe case failed: ") + tc.name);
  }
}

void test_edge_single_frame_misread_and_recovery() {
  for (int committed_misread = 0; committed_misread <= 1; ++committed_misread) {
    for (int recover_with_empty = 0; recover_with_empty <= 1; ++recover_with_empty) {
      VehicleTracker tracker(0.18, 0.08, 2, 3.0, make_vt_opts(0.0));
      IdentityManager ids({"R1", "R4"}, 0.85, 0.55, 0.12, 2, 5, make_id_opts(true));
      std::vector<CarDetection> dets;
      CarDetection d{};
      d.box = {100, 100, 210, 200};
      d.confidence = 0.85f;
      // Warm up R1 on frames 1..12, lose on 13..36 (2.4s gap).
      for (int i = 1; i <= 36; ++i) {
        dets.clear();
        if (i <= 12) dets.push_back(d);
        auto trs = tracker.update(dets, i * 0.1);
        std::vector<int> dec;
        std::map<int, Point2d> pos;
        for (auto* tr : trs) {
          if (tr->state != TrackState::CONFIRMED) continue;
          dec.push_back(tr->track_id);
          if (tr->observed) pos[tr->track_id] = {600.0, 500.0};
        }
        ids.begin_frame(dec, i);
        if (i <= 12) {
          for (const auto& [tid, _] : pos) ids.add_evidence(make_ev(tid, "R1", 0.85, true), i, i * 0.1);
        }
        ids.assign(trs, pos, nullptr, nullptr, i * 0.1);
      }
      // Frame 37: single misread R4.
      dets = {d};
      auto trs37 = tracker.update(dets, 3.7);
      std::vector<int> dec37;
      std::map<int, Point2d> pos37;
      for (auto* tr : trs37) {
        if (tr->state != TrackState::CONFIRMED) continue;
        dec37.push_back(tr->track_id);
        if (tr->observed) pos37[tr->track_id] = {600.0, 500.0};
      }
      check(pos37.size() == 1, "single_misread: track must stay alive geometrically");
      int tid = pos37.begin()->first;
      ids.begin_frame(dec37, 37);
      ids.add_evidence(make_ev(tid, "R4", 0.82, committed_misread == 1), 37, 3.7);
      std::map<int, IdentityAssignDebug> dbg37;
      auto a37 = ids.assign(trs37, pos37, &dbg37, nullptr, 3.7);
      check(a37.count("R1") == 0 && a37.count("R4") == 0, "single_misread: frame 37 must pause");
      check(dbg37[tid].conflict_paused, "single_misread: conflict_paused must be true");
      check(ids.was_conflict_paused(tid), "single_misread: was_conflict_paused must be true");
      check(dbg37[tid].confirmed_after == "R1", "single_misread: must NOT revoke R1 on 1st conflict");
      check(dbg37[tid].last_confirmed_label_evidence_frame == 12,
            "single_misread: confirmed label evidence frame must remain 12");
      check(std::abs(dbg37[tid].last_confirmed_label_age_s - 2.5) < 1e-6,
            "single_misread: confirmed label age must be 2.5s");

      // Frame 38: recovery (either empty or R1).
      auto trs38 = tracker.update(dets, 3.8);
      ids.begin_frame({tid}, 38);
      if (!recover_with_empty) {
        ids.add_evidence(make_ev(tid, "R1", 0.85, true), 38, 3.8);
      }
      std::map<int, IdentityAssignDebug> dbg38;
      auto a38 = ids.assign(trs38, {{tid, {600.0, 500.0}}}, &dbg38, nullptr, 3.8);
      check(a38.count("R1") == 1 && a38.count("R4") == 0, "single_misread: R1 must recover on frame 38");
      check(!dbg38[tid].conflict_paused, "single_misread: conflict_paused clears on frame 38");
      check(!dbg38[tid].filter_reset_triggered, "single_misread: true R1 recovery must not reset filter");
    }
  }
}

void test_edge_same_frame_duplicates_and_empty_followups() {
  VehicleTracker tracker(0.18, 0.08, 2, 3.0, make_vt_opts(0.0));
  IdentityManager ids({"R1", "R4"}, 0.85, 0.55, 0.12, 2, 5, make_id_opts(true));
  CarDetection d{};
  d.box = {100, 100, 210, 200};
  d.confidence = 0.85f;
  int tid = -1;
  for (int i = 1; i <= 36; ++i) {
    std::vector<CarDetection> dets;
    if (i <= 12) dets.push_back(d);
    auto trs = tracker.update(dets, i * 0.1);
    std::vector<int> dec;
    std::map<int, Point2d> pos;
    for (auto* tr : trs) {
      if (tr->state != TrackState::CONFIRMED) continue;
      tid = tr->track_id;
      dec.push_back(tid);
      if (tr->observed) pos[tid] = {600.0, 500.0};
    }
    ids.begin_frame(dec, i);
    if (i <= 12 && !pos.empty()) {
      ids.add_evidence(make_ev(tid, "R1", 0.85, true), i, i * 0.1);
      // Duplicate R1 on frame 12 must not extend beyond 1.2s.
      if (i == 12) ids.add_evidence(make_ev(tid, "R1", 0.85, true), i, i * 0.1);
    }
    ids.assign(trs, pos, nullptr, nullptr, i * 0.1);
  }
  // Frame 37: two committed R4 plates in SAME frame -> must count as 1 distinct frame (pause, NO revoke).
  auto trs37 = tracker.update({d}, 3.7);
  ids.begin_frame({tid}, 37);
  ids.add_evidence(make_ev(tid, "R4", 0.85, true), 37, 3.7);
  ids.add_evidence(make_ev(tid, "R4", 0.85, true), 37, 3.7);
  std::map<int, IdentityAssignDebug> dbg37;
  auto a37 = ids.assign(trs37, {{tid, {600.0, 500.0}}}, &dbg37, nullptr, 3.7);
  check(a37.empty(), "same_frame_dup: must pause on frame 37");
  check(dbg37[tid].confirmed_after == "R1", "same_frame_dup: 2 plates same frame must NOT revoke R1");

  // Frame 38: empty query follow-up must NOT advance conflict count or revoke R1.
  auto trs38 = tracker.update({d}, 3.8);
  ids.begin_frame({tid}, 38);
  std::map<int, IdentityAssignDebug> dbg38;
  auto a38 = ids.assign(trs38, {{tid, {600.0, 500.0}}}, &dbg38, nullptr, 3.8);
  check(a38.count("R1") == 1 && dbg38[tid].confirmed_after == "R1",
        "empty_followup: empty frame must not revoke R1");

  // Frame 39: 2nd DISTINCT committed R4 frame -> now revokes R1 and confirms R4!
  auto trs39 = tracker.update({d}, 3.9);
  ids.begin_frame({tid}, 39);
  ids.add_evidence(make_ev(tid, "R4", 0.85, true), 39, 3.9);
  std::map<int, IdentityAssignDebug> dbg39;
  auto a39 = ids.assign(trs39, {{tid, {600.0, 500.0}}}, &dbg39, nullptr, 3.9);
  check(a39.count("R4") == 1 && a39.count("R1") == 0,
        "same_frame_dup: 2nd distinct frame must switch to R4");
  check(dbg39[tid].confirmed_after == "R4", "same_frame_dup: confirmed_after must be R4");

  // Same frame duplicate at revoked boundary (R1 at frame 39) must be rejected.
  auto rev_res = ids.add_evidence(make_ev(tid, "R1", 0.90, true), 39, 3.9);
  check(!rev_res.accepted && rev_res.reject_reason == "revoked_boundary",
        "revoked_boundary: vote at revoke frame must be rejected");
}

void test_edge_neighbor_held_measurable_slot() {
  VehicleTracker tracker(0.18, 0.08, 2, 3.0, make_vt_opts(0.0));
  IdentityManager ids({"R1", "R4"}, 0.85, 0.55, 0.12, 2, 5, make_id_opts(true));
  CarDetection d1{{100, 100, 210, 200}, 0.85f};
  CarDetection d2{{500, 100, 610, 200}, 0.85f};
  for (int i = 1; i <= 36; ++i) {
    std::vector<CarDetection> dets;
    if (i <= 12) dets = {d1, d2};
    else dets = {d2};  // Track 1 lost; Track 2 stays alive holding R4.
    auto trs = tracker.update(dets, i * 0.1);
    std::vector<int> dec;
    std::map<int, Point2d> pos;
    for (auto* tr : trs) {
      if (tr->state != TrackState::CONFIRMED) continue;
      dec.push_back(tr->track_id);
      if (tr->observed) {
        pos[tr->track_id] = (tr->measurement_box().cx() < 300.0f) ? Point2d{600.0, 500.0} : Point2d{1400.0, 500.0};
      }
    }
    ids.begin_frame(dec, i);
    for (const auto& [tid, p] : pos) {
      ids.add_evidence(make_ev(tid, p.x < 1000.0 ? "R1" : "R4", 0.85, true), i, i * 0.1);
    }
    ids.assign(trs, pos, nullptr, nullptr, i * 0.1);
  }
  // Track 1 reappears on frames 37..38 showing R4 while Track 2 is still measurable on R4.
  for (int i = 37; i <= 38; ++i) {
    auto trs = tracker.update({d1, d2}, i * 0.1);
    std::vector<int> dec;
    std::map<int, Point2d> pos;
    int t1 = -1, t2 = -1;
    for (auto* tr : trs) {
      if (tr->state != TrackState::CONFIRMED) continue;
      dec.push_back(tr->track_id);
      if (tr->measurement_box().cx() < 300.0f) { t1 = tr->track_id; pos[t1] = {600.0, 500.0}; }
      else { t2 = tr->track_id; pos[t2] = {1400.0, 500.0}; }
    }
    ids.begin_frame(dec, i);
    ids.add_evidence(make_ev(t1, "R4", 0.85, true), i, i * 0.1);
    ids.add_evidence(make_ev(t2, "R4", 0.85, true), i, i * 0.1);
    auto a = ids.assign(trs, pos, nullptr, nullptr, i * 0.1);
    check(t1 >= 0 && t2 >= 0, "neighbor_slot: both tracks stay alive geometrically");
    check(a.count("R4") == 1 && a["R4"]->track_id == t2, "neighbor_slot: R4 must stay owned by measurable neighbor t2");
    check(a.count("R1") == 0, "neighbor_slot: stale R1 must not be emitted on t1");
    if (i == 38) {
      check(!ids.has_confirmed_identity(t1), "neighbor_slot: t1 stale R1 revoked without stealing R4");
    }
  }
}

void test_edge_out_of_roster_and_nonfinite_and_debug_parity() {
  VehicleTracker tracker(0.18, 0.08, 2, 3.0, make_vt_opts(0.0));
  IdentityManager ids_dbg({"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"}, 0.85, 0.55, 0.12, 2, 5, make_id_opts(true));
  IdentityManager ids_nodbg({"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"}, 0.85, 0.55, 0.12, 2, 5, make_id_opts(true));
  CarDetection d{{100, 100, 210, 200}, 0.85f};
  int tid = -1;
  for (int i = 1; i <= 36; ++i) {
    std::vector<CarDetection> dets;
    if (i <= 12) dets.push_back(d);
    auto trs = tracker.update(dets, i * 0.1);
    std::vector<int> dec;
    std::map<int, Point2d> pos;
    for (auto* tr : trs) {
      if (tr->state != TrackState::CONFIRMED) continue;
      tid = tr->track_id;
      dec.push_back(tid);
      if (tr->observed) pos[tid] = {600.0, 500.0};
    }
    ids_dbg.begin_frame(dec, i);
    ids_nodbg.begin_frame(dec, i);
    if (i <= 12 && !pos.empty()) {
      ids_dbg.add_evidence(make_ev(tid, "R1", 0.85, true), i, i * 0.1);
      ids_nodbg.add_evidence(make_ev(tid, "R1", 0.85, true), i, i * 0.1);
    }
    std::map<int, IdentityAssignDebug> dbg;
    ids_dbg.assign(trs, pos, &dbg, nullptr, i * 0.1);
    ids_nodbg.assign(trs, pos, nullptr, nullptr, i * 0.1);
  }
  auto trs37 = tracker.update({d}, 3.7);
  ids_dbg.begin_frame({tid}, 37);
  ids_nodbg.begin_frame({tid}, 37);
  auto r_nan = ids_dbg.add_evidence(make_ev(tid, "R4", std::numeric_limits<double>::quiet_NaN(), true), 37, 3.7);
  check(!r_nan.accepted && r_nan.reject_reason == "nonfinite_conf", "nonfinite_conf rejected");
  auto r_oor1 = ids_dbg.add_evidence(make_ev(tid, "R5", 0.90, true), 37, 3.7);
  auto r_oor2 = ids_dbg.add_evidence(make_ev(tid, "R2", 0.90, false), 37, 3.7);
  check(!r_oor1.accepted && r_oor1.reject_reason == "not_in_roster", "R5 rejected as not_in_roster");
  check(!r_oor2.accepted && r_oor2.reject_reason == "not_in_roster", "R2 rejected as not_in_roster");
  std::map<int, IdentityAssignDebug> dbg37;
  auto a_dbg = ids_dbg.assign(trs37, {{tid, {600.0, 500.0}}}, &dbg37, nullptr, 3.7);
  auto a_nodbg = ids_nodbg.assign(trs37, {{tid, {600.0, 500.0}}}, nullptr, nullptr, 3.7);
  check(a_dbg.count("R1") == 1 && a_nodbg.count("R1") == 1, "OOR labels must not pause R1");
  check(!dbg37[tid].conflict_paused && !ids_nodbg.was_conflict_paused(tid), "OOR must not set conflict_paused");

  // Uncommitted in-roster conflict must match with and without out_debug.
  auto trs38 = tracker.update({d}, 3.8);
  ids_dbg.begin_frame({tid}, 38);
  ids_nodbg.begin_frame({tid}, 38);
  ids_dbg.add_evidence(make_ev(tid, "R4", 0.85, false), 38, 3.8);
  ids_nodbg.add_evidence(make_ev(tid, "R4", 0.85, false), 38, 3.8);
  std::map<int, IdentityAssignDebug> dbg38;
  auto b_dbg = ids_dbg.assign(trs38, {{tid, {600.0, 500.0}}}, &dbg38, nullptr, 3.8);
  auto b_nodbg = ids_nodbg.assign(trs38, {{tid, {600.0, 500.0}}}, nullptr, nullptr, 3.8);
  check(b_dbg.empty() && b_nodbg.empty(), "debug on/off parity on pause");
  check(dbg38[tid].conflict_paused == ids_nodbg.was_conflict_paused(tid) && ids_nodbg.was_conflict_paused(tid),
        "was_conflict_paused parity with debug off");
}

void test_edge_clock_rollback_and_reset_and_swaps() {
  // Clock rollback must not trigger spurious stale conflict pause/revoke.
  {
    VehicleTracker tracker(0.18, 0.08, 2, 3.0, make_vt_opts(0.0));
    IdentityManager ids({"B3", "B7"}, 0.85, 0.55, 0.12, 2, 5, make_id_opts(true));
    CarDetection d{{100, 100, 210, 200}, 0.85f};
    int tid = -1;
    for (int i = 1; i <= 5; ++i) {
      auto trs = tracker.update({d}, 10.0 + i * 0.1);
      std::vector<int> dec;
      std::map<int, Point2d> pos;
      for (auto* tr : trs) {
        if (tr->state != TrackState::CONFIRMED) continue;
        tid = tr->track_id;
        dec.push_back(tid);
        pos[tid] = {800.0, 600.0};
      }
      ids.begin_frame(dec, i);
      if (!pos.empty()) ids.add_evidence(make_ev(tid, "B3", 0.85, true, 'B'), i, 10.0 + i * 0.1);
      ids.assign(trs, pos, nullptr, nullptr, 10.0 + i * 0.1);
    }
    // Timestamp jumps backward to 2.0 (< 10.5) -> label_age_exceeds must return false.
    auto trs6 = tracker.update({d}, 2.0);
    ids.begin_frame({tid}, 6);
    ids.add_evidence(make_ev(tid, "B7", 0.85, false, 'B'), 6, 2.0);
    auto a6 = ids.assign(trs6, {{tid, {800.0, 600.0}}}, nullptr, nullptr, 2.0);
    check(a6.count("B3") == 1 && !ids.was_conflict_paused(tid), "clock rollback must not pause B3");
    ids.reset();
    check(!ids.has_confirmed_identity(tid) && !ids.was_conflict_paused(tid), "reset clears all state");
  }

  // Red/Blue & digit swap matrix (B3->B7, R4->R1, B1->B4) including prior neighbor slot owner filter reset.
  for (const auto& [old_l, new_l, light] : std::vector<std::tuple<std::string, std::string, char>>{
           {"B3", "B7", 'B'}, {"R4", "R1", 'R'}, {"B1", "B4", 'B'}}) {
    VehicleTracker tracker(0.18, 0.08, 2, 3.0, make_vt_opts(0.0));
    IdentityManager ids({"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"}, 0.85, 0.55, 0.12, 2, 5, make_id_opts(true));
    CarDetection d1{{100, 100, 210, 200}, 0.85f};
    CarDetection d2{{500, 100, 610, 200}, 0.85f};
    int tid1 = -1;
    bool switched_reset = false;
    bool reset_pos_exact = false;
    for (int i = 1; i <= 42; ++i) {
      const double ts = i * 0.1;
      std::vector<CarDetection> dets;
      if (i <= 6) { dets = {d1, d2}; }
      else if (i <= 12 || i >= 37) { dets = {d1}; }
      auto trs = tracker.update(dets, ts);
      std::vector<int> dec;
      std::map<int, Point2d> pos;
      for (auto* tr : trs) {
        if (tr->state != TrackState::CONFIRMED) continue;
        dec.push_back(tr->track_id);
        if (!tr->observed) continue;
        if (tr->measurement_box().cx() < 300.0f) {
          tid1 = tr->track_id;
          pos[tid1] = (i <= 12) ? Point2d{500.0, 500.0} : Point2d{900.0, 500.0};
        } else {
          pos[tr->track_id] = {1600.0, 1000.0};
        }
      }
      ids.begin_frame(dec, i);
      for (const auto& [tid, p] : pos) {
        if (p.x > 1200.0) {
          ids.add_evidence(make_ev(tid, new_l, 0.85, true, light), i, ts);
        } else if (i <= 12) {
          ids.add_evidence(make_ev(tid, old_l, 0.85, true, light), i, ts);
        } else if (i >= 37) {
          ids.add_evidence(make_ev(tid, new_l, 0.85, i >= 39, light), i, ts);
        }
      }
      std::map<int, IdentityAssignDebug> dbg;
      auto a = ids.assign(trs, pos, &dbg, nullptr, ts);
      for (auto& [sname, slot] : ids.slots()) {
        auto it = a.find(sname);
        if (it != a.end() && pos.count(it->second->track_id)) {
          const Point2d fpos = slot.world_filter.update(pos.at(it->second->track_id), ts);
          slot.last_measured_time = ts;
          if (i == 40 && sname == new_l) {
            reset_pos_exact = (std::hypot(fpos.x - 900.0, fpos.y - 500.0) < 1e-3);
          }
        }
      }
      if (i >= 37 && i <= 39) {
        check(a.count(old_l) == 0, old_l + "->" + new_l + ": old label must not emit during conflict");
      }
      if (i >= 40) {
        check(a.count(new_l) == 1 && a.count(old_l) == 0, old_l + "->" + new_l + ": new label must emit");
      }
      if (tid1 >= 0 && dbg.count(tid1) && dbg[tid1].filter_reset_triggered) {
        switched_reset = true;
      }
    }
    check(switched_reset, old_l + "->" + new_l + ": filter reset should trigger on track switch/gap");
    check(reset_pos_exact, old_l + "->" + new_l + ": filter position must reset cleanly to new track");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "guard";
  if (argc >= 3 && std::string(argv[1]) == "--mode") mode = argv[2];
  if (mode == "ca_h1") {
    test_six_probe_scenarios(false);
  } else if (mode == "guard") {
    test_six_probe_scenarios(true);
    test_edge_single_frame_misread_and_recovery();
    test_edge_same_frame_duplicates_and_empty_followups();
    test_edge_neighbor_held_measurable_slot();
    test_edge_out_of_roster_and_nonfinite_and_debug_parity();
    test_edge_clock_rollback_and_reset_and_swaps();
  } else {
    std::cerr << "Unknown mode: " << mode << "\n";
    return 2;
  }
  if (g_failed) {
    std::cerr << "test_reacq_conflict_guard_cpp FAILED (mode=" << mode << ")\n";
    return 1;
  }
  std::cout << "test_reacq_conflict_guard_cpp PASSED (mode=" << mode << ")\n";
  return 0;
}
