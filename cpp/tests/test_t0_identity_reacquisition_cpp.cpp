// T0 fail-first & protection suite for lost low-conf reacquisition, per-label freshness,
// and stale-holder challenger takeover. Uses ONLY existing symbols at baseline so failures
// expose true behavioral bugs (never missing-symbol compile errors).
// Optional CLI flag --mode baseline|enabled lets T0 run against unmodified baseline and T1
// verify both default-OFF parity and opt-IN fixes.
#include "radar/tracker.hpp"

#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace radar;

namespace {

int g_failures = 0;

bool check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
  return cond;
}

ArmorEvidence make_ev(int tid, const std::string& lbl, double conf = 0.90, bool committed = true, char lc = '\0') {
  ArmorEvidence ev{};
  ev.track_id = tid;
  ev.label = lbl;
  ev.confidence = conf;
  ev.color_committed = committed;
  ev.light_color = lc ? lc : lbl[0];
  return ev;
}

std::vector<std::string> roster() {
  return {"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"};
}

// Failing Case A:
// Track A confirms target L with high-conf car + armor, then disappears (LOST) for 2.3 s,
// then reacquires a low-conf box with NO armor for 20 frames while Track B (high-conf)
// supplies fresh color-committed L armor evidence every frame.
// Parameterized across swapped sides, numbers, detection order, track ID order, and
// both competition [0.10, 0.30) and simulation [0.08, 0.18) low-conf bands.
void test_low_conf_lost_reacq_starves_challenger(bool enabled_fix) {
  struct Scenario {
    std::string name;
    std::string label;
    double high_thr;
    double low_thr;
    float low_det_conf;
    bool swap_det_order;
    bool create_b_first;
  };
  const std::vector<Scenario> scenarios = {
      {"comp_R1_normal", "R1", 0.30, 0.10, 0.12f, false, false},
      {"comp_B1_swapped_side", "B1", 0.30, 0.10, 0.12f, true, false},
      {"comp_R3_swapped_num", "R3", 0.30, 0.10, 0.15f, false, true},
      {"comp_B7_swapped_all", "B7", 0.30, 0.10, 0.11f, true, true},
      {"sim_R1_band", "R1", 0.18, 0.08, 0.095f, false, false},
      {"sim_B4_band_swapped", "B4", 0.18, 0.08, 0.090f, true, true},
  };

  for (const auto& sc : scenarios) {
    IdentityOptions id_opts;
#ifdef RM27_HAS_T1_IDENTITY_OPTIONS
    VehicleTrackerOptions vt_opts;
    if (enabled_fix) {
      vt_opts.restrict_lost_low_conf_reacq = true;
      vt_opts.max_lost_low_reacq_seconds = 0.6;
      vt_opts.lost_low_reacq_max_cost = 0.55;
      vt_opts.suspicious_reacq_lost_seconds = 0.8;
      id_opts.per_label_freshness = true;
      id_opts.release_stale_on_challenger = true;
      id_opts.challenger_holder_stale_s = 1.5;
      id_opts.challenger_max_age_s = 0.6;
      id_opts.challenger_min_frames = 1;
      id_opts.challenger_min_score = 0.45;
      id_opts.revoke_unverified_reacq = true;
      id_opts.max_unverified_low_conf_frames = 3;
      id_opts.reacq_stale_evidence_s = 1.0;
      id_opts.reset_filter_on_track_switch = true;
    }
    VehicleTracker tracker(sc.high_thr, sc.low_thr, 2, 3.0, vt_opts);
#else
    (void)enabled_fix;
    VehicleTracker tracker(sc.high_thr, sc.low_thr, 2, 3.0);
#endif
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, id_opts);

    const Box box_a{100.f, 100.f, 200.f, 200.f};
    const Box box_b{600.f, 100.f, 700.f, 200.f};
    const Box box_a_low{118.f, 108.f, 218.f, 208.f};  // Slight shift, still matches LOST Track A

    auto step_frame = [&](int seq, double ts, const std::vector<CarDetection>& dets,
                          const std::vector<std::pair<Box, std::string>>& armor_hints) {
      auto tracks = tracker.update(dets, ts);
      std::vector<int> decay;
      std::map<int, Point2d> pos;
      std::map<int, char> ccols;
      for (VehicleTrack* tr : tracks) {
        if (tr->state == TrackState::CONFIRMED) decay.push_back(tr->track_id);
        if (tr->observed) {
          pos[tr->track_id] = Point2d{static_cast<double>(tr->measurement_box().cx()),
                                      static_cast<double>(tr->measurement_box().cy())};
        }
      }
      ids.begin_frame(decay, seq);
      for (const auto& [abox, lbl] : armor_hints) {
        int best_tid = -1;
        double best_iou = 0.0;
        for (VehicleTrack* tr : tracks) {
          if (!tr->observed) continue;
          double iou = box_iou(tr->measurement_box(), abox);
          if (iou > best_iou) {
            best_iou = iou;
            best_tid = tr->track_id;
          }
        }
        if (best_tid >= 0) {
          ids.add_evidence(make_ev(best_tid, lbl, 0.90), seq, ts);
          ccols[best_tid] = lbl[0];
        }
      }
      auto assigned = ids.assign(tracks, pos, nullptr, &ccols, ts);
      // Uniqueness invariant: no two roles may share the same track_id in one frame.
      std::set<int> used_tids;
      for (const auto& [name, tr] : assigned) {
        check(used_tids.insert(tr->track_id).second,
              sc.name + " frame " + std::to_string(seq) + " duplicate track ownership for " + name);
      }
      return std::make_pair(tracks, assigned);
    };

    int seq = 0;
    double ts = 1.0;
    const double dt = 0.25;  // ~4 Hz matching R4 Gazebo patrol cadence

    // Optionally pre-create Track B (with unrelated high-conf detection far away) first to swap track IDs
    int tid_a = -1, tid_b = -1;
    for (int f = 0; f < 4; ++f) {
      ++seq;
      ts += dt;
      std::vector<CarDetection> dets;
      std::vector<std::pair<Box, std::string>> evs;
      if (sc.create_b_first && f == 0) {
        dets.push_back(CarDetection{box_b, 0.90f});
      } else {
        if (sc.swap_det_order) {
          if (sc.create_b_first) dets.push_back(CarDetection{box_b, 0.90f});
          dets.push_back(CarDetection{box_a, 0.90f});
        } else {
          dets.push_back(CarDetection{box_a, 0.90f});
          if (sc.create_b_first) dets.push_back(CarDetection{box_b, 0.90f});
        }
        evs.push_back({box_a, sc.label});
      }
      auto [tracks, assigned] = step_frame(seq, ts, dets, evs);
      for (VehicleTrack* tr : tracks) {
        if (tr->observed && box_iou(tr->measurement_box(), box_a) > 0.5) tid_a = tr->track_id;
        if (tr->observed && box_iou(tr->measurement_box(), box_b) > 0.5) tid_b = tr->track_id;
      }
    }
    check(tid_a >= 0, sc.name + " Track A created");
    // Ensure Track A owns sc.label before drop
    auto check_pre = step_frame(++seq, (ts += dt), {CarDetection{box_a, 0.90f}}, {{box_a, sc.label}});
    check(check_pre.second.count(sc.label) && check_pre.second.at(sc.label)->track_id == tid_a,
          sc.name + " Track A confirmed " + sc.label + " before LOST");

    // Drop Track A to LOST for 2.3 s (9 frames at 0.255 s step -> 2.295 s, within 3.0 s remove_seconds)
    for (int f = 0; f < 9; ++f) {
      ++seq;
      ts += 0.255;
      step_frame(seq, ts, {}, {});
    }

    // Reacquire Track A with low-conf box & NO armor while Track B (high-conf) provides fresh L armor
    int takeover_frame = -1;
    int holder_a_frames = 0;
    for (int f = 0; f < 20; ++f) {
      ++seq;
      ts += 0.25;
      std::vector<CarDetection> dets;
      if (sc.swap_det_order) {
        dets = {CarDetection{box_b, 0.90f}, CarDetection{box_a_low, sc.low_det_conf}};
      } else {
        dets = {CarDetection{box_a_low, sc.low_det_conf}, CarDetection{box_b, 0.90f}};
      }
      auto [tracks, assigned] = step_frame(seq, ts, dets, {{box_b, sc.label}});
      for (VehicleTrack* tr : tracks) {
        if (tr->observed && box_iou(tr->measurement_box(), box_b) > 0.5) tid_b = tr->track_id;
      }
      if (auto it = assigned.find(sc.label); it != assigned.end()) {
        if (it->second->track_id == tid_a) ++holder_a_frames;
        if (it->second->track_id == tid_b && takeover_frame < 0) takeover_frame = f + 1;
      }
    }
    check(takeover_frame > 0 && takeover_frame <= 6,
          sc.name + " expected challenger Track B to take over " + sc.label +
              " within 6 frames (got takeover=" + std::to_string(takeover_frame) +
              ", stale_holder_A_frames=" + std::to_string(holder_a_frames) + ")");
  }
}

// Failing Case B:
// Wrong-label evidence (R4) must NOT refresh confirmed label (R1) freshness timer.
void test_wrong_label_does_not_refresh_confirmed_age(bool enabled_fix) {
  IdentityOptions opts;
  opts.stale_label_timeout_s = 2.0;
#ifdef RM27_HAS_T1_IDENTITY_OPTIONS
  if (enabled_fix) {
    opts.per_label_freshness = true;
  }
#endif
  IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, opts);
  VehicleTrack tr;
  tr.track_id = 1;
  tr.state = TrackState::CONFIRMED;
  tr.observed = true;
  std::map<int, Point2d> pos{{1, Point2d{500.0, 500.0}}};

  // Confirm R1 at t=1.0 and t=1.2
  ids.begin_frame({1}, 1);
  ids.add_evidence(make_ev(1, "R1", 0.95), 1, 1.0);
  ids.assign({&tr}, pos, nullptr, nullptr, 1.0);
  ids.begin_frame({1}, 2);
  ids.add_evidence(make_ev(1, "R1", 0.95), 2, 1.2);
  auto a2 = ids.assign({&tr}, pos, nullptr, nullptr, 1.2);
  check(a2.count("R1") == 1, "R1 confirmed at t=1.2");

  // Feed wrong-label R4 evidence at t=2.5 (1.3s after R1)
  ids.begin_frame({1}, 3);
  ids.add_evidence(make_ev(1, "R4", 0.25), 3, 2.5);
  ids.assign({&tr}, pos, nullptr, nullptr, 2.5);

  // At t=3.5, R1 age is 2.3s (> 2.0s timeout), even though R4 was seen 1.0s ago.
  ids.begin_frame({1}, 4);
  auto a4 = ids.assign({&tr}, pos, nullptr, nullptr, 3.5);
  check(a4.count("R1") == 0,
        "wrong_label_refresh: R1 age=2.3s > timeout=2.0s must expire despite R4 at t=2.5s");
}

// Reverse / Protection Cases (must pass both before and after T1)
void test_protection_cases(bool enabled_fix) {
  IdentityOptions opts;
#ifdef RM27_HAS_T1_IDENTITY_OPTIONS
  if (enabled_fix) {
    opts.per_label_freshness = true;
    opts.release_stale_on_challenger = true;
    opts.challenger_holder_stale_s = 1.5;
    opts.challenger_max_age_s = 0.6;
    opts.revoke_unverified_reacq = true;
    opts.reset_filter_on_track_switch = true;
    opts.gate_color_conflict = true;
  }
#else
  opts.gate_color_conflict = true;
#endif
  // 1. Short occlusion (0.4s, 2 misses) + high-conf recovery keeps L continuously without challenger
  {
    VehicleTracker tracker(0.30, 0.10, 2, 3.0);
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, opts);
    Box ba{100.f, 100.f, 200.f, 200.f};
    double t = 0.0;
    int tid = -1;
    for (int f = 1; f <= 3; ++f) {
      t += 0.2;
      auto trs = tracker.update({CarDetection{ba, 0.9f}}, t);
      ids.begin_frame({trs[0]->track_id}, f);
      ids.add_evidence(make_ev(trs[0]->track_id, "R1", 0.9), f, t);
      ids.assign(trs, {{trs[0]->track_id, {500, 500}}}, nullptr, nullptr, t);
      tid = trs[0]->track_id;
    }
    // 2 missed frames (0.4s)
    for (int f = 4; f <= 5; ++f) {
      t += 0.2;
      auto trs = tracker.update({}, t);
      ids.begin_frame({tid}, f);
      ids.assign(trs, {}, nullptr, nullptr, t);
    }
    t += 0.2;
    auto trs = tracker.update({CarDetection{ba, 0.9f}}, t);
    ids.begin_frame({tid}, 6);
    auto res = ids.assign(trs, {{tid, {500, 500}}}, nullptr, nullptr, t);
    check(res.count("R1") == 1 && res.at("R1")->track_id == tid,
          "protect_short_occlusion: high-conf recovery keeps R1");
  }

  // 2. Uncontested reliable high-conf car with intermittent armor invisibility (5.0s, no challenger)
  {
    VehicleTracker tracker(0.30, 0.10, 2, 3.0);
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, opts);
    Box ba{100.f, 100.f, 200.f, 200.f};
    double t = 0.0;
    int tid = -1;
    for (int f = 1; f <= 3; ++f) {
      t += 0.2;
      auto trs = tracker.update({CarDetection{ba, 0.9f}}, t);
      tid = trs[0]->track_id;
      ids.begin_frame({tid}, f);
      ids.add_evidence(make_ev(tid, "B3", 0.9), f, t);
      ids.assign(trs, {{tid, {1200, 600}}}, nullptr, nullptr, t);
    }
    bool kept_all = true;
    for (int f = 4; f <= 28; ++f) {
      t += 0.2;  // 5.0 s without armor, reliable high-conf car box, no challenger
      auto trs = tracker.update({CarDetection{ba, 0.9f}}, t);
      ids.begin_frame({tid}, f);
      auto res = ids.assign(trs, {{tid, {1200, 600}}}, nullptr, nullptr, t);
      if (res.count("B3") != 1 || res.at("B3")->track_id != tid) kept_all = false;
    }
    check(kept_all, "protect_uncontested_reliable_car: keeps B3 for 5s without challenger");
  }

  // 3. ROI not scheduled (omitted from decay_ids) vs queried-empty (included)
  {
    IdentityManager ids(roster(), 0.50, 0.55, 0.12, 2, 5, opts);
    VehicleTrack tr;
    tr.track_id = 1;
    tr.state = TrackState::CONFIRMED;
    ids.begin_frame({1}, 1);
    ids.add_evidence(make_ev(1, "R4", 0.8), 1, 1.0);
    std::map<int, IdentityAssignDebug> dbg1, dbg2;
    ids.assign({&tr}, {{1, {500, 500}}}, &dbg1, nullptr, 1.0);
    double ev_before = dbg1[1].total_evidence;
    ids.begin_frame({}, 2);  // NOT scheduled
    ids.assign({&tr}, {{1, {500, 500}}}, &dbg2, nullptr, 1.2);
    check(std::abs(dbg2[1].total_evidence - ev_before) < 1e-9,
          "protect_unscheduled_roi: evidence does not decay when omitted from decay_ids");
    ids.begin_frame({1}, 3);  // Queried empty
    ids.assign({&tr}, {{1, {500, 500}}}, &dbg2, nullptr, 1.4);
    check(dbg2[1].total_evidence < ev_before,
          "protect_queried_empty_roi: evidence decays when in decay_ids");
  }

  // 4. Wrong color blocked by color gate; single wrong-digit glitch does not overwrite; multi armor <=1 hit/frame
  {
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, opts);
    VehicleTrack tr;
    tr.track_id = 1;
    tr.state = TrackState::CONFIRMED;
    // Two same-label armors in one frame must count at most 1 confirmation hit (confirm_hits=2)
    ids.begin_frame({1}, 1);
    ids.add_evidence(make_ev(1, "R1", 0.9), 1, 1.0);
    ids.add_evidence(make_ev(1, "R1", 0.9), 1, 1.0);
    std::map<int, char> ccol{{1, 'R'}};
    auto a1 = ids.assign({&tr}, {{1, {500, 500}}}, nullptr, &ccol, 1.0);
    check(a1.count("R1") == 0, "protect_multi_armor_single_frame: cannot confirm in 1 frame");
    ids.begin_frame({1}, 2);
    ids.add_evidence(make_ev(1, "R1", 0.9), 2, 1.2);
    auto a2 = ids.assign({&tr}, {{1, {500, 500}}}, nullptr, &ccol, 1.2);
    check(a2.count("R1") == 1, "protect_multi_armor_single_frame: confirms on frame 2");
    // Single wrong-digit glitch
    ids.begin_frame({1}, 3);
    ids.add_evidence(make_ev(1, "R4", 0.6), 3, 1.4);
    auto a3 = ids.assign({&tr}, {{1, {500, 500}}}, nullptr, &ccol, 1.4);
    check(a3.count("R1") == 1, "protect_single_wrong_digit_glitch: retains R1");
    // Wrong color gate
    std::map<int, char> blue_col{{1, 'B'}};
    auto a4 = ids.assign({&tr}, {{1, {500, 500}}}, nullptr, &blue_col, 1.6);
    check(a4.count("R1") == 0, "protect_wrong_color_gate: blocks R1 when color_committed=B");
  }

  // 5. Empty field, duplicate zero-dt frame, clock rollback, exact timeout boundary (dt == T vs dt > T)
  {
    IdentityOptions topts = opts;
    topts.stale_label_timeout_s = 1.0;
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, topts);
    auto empty = ids.assign({}, {}, nullptr, nullptr, 1.0);
    check(empty.empty(), "protect_empty_field: returns empty assignments");

    VehicleTrack tr;
    tr.track_id = 1;
    tr.state = TrackState::CONFIRMED;
    ids.begin_frame({1}, 1);
    ids.add_evidence(make_ev(1, "B1", 0.9), 1, 2.0);
    ids.assign({&tr}, {{1, {2000, 500}}}, nullptr, nullptr, 2.0);
    ids.begin_frame({1}, 2);
    ids.add_evidence(make_ev(1, "B1", 0.9), 2, 2.0);  // duplicate zero-dt
    auto at_eq = ids.assign({&tr}, {{1, {2000, 500}}}, nullptr, nullptr, 3.0);  // dt == 1.0
    check(at_eq.count("B1") == 1, "protect_timeout_exact_boundary: dt == timeout stays valid");
    auto after_eq = ids.assign({&tr}, {{1, {2000, 500}}}, nullptr, nullptr, 3.001);  // dt > 1.0
    check(after_eq.count("B1") == 0, "protect_timeout_after_boundary: dt > timeout expires");
  }

  // 6. Different FPS (10 Hz vs 30 Hz) time-based timeout consistency
  {
    for (double fps : {10.0, 30.0}) {
      IdentityOptions topts = opts;
      topts.stale_label_timeout_s = 1.0;
      IdentityManager ids(roster(), 0.95, 0.55, 0.12, 2, 5, topts);
      VehicleTrack tr;
      tr.track_id = 1;
      tr.state = TrackState::CONFIRMED;
      const double step = 1.0 / fps;
      ids.begin_frame({1}, 1);
      ids.add_evidence(make_ev(1, "R7", 0.9), 1, 1.0);
      ids.assign({&tr}, {{1, {500, 900}}}, nullptr, nullptr, 1.0);
      ids.begin_frame({1}, 2);
      ids.add_evidence(make_ev(1, "R7", 0.9), 2, 1.0 + step);
      auto ok = ids.assign({&tr}, {{1, {500, 900}}}, nullptr, nullptr, 1.0 + step);
      check(ok.count("R7") == 1, "protect_fps_confirm_" + std::to_string(static_cast<int>(fps)));
      auto expired = ids.assign({&tr}, {{1, {500, 900}}}, nullptr, nullptr, 2.0 + step + 0.01);
      check(expired.count("R7") == 0, "protect_fps_timeout_" + std::to_string(static_cast<int>(fps)));
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "enabled";
  if (argc >= 2 && std::string(argv[1]) == "--mode" && argc >= 3) {
    mode = argv[2];
  }
  const bool run_fix = (mode == "enabled");
  test_low_conf_lost_reacq_starves_challenger(run_fix);
  test_wrong_label_does_not_refresh_confirmed_age(run_fix);
  test_protection_cases(run_fix);

  if (g_failures > 0) {
    std::cerr << "T0 identity reacquisition test FAILED (" << g_failures << " failures, mode=" << mode << ")\n";
    return 1;
  }
  std::cout << "T0 identity reacquisition test PASSED (mode=" << mode << ")\n";
  return 0;
}
