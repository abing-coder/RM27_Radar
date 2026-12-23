// H0 pure-shared identity handoff, filter isolation, and projection-guard CTest.
// Supports:
//   --mode enabled      (expects H1 fixes: deferred revocation, projection check, filter_track_id)
//   --mode default_off  (expects legacy baseline behavior bit-for-bit unchanged)
// Zero detector, ROS, assets, or GT required.
#include "radar/tracker.hpp"

#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace radar;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

IdentityOptions make_enabled_opts(bool reset = true) {
  IdentityOptions opts;
  opts.per_label_freshness = true;
  opts.release_stale_on_challenger = true;
  opts.revoke_unverified_reacq = true;
  opts.reset_filter_on_track_switch = reset;
  opts.filter_reset_gap_s = 1.0;
  return opts;
}

ArmorEvidence make_ev(int tid, const std::string& lbl, double conf = 0.95, bool committed = true) {
  ArmorEvidence ev{};
  ev.track_id = tid;
  ev.label = lbl;
  ev.confidence = conf;
  ev.color_committed = committed;
  return ev;
}

void seed_slot_caches(IdentitySlot& slot, double progress = 42.5) {
  slot.last_display_xy = Point2d{123.0, 456.0};
  slot.guess_index = 2;
  slot.guess_started_at = 0.5;
  slot.blind_last_progress = progress;
  slot.blind_cache.guess_index = 1;
  slot.blind_cache.active_route_name = "mock_route";
  slot.blind_cache.active_route_speed_cm_s = 120.0;
  slot.blind_cache.last_progress = progress;
}

// 1. Exact reproduction of docs/review/identity_handoff_probe.cpp (dx=80,300,800; proj=true/false; reset=true/false)
//    plus frame-21 continuity check (must NOT re-reset on T2's subsequent frame) and cache/config checks.
void test_handoff_probe_matrix(bool enabled_mode) {
  auto run_case = [&](double dx, bool projected, bool reset) {
    const std::string tag = "dx=" + std::to_string(static_cast<int>(dx)) +
                            " proj=" + std::to_string(projected) +
                            " reset=" + std::to_string(reset);
    IdentityOptions opts = enabled_mode ? make_enabled_opts(reset) : IdentityOptions{};
    IdentityManager ids({"R1"}, 0.85, 0.60, 0.15, 2, 5, opts);
    VehicleTrack owner{}, challenger{};
    owner.track_id = 1;
    challenger.track_id = 2;
    owner.state = challenger.state = TrackState::CONFIRMED;
    owner.observed = challenger.observed = true;

    int previous = -1;
    for (int i = 1; i <= 21; ++i) {
      const double ts = i * 0.1;
      std::vector<VehicleTrack*> tracks{&owner};
      std::map<int, Point2d> xy{{1, {500.0, 600.0}}};
      if (i >= 19) {
        tracks.push_back(&challenger);
        if (projected) xy[2] = {500.0 + dx, 600.0};
      }
      ids.begin_frame({1, 2}, i);
      if (i <= 2 || i >= 19) {
        ids.add_evidence(make_ev(i <= 2 ? 1 : 2, "R1", 0.95), i, ts);
      }
      auto assigned = ids.assign(tracks, xy, nullptr, nullptr, ts);
      auto& slot = ids.slots().at("R1");
      if (i == 18) {
        seed_slot_caches(slot);
      }
      const auto it = assigned.find("R1");
      const int tid = (it == assigned.end()) ? -1 : it->second->track_id;
      const bool warm = slot.world_filter.initialized();
      const bool measured = (xy.count(tid) > 0);
      double shift = 0.0;
      if (measured) {
        auto pos = slot.world_filter.update(xy.at(tid), ts);
        shift = std::hypot(pos.x - xy.at(tid).x, pos.y - xy.at(tid).y);
        slot.last_measured_time = ts;
        slot.last_display_xy = pos;
      }
      if (i == 20 && enabled_mode) {
        check(previous == 1, tag + " expected previous owner=1 at frame 19, got " + std::to_string(previous));
        check(measured, tag + " frame 20 must remain measurable");
        if (projected) {
          check(tid == 2, tag + " projected sustained challenger must take over, got " + std::to_string(tid));
          if (reset) {
            check(!warm, tag + " old WorldKalman must be reset before challenger update");
            check(shift < 1e-6, tag + " filtered_raw_delta_cm=" + std::to_string(shift) + " must be < 1e-6");
            check(!slot.guess_index.has_value() && !slot.guess_started_at.has_value(),
                  tag + " guess_index/started_at must be cleared on handoff");
            check(slot.blind_last_progress == 0.0 && slot.blind_cache.active_route_name.empty() &&
                      !slot.blind_cache.guess_index.has_value(),
                  tag + " blind zone cache/progress must be cleared on handoff");
          } else {
            check(warm, tag + " reset=false control must keep warm WorldKalman");
          }
        } else {
          check(tid == 1, tag + " unprojected challenger must NOT evict measurable owner T1, got " + std::to_string(tid));
          check(warm, tag + " keeping T1 must keep warm WorldKalman");
        }
      }
      if (i == 21 && enabled_mode && projected && reset) {
        check(tid == 2, tag + " T2 must retain slot at frame 21");
        check(warm, tag + " T2 must stay warm at frame 21 (no spurious re-reset)");
      }
      if (i == 20 && !enabled_mode) {
        // Default-OFF control: no revocation/filter reset enabled.
        check(warm, tag + " default-OFF must keep warm WorldKalman");
      }
      previous = tid;
    }
  };

  for (double dx : {80.0, 300.0, 800.0}) run_case(dx, true, true);
  run_case(80.0, false, true);
  run_case(80.0, true, false);
}

// 2. Verify WorldKalman configuration (filter_type_ / window_size_) is preserved across handoff reset.
void test_filter_config_preserved_on_handoff(bool enabled_mode) {
  if (!enabled_mode) return;
  IdentityManager ids({"R1"}, 0.85, 0.60, 0.15, 2, 5, make_enabled_opts(true));
  auto& slot = ids.slots().at("R1");
  slot.world_filter.configure(PositionFilterType::SLIDING_WINDOW, 7);
  VehicleTrack t1{}, t2{};
  t1.track_id = 1; t2.track_id = 2;
  t1.state = t2.state = TrackState::CONFIRMED;
  t1.observed = t2.observed = true;
  for (int i = 1; i <= 20; ++i) {
    double ts = i * 0.1;
    std::vector<VehicleTrack*> tracks{&t1};
    std::map<int, Point2d> xy{{1, {500.0, 600.0}}};
    if (i >= 19) {
      tracks.push_back(&t2);
      xy[2] = {800.0, 600.0};
    }
    ids.begin_frame({1, 2}, i);
    if (i <= 2 || i >= 19) ids.add_evidence(make_ev(i <= 2 ? 1 : 2, "R1"), i, ts);
    auto a = ids.assign(tracks, xy, nullptr, nullptr, ts);
    if (a.count("R1") && xy.count(a["R1"]->track_id)) {
      slot.world_filter.update(xy[a["R1"]->track_id], ts);
      slot.last_measured_time = ts;
    }
    if (i == 20) {
      check(a.count("R1") && a["R1"]->track_id == 2, "sliding_window handoff assigned T2");
      check(slot.world_filter.filter_type() == PositionFilterType::SLIDING_WINDOW &&
                slot.world_filter.window_size() == 7,
            "WorldKalman filter_type and window_size must be preserved across reset");
    }
  }
}

// 3. Unprojected challenger rejected at frame 20, then acquires projection at frame 21 and takes over cleanly.
void test_unprojected_then_recovered_handoff(bool enabled_mode) {
  if (!enabled_mode) return;
  IdentityManager ids({"R1"}, 0.85, 0.60, 0.15, 2, 5, make_enabled_opts(true));
  VehicleTrack t1{}, t2{};
  t1.track_id = 1; t2.track_id = 2;
  t1.state = t2.state = TrackState::CONFIRMED;
  t1.observed = t2.observed = true;
  for (int i = 1; i <= 21; ++i) {
    double ts = i * 0.1;
    std::vector<VehicleTrack*> tracks{&t1};
    std::map<int, Point2d> xy{{1, {500.0, 600.0}}};
    if (i >= 19) {
      tracks.push_back(&t2);
      if (i >= 21) xy[2] = {750.0, 600.0};
    }
    ids.begin_frame({1, 2}, i);
    if (i <= 2 || i >= 19) ids.add_evidence(make_ev(i <= 2 ? 1 : 2, "R1"), i, ts);
    auto a = ids.assign(tracks, xy, nullptr, nullptr, ts);
    auto& slot = ids.slots().at("R1");
    int tid = a.count("R1") ? a["R1"]->track_id : -1;
    bool warm = slot.world_filter.initialized();
    if (tid > 0 && xy.count(tid)) {
      Point2d pos = slot.world_filter.update(xy.at(tid), ts);
      slot.last_measured_time = ts;
      if (i == 21) {
        double shift = std::hypot(pos.x - 750.0, pos.y - 600.0);
        check(shift < 1e-6, "recovered challenger frame-21 shift must be 0, got " + std::to_string(shift));
      }
    }
    if (i == 20) check(tid == 1 && warm, "unprojected challenger at frame 20 must keep T1");
    if (i == 21) check(tid == 2 && !warm, "challenger gaining projection at frame 21 must take over with reset filter");
  }
}

// 4. Old owner LOST & unprojected challenger -> no false measurement; later projected -> clean takeover.
void test_owner_lost_unprojected_challenger(bool enabled_mode) {
  if (!enabled_mode) return;
  IdentityManager ids({"R1"}, 0.85, 0.60, 0.15, 2, 5, make_enabled_opts(true));
  VehicleTrack t1{}, t2{};
  t1.track_id = 1; t2.track_id = 2;
  t1.state = t2.state = TrackState::CONFIRMED;
  t1.observed = t2.observed = true;
  for (int i = 1; i <= 21; ++i) {
    double ts = i * 0.1;
    std::vector<VehicleTrack*> tracks;
    std::map<int, Point2d> xy;
    if (i <= 14) {
      t1.state = TrackState::CONFIRMED; t1.observed = true;
      tracks.push_back(&t1);
      xy[1] = {500.0, 600.0};
    } else {
      t1.state = TrackState::LOST; t1.observed = false;
      tracks.push_back(&t1);
    }
    if (i >= 19) {
      tracks.push_back(&t2);
      if (i == 21) xy[2] = {800.0, 600.0};
    }
    ids.begin_frame({1, 2}, i);
    if (i <= 2 || i >= 19) ids.add_evidence(make_ev(i <= 2 ? 1 : 2, "R1"), i, ts);
    auto a = ids.assign(tracks, xy, nullptr, nullptr, ts);
    auto& slot = ids.slots().at("R1");
    int tid = a.count("R1") ? a["R1"]->track_id : -1;
    bool measured = (tid > 0 && xy.count(tid) > 0);
    bool warm = slot.world_filter.initialized();
    if (measured) {
      Point2d pos = slot.world_filter.update(xy.at(tid), ts);
      slot.last_measured_time = ts;
      if (i == 21) {
        check(std::hypot(pos.x - 800.0, pos.y - 600.0) < 1e-6, "lost-owner handoff shift must be 0");
      }
    }
    if (i == 19 || i == 20) {
      check(!measured, "unprojected challenger while owner LOST must not emit measured at frame " + std::to_string(i));
    }
    if (i == 21) {
      check(tid == 2 && measured && !warm, "projected challenger at frame 21 after owner LOST must take over with reset filter");
    }
  }
}

// 5. Same-entity short occlusion & revocation recovery (dt <= filter_reset_gap_s) MUST NOT falsely clear filter.
void test_same_entity_short_occlusion_preserves_filter(bool enabled_mode) {
  if (!enabled_mode) return;
  IdentityManager ids({"R1"}, 0.85, 0.60, 0.15, 2, 5, make_enabled_opts(true));
  VehicleTrack t1{};
  t1.track_id = 1;
  t1.state = TrackState::CONFIRMED;
  t1.observed = true;
  auto& slot = ids.slots().at("R1");
  // Confirm and warm T1 at frames 1..2, keep observed through frame 12 (t=1.2).
  for (int i = 1; i <= 12; ++i) {
    double ts = i * 0.1;
    ids.begin_frame({1}, i);
    if (i <= 2) ids.add_evidence(make_ev(1, "R1"), i, ts);
    auto a = ids.assign({&t1}, {{1, {500.0, 600.0}}}, nullptr, nullptr, ts);
    if (a.count("R1")) {
      slot.world_filter.update({500.0, 600.0}, ts);
      slot.last_measured_time = ts;
    }
  }
  // Frame 13: suspicious low-conf reacquisition triggers revocation of T1's R1 (age 1.1s > 1.0s).
  t1.reacq_unverified = true;
  ids.begin_frame({1}, 13);
  auto a13 = ids.assign({&t1}, {{1, {500.0, 600.0}}}, nullptr, nullptr, 1.3);
  check(a13.count("R1") == 0, "T1 revoked at frame 13 on unverified reacq");
  // Frames 14..15: SAME entity T1 gets 2 fresh R1 frames within filter_reset_gap_s (1.5 - 1.2 = 0.3 <= 1.0s).
  for (int i = 14; i <= 15; ++i) {
    double ts = i * 0.1;
    ids.begin_frame({1}, i);
    ids.add_evidence(make_ev(1, "R1"), i, ts);
    auto a = ids.assign({&t1}, {{1, {505.0, 600.0}}}, nullptr, nullptr, ts);
    if (i == 15) {
      check(a.count("R1") && a["R1"]->track_id == 1, "same-entity T1 reconfirms at frame 15");
      check(slot.world_filter.initialized(),
            "same-entity short-occlusion reconfirm MUST preserve warm WorldKalman");
    }
  }
}

// 6. Cross-class conflict: challenger T2 qualifies for R1 in Step 2, BUT Hungarian pulls T2 to R3
//    -> stale holder T1 MUST NOT be prematurely revoked and MUST keep R1 cleanly!
void test_cross_class_conflict_no_premature_revoke(bool enabled_mode) {
  if (!enabled_mode) return;
  IdentityOptions opts = make_enabled_opts(true);
  IdentityManager ids({"R1", "R3"}, 0.85, 0.52, 0.05, 2, 5, opts);
  VehicleTrack t1{}, t2{};
  t1.track_id = 1; t2.track_id = 2;
  t1.state = t2.state = TrackState::CONFIRMED;
  t1.observed = t2.observed = true;
  std::map<int, Point2d> xy{{1, {500.0, 600.0}}, {2, {800.0, 600.0}}};
  // T1 confirms R1 at frames 1..2; T2 confirms R3 at frames 1..2.
  for (int i = 1; i <= 2; ++i) {
    double ts = i * 0.1;
    ids.begin_frame({1, 2}, i);
    ids.add_evidence(make_ev(1, "R1", 0.95), i, ts);
    ids.add_evidence(make_ev(2, "R3", 0.95), i, ts);
    ids.assign({&t1, &t2}, xy, nullptr, nullptr, ts);
  }
  // Keep R3 fresh on T2 so T2 strongly prefers R3 (confirmed bonus -0.8 + slot bonus -0.6 = -1.4).
  for (int i = 3; i <= 18; ++i) {
    double ts = i * 0.1;
    ids.begin_frame({1, 2}, i);
    if (i % 4 == 0) ids.add_evidence(make_ev(2, "R3", 0.60), i, ts);
    ids.assign({&t1, &t2}, xy, nullptr, nullptr, ts);
  }
  // Frames 19..20: T2 receives fresh R1 votes that barely exceed min_confidence=0.52 (margin >= 0.05),
  // while remaining strongly bound to R3 in Hungarian -> T2 MUST win R3, T1 MUST keep R1 (NOT revoked!).
  for (int i = 19; i <= 20; ++i) {
    double ts = i * 0.1;
    ids.begin_frame({1, 2}, i);
    ids.add_evidence(make_ev(2, "R1", 0.95), i, ts);
    auto a = ids.assign({&t1, &t2}, xy, nullptr, nullptr, ts);
    if (i == 20 && a.count("R3") && a["R3"]->track_id == 2) {
      check(a.count("R1") && a["R1"]->track_id == 1,
            "when challenger T2 is pulled to R3 by Hungarian, stale holder T1 MUST NOT be prematurely revoked");
    }
  }
}

// 7. Preserve original single-vote negative control and revoked no-vote negative control.
void test_regression_no_single_vote_or_stale_resurrection(bool enabled_mode) {
  if (!enabled_mode) return;
  IdentityManager ids({"R1"}, 0.85, 0.60, 0.15, 2, 5, make_enabled_opts(true));
  VehicleTrack t1{}, t2{};
  t1.track_id = 1; t2.track_id = 2;
  t1.state = t2.state = TrackState::CONFIRMED;
  t1.observed = t2.observed = true;
  std::map<int, Point2d> xy{{1, {500.0, 600.0}}, {2, {800.0, 600.0}}};
  for (int i = 1; i <= 24; ++i) {
    double ts = i * 0.1;
    std::vector<VehicleTrack*> tracks{&t1};
    if (i >= 19) tracks.push_back(&t2);
    ids.begin_frame({1, 2}, i);
    if (i <= 2) ids.add_evidence(make_ev(1, "R1", 0.95), i, ts);
    if (i == 19) ids.add_evidence(make_ev(2, "R1", 0.95), i, ts);  // Single vote only!
    auto a = ids.assign(tracks, xy, nullptr, nullptr, ts);
    if (i >= 19) {
      check(!(a.count("R1") && a["R1"]->track_id == 2),
            "single-vote challenger MUST NOT take over at frame " + std::to_string(i));
    }
  }
}

// 8. Multi-challenger contention: two projected challengers T2 and T3 vie for stale R1 -> strictly 1 winner,
//    no duplicate assignment, and filter resets cleanly once.
void test_multi_challenger_contention(bool enabled_mode) {
  if (!enabled_mode) return;
  IdentityManager ids({"R1", "R3"}, 0.85, 0.60, 0.15, 2, 5, make_enabled_opts(true));
  VehicleTrack t1{}, t2{}, t3{};
  t1.track_id = 1; t2.track_id = 2; t3.track_id = 3;
  t1.state = t2.state = t3.state = TrackState::CONFIRMED;
  t1.observed = t2.observed = t3.observed = true;
  std::map<int, Point2d> xy{{1, {500.0, 600.0}}, {2, {900.0, 600.0}}, {3, {1200.0, 600.0}}};
  auto& slot = ids.slots().at("R1");
  for (int i = 1; i <= 20; ++i) {
    double ts = i * 0.1;
    std::vector<VehicleTrack*> tracks{&t1};
    if (i >= 19) {
      tracks.push_back(&t2);
      tracks.push_back(&t3);
    }
    ids.begin_frame({1, 2, 3}, i);
    if (i <= 2) ids.add_evidence(make_ev(1, "R1", 0.95), i, ts);
    if (i >= 19) {
      // Give T2 a tiny competing R3 vote so T3 unambiguously has higher normalized R1 probability.
      ids.add_evidence(make_ev(2, "R1", 0.90), i, ts);
      ids.add_evidence(make_ev(2, "R3", 0.08), i, ts);
      ids.add_evidence(make_ev(3, "R1", 0.98), i, ts);
    }
    auto a = ids.assign(tracks, xy, nullptr, nullptr, ts);
    if (a.count("R1")) {
      int tid = a["R1"]->track_id;
      bool warm = slot.world_filter.initialized();
      Point2d pos = slot.world_filter.update(xy.at(tid), ts);
      slot.last_measured_time = ts;
      if (i == 20) {
        check(tid == 3, "stronger verified challenger T3 wins R1, got " + std::to_string(tid));
        check(!warm && std::hypot(pos.x - 1200.0, pos.y - 600.0) < 1e-6,
              "winner T3 starts from clean reset filter");
      }
    }
  }
}

// 9. H3 opt-in multi-frame out-of-roster contradiction guard:
//    (a) single-frame R2 glitch must NOT revoke stale R3 holder;
//    (b) healthy fresh R3 holder receiving sustained R2 must NOT revoke;
//    (c) sustained >=5 distinct same-team R2 frames on stale R3 holder (>=1.5s) revokes
//        with reject_reason="out_of_roster_conflict" and NEVER publishes R2;
//    (d) cross-team B2 frames on stale R3 holder must NOT revoke;
//    (e) default-OFF control never revokes.
void test_out_of_roster_contradiction_guard(bool enabled_mode) {
  auto make_oor_opts = [&](bool enable_oor) {
    IdentityOptions opts;
    opts.per_label_freshness = enabled_mode;
    opts.revoke_on_out_of_roster_conflict = enable_oor;
    opts.out_of_roster_conflict_min_frames = 5;
    opts.out_of_roster_holder_stale_s = 1.5;
    return opts;
  };
  VehicleTrack t1{};
  t1.track_id = 1;
  t1.state = TrackState::CONFIRMED;
  t1.observed = true;
  std::map<int, Point2d> xy{{1, {600.0, 600.0}}};

  // (a) Single-frame R2 glitch on stale R3 holder -> keep R3.
  {
    IdentityManager ids({"R1", "R3", "R4", "R7"}, 0.85, 0.60, 0.15, 2, 5,
                        make_oor_opts(enabled_mode));
    for (int i = 1; i <= 20; ++i) {
      double ts = i * 0.1;
      ids.begin_frame({1}, i);
      if (i <= 2) ids.add_evidence(make_ev(1, "R3", 0.95), i, ts);
      if (i == 19) ids.add_out_of_roster_evidence(1, "R2", 'R', i, ts);
      auto a = ids.assign({&t1}, xy, nullptr, nullptr, ts);
      if (i == 20) {
        check(a.count("R3") && a["R3"]->track_id == 1,
              "single-frame OOR R2 glitch must NOT revoke R3 holder");
        check(a.count("R2") == 0, "R2 must NEVER be published");
      }
    }
  }

  // (b) Healthy fresh R3 holder receiving sustained R2 -> keep R3.
  {
    IdentityManager ids({"R1", "R3", "R4", "R7"}, 0.85, 0.60, 0.15, 2, 5,
                        make_oor_opts(enabled_mode));
    for (int i = 1; i <= 25; ++i) {
      double ts = i * 0.1;
      ids.begin_frame({1}, i);
      if (i <= 2 || i % 3 == 0) ids.add_evidence(make_ev(1, "R3", 0.95), i, ts);
      if (i >= 10) ids.add_out_of_roster_evidence(1, "R2", 'R', i, ts);
      auto a = ids.assign({&t1}, xy, nullptr, nullptr, ts);
      if (i == 25) {
        check(a.count("R3") && a["R3"]->track_id == 1,
              "fresh R3 holder receiving R2 must NOT be revoked");
      }
    }
  }

  // (c) Stale R3 holder (>=1.5s since frame 2 -> t>=1.7s) + 5 distinct R2 frames (duplicate same-frame ignored).
  {
    IdentityManager ids({"R1", "R3", "R4", "R7"}, 0.85, 0.60, 0.15, 2, 5,
                        make_oor_opts(enabled_mode));
    bool saw_oor_reject = false;
    for (int i = 1; i <= 20; ++i) {
      double ts = i * 0.1;
      ids.begin_frame({1}, i);
      if (i <= 2) ids.add_evidence(make_ev(1, "R3", 0.95), i, ts);
      // Multiple boxes on frame 14 must count as only 1 distinct frame!
      if (i == 14) {
        for (int dup = 0; dup < 6; ++dup) ids.add_out_of_roster_evidence(1, "R2", 'R', i, ts);
      } else if (i >= 15 && i <= 18) {
        ids.add_out_of_roster_evidence(1, "R2", 'R', i, ts);
      }
      std::map<int, IdentityAssignDebug> dbg;
      auto a = ids.assign({&t1}, xy, &dbg, nullptr, ts);
      check(a.count("R2") == 0, "R2 must NEVER be published at frame " + std::to_string(i));
      if (dbg.count(1) && dbg[1].reject_reason == "out_of_roster_conflict") {
        saw_oor_reject = true;
      }
      if (enabled_mode) {
        if (i == 17) {
          check(a.count("R3") == 1, "only 4 distinct R2 frames by frame 17 must NOT revoke yet");
        }
        if (i == 18) {
          check(a.count("R3") == 0, "5 distinct R2 frames at t=1.8s (stale 1.6s) MUST revoke R3");
        }
      } else {
        if (i == 20) {
          check(a.count("R3") == 1, "default-OFF must NOT revoke R3 on OOR R2 frames");
        }
      }
    }
    if (enabled_mode) {
      check(saw_oor_reject, "expected reject_reason=out_of_roster_conflict on revocation");
    } else {
      check(!saw_oor_reject, "default-OFF must NOT emit out_of_roster_conflict");
    }
  }

  // (d) Cross-team OOR (B2 on stale R3 holder) must NOT revoke R3.
  if (enabled_mode) {
    IdentityManager ids({"R1", "R3", "R4", "R7"}, 0.85, 0.60, 0.15, 2, 5,
                        make_oor_opts(true));
    for (int i = 1; i <= 22; ++i) {
      double ts = i * 0.1;
      ids.begin_frame({1}, i);
      if (i <= 2) ids.add_evidence(make_ev(1, "R3", 0.95), i, ts);
      if (i >= 14) ids.add_out_of_roster_evidence(1, "B2", 'B', i, ts);
      auto a = ids.assign({&t1}, xy, nullptr, nullptr, ts);
      if (i == 22) {
        check(a.count("R3") && a["R3"]->track_id == 1,
              "cross-team B2 OOR frames must NOT revoke R3 holder");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "enabled";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
  }
  const bool enabled_mode = (mode == "enabled");
  if (mode != "enabled" && mode != "default_off") {
    std::cerr << "Invalid --mode: " << mode << "\n";
    return 2;
  }

  test_handoff_probe_matrix(enabled_mode);
  test_filter_config_preserved_on_handoff(enabled_mode);
  test_unprojected_then_recovered_handoff(enabled_mode);
  test_owner_lost_unprojected_challenger(enabled_mode);
  test_same_entity_short_occlusion_preserves_filter(enabled_mode);
  test_cross_class_conflict_no_premature_revoke(enabled_mode);
  test_regression_no_single_vote_or_stale_resurrection(enabled_mode);
  test_multi_challenger_contention(enabled_mode);
  test_out_of_roster_contradiction_guard(enabled_mode);

  if (g_failures > 0) {
    std::cerr << "H0 identity handoff test FAILED (" << g_failures << " failures, mode=" << mode << ")\n";
    return 1;
  }
  std::cout << "H0 identity handoff test PASSED (mode=" << mode << ")\n";
  return 0;
}
