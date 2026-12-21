// U3 CTest suite:
// 1. low_conf_position_keep_max_cost decouples tight position track continuation from
//    identity authorization (reacq_unverified=true keeps identity withheld until fresh armor,
//    loose outlier cost is rejected).
// 2. compact_pair_window_enabled verifies intermittent small-armor color across distinct
//    frames inside a bounded window while rejecting opposite/flickering colors and model
//    disagreement, across close/medium/far box sizes.
// 3. Default-OFF behavior remains unchanged.
#include "radar/config.hpp"
#include "radar/tracker.hpp"
#include "radar/vehicle_color.hpp"

#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace radar;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

ArmorEvidence make_ev(int tid, const std::string& lbl, double conf = 0.95) {
  ArmorEvidence ev{};
  ev.track_id = tid;
  ev.label = lbl;
  ev.confidence = conf;
  ev.color_committed = true;
  ev.light_color = lbl[0];
  return ev;
}

void test_position_keep_decoupled_from_identity() {
  // Confirm R3 at t=0.1, 0.2 -> LOST for 0.9s (> max_lost_low_reacq_seconds=0.6)
  // -> tight low-conf box (cost ~0.0-0.15 <= 0.35) continues position track WITH
  //    reacq_unverified=true, withholding R3 identity until fresh armor re-verifies it.
  VehicleTrackerOptions vt;
  vt.restrict_lost_low_conf_reacq = true;
  vt.max_lost_low_reacq_seconds = 0.6;
  vt.lost_low_reacq_max_cost = 0.55;
  vt.suspicious_reacq_lost_seconds = 0.0;
  vt.low_conf_position_keep_max_cost = 0.35;

  IdentityOptions id_opts;
  id_opts.per_label_freshness = true;
  id_opts.release_stale_on_challenger = true;
  id_opts.revoke_unverified_reacq = true;
  id_opts.reset_filter_on_track_switch = true;
  id_opts.reacq_stale_evidence_s = 1.0;

  VehicleTracker tracker(0.30, 0.10, 1, 3.0, vt);
  IdentityManager ids({"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"}, 0.85, 0.60, 0.15, 2, 5, id_opts);
  const Box box{300.f, 200.f, 380.f, 280.f};
  int tid = -1;

  for (int f = 1; f <= 2; ++f) {
    auto trs = tracker.update({CarDetection{box, 0.90f}}, f * 0.1);
    tid = trs[0]->track_id;
    ids.begin_frame({tid}, f);
    ids.add_evidence(make_ev(tid, "R3", 0.95), f, f * 0.1);
    auto a = ids.assign(trs, {{tid, {800, 400}}}, nullptr, nullptr, f * 0.1);
    if (f == 2) check(a.count("R3") == 1, "pos_keep: R3 confirmed before loss");
  }
  // Drop frames up to t=1.2 (lost gap=1.0s > max_lost_low_reacq_seconds=0.6,
  // armor age at t=1.3 is 1.1s > reacq_stale_evidence_s=1.0).
  for (int f = 3; f <= 12; ++f) {
    auto trs = tracker.update({}, f * 0.1);
    ids.begin_frame({tid}, f);
    ids.assign(trs, {}, nullptr, nullptr, f * 0.1);
  }
  // At t=1.3, tight low-conf match (shift 2 px) MUST keep position track alive
  // with reacq_unverified=true and MUST NOT emit R3 identity without fresh armor!
  const Box tight{302.f, 201.f, 382.f, 281.f};
  auto trs13 = tracker.update({CarDetection{tight, 0.15f}}, 1.3);
  bool kept_pos = (!trs13.empty() && trs13[0]->track_id == tid && trs13[0]->observed &&
                   trs13[0]->reacq_unverified);
  check(kept_pos, "pos_keep: tight low-conf match keeps position track with reacq_unverified=true");
  ids.begin_frame({tid}, 13);
  auto a13 = ids.assign(trs13, {{tid, {802, 401}}}, nullptr, nullptr, 1.3);
  check(a13.count("R3") == 0, "pos_keep: identity withheld until fresh armor after tight position keep");
  // Empty follow-up frame must NOT resurrect R3 either.
  auto trs14 = tracker.update({CarDetection{tight, 0.15f}}, 1.4);
  ids.begin_frame({tid}, 14);
  auto a14 = ids.assign(trs14, {{tid, {802, 401}}}, nullptr, nullptr, 1.4);
  check(a14.count("R3") == 0, "pos_keep: empty follow-up still withholds identity");

  // Loose box (cost > 0.35) MUST be rejected past max_lost_low_reacq_seconds.
  {
    VehicleTracker tracker_loose(0.30, 0.10, 1, 3.0, vt);
    auto t0 = tracker_loose.update({CarDetection{box, 0.90f}}, 0.1);
    int ltid = t0[0]->track_id;
    for (int f = 2; f <= 11; ++f) tracker_loose.update({}, f * 0.1);
    const Box loose{375.f, 260.f, 455.f, 340.f};  // High cost > 0.35, still < 0.70
    auto tl = tracker_loose.update({CarDetection{loose, 0.15f}}, 1.2);
    bool rejected_loose = (tl.empty() || tl[0]->track_id != ltid || !tl[0]->observed);
    check(rejected_loose, "pos_keep: loose low-conf box (cost > 0.35) rejected past 0.6s");
  }
}

void test_position_keep_default_off() {
  VehicleTrackerOptions vt;  // default OFF (low_conf_position_keep_max_cost=0.0)
  vt.restrict_lost_low_conf_reacq = true;
  vt.max_lost_low_reacq_seconds = 0.6;
  vt.lost_low_reacq_max_cost = 0.55;
  VehicleTracker tracker(0.30, 0.10, 1, 3.0, vt);
  const Box box{300.f, 200.f, 380.f, 280.f};
  auto t0 = tracker.update({CarDetection{box, 0.90f}}, 0.1);
  int tid = t0[0]->track_id;
  for (int f = 2; f <= 11; ++f) tracker.update({}, f * 0.1);
  const Box tight{302.f, 201.f, 382.f, 281.f};
  auto t12 = tracker.update({CarDetection{tight, 0.15f}}, 1.2);
  check(t12.empty() || t12[0]->track_id != tid || !t12[0]->observed,
        "pos_keep_default_off: does not reacquire past max_lost_low_reacq_seconds");
}

void test_compact_pair_window() {
  // Base config mirrors strict compact_pair_confirmation_count=5.
  RadarConfig cfg_off;
  cfg_off.vehicle_color.enabled = true;
  cfg_off.vehicle_color.compact_pair_confirmation_count = 5;
  cfg_off.vehicle_color.max_missed_frames = 4;
  cfg_off.vehicle_color.compact_pair_window_enabled = false;

  // Test across near/mid/far car box sizes.
  const std::vector<std::pair<std::string, Box>> sizes = {
      {"near", {100.f, 100.f, 260.f, 240.f}},
      {"mid", {300.f, 200.f, 400.f, 290.f}},
      {"far", {600.f, 300.f, 650.f, 345.f}},
  };
  for (const auto& [tag, b] : sizes) {
    // Default OFF: intermittent frames 118, 120, 121 (only 3 hits < 5) MUST NOT commit.
    VehicleColorMemory m_off(cfg_off);
    bool c_off = false;
    for (int f : {118, 120, 121}) {
      auto [lbl, hold, committed] = m_off.resolve("R3", 'R', b, f, 0.85, 0.55, 2, "compact_pair");
      (void)lbl; (void)hold;
      c_off = committed;
    }
    check(!c_off, "compact_win_default_off_" + tag + ": 3 hits must not commit when disabled");

    // Enabled (3 distinct frames in 8-frame window): commits on 3rd distinct frame (121).
    RadarConfig cfg_on = cfg_off;
    cfg_on.vehicle_color.compact_pair_window_enabled = true;
    cfg_on.vehicle_color.compact_pair_window_frames = 8;
    cfg_on.vehicle_color.compact_pair_window_min_hits = 3;
    cfg_on.vehicle_color.compact_pair_window_require_model_agreement = true;

    VehicleColorMemory m_on(cfg_on);
    auto [l1, h1, c1] = m_on.resolve("R3", 'R', b, 118, 0.85, 0.55, 2, "compact_pair");
    auto [l2, h2, c2] = m_on.resolve("R3", 'R', b, 120, 0.85, 0.55, 2, "compact_pair");
    auto [l3, h3, c3] = m_on.resolve("R3", 'R', b, 121, 0.85, 0.55, 2, "compact_pair");
    (void)h1; (void)h2; (void)h3;
    check(!c1 && !c2 && c3 && l3 == "R3", "compact_win_commit_" + tag + ": commits on 3rd distinct frame");
    // Gap longer than max_missed_frames=4 (frame 118 -> 124 gap=6 <= 8) still commits!
    VehicleColorMemory m_gap(cfg_on);
    m_gap.resolve("R3", 'R', b, 118, 0.85, 0.55, 2, "compact_pair");
    m_gap.resolve("R3", 'R', b, 124, 0.85, 0.55, 2, "compact_pair");
    auto [lg, hg, cg] = m_gap.resolve("R3", 'R', b, 125, 0.85, 0.55, 2, "compact_pair");
    (void)hg;
    check(cg && lg == "R3", "compact_win_gap6_" + tag + ": survives gap=6 inside window=8");

    // Wrong-color / flickering counterexample MUST NOT commit.
    VehicleColorMemory m_flick(cfg_on);
    m_flick.resolve("R3", 'R', b, 10, 0.85, 0.55, 2, "compact_pair");
    m_flick.resolve("R3", 'R', b, 11, 0.85, 0.55, 2, "compact_pair");
    m_flick.resolve("R3", 'B', b, 12, 0.85, 0.55, 2, "compact_pair");  // Opposite color clears window!
    auto [lf, hf, cf] = m_flick.resolve("R3", 'R', b, 13, 0.85, 0.55, 2, "compact_pair");
    (void)lf; (void)hf;
    check(!cf, "compact_win_flicker_" + tag + ": opposite color clears window");

    // Model disagreement counterexample MUST NOT commit.
    VehicleColorMemory m_dis(cfg_on);
    m_dis.resolve("R3", 'B', b, 10, 0.85, 0.55, 2, "compact_pair");
    m_dis.resolve("R3", 'B', b, 11, 0.85, 0.55, 2, "compact_pair");
    auto [ld, hd, cd] = m_dis.resolve("R3", 'B', b, 12, 0.85, 0.55, 2, "compact_pair");
    (void)ld; (void)hd;
    check(!cd, "compact_win_disagree_" + tag + ": model/light color mismatch rejected");

    // Expired outside window (> 8 frames) MUST NOT commit on 3rd hit.
    VehicleColorMemory m_exp(cfg_on);
    m_exp.resolve("R3", 'R', b, 1, 0.85, 0.55, 2, "compact_pair");
    m_exp.resolve("R3", 'R', b, 5, 0.85, 0.55, 2, "compact_pair");
    auto [le, he, ce] = m_exp.resolve("R3", 'R', b, 11, 0.85, 0.55, 2, "compact_pair");  // frame 1 expired
    (void)le; (void)he;
    check(!ce, "compact_win_expired_" + tag + ": expired vote pruned before commit");
  }
}

}  // namespace

int main() {
  test_position_keep_decoupled_from_identity();
  test_position_keep_default_off();
  test_compact_pair_window();
  if (g_failures > 0) {
    std::cerr << "U3 color and reacq test FAILED (" << g_failures << " failures)\n";
    return 1;
  }
  std::cout << "U3 color and reacq test PASSED\n";
  return 0;
}
