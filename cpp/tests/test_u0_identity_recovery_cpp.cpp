// U0 pre-fix behavioral test suite for identity revocation no-resurrection,
// single-vote challenger rejection, sustained challenger takeover, and
// lifecycle boundary cases (competition & sim thresholds, red/blue & role swaps,
// duplicate same-frame armors, frame skips, exact timeout boundaries, short occlusion,
// same-number crossing, color swap, unscheduled vs empty ROI, third-track contention,
// default-OFF parity, and lifecycle snapshots).
// Uses ONLY existing baseline symbols so failures expose real behavioral defects.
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

std::vector<std::string> roster() {
  return {"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"};
}

ArmorEvidence make_ev(int tid, const std::string& lbl, double conf = 0.95, bool committed = true, char lc = '\0') {
  ArmorEvidence ev{};
  ev.track_id = tid;
  ev.label = lbl;
  ev.confidence = conf;
  ev.color_committed = committed;
  ev.light_color = lc ? lc : lbl[0];
  return ev;
}

IdentityOptions make_enabled_id_opts(double stale_timeout_s = 0.0) {
  IdentityOptions o;
  o.per_label_freshness = true;
  o.release_stale_on_challenger = true;
  o.revoke_unverified_reacq = true;
  o.reset_filter_on_track_switch = true;
  o.gate_color_conflict = true;
  o.stale_label_timeout_s = stale_timeout_s;
  o.challenger_holder_stale_s = 1.5;
  o.challenger_max_age_s = 0.6;
  o.challenger_min_frames = 1;
  o.challenger_min_score = 0.45;
  o.max_unverified_low_conf_frames = 3;
  o.reacq_stale_evidence_s = 1.0;
  return o;
}

VehicleTrackerOptions make_enabled_vt_opts() {
  VehicleTrackerOptions o;
  o.restrict_lost_low_conf_reacq = true;
  o.max_lost_low_reacq_seconds = 0.6;
  o.lost_low_reacq_max_cost = 0.55;
  o.suspicious_reacq_lost_seconds = 0.0;
  return o;
}

void log_snap(const std::string& tag, int seq, double ts,
              const std::map<std::string, VehicleTrack*>& assigned,
              const std::string& lbl,
              const std::map<int, IdentityAssignDebug>& dbg) {
  std::string owner = "none";
  if (auto it = assigned.find(lbl); it != assigned.end()) {
    owner = "T" + std::to_string(it->second->track_id);
  }
  std::cerr << "[SNAP] " << tag << " seq=" << seq << " t=" << ts << " " << lbl << "=" << owner;
  for (const auto& [tid, d] : dbg) {
    std::cerr << " | T" << tid << "(bef=" << (d.confirmed_before.empty() ? "-" : d.confirmed_before)
              << ",aft=" << (d.confirmed_after.empty() ? "-" : d.confirmed_after)
              << ",cand=" << (d.candidate_label.empty() ? "-" : d.candidate_label) << ":" << d.candidate_count
              << ",last_ef=" << d.last_evidence_frame
              << ",rej=" << (d.reject_reason.empty() ? "-" : d.reject_reason) << ")";
  }
  std::cerr << "\n";
}

struct ThresholdProfile {
  std::string name;
  double high_det;
  double low_det;
  float low_match_conf;
  double min_conf;
  double min_margin;
  int confirm_hits;
  int switch_hits;
};

// 1. Revocation must NOT resurrect old votes on subsequent empty low-conf frames,
//    AND genuine post-revocation recovery must require confirm_hits distinct frames.
void test_revocation_no_resurrection_and_reconfirm(bool enabled_mode) {
  const std::vector<ThresholdProfile> profiles = {
      {"comp", 0.30, 0.10, 0.15f, 0.60, 0.15, 2, 5},
      {"sim", 0.18, 0.08, 0.12f, 0.55, 0.12, 2, 5},
  };
  const std::vector<std::string> labels = {"R1", "B1", "R3", "B4", "R7", "B7"};

  for (const auto& pr : profiles) {
    for (const auto& lbl : labels) {
      const std::string tag = "revoke_" + pr.name + "_" + lbl;
      IdentityOptions id_opts = enabled_mode ? make_enabled_id_opts() : IdentityOptions{};
      VehicleTrackerOptions vt_opts = enabled_mode ? make_enabled_vt_opts() : VehicleTrackerOptions{};
      VehicleTracker tracker(pr.high_det, pr.low_det, 1, 3.0, vt_opts);
      IdentityManager ids(roster(), 0.85, pr.min_conf, pr.min_margin, pr.confirm_hits, pr.switch_hits, id_opts);

      const Box box{200.f, 100.f, 290.f, 180.f};
      const Point2d wp{500.0, 200.0};
      int tid = -1;
      std::vector<int> reissued;
      int revoked_seq = -1;
      int last_vote_seq = -1;

      for (int seq = 1; seq <= 24; ++seq) {
        const double ts = seq * 0.1;  // 10 Hz matching reacquisition_probe.py
        const bool is_lost = (seq >= 15 && seq <= 16);
        std::vector<CarDetection> dets;
        if (!is_lost) {
          dets.push_back(CarDetection{box, (seq >= 17) ? pr.low_match_conf : 0.90f});
        }
        auto tracks = tracker.update(dets, ts);
        std::vector<int> decay;
        std::map<int, Point2d> pos;
        std::map<int, char> ccol;
        for (VehicleTrack* tr : tracks) {
          if (tr->state == TrackState::CONFIRMED) decay.push_back(tr->track_id);
          if (tr->observed) {
            tid = tr->track_id;
            pos[tid] = wp;
            if (seq <= 2) ccol[tid] = lbl[0];
          }
        }
        ids.begin_frame(decay, seq);
        if (seq <= 2 && tid >= 0) {
          ids.add_evidence(make_ev(tid, lbl, 0.95), seq, ts);
          last_vote_seq = seq;
        }
        std::map<int, IdentityAssignDebug> dbg;
        auto assigned = ids.assign(tracks, pos, &dbg, &ccol, ts);
        const bool has_lbl = (assigned.count(lbl) == 1);
        if (seq == 1 || seq == 2 || seq == 17 || seq == 18) {
          log_snap(tag, seq, ts, assigned, lbl, dbg);
        }
        if (seq >= 2 && seq <= 14) {
          check(has_lbl, tag + " positive control before loss seq=" + std::to_string(seq));
        }
        if (seq == 17 && !has_lbl) revoked_seq = seq;
        if (seq >= 17 && has_lbl) reissued.push_back(seq);
      }

      if (enabled_mode) {
        check(reissued.empty(),
              tag + " reissued without new plate after revocation (count=" +
                  std::to_string(reissued.size()) + ", first=" +
                  (reissued.empty() ? "none" : std::to_string(reissued.front())) + ")");
        check(revoked_seq == 17 && last_vote_seq == 2,
              tag + " expected revocation at seq=17 after last_vote=2");

        // Post-revocation genuine recovery:
        // seq=25: two duplicate armors of lbl on SAME frame -> must count as only 1 hit (not confirmed yet).
        {
          double ts = 2.5;
          auto tracks = tracker.update({CarDetection{box, 0.90f}}, ts);
          ids.begin_frame({tid}, 25);
          ids.add_evidence(make_ev(tid, lbl, 0.95), 25, ts);
          ids.add_evidence(make_ev(tid, lbl, 0.95), 25, ts);
          std::map<int, char> ccol{{tid, lbl[0]}};
          std::map<int, IdentityAssignDebug> dbg;
          auto a25 = ids.assign(tracks, {{tid, wp}}, &dbg, &ccol, ts);
          log_snap(tag + "_reconfirm", 25, ts, a25, lbl, dbg);
          check(a25.count(lbl) == 0,
                tag + " duplicate same-frame armor after revocation must not reconfirm in 1 frame");
        }
        // seq=26: empty frame -> must NOT advance reconfirmation!
        {
          double ts = 2.6;
          auto tracks = tracker.update({CarDetection{box, 0.90f}}, ts);
          ids.begin_frame({tid}, 26);
          std::map<int, IdentityAssignDebug> dbg;
          auto a26 = ids.assign(tracks, {{tid, wp}}, &dbg, nullptr, ts);
          check(a26.count(lbl) == 0,
                tag + " empty frame after 1 post-revocation vote must not reconfirm");
        }
        // seq=27: second DISTINCT capture frame with fresh armor -> NOW cleanly reconfirms!
        {
          double ts = 2.7;
          auto tracks = tracker.update({CarDetection{box, 0.90f}}, ts);
          ids.begin_frame({tid}, 27);
          ids.add_evidence(make_ev(tid, lbl, 0.95), 27, ts);
          std::map<int, char> ccol{{tid, lbl[0]}};
          std::map<int, IdentityAssignDebug> dbg;
          auto a27 = ids.assign(tracks, {{tid, wp}}, &dbg, &ccol, ts);
          log_snap(tag + "_reconfirm", 27, ts, a27, lbl, dbg);
          check(a27.count(lbl) == 1 && a27.at(lbl)->track_id == tid,
                tag + " expected clean reconfirmation on 2nd distinct post-revocation frame (seq=27)");
        }
      } else {
        // Default-OFF preserves baseline behavior (no revocation guard).
        check(!reissued.empty(), tag + " default-OFF should preserve baseline unguarded retention");
      }
    }
  }
}

// 2. Single-vote challenger MUST NOT kick out holder or take over on empty follow-up frames.
//    Sustained challenger (distinct frames >= confirm_hits) MUST take over cleanly.
//    Also tests third-track column contention.
void test_challenger_single_vs_sustained(bool enabled_mode) {
  const std::vector<ThresholdProfile> profiles = {
      {"comp", 0.30, 0.10, 0.15f, 0.60, 0.15, 2, 5},
      {"sim", 0.18, 0.08, 0.12f, 0.55, 0.12, 2, 5},
  };
  for (const auto& pr : profiles) {
    for (const std::string& lbl : {"R1", "B4", "R7"}) {
      for (const bool sustained : {false, true}) {
        const std::string tag = (sustained ? "sustained_" : "single_") + pr.name + "_" + lbl;
        IdentityOptions id_opts = enabled_mode ? make_enabled_id_opts() : IdentityOptions{};
        VehicleTrackerOptions vt_opts = enabled_mode ? make_enabled_vt_opts() : VehicleTrackerOptions{};
        VehicleTracker tracker(pr.high_det, pr.low_det, 1, 3.0, vt_opts);
        IdentityManager ids(roster(), 0.85, pr.min_conf, pr.min_margin, pr.confirm_hits, pr.switch_hits, id_opts);

        const Box b1{200.f, 100.f, 290.f, 180.f};
        const Box b2{400.f, 100.f, 490.f, 180.f};
        const Box b3{650.f, 100.f, 740.f, 180.f};  // Third track for column contention on sustained
        int tid1 = -1, tid2 = -1;
        std::vector<int> takeovers;
        int holder_dropped_seq = -1;

        for (int seq = 1; seq <= 24; ++seq) {
          const double ts = seq * 0.1;
          std::vector<CarDetection> dets{CarDetection{b1, 0.90f}};
          if (seq >= 19) {
            dets.push_back(CarDetection{b2, 0.90f});
            if (sustained) dets.push_back(CarDetection{b3, 0.90f});  // Weak unverified bystander
          }
          auto tracks = tracker.update(dets, ts);
          std::vector<int> decay;
          std::map<int, Point2d> pos;
          std::map<int, char> ccol;
          for (VehicleTrack* tr : tracks) {
            if (tr->state == TrackState::CONFIRMED) decay.push_back(tr->track_id);
            if (tr->observed) {
              if (box_iou(tr->measurement_box(), b1) > 0.5) {
                tid1 = tr->track_id;
                pos[tid1] = {500.0, 200.0};
                if (seq <= 2) ccol[tid1] = lbl[0];
              } else if (box_iou(tr->measurement_box(), b2) > 0.5) {
                tid2 = tr->track_id;
                pos[tid2] = {1000.0, 200.0};
                if (seq == 19 || (sustained && seq >= 20)) ccol[tid2] = lbl[0];
              } else {
                pos[tr->track_id] = {1500.0, 200.0};
              }
            }
          }
          ids.begin_frame(decay, seq);
          if (seq <= 2 && tid1 >= 0) ids.add_evidence(make_ev(tid1, lbl, 0.95), seq, ts);
          if (tid2 >= 0 && (seq == 19 || (sustained && seq >= 20))) {
            ids.add_evidence(make_ev(tid2, lbl, 0.95), seq, ts);
          }
          std::map<int, IdentityAssignDebug> dbg;
          auto assigned = ids.assign(tracks, pos, &dbg, &ccol, ts);
          if (seq == 1 || seq == 2 || seq == 19 || seq == 20 || seq == 24) {
            log_snap(tag, seq, ts, assigned, lbl, dbg);
          }
          // Same-frame uniqueness
          std::set<int> used;
          for (const auto& [nm, tr] : assigned) {
            check(used.insert(tr->track_id).second, tag + " duplicate track at seq=" + std::to_string(seq) + " role=" + nm);
          }
          if (seq >= 2 && seq <= 14) {
            check(assigned.count(lbl) == 1 && assigned.at(lbl)->track_id == tid1,
                  tag + " holder T1 lost early at seq=" + std::to_string(seq));
          }
          if (seq == 19 && assigned.count(lbl) == 0 && holder_dropped_seq < 0) holder_dropped_seq = seq;
          if (seq >= 19 && assigned.count(lbl) == 1 && assigned.at(lbl)->track_id == tid2) {
            takeovers.push_back(seq);
          }
        }
        if (enabled_mode) {
          if (!sustained) {
            check(takeovers.empty(),
                  tag + " 1-vote challenger MUST NOT take over (got count=" +
                      std::to_string(takeovers.size()) + ")");
            check(holder_dropped_seq < 0,
                  tag + " stale holder prematurely cleared on 1 unconfirmed challenger vote at seq=" +
                      std::to_string(holder_dropped_seq));
          } else {
            check(takeovers.size() >= 2 && takeovers.back() == 24,
                  tag + " sustained challenger MUST take over by seq=24 (count=" +
                      std::to_string(takeovers.size()) + ")");
          }
        }
      }
    }
  }
}

// 3. Additional lifecycle cases (enabled mode):
//    color swap blocks challenger, wrong-number glitch does not kick holder,
//    frame skip + timeout exact boundary (dt==T vs dt>T), short high-conf occlusion,
//    same-number crossing with different colors, unscheduled vs empty ROI.
void test_lifecycle_boundaries(bool enabled_mode) {
  if (!enabled_mode) return;
  const IdentityOptions id_opts = make_enabled_id_opts();

  // 3a. Wrong-color challenger with high score MUST NOT kick stale holder or take slot
  {
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, id_opts);
    VehicleTrack t1, t2;
    t1.track_id = 1; t1.state = TrackState::CONFIRMED; t1.observed = true;
    t2.track_id = 2; t2.state = TrackState::CONFIRMED; t2.observed = true;
    std::map<int, Point2d> pos{{1, {500, 200}}, {2, {1000, 200}}};
    for (int f = 1; f <= 2; ++f) {
      ids.begin_frame({1}, f);
      ids.add_evidence(make_ev(1, "R1", 0.95), f, f * 0.1);
      ids.assign({&t1}, pos, nullptr, nullptr, f * 0.1);
    }
    // At t=2.0..2.2, T2 gives blue light color with raw R1 label -> MUST be blocked!
    for (int f = 3; f <= 5; ++f) {
      double ts = 1.8 + f * 0.1;
      ids.begin_frame({1, 2}, f);
      ids.add_evidence(make_ev(2, "R1", 0.95, true, 'B'), f, ts);
      std::map<int, char> ccol{{2, 'B'}};
      auto a = ids.assign({&t1, &t2}, pos, nullptr, &ccol, ts);
      check(!(a.count("R1") && a.at("R1")->track_id == 2),
            "color_swap_challenger_blocked frame=" + std::to_string(f));
    }
  }

  // 3b. Brief wrong-number glitch on same track does not steal healthy holder
  {
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, id_opts);
    VehicleTrack t1;
    t1.track_id = 1; t1.state = TrackState::CONFIRMED; t1.observed = true;
    std::map<int, Point2d> pos{{1, {500, 200}}};
    std::map<int, char> ccol{{1, 'R'}};
    for (int f = 1; f <= 2; ++f) {
      ids.begin_frame({1}, f);
      ids.add_evidence(make_ev(1, "R3", 0.95), f, f * 0.1);
      ids.assign({&t1}, pos, nullptr, &ccol, f * 0.1);
    }
    ids.begin_frame({1}, 3);
    ids.add_evidence(make_ev(1, "R4", 0.70), 3, 0.3);
    auto a = ids.assign({&t1}, pos, nullptr, &ccol, 0.3);
    check(a.count("R3") == 1 && a.at("R3")->track_id == 1, "brief_wrong_number_retains_holder");
  }

  // 3c. Same-number crossing (R3 vs B3) keeps both distinct and never mixes
  {
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, id_opts);
    VehicleTrack t1, t2;
    t1.track_id = 1; t1.state = TrackState::CONFIRMED; t1.observed = true;
    t2.track_id = 2; t2.state = TrackState::CONFIRMED; t2.observed = true;
    std::map<int, Point2d> pos{{1, {900, 500}}, {2, {920, 510}}};
    std::map<int, char> ccol{{1, 'R'}, {2, 'B'}};
    for (int f = 1; f <= 3; ++f) {
      ids.begin_frame({1, 2}, f);
      ids.add_evidence(make_ev(1, "R3", 0.92), f, f * 0.1);
      ids.add_evidence(make_ev(2, "B3", 0.92), f, f * 0.1);
      auto a = ids.assign({&t1, &t2}, pos, nullptr, &ccol, f * 0.1);
      if (f >= 2) {
        check(a.count("R3") && a.at("R3")->track_id == 1 && a.count("B3") && a.at("B3")->track_id == 2,
              "same_number_crossing_distinct frame=" + std::to_string(f));
      }
    }
  }

  // 3d. Frame skip + exact timeout boundary (dt == T valid, dt > T revoked and cannot resurrect!)
  {
    IdentityOptions topts = make_enabled_id_opts(/*stale_timeout_s=*/1.0);
    IdentityManager ids(roster(), 0.95, 0.55, 0.12, 2, 5, topts);
    VehicleTrack t1;
    t1.track_id = 1; t1.state = TrackState::CONFIRMED; t1.observed = true;
    std::map<int, Point2d> pos{{1, {600, 400}}};
    ids.begin_frame({1}, 1);
    ids.add_evidence(make_ev(1, "B7", 0.95), 1, 1.0);
    ids.assign({&t1}, pos, nullptr, nullptr, 1.0);
    ids.begin_frame({1}, 5);  // Frame skip 2..4
    ids.add_evidence(make_ev(1, "B7", 0.95), 5, 1.4);
    auto ok = ids.assign({&t1}, pos, nullptr, nullptr, 1.4);
    check(ok.count("B7") == 1, "frame_skip_confirm_B7");
    auto at_eq = ids.assign({&t1}, pos, nullptr, nullptr, 2.4);  // dt == 1.0
    check(at_eq.count("B7") == 1, "timeout_exact_boundary_valid");
    auto after_eq = ids.assign({&t1}, pos, nullptr, nullptr, 2.401);  // dt > 1.0
    check(after_eq.count("B7") == 0, "timeout_after_boundary_revoked");
    // Follow-up empty frame MUST NOT resurrect B7!
    ids.begin_frame({1}, 6);
    auto still_off = ids.assign({&t1}, pos, nullptr, nullptr, 2.5);
    check(still_off.count("B7") == 0, "timeout_revoked_no_resurrection");
  }

  // 3e. Unscheduled ROI (omitted from decay_ids) vs queried-empty (included)
  {
    IdentityManager ids(roster(), 0.50, 0.55, 0.12, 2, 5, id_opts);
    VehicleTrack t1;
    t1.track_id = 1; t1.state = TrackState::CONFIRMED; t1.observed = true;
    ids.begin_frame({1}, 1);
    ids.add_evidence(make_ev(1, "R4", 0.90), 1, 1.0);
    std::map<int, IdentityAssignDebug> d1, d2, d3;
    ids.assign({&t1}, {{1, {500, 500}}}, &d1, nullptr, 1.0);
    ids.begin_frame({}, 2);  // NOT queried
    ids.assign({&t1}, {{1, {500, 500}}}, &d2, nullptr, 1.1);
    check(std::abs(d2[1].total_evidence - d1[1].total_evidence) < 1e-9, "unscheduled_roi_no_decay");
    ids.begin_frame({1}, 3);  // Queried empty
    ids.assign({&t1}, {{1, {500, 500}}}, &d3, nullptr, 1.2);
    check(d3[1].total_evidence < d1[1].total_evidence, "queried_empty_roi_decays");
  }

  // 3f. Short high-conf occlusion recovery keeps label continuously
  {
    VehicleTracker tracker(0.30, 0.10, 1, 3.0, make_enabled_vt_opts());
    IdentityManager ids(roster(), 0.85, 0.55, 0.12, 2, 5, id_opts);
    Box box{200.f, 200.f, 290.f, 280.f};
    int tid = -1;
    for (int f = 1; f <= 3; ++f) {
      auto trs = tracker.update({CarDetection{box, 0.90f}}, f * 0.1);
      tid = trs[0]->track_id;
      ids.begin_frame({tid}, f);
      ids.add_evidence(make_ev(tid, "R1", 0.95), f, f * 0.1);
      ids.assign(trs, {{tid, {500, 300}}}, nullptr, nullptr, f * 0.1);
    }
    for (int f = 4; f <= 5; ++f) {
      auto trs = tracker.update({}, f * 0.1);
      ids.begin_frame({tid}, f);
      ids.assign(trs, {}, nullptr, nullptr, f * 0.1);
    }
    auto trs = tracker.update({CarDetection{box, 0.90f}}, 0.6);
    ids.begin_frame({tid}, 6);
    auto a6 = ids.assign(trs, {{tid, {500, 300}}}, nullptr, nullptr, 0.6);
    check(a6.count("R1") == 1 && a6.at("R1")->track_id == tid, "short_high_conf_occlusion_kept");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "enabled";
  if (argc >= 2 && std::string(argv[1]) == "--mode" && argc >= 3) {
    mode = argv[2];
  }
  const bool enabled_mode = (mode != "default_off");
  test_revocation_no_resurrection_and_reconfirm(enabled_mode);
  test_challenger_single_vs_sustained(enabled_mode);
  test_lifecycle_boundaries(enabled_mode);
  if (g_failures > 0) {
    std::cerr << "U0 identity recovery test FAILED (" << g_failures << " failures, mode=" << mode << ")\n";
    return 1;
  }
  std::cout << "U0 identity recovery test PASSED (mode=" << mode << ")\n";
  return 0;
}
