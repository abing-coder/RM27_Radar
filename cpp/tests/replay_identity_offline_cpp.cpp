#include "radar/tracker.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace radar;

namespace {

struct VariantSpec {
  std::string name;
  IdentityOptions opts;
};

struct ReplayTrack {
  int track_id = -1;
  bool confirmed = false;
  bool observed = false;
  bool armor_queried = false;
  std::string true_tgt;
  bool has_world = false;
  Point2d world_xy{0.0, 0.0};
  char committed_color = '\0';
  std::vector<ArmorEvidence> evidences;
};

struct ReplayFrame {
  std::string run_id;
  char side = 'B';
  int proc_seq = 0;
  double timestamp_s = 0.0;
  double decay = 0.85;
  double min_confidence = 0.55;
  double min_margin = 0.12;
  int confirm_hits = 2;
  int switch_hits = 5;
  std::vector<ReplayTrack> tracks;
  std::vector<std::string> enemy_gt_targets;
};

std::vector<VariantSpec> build_variants() {
  std::vector<VariantSpec> vs;
  vs.push_back({"I0", IdentityOptions{}});

  {
    IdentityOptions o;
    o.filter_unconfirmable_before_assign = true;
    vs.push_back({"C1", o});
  }

  for (double p : {0.3, 0.5, 0.8, 1.0}) {
    std::string ps = std::to_string(p).substr(0, 3);
    {
      IdentityOptions o;
      o.evidence_strength_prior = p;
      o.min_label_evidence_frames = 2;
      vs.push_back({"C2_p" + ps + "_f2", o});
    }
    {
      IdentityOptions o;
      o.filter_unconfirmable_before_assign = true;
      o.evidence_strength_prior = p;
      o.min_label_evidence_frames = 2;
      vs.push_back({"C3_p" + ps + "_f2", o});
    }
  }

  // Isolate prior without min_label_evidence_frames
  for (double p : {0.5, 0.8}) {
    std::string ps = std::to_string(p).substr(0, 3);
    {
      IdentityOptions o;
      o.evidence_strength_prior = p;
      o.min_label_evidence_frames = 0;
      vs.push_back({"C2_p" + ps + "_f0", o});
    }
    {
      IdentityOptions o;
      o.filter_unconfirmable_before_assign = true;
      o.evidence_strength_prior = p;
      o.min_label_evidence_frames = 0;
      vs.push_back({"C3_p" + ps + "_f0", o});
    }
  }

  for (double p : {0.5, 0.8}) {
    std::string ps = std::to_string(p).substr(0, 3);
    IdentityOptions o;
    o.require_fresh_evidence_for_confirm = true;
    o.filter_unconfirmable_before_assign = true;
    o.evidence_strength_prior = p;
    o.min_label_evidence_frames = 2;
    vs.push_back({"I1_C3_p" + ps + "_f2", o});
  }
  return vs;
}

struct Stats {
  int frames = 0;
  int enemy_obs_slots = 0;
  int enemy_correct = 0;
  int enemy_wrong = 0;
  int enemy_unassigned = 0;
  int ally_obs_slots = 0;
  int ally_correct = 0;
  int ally_wrong = 0;
  int wrong_bind_events = 0;
  int r7_as_r1_frames = 0;
  int b7_as_b1_frames = 0;
  int r1_correct_frames = 0;
  int b1_correct_frames = 0;
  int r3_correct_frames = 0;
  int r4_correct_frames = 0;
  int b3_correct_frames = 0;
  int b4_correct_frames = 0;
  int wrong_target_recoveries = 0;
  int recovery_delay_sum = 0;
  double assign_us_sum = 0.0;
  std::map<std::string, int> reject_reasons;
  std::map<std::string, int> confusions;

  json to_json() const {
    auto safe_rate = [](int n, int d) -> json {
      return (d > 0) ? json(static_cast<double>(n) / static_cast<double>(d)) : json(nullptr);
    };
    int en_assigned = enemy_correct + enemy_wrong;
    int all_correct = enemy_correct + ally_correct;
    int all_wrong = enemy_wrong + ally_wrong;
    return {
        {"frames", frames},
        {"enemy_obs_slots", enemy_obs_slots},
        {"enemy_assigned", en_assigned},
        {"enemy_correct", enemy_correct},
        {"enemy_wrong", enemy_wrong},
        {"enemy_unassigned", enemy_unassigned},
        {"enemy_id_acc", safe_rate(enemy_correct, en_assigned)},
        {"enemy_correct_over_obs", safe_rate(enemy_correct, enemy_obs_slots)},
        {"ally_obs_slots", ally_obs_slots},
        {"ally_correct", ally_correct},
        {"ally_wrong", ally_wrong},
        {"all_id_acc", safe_rate(all_correct, all_correct + all_wrong)},
        {"wrong_bind_events", wrong_bind_events},
        {"r7_as_r1_frames", r7_as_r1_frames},
        {"b7_as_b1_frames", b7_as_b1_frames},
        {"r1_correct_frames", r1_correct_frames},
        {"b1_correct_frames", b1_correct_frames},
        {"r3_correct_frames", r3_correct_frames},
        {"r4_correct_frames", r4_correct_frames},
        {"b3_correct_frames", b3_correct_frames},
        {"b4_correct_frames", b4_correct_frames},
        {"mean_recovery_frames", safe_rate(recovery_delay_sum, wrong_target_recoveries)},
        {"assign_us_per_frame", (frames > 0) ? json(assign_us_sum / frames) : json(nullptr)},
        {"reject_reasons", reject_reasons},
        {"confusions", confusions},
    };
  }
};

void add_stats(Stats& dst, const Stats& s) {
  dst.frames += s.frames;
  dst.enemy_obs_slots += s.enemy_obs_slots;
  dst.enemy_correct += s.enemy_correct;
  dst.enemy_wrong += s.enemy_wrong;
  dst.enemy_unassigned += s.enemy_unassigned;
  dst.ally_obs_slots += s.ally_obs_slots;
  dst.ally_correct += s.ally_correct;
  dst.ally_wrong += s.ally_wrong;
  dst.wrong_bind_events += s.wrong_bind_events;
  dst.r7_as_r1_frames += s.r7_as_r1_frames;
  dst.b7_as_b1_frames += s.b7_as_b1_frames;
  dst.r1_correct_frames += s.r1_correct_frames;
  dst.b1_correct_frames += s.b1_correct_frames;
  dst.r3_correct_frames += s.r3_correct_frames;
  dst.r4_correct_frames += s.r4_correct_frames;
  dst.b3_correct_frames += s.b3_correct_frames;
  dst.b4_correct_frames += s.b4_correct_frames;
  dst.wrong_target_recoveries += s.wrong_target_recoveries;
  dst.recovery_delay_sum += s.recovery_delay_sum;
  dst.assign_us_sum += s.assign_us_sum;
  for (const auto& [k, v] : s.reject_reasons) dst.reject_reasons[k] += v;
  for (const auto& [k, v] : s.confusions) dst.confusions[k] += v;
}

Stats replay_run(const std::vector<ReplayFrame>& frames, const VariantSpec& spec) {
  Stats st;
  if (frames.empty()) return st;
  const auto& f0 = frames.front();
  const std::vector<std::string> roster = {"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"};
  const char enemy_prefix = (f0.side == 'B') ? 'R' : 'B';
  IdentityManager mgr(roster, f0.decay, f0.min_confidence, f0.min_margin, f0.confirm_hits, f0.switch_hits, spec.opts);

  std::map<int, std::string> prev_wrong_label;
  std::map<std::string, int> wrong_start_frame;

  for (size_t fi = 0; fi < frames.size(); ++fi) {
    const auto& fr = frames[fi];
    const int frame_idx = static_cast<int>(fi) + 1;
    st.frames += 1;

    std::vector<VehicleTrack> storage;
    storage.reserve(fr.tracks.size());
    std::vector<VehicleTrack*> track_ptrs;
    std::vector<int> decay_ids;
    std::map<int, Point2d> wpos;
    std::map<int, char> ccols;
    std::map<int, std::string> true_by_tid;

    for (const auto& rt : fr.tracks) {
      VehicleTrack vt;
      vt.track_id = rt.track_id;
      vt.state = rt.confirmed ? TrackState::CONFIRMED : TrackState::TENTATIVE;
      vt.observed = rt.observed;
      if (rt.has_world) {
        vt.world_measurement = rt.world_xy;
        wpos[rt.track_id] = rt.world_xy;
      }
      if (rt.committed_color == 'R' || rt.committed_color == 'B') {
        ccols[rt.track_id] = rt.committed_color;
      }
      if (rt.confirmed && (!rt.observed || rt.armor_queried)) {
        decay_ids.push_back(rt.track_id);
      }
      true_by_tid[rt.track_id] = rt.true_tgt;
      storage.push_back(vt);
    }
    for (auto& vt : storage) track_ptrs.push_back(&vt);

    mgr.begin_frame(decay_ids, frame_idx);
    for (const auto& rt : fr.tracks) {
      for (const auto& ev : rt.evidences) {
        mgr.add_evidence(ev, frame_idx);
      }
    }

    std::map<int, IdentityAssignDebug> dbg;
    auto t0 = std::chrono::steady_clock::now();
    auto assigned = mgr.assign(track_ptrs, wpos, &dbg, &ccols, fr.timestamp_s);
    auto t1 = std::chrono::steady_clock::now();
    st.assign_us_sum += std::chrono::duration<double, std::micro>(t1 - t0).count();

    std::map<int, std::string> assigned_by_tid;
    for (const auto& [name, tr] : assigned) {
      assigned_by_tid[tr->track_id] = name;
    }

    for (const auto& [tid, d] : dbg) {
      if (!d.reject_reason.empty()) {
        st.reject_reasons[d.reject_reason] += 1;
      }
    }

    for (const auto& rt : fr.tracks) {
      if (!rt.observed || rt.true_tgt.empty()) continue;
      const bool is_enemy = (rt.true_tgt[0] == enemy_prefix);
      const std::string pred = assigned_by_tid.count(rt.track_id) ? assigned_by_tid[rt.track_id] : "";

      if (is_enemy) st.enemy_obs_slots += 1;
      else st.ally_obs_slots += 1;

      if (pred.empty()) {
        if (is_enemy) st.enemy_unassigned += 1;
        prev_wrong_label.erase(rt.track_id);
      } else if (pred == rt.true_tgt) {
        if (is_enemy) st.enemy_correct += 1;
        else st.ally_correct += 1;
        if (rt.true_tgt == "R1") st.r1_correct_frames += 1;
        else if (rt.true_tgt == "B1") st.b1_correct_frames += 1;
        else if (rt.true_tgt == "R3") st.r3_correct_frames += 1;
        else if (rt.true_tgt == "R4") st.r4_correct_frames += 1;
        else if (rt.true_tgt == "B3") st.b3_correct_frames += 1;
        else if (rt.true_tgt == "B4") st.b4_correct_frames += 1;
        prev_wrong_label.erase(rt.track_id);
        if (auto wit = wrong_start_frame.find(rt.true_tgt); wit != wrong_start_frame.end()) {
          st.wrong_target_recoveries += 1;
          st.recovery_delay_sum += (frame_idx - wit->second);
          wrong_start_frame.erase(wit);
        }
      } else {
        if (is_enemy) st.enemy_wrong += 1;
        else st.ally_wrong += 1;
        st.confusions[rt.true_tgt + "->" + pred] += 1;
        if (rt.true_tgt == "R7" && pred == "R1") st.r7_as_r1_frames += 1;
        if (rt.true_tgt == "B7" && pred == "B1") st.b7_as_b1_frames += 1;
        if (prev_wrong_label[rt.track_id] != pred) {
          st.wrong_bind_events += 1;
          prev_wrong_label[rt.track_id] = pred;
        }
        if (!wrong_start_frame.count(rt.true_tgt)) {
          wrong_start_frame[rt.true_tgt] = frame_idx;
        }
      }
    }
  }
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: replay_identity_offline_cpp <input.jsonl> <output.json>\n";
    return 2;
  }
  std::ifstream in(argv[1]);
  if (!in) {
    std::cerr << "Cannot open input: " << argv[1] << "\n";
    return 2;
  }

  std::map<std::string, std::vector<ReplayFrame>> runs;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    json j = json::parse(line);
    ReplayFrame fr;
    fr.run_id = j.at("run_id").get<std::string>();
    std::string side_s = j.value("side", "B");
    fr.side = side_s.empty() ? 'B' : side_s[0];
    fr.proc_seq = j.value("proc_seq", 0);
    fr.timestamp_s = j.value("timestamp_s", 0.0);
    fr.decay = j.value("decay", 0.85);
    fr.min_confidence = j.value("min_confidence", 0.55);
    fr.min_margin = j.value("min_margin", 0.12);
    fr.confirm_hits = j.value("confirm_hits", 2);
    fr.switch_hits = j.value("switch_hits", 5);
    if (j.contains("enemy_gt_targets")) {
      for (const auto& t : j["enemy_gt_targets"]) fr.enemy_gt_targets.push_back(t.get<std::string>());
    }
    for (const auto& tj : j["tracks"]) {
      ReplayTrack rt;
      rt.track_id = tj.at("track_id").get<int>();
      rt.confirmed = tj.value("confirmed", false);
      rt.observed = tj.value("observed", false);
      rt.armor_queried = tj.value("armor_queried", false);
      rt.true_tgt = tj.value("true_tgt", "");
      if (tj.contains("world_xy_cm") && tj["world_xy_cm"].is_array() && tj["world_xy_cm"].size() == 2) {
        rt.has_world = true;
        rt.world_xy = Point2d{tj["world_xy_cm"][0].get<double>(), tj["world_xy_cm"][1].get<double>()};
      }
      std::string cc = tj.value("committed_color", "");
      if (!cc.empty()) rt.committed_color = cc[0];
      if (tj.contains("evidences")) {
        for (const auto& ej : tj["evidences"]) {
          ArmorEvidence ev;
          ev.track_id = rt.track_id;
          ev.label = ej.value("label", "");
          ev.confidence = ej.value("confidence", 0.0);
          ev.color_committed = ej.value("color_committed", false);
          std::string lc = ej.value("light_color", "");
          ev.light_color = lc.empty() ? '\0' : lc[0];
          rt.evidences.push_back(std::move(ev));
        }
      }
      fr.tracks.push_back(std::move(rt));
    }
    runs[fr.run_id].push_back(std::move(fr));
  }

  auto variants = build_variants();
  json out;
  out["schema"] = "uprising.radar.s51_identity_offline_ablation.v1";
  out["run_count"] = runs.size();
  out["variants"] = json::array();

  for (const auto& spec : variants) {
    Stats pooled;
    Stats pooled_red_freeze;
    Stats pooled_patrol;
    json per_run = json::object();
    for (const auto& [rid, rframes] : runs) {
      Stats rs = replay_run(rframes, spec);
      per_run[rid] = rs.to_json();
      add_stats(pooled, rs);
      if (rid.find("red_freeze") != std::string::npos) add_stats(pooled_red_freeze, rs);
      if (rid.find("patrol") != std::string::npos) add_stats(pooled_patrol, rs);
    }
    json vj = {
        {"variant", spec.name},
        {"options", {
            {"require_fresh_evidence_for_confirm", spec.opts.require_fresh_evidence_for_confirm},
            {"filter_unconfirmable_before_assign", spec.opts.filter_unconfirmable_before_assign},
            {"evidence_strength_prior", spec.opts.evidence_strength_prior},
            {"min_label_evidence_frames", spec.opts.min_label_evidence_frames},
            {"unmatched_cost", spec.opts.unmatched_cost},
        }},
        {"pooled", pooled.to_json()},
        {"pooled_red_freeze", pooled_red_freeze.to_json()},
        {"pooled_patrol", pooled_patrol.to_json()},
        {"per_run", per_run},
    };
    out["variants"].push_back(std::move(vj));
    auto pj = pooled.to_json();
    std::cout << "[" << spec.name << "] en_corr=" << pooled.enemy_correct
              << "/" << pooled.enemy_obs_slots
              << " en_wrong=" << pooled.enemy_wrong
              << " r7->r1=" << pooled.r7_as_r1_frames
              << " b7->b1=" << pooled.b7_as_b1_frames
              << " wbe=" << pooled.wrong_bind_events
              << " r1_corr=" << pooled.r1_correct_frames
              << " id_acc=" << (pj["enemy_id_acc"].is_null() ? -1.0 : pj["enemy_id_acc"].get<double>())
              << "\n";
  }

  std::ofstream fout(argv[2]);
  fout << out.dump(2) << "\n";
  return 0;
}
