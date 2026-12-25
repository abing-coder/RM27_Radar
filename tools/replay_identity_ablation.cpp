// T2 pure-shared offline ablation driver for RM27 identity reacquisition & slot release.
// Zero ground truth input. Supports:
//   - mode="identity_only": fixed tracks from diag_frames.jsonl, provenance reconstructed
//     strictly from observed track state transitions and matching raw_car_detections.
//   - mode="tracker_replay": feeds raw_car_detections through VehicleTracker with
//     VehicleTrackerOptions, matching per-frame armor detections by IoU.
#include "radar/hungarian.hpp"
#include "radar/tracker.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace radar;

namespace {

template <typename T>
T jget(const json& j, const char* key, const T& fallback) {
  if (!j.contains(key) || j[key].is_null()) return fallback;
  return j[key].get<T>();
}

Box parse_box(const json& arr) {
  return Box{arr.at(0).get<float>(), arr.at(1).get<float>(),
             arr.at(2).get<float>(), arr.at(3).get<float>()};
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3) {
    throw std::runtime_error("usage: replay_identity_ablation <diag_frames.jsonl> <options.json>");
  }
  std::ifstream input(argv[1]);
  if (!input) throw std::runtime_error(std::string("missing input file: ") + argv[1]);
  std::ifstream opt_in(argv[2]);
  if (!opt_in) throw std::runtime_error(std::string("missing options file: ") + argv[2]);
  const json ocfg = json::parse(opt_in);
  if (!ocfg.is_object()) {
    throw std::invalid_argument("replay options JSON must be an object");
  }
  static const std::set<std::string> kAllowedOptionKeys = {
      "mode",
      "high_confidence",
      "low_confidence",
      "tracker_confirm_hits",
      "remove_seconds",
      "restrict_lost_low_conf_reacq",
      "max_lost_low_reacq_seconds",
      "lost_low_reacq_max_cost",
      "suspicious_reacq_lost_seconds",
      "low_conf_position_keep_max_cost",
      "require_fresh_evidence_for_confirm",
      "min_total_evidence",
      "max_evidence_age_frames",
      "gate_color_conflict",
      "gate_motion_unreachable",
      "max_rebind_speed_cm_s",
      "rebind_margin_cm",
      "max_motion_gate_age_s",
      "reset_filter_on_track_switch",
      "filter_reset_gap_s",
      "filter_unconfirmable_before_assign",
      "evidence_strength_prior",
      "min_label_evidence_frames",
      "unmatched_cost",
      "history_window_frames",
      "switch_margin",
      "stale_label_timeout_s",
      "per_label_freshness",
      "release_stale_on_challenger",
      "challenger_holder_stale_s",
      "challenger_max_age_s",
      "challenger_min_frames",
      "challenger_min_score",
      "revoke_unverified_reacq",
      "max_unverified_low_conf_frames",
      "reacq_stale_evidence_s",
      "filter_unconfirmable_confirmed_when_stale",
      "revoke_on_out_of_roster_conflict",
      "out_of_roster_conflict_min_frames",
      "out_of_roster_holder_stale_s",
      "reacq_conflict_guard",
      "decay",
      "min_confidence",
      "min_margin",
      "confirm_hits",
      "switch_hits",
  };
  for (auto it = ocfg.begin(); it != ocfg.end(); ++it) {
    if (kAllowedOptionKeys.count(it.key()) == 0) {
      throw std::invalid_argument("unknown replay option: " + it.key());
    }
  }

  const std::string mode = jget<std::string>(ocfg, "mode", "identity_only");
  const double high_thr = jget<double>(ocfg, "high_confidence", 0.18);
  const double low_thr = jget<double>(ocfg, "low_confidence", 0.08);
  const int tr_confirm = jget<int>(ocfg, "tracker_confirm_hits", 1);
  const double remove_s = jget<double>(ocfg, "remove_seconds", 3.0);

  VehicleTrackerOptions vt_opts;
  vt_opts.restrict_lost_low_conf_reacq = jget<bool>(ocfg, "restrict_lost_low_conf_reacq", false);
  vt_opts.max_lost_low_reacq_seconds = jget<double>(ocfg, "max_lost_low_reacq_seconds", 0.6);
  vt_opts.lost_low_reacq_max_cost = jget<double>(ocfg, "lost_low_reacq_max_cost", 0.55);
  vt_opts.suspicious_reacq_lost_seconds = jget<double>(ocfg, "suspicious_reacq_lost_seconds", 0.8);
  vt_opts.low_conf_position_keep_max_cost = jget<double>(ocfg, "low_conf_position_keep_max_cost", 0.0);

  IdentityOptions id_opts;
  id_opts.require_fresh_evidence_for_confirm = jget<bool>(ocfg, "require_fresh_evidence_for_confirm", false);
  id_opts.min_total_evidence = jget<double>(ocfg, "min_total_evidence", 0.0);
  id_opts.max_evidence_age_frames = jget<int>(ocfg, "max_evidence_age_frames", 0);
  id_opts.gate_color_conflict = jget<bool>(ocfg, "gate_color_conflict", false);
  id_opts.gate_motion_unreachable = jget<bool>(ocfg, "gate_motion_unreachable", false);
  id_opts.max_rebind_speed_cm_s = jget<double>(ocfg, "max_rebind_speed_cm_s", 450.0);
  id_opts.rebind_margin_cm = jget<double>(ocfg, "rebind_margin_cm", 180.0);
  id_opts.max_motion_gate_age_s = jget<double>(ocfg, "max_motion_gate_age_s", 3.0);
  id_opts.reset_filter_on_track_switch = jget<bool>(ocfg, "reset_filter_on_track_switch", false);
  id_opts.filter_reset_gap_s = jget<double>(ocfg, "filter_reset_gap_s", 1.0);
  id_opts.filter_unconfirmable_before_assign = jget<bool>(ocfg, "filter_unconfirmable_before_assign", false);
  id_opts.evidence_strength_prior = jget<double>(ocfg, "evidence_strength_prior", 0.0);
  id_opts.min_label_evidence_frames = jget<int>(ocfg, "min_label_evidence_frames", 0);
  id_opts.unmatched_cost = jget<double>(ocfg, "unmatched_cost", 1.4);
  id_opts.history_window_frames = jget<int>(ocfg, "history_window_frames", 0);
  id_opts.switch_margin = jget<double>(ocfg, "switch_margin", 0.0);
  id_opts.stale_label_timeout_s = jget<double>(ocfg, "stale_label_timeout_s", 0.0);
  id_opts.per_label_freshness = jget<bool>(ocfg, "per_label_freshness", false);
  id_opts.release_stale_on_challenger = jget<bool>(ocfg, "release_stale_on_challenger", false);
  id_opts.challenger_holder_stale_s = jget<double>(ocfg, "challenger_holder_stale_s", 1.5);
  id_opts.challenger_max_age_s = jget<double>(ocfg, "challenger_max_age_s", 0.6);
  id_opts.challenger_min_frames = jget<int>(ocfg, "challenger_min_frames", 1);
  id_opts.challenger_min_score = jget<double>(ocfg, "challenger_min_score", 0.45);
  id_opts.revoke_unverified_reacq = jget<bool>(ocfg, "revoke_unverified_reacq", false);
  id_opts.max_unverified_low_conf_frames = jget<int>(ocfg, "max_unverified_low_conf_frames", 3);
  id_opts.reacq_stale_evidence_s = jget<double>(ocfg, "reacq_stale_evidence_s", 1.0);
  id_opts.filter_unconfirmable_confirmed_when_stale =
      jget<bool>(ocfg, "filter_unconfirmable_confirmed_when_stale", false);
  id_opts.revoke_on_out_of_roster_conflict =
      jget<bool>(ocfg, "revoke_on_out_of_roster_conflict", false);
  id_opts.out_of_roster_conflict_min_frames =
      jget<int>(ocfg, "out_of_roster_conflict_min_frames", 5);
  id_opts.out_of_roster_holder_stale_s =
      jget<double>(ocfg, "out_of_roster_holder_stale_s", 1.5);
  id_opts.reacq_conflict_guard = jget<bool>(ocfg, "reacq_conflict_guard", false);

  IdentityManager ids({"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"},
                      jget<double>(ocfg, "decay", 0.85),
                      jget<double>(ocfg, "min_confidence", 0.55),
                      jget<double>(ocfg, "min_margin", 0.12),
                      jget<int>(ocfg, "confirm_hits", 2),
                      jget<int>(ocfg, "switch_hits", 5),
                      id_opts);

  // Per-track provenance memory for identity_only mode.
  struct TrackProv {
    TrackState prev_state = TrackState::TENTATIVE;
    double last_seen_time = -1.0;
    double last_reliable_time = -1.0;
    double lost_since_time = -1.0;
    double last_reacq_gap_s = 0.0;
    bool last_match_low_conf = false;
    int consecutive_low_conf_matches = 0;
    bool reacq_unverified = false;
    bool ever_seen = false;
  };
  std::map<int, TrackProv> prov_map;
  VehicleTracker tracker(high_thr, low_thr, tr_confirm, remove_s, vt_opts);

  std::string line, run;
  int seq = 0, epoch = -1;
  double prev = -1.0;
  int unknown_conf_matches = 0;
  int missing_sim_pos_dets = 0;
  int missing_plate_team_dets = 0;
  int unmatched_src_tracks = 0;
  int unmatched_replay_tracks = 0;

  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto row = json::parse(line);
    const double ts = row.at("image_stamp_ns").get<int64_t>() * 1e-9;
    if (seq == 0) {
      run = row.at("run_id").get<std::string>();
      epoch = row.at("sim_epoch").get<int>();
    }
    if (row.at("run_id") != run || row.at("sim_epoch") != epoch ||
        row.at("proc_seq") != ++seq || ts <= prev) {
      throw std::runtime_error("need a single contiguous run");
    }
    prev = ts;

    std::vector<CarDetection> raw_dets;
    if (row.contains("raw_car_detections") && row["raw_car_detections"].is_array()) {
      for (const auto& rd : row["raw_car_detections"]) {
        if (!rd.contains("box") || !rd.contains("confidence")) continue;
        CarDetection cd;
        cd.box = parse_box(rd["box"]);
        cd.confidence = rd["confidence"].get<float>();
        if (rd.contains("sim_position_cm") && rd["sim_position_cm"].is_array() &&
            rd["sim_position_cm"].size() == 2) {
          cd.sim_position_cm = Point2d{rd["sim_position_cm"].at(0).get<double>(),
                                       rd["sim_position_cm"].at(1).get<double>()};
        } else if (mode == "tracker_replay") {
          ++missing_sim_pos_dets;
        }
        if (rd.contains("plate_team") && rd["plate_team"].is_string()) {
          const std::string pt = rd["plate_team"].get<std::string>();
          if (!pt.empty()) cd.plate_team = pt[0];
        } else if (mode == "tracker_replay") {
          ++missing_plate_team_dets;
        }
        raw_dets.push_back(cd);
      }
    }

    json measured = json::object();
    json track_boxes = json::object();
    json track_xy = json::object();
    json filtered_xy = json::object();
    json reject_reasons = json::object();
    json handoff_events = json::array();

    if (mode == "identity_only") {
      std::map<int, VehicleTrack> storage;
      std::map<int, Point2d> positions;
      std::map<int, char> committed_colors;
      std::vector<VehicleTrack*> tracks;
      std::vector<int> decay;

      for (const auto& t : row.at("tracks")) {
        int tid = t.at("track_id");
        if (storage.count(tid)) throw std::runtime_error("duplicate track");
        auto& tr = storage[tid];
        tr.track_id = tid;
        tr.observed = t.at("observed").get<bool>();
        tr.state = t.at("state") == "confirmed"
                       ? TrackState::CONFIRMED
                       : (t.at("state") == "lost" ? TrackState::LOST : TrackState::TENTATIVE);
        if (t.contains("car_box") && t["car_box"].is_array() && t["car_box"].size() == 4) {
          tr.last_detection_box = parse_box(t["car_box"]);
        }

        // Reconstruct provenance strictly from observed track state + raw_car_detections.
        auto& pv = prov_map[tid];
        const bool was_lost = pv.ever_seen && (pv.prev_state == TrackState::LOST);
        if (tr.observed) {
          double matched_conf = -1.0;
          if (tr.last_detection_box.has_value() && !raw_dets.empty()) {
            double best_iou = 0.90;
            for (const auto& rd : raw_dets) {
              double iou = box_iou(*tr.last_detection_box, rd.box);
              if (iou >= best_iou) {
                best_iou = iou;
                matched_conf = rd.confidence;
              }
            }
          }
          if (matched_conf < 0.0) {
            // Missing confidence is explicitly recorded as unknown (do NOT fabricate high-conf).
            ++unknown_conf_matches;
            if (was_lost) {
              double gap = (pv.lost_since_time >= 0.0 && ts >= pv.lost_since_time)
                               ? (ts - pv.lost_since_time)
                               : 0.0;
              pv.last_reacq_gap_s = gap;
              if (vt_opts.suspicious_reacq_lost_seconds > 0.0 &&
                  gap > vt_opts.suspicious_reacq_lost_seconds) {
                pv.reacq_unverified = true;
              }
            }
          } else {
            const bool is_high = (matched_conf >= high_thr);
            const double gap = (was_lost && pv.lost_since_time >= 0.0 && ts >= pv.lost_since_time)
                                   ? (ts - pv.lost_since_time)
                                   : ((pv.last_seen_time >= 0.0 && ts >= pv.last_seen_time) ? (ts - pv.last_seen_time) : 0.0);
            pv.last_match_low_conf = !is_high;
            if (is_high) {
              pv.last_reliable_time = ts;
              pv.consecutive_low_conf_matches = 0;
              if (was_lost) {
                pv.last_reacq_gap_s = gap;
                pv.reacq_unverified = (vt_opts.suspicious_reacq_lost_seconds > 0.0 &&
                                       gap > vt_opts.suspicious_reacq_lost_seconds);
              }
            } else {
              pv.consecutive_low_conf_matches += 1;
              if (was_lost) {
                pv.last_reacq_gap_s = gap;
                pv.reacq_unverified = true;
              }
            }
          }
          pv.last_seen_time = ts;
          pv.lost_since_time = -1.0;
        } else if (tr.state == TrackState::LOST) {
          if (pv.prev_state != TrackState::LOST) {
            pv.lost_since_time = (pv.last_seen_time >= 0.0) ? pv.last_seen_time : ts;
          }
        }
        pv.prev_state = tr.state;
        pv.ever_seen = true;

        tr.last_seen_time = pv.last_seen_time;
        tr.last_reliable_time = pv.last_reliable_time;
        tr.lost_since_time = pv.lost_since_time;
        tr.last_reacq_gap_s = pv.last_reacq_gap_s;
        tr.last_match_low_conf = pv.last_match_low_conf;
        tr.consecutive_low_conf_matches = pv.consecutive_low_conf_matches;
        tr.reacq_unverified = pv.reacq_unverified;

        if (tr.state == TrackState::CONFIRMED && (!tr.observed || t.at("armor_queried").get<bool>())) {
          decay.push_back(tid);
        }
        if (tr.observed && t.at("has_projection").get<bool>() && !t.at("proj_clamped").get<bool>()) {
          const auto& p = t.at("raw_proj_referee_xy");
          positions[tid] = {p.at(0).get<double>(), p.at(1).get<double>()};
        }
        // Track committed color from committed in-roster armors when gate_color_conflict is used.
        for (const auto& a : t.at("armors")) {
          if (a.at("in_roster").get<bool>() && a.at("color_committed").get<bool>()) {
            const std::string lbl = a.at("resolved_label").get<std::string>();
            if (!lbl.empty() && (lbl[0] == 'R' || lbl[0] == 'B')) {
              committed_colors[tid] = lbl[0];
            }
          }
        }
        tracks.push_back(&tr);
      }

      ids.begin_frame(decay, seq);
      for (const auto& t : row.at("tracks")) {
        for (const auto& a : t.at("armors")) {
          const bool committed = a.at("color_committed").get<bool>();
          const std::string rlbl = a.at("resolved_label").get<std::string>();
          if (!a.at("in_roster").get<bool>()) {
            if (committed && !rlbl.empty()) {
              ids.add_out_of_roster_evidence(
                  t.at("track_id"), rlbl, rlbl[0], seq, ts);
            }
            continue;
          }
          ArmorEvidence ev{};
          ev.track_id = t.at("track_id");
          ev.label = rlbl;
          ev.confidence = a.at("confidence");
          ev.color_committed = committed;
          ids.add_evidence(ev, seq, ts);
        }
      }
      std::map<int, IdentityAssignDebug> dbg;
      auto assigned = ids.assign(tracks, positions, &dbg, &committed_colors, ts);
      // Sync back cleared reacq_unverified flags.
      for (VehicleTrack* tr : tracks) {
        prov_map[tr->track_id].reacq_unverified = tr->reacq_unverified;
      }
      for (auto& [name, slot] : ids.slots()) {
        auto it = assigned.find(name);
        if (it != assigned.end() && positions.count(it->second->track_id)) {
          int tid = it->second->track_id;
          const Point2d fpos = slot.world_filter.update(positions.at(tid), ts);
          slot.filter_track_id = tid;
          slot.last_measured_time = ts;
          measured[name] = tid;
          track_xy[name] = json::array({positions.at(tid).x, positions.at(tid).y});
          filtered_xy[name] = json::array({fpos.x, fpos.y});
        } else if (slot.world_filter.initialized()) {
          slot.world_filter.predict(ts);
        }
      }
      for (const auto& [tid, d] : dbg) {
        if (!d.reject_reason.empty()) reject_reasons[std::to_string(tid)] = d.reject_reason;
        if (d.filter_reset_triggered || !d.handoff_reason.empty()) {
          handoff_events.push_back({{"track_id", tid},
                                    {"prev_slot_track_id", d.prev_slot_track_id},
                                    {"prev_filter_track_id", d.prev_filter_track_id},
                                    {"filter_reset_triggered", d.filter_reset_triggered},
                                    {"handoff_reason", d.handoff_reason},
                                    {"confirmed_after", d.confirmed_after}});
        }
      }
    } else if (mode == "tracker_replay") {
      auto tracks = tracker.update(raw_dets, ts);
      // Match original per-track projection & armor evidence strictly by box IoU to observed tracks.
      std::map<int, Point2d> positions;
      std::map<int, char> committed_colors;
      std::vector<int> decay;
      std::set<int> armor_queried_tids;

      struct SrcTrackInfo {
        Box box;
        bool has_proj = false;
        Point2d proj_xy;
        bool armor_queried = false;
        std::vector<std::tuple<std::string, double, bool>> armors;
        std::vector<std::string> oor_armors;
      };
      std::vector<SrcTrackInfo> src_tracks;
      for (const auto& t : row.at("tracks")) {
        if (!t.at("observed").get<bool>()) continue;
        if (!t.contains("car_box") || !t["car_box"].is_array() || t["car_box"].size() != 4) continue;
        SrcTrackInfo info;
        info.box = parse_box(t["car_box"]);
        info.has_proj = t.at("has_projection").get<bool>() && !t.at("proj_clamped").get<bool>();
        if (info.has_proj) {
          const auto& p = t.at("raw_proj_referee_xy");
          info.proj_xy = {p.at(0).get<double>(), p.at(1).get<double>()};
        }
        info.armor_queried = t.at("armor_queried").get<bool>();
        for (const auto& a : t.at("armors")) {
          const bool committed = a.at("color_committed").get<bool>();
          const std::string rlbl = a.at("resolved_label").get<std::string>();
          if (a.at("in_roster").get<bool>()) {
            info.armors.emplace_back(rlbl, a.at("confidence").get<double>(), committed);
          } else if (committed && !rlbl.empty()) {
            info.oor_armors.push_back(rlbl);
          }
        }
        src_tracks.push_back(std::move(info));
      }

      std::vector<VehicleTrack*> obs_tracks;
      for (VehicleTrack* tr : tracks) {
        if (tr->observed) obs_tracks.push_back(tr);
      }

      // Strict 1-to-1 Hungarian IoU match (IoU >= 0.50) with unmatched dummy columns.
      constexpr double kMinReplayIoU = 0.50;
      constexpr double kUnmatchedCost = 0.5001;
      constexpr double kInfeasibleCost = 10.0;
      std::vector<std::tuple<int, std::string, double, bool>> pending_evs;
      std::vector<std::pair<int, std::string>> pending_oor;
      std::set<size_t> matched_src;
      std::set<size_t> matched_obs;
      if (!obs_tracks.empty() && !src_tracks.empty()) {
        const size_t n_obs = obs_tracks.size();
        const size_t n_src = src_tracks.size();
        std::vector<std::vector<double>> cost(n_obs, std::vector<double>(n_src + n_obs, kInfeasibleCost));
        for (size_t i = 0; i < n_obs; ++i) {
          for (size_t j = 0; j < n_src; ++j) {
            const double iou = box_iou(obs_tracks[i]->measurement_box(), src_tracks[j].box);
            if (iou >= kMinReplayIoU) {
              cost[i][j] = 1.0 - iou;
            }
          }
          cost[i][n_src + i] = kUnmatchedCost;
        }
        const auto pairs = solve_linear_sum_assignment(cost);
        for (const auto& [ri, cj] : pairs) {
          if (cj < 0 || static_cast<size_t>(cj) >= n_src) continue;
          if (cost[ri][cj] >= kUnmatchedCost) continue;
          VehicleTrack* tr = obs_tracks[ri];
          const auto& info = src_tracks[cj];
          matched_obs.insert(static_cast<size_t>(ri));
          matched_src.insert(static_cast<size_t>(cj));
          if (info.has_proj) positions[tr->track_id] = info.proj_xy;
          if (info.armor_queried) armor_queried_tids.insert(tr->track_id);
          for (const auto& [lbl, conf, committed] : info.armors) {
            pending_evs.emplace_back(tr->track_id, lbl, conf, committed);
            if (committed && !lbl.empty() && (lbl[0] == 'R' || lbl[0] == 'B')) {
              committed_colors[tr->track_id] = lbl[0];
            }
          }
          for (const auto& olbl : info.oor_armors) {
            pending_oor.emplace_back(tr->track_id, olbl);
          }
        }
      }
      unmatched_replay_tracks += static_cast<int>(obs_tracks.size() - matched_obs.size());
      unmatched_src_tracks += static_cast<int>(src_tracks.size() - matched_src.size());
      for (VehicleTrack* tr : tracks) {
        if (tr->state == TrackState::CONFIRMED &&
            (!tr->observed || armor_queried_tids.count(tr->track_id) > 0)) {
          decay.push_back(tr->track_id);
        }
      }
      ids.begin_frame(decay, seq);
      for (const auto& [tid, lbl, conf, committed] : pending_evs) {
        ArmorEvidence ev{};
        ev.track_id = tid;
        ev.label = lbl;
        ev.confidence = conf;
        ev.color_committed = committed;
        ids.add_evidence(ev, seq, ts);
      }
      for (const auto& [tid, olbl] : pending_oor) {
        if (!olbl.empty()) ids.add_out_of_roster_evidence(tid, olbl, olbl[0], seq, ts);
      }
      std::map<int, IdentityAssignDebug> dbg;
      auto assigned = ids.assign(tracks, positions, &dbg, &committed_colors, ts);
      for (auto& [name, slot] : ids.slots()) {
        auto it = assigned.find(name);
        if (it != assigned.end() && positions.count(it->second->track_id)) {
          int tid = it->second->track_id;
          const Point2d fpos = slot.world_filter.update(positions.at(tid), ts);
          slot.filter_track_id = tid;
          slot.last_measured_time = ts;
          measured[name] = tid;
          track_xy[name] = json::array({positions.at(tid).x, positions.at(tid).y});
          filtered_xy[name] = json::array({fpos.x, fpos.y});
        } else if (slot.world_filter.initialized()) {
          slot.world_filter.predict(ts);
        }
      }
      for (const auto& [tid, d] : dbg) {
        if (!d.reject_reason.empty()) reject_reasons[std::to_string(tid)] = d.reject_reason;
        if (d.filter_reset_triggered || !d.handoff_reason.empty()) {
          handoff_events.push_back({{"track_id", tid},
                                    {"prev_slot_track_id", d.prev_slot_track_id},
                                    {"prev_filter_track_id", d.prev_filter_track_id},
                                    {"filter_reset_triggered", d.filter_reset_triggered},
                                    {"handoff_reason", d.handoff_reason},
                                    {"confirmed_after", d.confirmed_after}});
        }
      }
    } else {
      throw std::runtime_error("unknown mode: " + mode);
    }

    json out_row = {{"run_id", run},
                    {"sim_epoch", epoch},
                    {"proc_seq", seq},
                    {"image_stamp_ns", row.at("image_stamp_ns")},
                    {"measured", measured},
                    {"track_xy", track_xy},
                    {"filtered_xy", filtered_xy},
                    {"handoff_events", handoff_events},
                    {"unknown_conf_matches", unknown_conf_matches},
                    {"reject_reasons", reject_reasons}};
    if (mode == "tracker_replay") {
      out_row["tracker_replay_stats"] = {
          {"unmatched_src_tracks", unmatched_src_tracks},
          {"unmatched_replay_tracks", unmatched_replay_tracks},
          {"missing_sim_pos_dets", missing_sim_pos_dets},
          {"missing_plate_team_dets", missing_plate_team_dets},
      };
    }
    std::cout << out_row.dump() << '\n';
  }
  if (seq == 0 || input.bad()) throw std::runtime_error("empty or incomplete input");
  return 0;
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 2;
}
