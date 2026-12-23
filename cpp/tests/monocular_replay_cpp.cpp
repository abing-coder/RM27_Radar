#include "radar/blind_zone.hpp"
#include "radar/config.hpp"
#include "radar/kalman.hpp"
#include "radar/projection_anchor.hpp"
#include "radar/projector.hpp"
#include "radar/tracker.hpp"
#include "radar/types.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

json point_json(const std::optional<radar::Point2d>& pt) {
  if (!pt.has_value()) return nullptr;
  return json::array({pt->x, pt->y});
}

std::vector<std::string> default_roster() {
  return {"B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"};
}

bool is_official_2027_role(const std::string& label) {
  return label.size() == 2 && (label[0] == 'R' || label[0] == 'B') &&
         (label[1] == '1' || label[1] == '3' || label[1] == '4' || label[1] == '7');
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: monocular_replay_cpp <config.yaml> <input.jsonl> <output.jsonl>\n";
    return 2;
  }
  const std::string config_path = argv[1];
  const std::string input_path = argv[2];
  const std::string output_path = argv[3];

  radar::RadarConfig cfg = radar::load_radar_config(config_path);
  std::ifstream ifs(input_path);
  if (!ifs.is_open()) {
    std::cerr << "Cannot open replay input: " << input_path << "\n";
    return 2;
  }
  std::ofstream ofs(output_path);
  if (!ofs.is_open()) {
    std::cerr << "Cannot open replay output: " << output_path << "\n";
    return 2;
  }

  std::vector<json> frames;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    frames.push_back(json::parse(line));
  }
  radar::IdentityOptions id_opts;
  id_opts.require_fresh_evidence_for_confirm = cfg.identity.require_fresh_evidence_for_confirm;
  id_opts.min_total_evidence = cfg.identity.min_total_evidence;
  id_opts.max_evidence_age_frames = cfg.identity.max_evidence_age_frames;
  id_opts.gate_color_conflict = cfg.identity.gate_color_conflict;
  id_opts.gate_motion_unreachable = cfg.identity.gate_motion_unreachable;
  id_opts.max_rebind_speed_cm_s = cfg.identity.max_rebind_speed_cm_s;
  id_opts.rebind_margin_cm = cfg.identity.rebind_margin_cm;
  id_opts.max_motion_gate_age_s = cfg.identity.max_motion_gate_age_s;
  id_opts.reset_filter_on_track_switch = cfg.identity.reset_filter_on_track_switch;
  id_opts.filter_reset_gap_s = cfg.identity.filter_reset_gap_s;
  id_opts.filter_unconfirmable_before_assign = cfg.identity.filter_unconfirmable_before_assign;
  id_opts.evidence_strength_prior = cfg.identity.evidence_strength_prior;
  id_opts.min_label_evidence_frames = cfg.identity.min_label_evidence_frames;
  id_opts.unmatched_cost = cfg.identity.unmatched_cost;
  id_opts.history_window_frames = cfg.identity.history_window_frames;
  id_opts.switch_margin = cfg.identity.switch_margin;
  id_opts.stale_label_timeout_s = cfg.identity.stale_label_timeout_s;
  id_opts.per_label_freshness = cfg.identity.per_label_freshness;
  id_opts.release_stale_on_challenger = cfg.identity.release_stale_on_challenger;
  id_opts.challenger_holder_stale_s = cfg.identity.challenger_holder_stale_s;
  id_opts.challenger_max_age_s = cfg.identity.challenger_max_age_s;
  id_opts.challenger_min_frames = cfg.identity.challenger_min_frames;
  id_opts.challenger_min_score = cfg.identity.challenger_min_score;
  id_opts.revoke_unverified_reacq = cfg.identity.revoke_unverified_reacq;
  id_opts.max_unverified_low_conf_frames = cfg.identity.max_unverified_low_conf_frames;
  id_opts.reacq_stale_evidence_s = cfg.identity.reacq_stale_evidence_s;
  id_opts.filter_unconfirmable_confirmed_when_stale =
      cfg.identity.filter_unconfirmable_confirmed_when_stale;
  id_opts.revoke_on_out_of_roster_conflict =
      cfg.identity.revoke_on_out_of_roster_conflict;
  id_opts.out_of_roster_conflict_min_frames =
      cfg.identity.out_of_roster_conflict_min_frames;
  id_opts.out_of_roster_holder_stale_s =
      cfg.identity.out_of_roster_holder_stale_s;

  radar::VehicleTrackerOptions vt_opts;
  vt_opts.restrict_lost_low_conf_reacq = cfg.vehicle_tracker.restrict_lost_low_conf_reacq;
  vt_opts.max_lost_low_reacq_seconds = cfg.vehicle_tracker.max_lost_low_reacq_seconds;
  vt_opts.lost_low_reacq_max_cost = cfg.vehicle_tracker.lost_low_reacq_max_cost;
  vt_opts.suspicious_reacq_lost_seconds = cfg.vehicle_tracker.suspicious_reacq_lost_seconds;
  vt_opts.low_conf_position_keep_max_cost = cfg.vehicle_tracker.low_conf_position_keep_max_cost;

  if (!frames.empty() && frames.front().contains("config_overrides")) {
    const auto& ov = frames.front()["config_overrides"];
    if (ov.contains("side")) {
      std::string s = ov["side"].get<std::string>();
      if (!s.empty()) cfg.side = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    }
    if (ov.contains("calib_red")) cfg.calib_red = ov["calib_red"].get<std::string>();
    if (ov.contains("calib_blue")) cfg.calib_blue = ov["calib_blue"].get<std::string>();
    if (ov.contains("map_mask")) cfg.map_mask = ov["map_mask"].get<std::string>();
    if (ov.contains("map_backup")) cfg.map_backup = ov["map_backup"].get<std::string>();
    if (ov.contains("point_source")) {
      cfg.point_source = radar::normalize_point_source(
          ov["point_source"].get<std::string>(), /*allow_sim_modes=*/true);
    }
    if (ov.contains("car_x_ratio")) cfg.car_x_ratio = ov["car_x_ratio"].get<double>();
    if (ov.contains("car_y_ratio")) cfg.car_y_ratio = ov["car_y_ratio"].get<double>();
    if (ov.contains("armor_x_ratio")) cfg.armor_x_ratio = ov["armor_x_ratio"].get<double>();
    if (ov.contains("armor_y_ratio")) cfg.armor_y_ratio = ov["armor_y_ratio"].get<double>();
    if (ov.contains("position_filter_type")) {
      cfg.position_filter.type = ov["position_filter_type"].get<std::string>();
    }
    if (ov.contains("position_filter_window")) {
      cfg.position_filter.window_size = std::max(1, ov["position_filter_window"].get<int>());
    }
    if (ov.contains("lost_predict_seconds")) {
      cfg.lost_predict_seconds = ov["lost_predict_seconds"].get<double>();
    }
    if (ov.contains("blind_zone_enabled")) {
      cfg.blind_zone.enabled = ov["blind_zone_enabled"].get<bool>();
    }
    if (ov.contains("blind_zone_mode")) {
      cfg.blind_zone.mode = ov["blind_zone_mode"].get<std::string>();
    }
    if (ov.contains("history_window_frames")) {
      id_opts.history_window_frames = std::max(0, ov["history_window_frames"].get<int>());
    }
    if (ov.contains("switch_margin")) {
      id_opts.switch_margin = std::max(0.0, ov["switch_margin"].get<double>());
    }
    if (ov.contains("stale_label_timeout_s")) {
      id_opts.stale_label_timeout_s = std::max(0.0, ov["stale_label_timeout_s"].get<double>());
    }
    if (ov.contains("require_fresh_evidence_for_confirm")) {
      id_opts.require_fresh_evidence_for_confirm = ov["require_fresh_evidence_for_confirm"].get<bool>();
    }
    if (ov.contains("gate_color_conflict")) {
      id_opts.gate_color_conflict = ov["gate_color_conflict"].get<bool>();
    }
    if (ov.contains("reset_filter_on_track_switch")) {
      id_opts.reset_filter_on_track_switch = ov["reset_filter_on_track_switch"].get<bool>();
    }
    if (ov.contains("per_label_freshness")) {
      id_opts.per_label_freshness = ov["per_label_freshness"].get<bool>();
    }
    if (ov.contains("release_stale_on_challenger")) {
      id_opts.release_stale_on_challenger = ov["release_stale_on_challenger"].get<bool>();
    }
    if (ov.contains("challenger_holder_stale_s")) {
      id_opts.challenger_holder_stale_s = std::max(0.0, ov["challenger_holder_stale_s"].get<double>());
    }
    if (ov.contains("challenger_max_age_s")) {
      id_opts.challenger_max_age_s = std::max(0.0, ov["challenger_max_age_s"].get<double>());
    }
    if (ov.contains("challenger_min_frames")) {
      id_opts.challenger_min_frames = std::max(1, ov["challenger_min_frames"].get<int>());
    }
    if (ov.contains("challenger_min_score")) {
      id_opts.challenger_min_score = std::max(0.0, ov["challenger_min_score"].get<double>());
    }
    if (ov.contains("revoke_unverified_reacq")) {
      id_opts.revoke_unverified_reacq = ov["revoke_unverified_reacq"].get<bool>();
    }
    if (ov.contains("max_unverified_low_conf_frames")) {
      id_opts.max_unverified_low_conf_frames = std::max(0, ov["max_unverified_low_conf_frames"].get<int>());
    }
    if (ov.contains("reacq_stale_evidence_s")) {
      id_opts.reacq_stale_evidence_s = std::max(0.0, ov["reacq_stale_evidence_s"].get<double>());
    }
    if (ov.contains("filter_unconfirmable_before_assign")) {
      id_opts.filter_unconfirmable_before_assign = ov["filter_unconfirmable_before_assign"].get<bool>();
    }
    if (ov.contains("filter_unconfirmable_confirmed_when_stale")) {
      id_opts.filter_unconfirmable_confirmed_when_stale = ov["filter_unconfirmable_confirmed_when_stale"].get<bool>();
    }
    if (ov.contains("revoke_on_out_of_roster_conflict")) {
      id_opts.revoke_on_out_of_roster_conflict = ov["revoke_on_out_of_roster_conflict"].get<bool>();
    }
    if (ov.contains("out_of_roster_conflict_min_frames")) {
      id_opts.out_of_roster_conflict_min_frames =
          std::max(1, ov["out_of_roster_conflict_min_frames"].get<int>());
    }
    if (ov.contains("out_of_roster_holder_stale_s")) {
      id_opts.out_of_roster_holder_stale_s =
          std::max(0.0, ov["out_of_roster_holder_stale_s"].get<double>());
    }
    if (ov.contains("evidence_strength_prior")) {
      id_opts.evidence_strength_prior = std::max(0.0, ov["evidence_strength_prior"].get<double>());
    }
    if (ov.contains("restrict_lost_low_conf_reacq")) {
      vt_opts.restrict_lost_low_conf_reacq = ov["restrict_lost_low_conf_reacq"].get<bool>();
    }
    if (ov.contains("max_lost_low_reacq_seconds")) {
      vt_opts.max_lost_low_reacq_seconds = std::max(0.0, ov["max_lost_low_reacq_seconds"].get<double>());
    }
    if (ov.contains("lost_low_reacq_max_cost")) {
      vt_opts.lost_low_reacq_max_cost = std::max(0.0, ov["lost_low_reacq_max_cost"].get<double>());
    }
    if (ov.contains("suspicious_reacq_lost_seconds")) {
      vt_opts.suspicious_reacq_lost_seconds = std::max(0.0, ov["suspicious_reacq_lost_seconds"].get<double>());
    }
    if (ov.contains("low_conf_position_keep_max_cost")) {
      vt_opts.low_conf_position_keep_max_cost =
          std::max(0.0, ov["low_conf_position_keep_max_cost"].get<double>());
    }
  }

  radar::AnchorConfig acfg;
  acfg.point_source = cfg.point_source;
  acfg.car_x_ratio = cfg.car_x_ratio;
  acfg.car_y_ratio = cfg.car_y_ratio;
  acfg.armor_x_ratio = cfg.armor_x_ratio;
  acfg.armor_y_ratio = cfg.armor_y_ratio;

  radar::FieldProjector projector(cfg);
  radar::VehicleTracker tracker(
      cfg.vehicle_tracker.high_confidence,
      cfg.vehicle_tracker.low_confidence,
      cfg.vehicle_tracker.confirm_hits,
      cfg.vehicle_tracker.remove_seconds,
      vt_opts);
  radar::IdentityManager identity(
      default_roster(),
      cfg.identity.decay,
      cfg.identity.min_confidence,
      cfg.identity.min_margin,
      cfg.identity.confirm_hits,
      cfg.identity.switch_hits,
      id_opts);

  const radar::PositionFilterType pft = radar::parse_position_filter_type(cfg.position_filter.type);
  for (auto& [sname, slot] : identity.slots()) {
    (void)sname;
    slot.world_filter.configure(pft, cfg.position_filter.window_size);
  }

  radar::BlindZoneConfig bzc;
  bzc.enabled = cfg.blind_zone.enabled;
  bzc.mode = cfg.blind_zone.mode;
  bzc.roles = cfg.blind_zone.roles;
  bzc.base_time = cfg.blind_zone.base_time;
  bzc.offset_time = cfg.blind_zone.offset_time;
  bzc.max_blind_seconds = cfg.blind_zone.max_blind_seconds;
  bzc.min_speed_cm_s = cfg.blind_zone.min_speed_cm_s;
  bzc.min_heading_cos = cfg.blind_zone.min_heading_cos;
  bzc.points = cfg.blind_zone.points;
  bzc.interior_routes = cfg.blind_zone.interior_routes;

  for (const auto& fj : frames) {
    const int frame_idx = fj.value("frame_idx", 0);
    const double timestamp_s = fj.value("timestamp_s", 0.0);
    const std::string clock_domain = fj.value("clock_domain", "offline_replay");
    const int img_w = fj.value("img_w", 1600);
    const int img_h = fj.value("img_h", 1000);

    std::vector<radar::CarDetection> car_dets;
    if (fj.contains("car_dets")) {
      for (const auto& dj : fj["car_dets"]) {
        radar::CarDetection cd;
        const auto& b = dj.at("box");
        cd.box = radar::Box{b[0].get<float>(), b[1].get<float>(), b[2].get<float>(), b[3].get<float>()};
        cd.confidence = dj.value("confidence", 0.9f);
        car_dets.push_back(cd);
      }
    }

    auto tracks = tracker.update(car_dets, timestamp_s);
    std::vector<int> decay_ids;
    for (radar::VehicleTrack* tr : tracks) {
      if (tr->state == radar::TrackState::CONFIRMED) {
        decay_ids.push_back(tr->track_id);
      }
    }

    identity.begin_frame(decay_ids, frame_idx);
    std::map<int, std::vector<radar::ArmorDetection>> same_frame_armors_by_tid;
    std::map<int, char> committed_colors;
    if (fj.contains("armor_evs")) {
      for (const auto& ej : fj["armor_evs"]) {
        radar::ArmorEvidence ev;
        const int det_idx = ej.value("car_det_idx", -1);
        int tid = ej.value("track_id", -1);
        if (tid < 0 && det_idx >= 0 && det_idx < static_cast<int>(car_dets.size())) {
          double best_iou = -1.0;
          for (radar::VehicleTrack* tr : tracks) {
            if (!tr->observed) continue;
            double iou = radar::box_iou(tr->measurement_box(), car_dets[det_idx].box);
            if (iou > best_iou) {
              best_iou = iou;
              tid = tr->track_id;
            }
          }
        }
        if (tid < 0) continue;
        ev.track_id = tid;
        ev.label = ej.value("label", "");
        ev.confidence = ej.value("confidence", 0.0);
        ev.color_committed = ej.value("color_committed", true);
        std::string lc = ej.value("light_color", "");
        ev.light_color = lc.empty() ? '\0' : lc[0];
        if (ev.color_committed && (ev.light_color == 'R' || ev.light_color == 'B')) {
          committed_colors[tid] = ev.light_color;
        }
        if (ej.contains("box")) {
          const auto& ab = ej["box"];
          ev.box = radar::Box{ab[0].get<float>(), ab[1].get<float>(), ab[2].get<float>(), ab[3].get<float>()};
          radar::ArmorDetection ad;
          ad.class_name = ev.label;
          ad.box = ev.box;
          ad.confidence = static_cast<float>(ev.confidence);
          same_frame_armors_by_tid[tid].push_back(ad);
        }
        if (is_official_2027_role(ev.label)) {
          identity.add_evidence(ev, frame_idx, timestamp_s);
        }
      }
    }

    std::map<int, radar::Point2d> world_positions;
    std::map<int, radar::AnchorSelection> anchor_by_tid;
    std::map<int, radar::ProjectionDetail> proj_by_tid;
    for (radar::VehicleTrack* tr : tracks) {
      if (!tr->observed) continue;
      radar::Box mbox = tr->measurement_box();
      std::optional<radar::Box> same_armor;
      if (auto ait = same_frame_armors_by_tid.find(tr->track_id); ait != same_frame_armors_by_tid.end()) {
        if (auto best = radar::select_best_same_frame_armor(ait->second); best.has_value()) {
          same_armor = best->box;
        }
      }
      auto anchor = radar::select_projection_anchor(mbox, same_armor, acfg, img_w, img_h);
      auto proj = projector.project_image_point_detailed(anchor.px.x, anchor.px.y, img_w, img_h);
      anchor_by_tid[tr->track_id] = anchor;
      proj_by_tid[tr->track_id] = proj;
      if (proj.valid) {
        tr->display_measurement = proj.display_xy;
        tr->world_measurement = proj.referee_xy;
        world_positions[tr->track_id] = proj.referee_xy;
      } else {
        tr->display_measurement.reset();
        tr->world_measurement.reset();
      }
    }

    auto assigned = identity.assign(tracks, world_positions, nullptr, &committed_colors, timestamp_s);
    json targets_j = json::object();
    for (auto& [name, slot] : identity.slots()) {
      radar::VehicleTrack* tr = assigned.count(name) ? assigned[name] : nullptr;
      std::string state = "missing";
      std::optional<radar::Point2d> raw_pt;
      std::optional<radar::Point2d> filt_pt;
      std::optional<radar::Point2d> pred_pt;
      std::optional<radar::Point2d> pos_pt;
      std::string layer = "unknown";
      std::string reject_reason;
      std::string fallback_reason;
      std::string blind_stop_reason;
      std::string source_used = acfg.point_source;
      json anchor_px_j = nullptr;

      if (tr != nullptr) {
        if (auto ait = anchor_by_tid.find(tr->track_id); ait != anchor_by_tid.end()) {
          source_used = ait->second.source_used;
          fallback_reason = ait->second.fallback_reason;
          anchor_px_j = json::array({ait->second.px.x, ait->second.px.y});
        }
        if (auto pit = proj_by_tid.find(tr->track_id); pit != proj_by_tid.end()) {
          layer = pit->second.layer;
          reject_reason = pit->second.reject_reason;
        }
      }

      if (tr != nullptr && tr->observed && tr->world_measurement.has_value()) {
        raw_pt = *tr->world_measurement;
        filt_pt = slot.world_filter.update(*tr->world_measurement, timestamp_s);
        slot.last_measured_time = timestamp_s;
        slot.blind_cache.clear();
        pos_pt = filt_pt;
        state = "measured";
      } else if (slot.world_filter.initialized() && slot.last_measured_time.has_value()) {
        pred_pt = slot.world_filter.predict(timestamp_s);
        if (timestamp_s - *slot.last_measured_time <= cfg.lost_predict_seconds) {
          state = "occlusion_hold";
          pos_pt = pred_pt;
        } else {
          auto bp = radar::predict_blind_zone(
              name, cfg.side, bzc,
              slot.world_filter.position(),
              slot.world_filter.last_velocity_snapshot(),
              *slot.last_measured_time,
              timestamp_s,
              0.0,
              slot.blind_cache);
          pred_pt = bp.point_cm;
          pos_pt = bp.point_cm;
          blind_stop_reason = bp.stop_reason;
          state = bp.point_cm.has_value() ? "blind_prediction" : "missing";
        }
      }
      json tj = {
          {"state", state},
          {"track_id", tr ? json(tr->track_id) : json(nullptr)},
          {"layer", layer},
          {"valid", pos_pt.has_value() && state != "missing"},
          {"reject_reason", reject_reason},
          {"fallback_reason", fallback_reason},
          {"blind_stop_reason", blind_stop_reason},
          {"source_used", source_used},
          {"raw_position_cm", point_json(raw_pt)},
          {"filtered_position_cm", point_json(filt_pt)},
          {"predicted_position_cm", point_json(pred_pt)},
          {"position_cm", point_json(pos_pt)},
          {"anchor_px", anchor_px_j},
      };
      targets_j[name] = std::move(tj);
    }

    json out_row = {
        {"frame_idx", frame_idx},
        {"timestamp_s", timestamp_s},
        {"clock_domain", clock_domain},
        {"targets", std::move(targets_j)},
    };
    ofs << out_row.dump() << "\n";
  }
  return 0;
}
