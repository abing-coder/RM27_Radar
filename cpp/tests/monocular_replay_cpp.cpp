#include "radar/config.hpp"
#include "radar/projector.hpp"
#include "radar/tracker.hpp"
#include "radar/types.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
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

  // Optional first-line config overrides via JSONL frame fields are applied before creating projector.
  std::vector<json> frames;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    frames.push_back(json::parse(line));
  }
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
    if (ov.contains("point_source")) cfg.point_source = ov["point_source"].get<std::string>();
    if (ov.contains("car_x_ratio")) cfg.car_x_ratio = ov["car_x_ratio"].get<double>();
    if (ov.contains("car_y_ratio")) cfg.car_y_ratio = ov["car_y_ratio"].get<double>();
  }

  radar::FieldProjector projector(cfg);
  radar::VehicleTracker tracker(
      cfg.vehicle_tracker.high_confidence,
      cfg.vehicle_tracker.low_confidence,
      cfg.vehicle_tracker.confirm_hits,
      cfg.vehicle_tracker.remove_seconds);
  radar::IdentityManager identity(
      default_roster(),
      cfg.identity.decay,
      cfg.identity.min_confidence,
      cfg.identity.min_margin,
      cfg.identity.confirm_hits,
      cfg.identity.switch_hits);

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
    std::map<int, radar::Point2d> world_positions;
    std::map<int, radar::Point2d> anchor_by_tid;
    for (radar::VehicleTrack* tr : tracks) {
      if (tr->state == radar::TrackState::CONFIRMED) {
        decay_ids.push_back(tr->track_id);
      }
      if (!tr->observed) continue;
      radar::Box mbox = tr->measurement_box();
      // M0 baseline path intentionally reflects existing main/sim pipeline behavior before M2 fix.
      double px = 0.5 * (mbox.x1 + mbox.x2);
      double py = mbox.y1 + (mbox.y2 - mbox.y1) * cfg.car_y_ratio;
      anchor_by_tid[tr->track_id] = radar::Point2d{px, py};
      radar::Point2d map_xy = projector.project_image_point(px, py, img_w, img_h);
      auto [disp, ref_xy] = projector.convert_map_point(map_xy);
      tr->display_measurement = disp;
      tr->world_measurement = ref_xy;
      world_positions[tr->track_id] = ref_xy;
    }

    identity.begin_frame(decay_ids);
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
        if (ej.contains("box")) {
          const auto& ab = ej["box"];
          ev.box = radar::Box{ab[0].get<float>(), ab[1].get<float>(), ab[2].get<float>(), ab[3].get<float>()};
        }
        if (is_official_2027_role(ev.label)) {
          identity.add_evidence(ev);
        }
      }
    }

    auto assigned = identity.assign(tracks, world_positions);
    json targets_j = json::object();
    for (auto& [name, slot] : identity.slots()) {
      radar::VehicleTrack* tr = assigned.count(name) ? assigned[name] : nullptr;
      std::string state = "missing";
      std::optional<radar::Point2d> raw_pt;
      std::optional<radar::Point2d> filt_pt;
      std::optional<radar::Point2d> pred_pt;
      std::optional<radar::Point2d> pos_pt;
      if (tr != nullptr && tr->observed && tr->world_measurement.has_value()) {
        raw_pt = *tr->world_measurement;
        filt_pt = slot.world_filter.update(*tr->world_measurement, timestamp_s);
        slot.last_measured_time = timestamp_s;
        pos_pt = filt_pt;
        state = "measured";
      } else if (slot.world_filter.initialized() && slot.last_measured_time.has_value()) {
        pred_pt = slot.world_filter.predict(timestamp_s);
        if (timestamp_s - *slot.last_measured_time <= cfg.lost_predict_seconds) {
          state = "occlusion_hold";
          pos_pt = pred_pt;
        }
      }
      json tj = {
          {"state", state},
          {"track_id", tr ? json(tr->track_id) : json(nullptr)},
          {"layer", "ground_or_elevated"},
          {"valid", pos_pt.has_value() && state != "missing"},
          {"reject_reason", ""},
          {"fallback_reason", ""},
          {"source_used", "car_bottom"},
          {"raw_position_cm", point_json(raw_pt)},
          {"filtered_position_cm", point_json(filt_pt)},
          {"predicted_position_cm", point_json(pred_pt)},
          {"position_cm", point_json(pos_pt)},
      };
      if (tr && anchor_by_tid.count(tr->track_id)) {
        tj["anchor_px"] = json::array({anchor_by_tid[tr->track_id].x, anchor_by_tid[tr->track_id].y});
      } else {
        tj["anchor_px"] = nullptr;
      }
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
