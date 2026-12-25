#include "radar/config.hpp"
#include "radar/projection_anchor.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace radar {

namespace {

template <typename T>
T read_or(const YAML::Node& node, const char* key, const T& fallback) {
  if (!node || !node[key] || node[key].IsNull()) return fallback;
  return node[key].as<T>();
}

std::string normalize_filter_type(const std::string& raw) {
  std::string s;
  for (char c : raw) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  if (s.empty() || s == "kalman") return "kalman";
  if (s == "none" || s == "raw" || s == "off") return "none";
  if (s == "sliding_window" || s == "window") return "sliding_window";
  throw std::invalid_argument("unknown position_filter.type: " + raw);
}

std::string normalize_bz_mode(const std::string& raw) {
  std::string s;
  for (char c : raw) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  if (s.empty() || s == "legacy" || s == "b0") return "legacy";
  if (s == "pnx_fixed" || s == "fixed" || s == "b1") return "pnx_fixed";
  if (s == "route_2027" || s == "route" || s == "b2") return "route_2027";
  throw std::invalid_argument("unknown blind_zone.mode: " + raw);
}

std::string normalize_schedule_mode(const std::string& raw) {
  std::string s;
  for (char c : raw) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  if (s.empty() || s == "serial") return "serial";
  if (s == "pipeline") return "pipeline";
  throw std::invalid_argument("unknown inference.schedule_mode: " + raw);
}

}  // namespace

RadarConfig load_radar_config(const std::string& path) {
  YAML::Node root = YAML::LoadFile(path);
  if (!root || !root.IsMap()) {
    throw std::runtime_error("Invalid config.yaml: " + path);
  }

  RadarConfig cfg;

  if (auto g = root["global"]) {
    std::string st = read_or<std::string>(g, "state", "R");
    cfg.side = st.empty() ? 'R' : static_cast<char>(std::toupper(static_cast<unsigned char>(st[0])));
    cfg.map_season = read_or<std::string>(g, "map_season", "");
    cfg.camera_mode = read_or<std::string>(g, "camera_mode", "test");
    if (g["map_size"] && g["map_size"].IsSequence() && g["map_size"].size() == 2) {
      cfg.map_size = {g["map_size"][0].as<int>(), g["map_size"][1].as<int>()};
    }
    if (auto t = g["test"]) {
      cfg.test_video_path = read_or<std::string>(t, "video_path", "");
      cfg.test_loop = read_or<bool>(t, "loop", true);
      cfg.test_start_frame = read_or<int>(t, "start_frame", 0);
      cfg.test_playback_speed = read_or<double>(t, "playback_speed", 1.0);
    }
  }

  if (auto alg = root["algorithm"]) {
    if (auto vt = alg["vehicle_tracker"]) {
      cfg.vehicle_tracker.high_confidence = read_or(vt, "high_confidence", 0.30);
      cfg.vehicle_tracker.low_confidence = read_or(vt, "low_confidence", 0.10);
      cfg.vehicle_tracker.confirm_hits = read_or(vt, "confirm_hits", 2);
      cfg.vehicle_tracker.remove_seconds = read_or(vt, "remove_seconds", 3.0);
      cfg.vehicle_tracker.draw_tentative = read_or(vt, "draw_tentative", false);
      cfg.vehicle_tracker.draw_lost = read_or(vt, "draw_lost", false);
      cfg.vehicle_tracker.restrict_lost_low_conf_reacq =
          read_or(vt, "restrict_lost_low_conf_reacq", false);
      cfg.vehicle_tracker.max_lost_low_reacq_seconds =
          std::max(0.0, read_or(vt, "max_lost_low_reacq_seconds", 0.6));
      cfg.vehicle_tracker.lost_low_reacq_max_cost =
          std::max(0.0, read_or(vt, "lost_low_reacq_max_cost", 0.55));
      cfg.vehicle_tracker.suspicious_reacq_lost_seconds =
          std::max(0.0, read_or(vt, "suspicious_reacq_lost_seconds", 0.8));
      cfg.vehicle_tracker.low_conf_position_keep_max_cost =
          std::max(0.0, read_or(vt, "low_conf_position_keep_max_cost", 0.0));
    }
    if (auto ar = alg["armor_roi"]) {
      cfg.armor_roi.size = read_or(ar, "size", 320);
      cfg.armor_roi.margin_ratio = read_or(ar, "margin_ratio", 0.08);
      cfg.armor_roi.top_k = read_or(ar, "top_k", 2);
      cfg.armor_roi.refresh_interval = std::max(1, read_or(ar, "refresh_interval", 1));
      cfg.armor_roi.priority_reacq_budget = std::max(0, read_or(ar, "priority_reacq_budget", 0));
    }
    if (auto id = alg["identity"]) {
      cfg.identity.decay = read_or(id, "decay", 0.85);
      cfg.identity.min_confidence = read_or(id, "min_confidence", 0.60);
      cfg.identity.min_margin = read_or(id, "min_margin", 0.15);
      cfg.identity.confirm_hits = read_or(id, "confirm_hits", 3);
      cfg.identity.switch_hits = read_or(id, "switch_hits", 5);
      cfg.identity.require_fresh_evidence_for_confirm =
          read_or(id, "require_fresh_evidence_for_confirm", false);
      cfg.identity.min_total_evidence = read_or(id, "min_total_evidence", 0.0);
      cfg.identity.max_evidence_age_frames = read_or(id, "max_evidence_age_frames", 0);
      cfg.identity.gate_color_conflict = read_or(id, "gate_color_conflict", false);
      cfg.identity.gate_motion_unreachable = read_or(id, "gate_motion_unreachable", false);
      cfg.identity.max_rebind_speed_cm_s = read_or(id, "max_rebind_speed_cm_s", 450.0);
      cfg.identity.rebind_margin_cm = read_or(id, "rebind_margin_cm", 180.0);
      cfg.identity.max_motion_gate_age_s = read_or(id, "max_motion_gate_age_s", 3.0);
      cfg.identity.reset_filter_on_track_switch =
          read_or(id, "reset_filter_on_track_switch", false);
      cfg.identity.filter_reset_gap_s = read_or(id, "filter_reset_gap_s", 1.0);
      cfg.identity.filter_unconfirmable_before_assign =
          read_or(id, "filter_unconfirmable_before_assign", false);
      cfg.identity.evidence_strength_prior = read_or(id, "evidence_strength_prior", 0.0);
      cfg.identity.min_label_evidence_frames = read_or(id, "min_label_evidence_frames", 0);
      cfg.identity.unmatched_cost = read_or(id, "unmatched_cost", 1.4);
      cfg.identity.history_window_frames = std::max(0, read_or(id, "history_window_frames", 0));
      cfg.identity.switch_margin = std::max(0.0, read_or(id, "switch_margin", 0.0));
      cfg.identity.stale_label_timeout_s = std::max(0.0, read_or(id, "stale_label_timeout_s", 0.0));
      cfg.identity.per_label_freshness = read_or(id, "per_label_freshness", false);
      cfg.identity.release_stale_on_challenger = read_or(id, "release_stale_on_challenger", false);
      cfg.identity.challenger_holder_stale_s =
          std::max(0.0, read_or(id, "challenger_holder_stale_s", 1.5));
      cfg.identity.challenger_max_age_s =
          std::max(0.0, read_or(id, "challenger_max_age_s", 0.6));
      cfg.identity.challenger_min_frames = std::max(1, read_or(id, "challenger_min_frames", 1));
      cfg.identity.challenger_min_score =
          std::max(0.0, read_or(id, "challenger_min_score", 0.45));
      cfg.identity.revoke_unverified_reacq = read_or(id, "revoke_unverified_reacq", false);
      cfg.identity.max_unverified_low_conf_frames =
          std::max(0, read_or(id, "max_unverified_low_conf_frames", 3));
      cfg.identity.reacq_stale_evidence_s =
          std::max(0.0, read_or(id, "reacq_stale_evidence_s", 1.0));
      cfg.identity.filter_unconfirmable_confirmed_when_stale =
          read_or(id, "filter_unconfirmable_confirmed_when_stale", false);
      cfg.identity.revoke_on_out_of_roster_conflict =
          read_or(id, "revoke_on_out_of_roster_conflict", false);
      cfg.identity.out_of_roster_conflict_min_frames =
          std::max(1, read_or(id, "out_of_roster_conflict_min_frames", 5));
      cfg.identity.out_of_roster_holder_stale_s =
          std::max(0.0, read_or(id, "out_of_roster_holder_stale_s", 1.5));
      cfg.identity.reacq_conflict_guard =
          read_or(id, "reacq_conflict_guard", false);
    }
    if (auto pf = alg["position_filter"]) {
      cfg.position_filter.type = normalize_filter_type(read_or<std::string>(pf, "type", "kalman"));
      cfg.position_filter.window_size = std::max(1, read_or(pf, "window_size", 5));
    }
    if (auto lt = alg["lost_target"]) {
      cfg.lost_predict_seconds = read_or(lt, "predict_seconds", 0.8);
    }
  }

  if (auto pr = root["projection"]) {
    cfg.point_source = normalize_point_source(
        read_or<std::string>(pr, "point_source", "car_bottom"),
        /*allow_sim_modes=*/false);
    cfg.car_x_ratio = read_or(pr, "car_x_ratio", 0.5);
    cfg.car_y_ratio = read_or(pr, "car_y_ratio", 0.92);
    cfg.armor_x_ratio = read_or(pr, "armor_x_ratio", 0.5);
    cfg.armor_y_ratio = read_or(pr, "armor_y_ratio", 1.5);
    cfg.allow_out_of_roster_armor_geometry = read_or(pr, "allow_out_of_roster_armor_geometry", false);
    cfg.runtime_undistort = read_or(pr, "runtime_undistort", false);
    if (auto oa = pr["occlusion_aware"]; oa && oa.IsDefined() && !oa.IsNull()) {
      cfg.projection_occlusion_aware = oa.as<bool>();
      cfg.projection_occlusion_aware_explicit = true;
    } else {
      cfg.projection_occlusion_aware = false;
      cfg.projection_occlusion_aware_explicit = false;
    }
    std::string om = read_or<std::string>(pr, "occlusion_mode", "full");
    if (om != "full" && om != "assoc_only" && om != "layer_only" && om != "plate_depth_only") {
      throw std::invalid_argument("unknown projection.occlusion_mode: " + om);
    }
    cfg.projection_occlusion_mode = om;
    cfg.projection_diag_details = read_or(pr, "diag_details", false);
  }

  if (auto inf = root["inference"]) {
    if (inf["car_img_size"] && inf["car_img_size"].IsSequence() && inf["car_img_size"].size() == 2) {
      cfg.car_img_h = inf["car_img_size"][0].as<int>();
      cfg.car_img_w = inf["car_img_size"][1].as<int>();
    }
    cfg.armor_conf_threshold = read_or(inf, "armor_conf_threshold", 0.40);
    cfg.openvino_device = read_or<std::string>(inf, "openvino_device", "CPU");
    cfg.car_openvino_device = read_or<std::string>(inf, "car_openvino_device", "");
    cfg.armor_openvino_device = read_or<std::string>(inf, "armor_openvino_device", "");
    cfg.openvino_cache_dir = read_or<std::string>(inf, "openvino_cache_dir", ".runtime/ov_cache");
    cfg.schedule_mode = normalize_schedule_mode(read_or<std::string>(inf, "schedule_mode", "serial"));
    cfg.strict_device = read_or<bool>(inf, "strict_device", false);
    cfg.armor_pool_size = std::max(0, read_or(inf, "armor_pool_size", 0));
    cfg.max_inflight_frames = std::max(1, read_or(inf, "max_inflight_frames", 2));
    cfg.prefetch_car_frames = std::max(1, read_or(inf, "prefetch_car_frames", 1));
    cfg.realtime_latest_queue = std::max(1, read_or(inf, "realtime_latest_queue", 1));
    cfg.offline_drain_all_rois = read_or<bool>(inf, "offline_drain_all_rois", true);
    cfg.realtime_max_rois = std::max(0, read_or(inf, "realtime_max_rois", 0));
  }
  if (cfg.car_openvino_device.empty()) cfg.car_openvino_device = cfg.openvino_device;
  if (cfg.armor_openvino_device.empty()) cfg.armor_openvino_device = cfg.openvino_device;

  if (auto vc = root["vehicle_color_hold"]) {
    cfg.vehicle_color.enabled = read_or(vc, "enabled", true);
    cfg.vehicle_color.confirmation_count = read_or(vc, "confirmation_count", 3);
    cfg.vehicle_color.switch_confirmation_count = read_or(vc, "switch_confirmation_count", 5);
    cfg.vehicle_color.single_bar_confirmation_count = read_or(vc, "single_bar_confirmation_count", 5);
    cfg.vehicle_color.compact_pair_confirmation_count = read_or(vc, "compact_pair_confirmation_count", 5);
    cfg.vehicle_color.compact_pair_window_enabled = read_or(vc, "compact_pair_window_enabled", false);
    cfg.vehicle_color.compact_pair_window_frames =
        std::max(1, read_or(vc, "compact_pair_window_frames", 8));
    cfg.vehicle_color.compact_pair_window_min_hits =
        std::max(1, read_or(vc, "compact_pair_window_min_hits", 3));
    cfg.vehicle_color.compact_pair_window_require_model_agreement =
        read_or(vc, "compact_pair_window_require_model_agreement", true);
    cfg.vehicle_color.model_only_confirmation_count = read_or(vc, "model_only_confirmation_count", 5);
    cfg.vehicle_color.model_only_min_confidence = read_or(vc, "model_only_min_confidence", 0.75);
    cfg.vehicle_color.model_only_max_conflicting_light_confidence =
        read_or(vc, "model_only_max_conflicting_light_confidence", 0.4);
    cfg.vehicle_color.require_model_agreement = read_or(vc, "require_model_agreement", true);
    cfg.vehicle_color.min_saturation = read_or(vc, "min_saturation", 70);
    cfg.vehicle_color.min_value = read_or(vc, "min_value", 55);
    cfg.vehicle_color.min_pixels = read_or(vc, "min_pixels", 4);
    cfg.vehicle_color.dominance_ratio = read_or(vc, "dominance_ratio", 1.5);
    cfg.vehicle_color.side_strip_ratio = read_or(vc, "side_strip_ratio", 0.4);
    cfg.vehicle_color.yellow_as_red = read_or(vc, "yellow_as_red", true);
    cfg.vehicle_color.yellow_hue_min = read_or(vc, "yellow_hue_min", 16);
    cfg.vehicle_color.yellow_hue_max = read_or(vc, "yellow_hue_max", 40);
    cfg.vehicle_color.require_light_bar_pair = read_or(vc, "require_light_bar_pair", true);
    cfg.vehicle_color.allow_single_light_bar = read_or(vc, "allow_single_light_bar", true);
    cfg.vehicle_color.single_bar_confidence_scale = read_or(vc, "single_bar_confidence_scale", 0.55);
    cfg.vehicle_color.allow_compact_light_pair = read_or(vc, "allow_compact_light_pair", true);
    cfg.vehicle_color.compact_pair_max_armor_height = read_or(vc, "compact_pair_max_armor_height", 16);
    cfg.vehicle_color.compact_pair_min_aspect_ratio = read_or(vc, "compact_pair_min_aspect_ratio", 1.0);
    cfg.vehicle_color.compact_pair_confidence_scale = read_or(vc, "compact_pair_confidence_scale", 0.7);
    cfg.vehicle_color.bar_min_aspect_ratio = read_or(vc, "bar_min_aspect_ratio", 1.3);
    cfg.vehicle_color.bar_min_height_ratio = read_or(vc, "bar_min_height_ratio", 0.12);
    cfg.vehicle_color.bar_min_height_similarity = read_or(vc, "bar_min_height_similarity", 0.4);
    cfg.vehicle_color.bar_max_y_offset_ratio = read_or(vc, "bar_max_y_offset_ratio", 0.8);
    cfg.vehicle_color.bar_max_angle_difference = read_or(vc, "bar_max_angle_difference", 35.0);
    cfg.vehicle_color.max_center_distance = read_or(vc, "max_center_distance", 120.0);
    cfg.vehicle_color.max_size_change_ratio = read_or(vc, "max_size_change_ratio", 0.5);
    cfg.vehicle_color.min_box_iou = read_or(vc, "min_box_iou", 0.3);
    cfg.vehicle_color.max_missed_frames = std::max(read_or(vc, "max_missed_frames", 1), 2);
    cfg.calibration_season = "";
  }
  if (auto rt = root["runtime"]) {
    cfg.runtime_profile = read_or<std::string>(rt, "profile", cfg.runtime_profile);
    cfg.allow_serial_fallback = read_or<bool>(rt, "allow_serial_fallback", cfg.allow_serial_fallback);
    cfg.warmup_frames = std::max(0, read_or<int>(rt, "warmup_frames", cfg.warmup_frames));
  }
  if (auto p = root["paths"]) {
    cfg.test_img = read_or<std::string>(p, "test_img", cfg.test_img);
    if (auto cal = p["calibration"]) {
      cfg.calib_red = read_or<std::string>(cal, "red", cfg.calib_red);
      cfg.calib_blue = read_or<std::string>(cal, "blue", cfg.calib_blue);
      cfg.calibration_season = read_or<std::string>(cal, "season", cfg.calibration_season);
    }
    if (auto mi = p["map_images"]) {
      cfg.map_red = read_or<std::string>(mi, "red", cfg.map_red);
      cfg.map_blue = read_or<std::string>(mi, "blue", cfg.map_blue);
      cfg.map_mask = read_or<std::string>(mi, "mask", cfg.map_mask);
      cfg.map_backup = read_or<std::string>(mi, "backup", cfg.map_backup);
    }
    if (!cfg.map_season.empty() && p["map_presets"] && p["map_presets"].IsMap()) {
      for (const auto& kv : p["map_presets"]) {
        if (kv.first.as<std::string>() == cfg.map_season && kv.second.IsMap()) {
          cfg.map_red = read_or<std::string>(kv.second, "red", cfg.map_red);
          cfg.map_blue = read_or<std::string>(kv.second, "blue", cfg.map_blue);
          cfg.map_mask = read_or<std::string>(kv.second, "mask", cfg.map_mask);
          cfg.map_backup = read_or<std::string>(kv.second, "backup", cfg.map_backup);
          cfg.calib_red = read_or<std::string>(kv.second, "calib_red", cfg.calib_red);
          cfg.calib_blue = read_or<std::string>(kv.second, "calib_blue", cfg.calib_blue);
          break;
        }
      }
    }
    if (auto md = p["models"]) {
      cfg.car_model = read_or<std::string>(md, "car", cfg.car_model);
      std::string batch = read_or<std::string>(md, "armor_batch", "");
      if (!batch.empty()) {
        cfg.armor_batch_model = batch;
      }
    }
  }

  if (auto pf = root["position_filter"]) {
    cfg.position_filter.type = normalize_filter_type(read_or<std::string>(pf, "type", cfg.position_filter.type));
    cfg.position_filter.window_size = std::max(1, read_or(pf, "window_size", cfg.position_filter.window_size));
  }

  if (auto bz = root["blind_zone"]) {
    cfg.blind_zone.enabled = read_or(bz, "enabled", true);
    cfg.blind_zone.mode = normalize_bz_mode(read_or<std::string>(bz, "mode", "legacy"));
    cfg.blind_zone.base_time = read_or(bz, "base_time", 3.0);
    cfg.blind_zone.offset_time = read_or(bz, "offset_time", 1.7);
    cfg.blind_zone.max_blind_seconds = read_or(bz, "max_blind_seconds", 6.0);
    cfg.blind_zone.min_speed_cm_s = read_or(bz, "min_speed_cm_s", 20.0);
    cfg.blind_zone.min_heading_cos = read_or(bz, "min_heading_cos", 0.5);
    if (bz["roles"] && bz["roles"].IsSequence()) {
      cfg.blind_zone.roles.clear();
      for (const auto& r : bz["roles"]) cfg.blind_zone.roles.push_back(r.as<int>());
    }
    if (bz["points"] && bz["points"].IsMap()) {
      for (const auto& it : bz["points"]) {
        std::string name = it.first.as<std::string>();
        std::vector<Point2d> pts;
        for (const auto& pt : it.second) {
          if (pt.IsSequence() && pt.size() >= 2) {
            pts.push_back(Point2d{pt[0].as<double>(), pt[1].as<double>()});
          }
        }
        cfg.blind_zone.points[name] = std::move(pts);
      }
    }
    if (bz["interior_routes"] && bz["interior_routes"].IsMap()) {
      for (const auto& it : bz["interior_routes"]) {
        const std::string role = it.first.as<std::string>();
        if (!it.second.IsSequence()) continue;
        std::vector<BlindZoneRoute> routes;
        for (const auto& rnode : it.second) {
          if (!rnode.IsMap()) continue;
          BlindZoneRoute r;
          r.name = read_or<std::string>(rnode, "name", "route");
          r.entry_radius_cm = read_or(rnode, "entry_radius_cm", 120.0);
          r.min_speed_cm_s = read_or(rnode, "min_speed_cm_s", 20.0);
          r.min_heading_cos = read_or(rnode, "min_heading_cos", 0.8);
          r.max_duration_s = read_or(rnode, "max_duration_s", 6.0);
          if (rnode["path_cm"] && rnode["path_cm"].IsSequence()) {
            for (const auto& pt : rnode["path_cm"]) {
              if (pt.IsSequence() && pt.size() >= 2) {
                r.path_cm.push_back(Point2d{pt[0].as<double>(), pt[1].as<double>()});
              }
            }
          }
          if (r.path_cm.size() >= 2) routes.push_back(std::move(r));
        }
        cfg.blind_zone.interior_routes[role] = std::move(routes);
      }
    }
  }

  if (auto rf = root["referee"]) {
    cfg.referee_transport = read_or<std::string>(rf, "transport", "radio_ros");
    cfg.publish_policy = read_or<std::string>(rf, "publish_policy", "fresh_measured_only");
    cfg.telemetry_rate_hz = read_or(rf, "telemetry_rate_hz", 20.0);
    cfg.referee_publish_rate_hz = read_or(rf, "referee_publish_rate_hz", 4.8);
  }
  if (auto cp = root["camera_params"]) {
    cfg.camera_exposure_us = read_or(cp, "exposure_time", 11000.0);
    cfg.camera_gain = read_or(cp, "gain", 17.9);
    cfg.camera_serial = read_or<std::string>(cp, "device_serial", "");
  }
  if (auto ui = root["ui"]) {
    if (ui["map_display_size"] && ui["map_display_size"].IsSequence() && ui["map_display_size"].size() == 2) {
      cfg.map_display_size = {ui["map_display_size"][0].as<int>(), ui["map_display_size"][1].as<int>()};
    }
    if (ui["img_display_size"] && ui["img_display_size"].IsSequence() && ui["img_display_size"].size() == 2) {
      cfg.img_display_size = {ui["img_display_size"][0].as<int>(), ui["img_display_size"][1].as<int>()};
    }
    if (ui["info_panel_size"] && ui["info_panel_size"].IsSequence() && ui["info_panel_size"].size() == 2) {
      cfg.info_panel_size = {ui["info_panel_size"][0].as<int>(), ui["info_panel_size"][1].as<int>()};
    }
  }

  return cfg;
}

std::vector<std::string> validate_startup_config(const RadarConfig& cfg,
                                                 bool has_ros2,
                                                 bool has_hik_mvs) {
  std::vector<std::string> errors;
  if (cfg.side != 'R' && cfg.side != 'B') {
    errors.push_back("global.state must be 'R' or 'B'");
  }
  if (cfg.runtime_profile != "competition" &&
      cfg.runtime_profile != "demo" &&
      cfg.runtime_profile != "offline") {
    errors.push_back("runtime.profile must be competition, demo, or offline");
  }
  if (cfg.publish_policy != "fresh_measured_only" &&
      cfg.publish_policy != "allow_hold_valid") {
    errors.push_back("referee.publish_policy must be fresh_measured_only or allow_hold_valid");
  }

  if (cfg.runtime_profile == "demo") {
    if (cfg.referee_transport != "disabled") {
      errors.push_back("demo profile requires referee.transport='disabled'");
    }
    if (!cfg.test_video_path.empty()) {
      std::error_code ec;
      if (!fs::is_regular_file(cfg.test_video_path, ec) || ec) {
        errors.push_back("demo profile requires an existing regular global.test.video_path: " + cfg.test_video_path);
      } else if (fs::file_size(cfg.test_video_path, ec) == 0 || ec) {
        errors.push_back("demo profile rejects empty global.test.video_path: " + cfg.test_video_path);
      }
    } else if (cfg.test_img.empty() || !fs::is_regular_file(cfg.test_img)) {
      errors.push_back("demo profile requires an existing paths.test_img");
    }
  }

  if (cfg.runtime_profile == "competition") {
    if (cfg.camera_mode != "hik") {
      errors.push_back("competition profile requires global.camera_mode='hik'");
    }
    if (!has_hik_mvs) {
      errors.push_back("competition profile requires Hikvision MVS SDK support");
    }
    if (cfg.camera_serial.empty()) {
      errors.push_back("competition profile requires non-empty camera_params.device_serial");
    }
    if (cfg.allow_serial_fallback) {
      errors.push_back("competition profile forbids runtime.allow_serial_fallback=true");
    }
    if (cfg.map_season != "2027") {
      errors.push_back("competition profile requires global.map_season='2027'");
    }
    if (!cfg.calibration_season.empty() && cfg.calibration_season != "2027") {
      errors.push_back("competition profile rejects non-2027 calibration_season");
    }
    const std::string& calib = (cfg.side == 'R') ? cfg.calib_red : cfg.calib_blue;
    if (calib.empty() || !fs::is_regular_file(calib)) {
      errors.push_back("competition profile calibration file missing: " + calib);
    }
    if (cfg.referee_transport != "radio_ros") {
      errors.push_back("competition profile requires referee.transport='radio_ros'");
    }
    if (!has_ros2) {
      errors.push_back("competition profile requires binary built with RADAR_ENABLE_ROS2=ON");
    }
  }
  return errors;
}

}  // namespace radar
