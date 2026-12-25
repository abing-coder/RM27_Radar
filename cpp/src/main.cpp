#include "radar/async_pipeline.hpp"
#include "radar/config.hpp"
#include "radar/frame_source.hpp"
#include "radar/ov_runtime.hpp"
#include "radar/pipeline.hpp"
#include "radar/runtime_control.hpp"
#include "radar/session_writer.hpp"
#include "radar/sha256.hpp"
#include "radar/telemetry.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_stop{false};

void signal_handler(int) {
  g_stop.store(true);
}

double steady_now_sec() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void atomic_write_text(const fs::path& target, const std::string& content) {
  if (target.empty()) return;
  try {
    if (!target.parent_path().empty()) fs::create_directories(target.parent_path());
    fs::path tmp = target;
    tmp += ".tmp";
    {
      std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
      if (!ofs.is_open()) return;
      ofs << content;
    }
    fs::rename(tmp, target);
  } catch (...) {
  }
}

void atomic_write_jpg(const fs::path& target, const cv::Mat& img, int quality = 85) {
  if (target.empty() || img.empty()) return;
  try {
    if (!target.parent_path().empty()) fs::create_directories(target.parent_path());
    fs::path tmp = target;
    tmp += ".tmp.jpg";
    if (cv::imwrite(tmp.string(), img, {cv::IMWRITE_JPEG_QUALITY, quality})) {
      fs::rename(tmp, target);
    }
  } catch (...) {
  }
}

std::string read_git_sha_best_effort() {
  try {
    std::ifstream head(".git/HEAD");
    if (!head.is_open()) return "unknown";
    std::string line;
    std::getline(head, line);
    if (line.rfind("ref: ", 0) == 0) {
      std::string ref = line.substr(5);
      while (!ref.empty() && (ref.back() == '\n' || ref.back() == '\r')) ref.pop_back();
      std::ifstream ref_ifs(fs::path(".git") / ref);
      if (ref_ifs.is_open()) {
        std::string sha;
        std::getline(ref_ifs, sha);
        if (sha.size() >= 7) return sha.substr(0, 7);
      }
      return "unknown";
    }
    return line.size() >= 7 ? line.substr(0, 7) : "unknown";
  } catch (...) {
    return "unknown";
  }
}

struct HudLine {
  std::string text;
  cv::Scalar color;
  double font_scale;
  int thickness;
};

void draw_hud_overlay(cv::Mat& img,
                      const radar::RadarConfig& cfg,
                      const std::string& ov_label,
                      const std::string& schedule_mode,
                      const radar::AlgorithmFrameResult& res,
                      double fps,
                      bool paused,
                      int64_t source_frame_idx,
                      uint64_t stream_gen) {
  if (img.empty() || img.cols < 40 || img.rows < 40) return;

  const double s = std::clamp(img.cols / 980.0, 0.75, 2.2);
  std::vector<HudLine> lines;
  char buf[192];

  std::snprintf(buf, sizeof(buf), "RM27 Radar C++ | Side: %c | Mode: %s | OV: %s | %s%s",
                cfg.side, cfg.camera_mode.c_str(), ov_label.c_str(),
                schedule_mode.c_str(), paused ? " [PAUSED]" : "");
  lines.push_back({buf, cv::Scalar(0, 225, 255), 0.54 * s, std::max(1, static_cast<int>(std::round(1.5 * s)))});

  if (source_frame_idx >= 0) {
    std::snprintf(buf, sizeof(buf), "FPS: %.1f | Total: %.1fms (Car %.1f | Armor %.1f | Post %.1f) | src=%lld gen=%llu",
                  fps, res.diagnostics.total_ms,
                  res.diagnostics.car_ms, res.diagnostics.armor_ms, res.diagnostics.post_ms,
                  static_cast<long long>(source_frame_idx),
                  static_cast<unsigned long long>(stream_gen));
  } else {
    std::snprintf(buf, sizeof(buf), "FPS: %.1f | Total: %.1fms (Car %.1f | Armor %.1f | Post %.1f) | gen=%llu",
                  fps, res.diagnostics.total_ms,
                  res.diagnostics.car_ms, res.diagnostics.armor_ms, res.diagnostics.post_ms,
                  static_cast<unsigned long long>(stream_gen));
  }
  lines.push_back({buf, cv::Scalar(90, 255, 130), 0.46 * s, std::max(1, static_cast<int>(std::round(1.2 * s)))});

  std::snprintf(buf, sizeof(buf), "Tracks: %d active/%d vis | Armors: %d (OOR %d)",
                res.diagnostics.active_tracks, res.diagnostics.visible_tracks,
                res.diagnostics.armor_detections, res.diagnostics.out_of_roster_armors);
  lines.push_back({buf, cv::Scalar(220, 220, 225), 0.45 * s, std::max(1, static_cast<int>(std::round(1.1 * s)))});

  for (const auto& [name, tout] : res.targets) {
    if (!tout.valid() || !tout.position_cm.has_value()) continue;
    cv::Scalar col = (name[0] == 'R') ? cv::Scalar(90, 90, 255) : cv::Scalar(255, 190, 60);
    std::snprintf(buf, sizeof(buf), "%s: (%4d, %4d) [%s]",
                  name.c_str(),
                  static_cast<int>(tout.position_cm->x),
                  static_cast<int>(tout.position_cm->y),
                  radar::target_state_str(tout.state));
    lines.push_back({buf, col, 0.45 * s, std::max(1, static_cast<int>(std::round(1.2 * s)))});
  }

  if (lines.empty()) return;

  const int pad_x = static_cast<int>(12 * s);
  const int pad_y = static_cast<int>(10 * s);
  const int line_gap = static_cast<int>(6 * s);
  const int box_x = 10;
  const int box_y = 10;
  const int max_avail_w = img.cols - 2 * box_x - 2 * pad_x;
  if (max_avail_w <= 20) return;

  int max_text_w = 0;
  for (const auto& line : lines) {
    int bl = 0;
    cv::Size sz = cv::getTextSize(line.text, cv::FONT_HERSHEY_SIMPLEX, line.font_scale, line.thickness, &bl);
    max_text_w = std::max(max_text_w, sz.width);
  }
  if (max_text_w > max_avail_w) {
    double shrink = static_cast<double>(max_avail_w) / static_cast<double>(max_text_w);
    for (auto& line : lines) line.font_scale *= shrink;
  }

  std::vector<int> heights, baselines;
  heights.reserve(lines.size());
  baselines.reserve(lines.size());
  max_text_w = 0;
  int content_h = 0;
  for (size_t i = 0; i < lines.size(); ++i) {
    int bl = 0;
    cv::Size sz = cv::getTextSize(lines[i].text, cv::FONT_HERSHEY_SIMPLEX,
                                  lines[i].font_scale, lines[i].thickness, &bl);
    heights.push_back(sz.height);
    baselines.push_back(bl);
    max_text_w = std::max(max_text_w, sz.width);
    content_h += sz.height + bl;
    if (i + 1 < lines.size()) content_h += line_gap;
  }

  const int total_h = pad_y * 2 + content_h;
  const int box_w = std::min(max_text_w + pad_x * 2, img.cols - 2 * box_x);
  const int box_h = std::min(total_h, img.rows - 2 * box_y);
  if (box_w <= 20 || box_h <= 20) return;

  cv::Rect roi_rect(box_x, box_y, box_w, box_h);
  cv::Mat roi = img(roi_rect);
  cv::Mat bg(roi.size(), roi.type(), cv::Scalar(18, 18, 24));
  cv::addWeighted(bg, 0.62, roi, 0.38, 0.0, roi);
  cv::rectangle(img, roi_rect, cv::Scalar(90, 90, 105), 1, cv::LINE_AA);

  int cursor_y = box_y + pad_y;
  for (size_t i = 0; i < lines.size(); ++i) {
    int baseline_y = cursor_y + heights[i];
    if (baseline_y + baselines[i] > box_y + box_h - pad_y / 2) break;
    cv::putText(img, lines[i].text, cv::Point(box_x + pad_x, baseline_y),
                cv::FONT_HERSHEY_SIMPLEX, lines[i].font_scale, lines[i].color,
                lines[i].thickness, cv::LINE_AA);
    cursor_y = baseline_y + baselines[i] + line_gap;
  }
}

nlohmann::json build_monocular_row_json(int frame_idx,
                                        const radar::FrameEnvelope& env,
                                        const std::string& source_desc,
                                        const radar::RadarConfig& cfg,
                                        const radar::AlgorithmFrameResult& res,
                                        double fps,
                                        bool include_sha) {
  auto pt_j = [](const std::optional<radar::Point2d>& p) -> nlohmann::json {
    if (!p.has_value()) return nullptr;
    return nlohmann::json::array({p->x, p->y});
  };
  nlohmann::json targets_j = nlohmann::json::object();
  std::map<int, const radar::TrackTrace*> trace_by_tid_diag;
  if (cfg.projection_diag_details) {
    for (const auto& ttr : res.trace.tracks) trace_by_tid_diag[ttr.track_id] = &ttr;
  }
  for (const auto& [tname, tout] : res.targets) {
    nlohmann::json entry = {
        {"state", radar::target_state_str(tout.state)},
        {"valid", tout.valid()},
        {"track_id", tout.track_id.has_value() ? nlohmann::json(*tout.track_id) : nlohmann::json(nullptr)},
        {"confidence", tout.confidence},
        {"anchor_px", pt_j(tout.anchor_px)},
        {"source_used", tout.source_used},
        {"layer", tout.layer},
        {"reject_reason", tout.reject_reason},
        {"fallback_reason", tout.fallback_reason},
        {"observed_at", tout.observed_at.has_value() ? nlohmann::json(*tout.observed_at) : nlohmann::json(nullptr)},
        {"data_age_s", tout.data_age_s.has_value() ? nlohmann::json(*tout.data_age_s) : nlohmann::json(nullptr)},
        {"raw_position_cm", pt_j(tout.raw_position_cm)},
        {"filtered_position_cm", pt_j(tout.filtered_position_cm)},
        {"predicted_position_cm", pt_j(tout.predicted_position_cm)},
        {"position_cm", pt_j(tout.position_cm)},
        {"blind_stop_reason", tout.blind_stop_reason},
        {"blind_route_name", tout.blind_route_name},
        {"gt_error_cm", nullptr},
    };
    if (cfg.projection_diag_details && tout.track_id.has_value()) {
      if (auto it = trace_by_tid_diag.find(*tout.track_id); it != trace_by_tid_diag.end() && it->second->has_projection) {
        const auto* ttr = it->second;
        entry["projection_source"] = ttr->projection_source;
        entry["plate_assoc_compatible"] = ttr->plate_assoc_compatible;
        entry["plate_assoc_reason"] = ttr->plate_assoc_reason;
        entry["has_depth_metrics"] = ttr->has_depth_metrics;
        entry["lateral_residual_cm"] = ttr->lateral_residual_cm;
        entry["along_ray_delta_cm"] = ttr->along_ray_delta_cm;
        entry["depth_correction_cm"] = ttr->depth_correction_cm;
        entry["depth_refined"] = ttr->depth_refined;
        entry["depth_reject_reason"] = ttr->depth_reject_reason;
      }
    }
    targets_j[tname] = std::move(entry);
  }
  std::string frame_sha;
  if (include_sha && !env.frame.empty() && env.frame.isContinuous()) {
    frame_sha = radar::sha256_bytes(env.frame.data, env.frame.total() * env.frame.elemSize());
  }
  return {
      {"frame_idx", frame_idx},
      {"seq", env.seq},
      {"source_frame_idx", env.source_frame_idx >= 0 ? nlohmann::json(env.source_frame_idx) : nlohmann::json(nullptr)},
      {"start_frame", cfg.test_start_frame},
      {"stream_generation", env.stream_generation},
      {"source", source_desc},
      {"capture_time_ns", env.capture_time_ns},
      {"clock_domain", env.clock_domain},
      {"media_time_source", env.media_time_source},
      {"media_time_fallback_reason", env.media_time_fallback_reason},
      {"frame_sha256", frame_sha},
      {"point_source", cfg.point_source},
      {"position_filter", cfg.position_filter.type},
      {"blind_zone_mode", cfg.blind_zone.mode},
      {"schedule_mode", cfg.schedule_mode},
      {"car_ms", res.diagnostics.car_ms},
      {"armor_ms", res.diagnostics.armor_ms},
      {"post_ms", res.diagnostics.post_ms},
      {"total_ms", res.diagnostics.total_ms},
      {"fps", fps},
      {"cars", res.diagnostics.vehicle_detections},
      {"car_dets_high", res.diagnostics.car_dets_high},
      {"car_dets_low", res.diagnostics.car_dets_low},
      {"active_tracks", res.diagnostics.active_tracks},
      {"visible_tracks", res.diagnostics.visible_tracks},
      {"confirmed_tracks", res.diagnostics.confirmed_tracks},
      {"roi_requests", res.diagnostics.roi_requests},
      {"armors", res.diagnostics.armor_detections},
      {"armors_raw", res.diagnostics.armors_raw},
      {"armors_post_topk", res.diagnostics.armors_post_topk},
      {"armors_in_roster", res.diagnostics.armors_in_roster},
      {"armors_color_committed", res.diagnostics.armors_color_committed},
      {"armors_identity_voted", res.diagnostics.armors_identity_voted},
      {"armors_identity_accepted", res.diagnostics.armors_identity_accepted},
      {"armors_identity_rejected", res.diagnostics.armors_identity_rejected},
      {"armors_used_for_projection", res.diagnostics.armors_used_for_projection},
      {"out_of_roster_armors", res.diagnostics.out_of_roster_armors},
      {"out_of_roster_labels", res.diagnostics.out_of_roster_labels},
      {"targets", std::move(targets_j)},
  };
}

std::string build_targets_csv_rows(int frame_idx,
                                   const radar::FrameEnvelope& env,
                                   const radar::AlgorithmFrameResult& res) {
  std::ostringstream oss;
  for (const auto& [name, tout] : res.targets) {
    oss << frame_idx << "," << env.source_frame_idx << "," << env.capture_time_ns << ","
        << env.stream_generation << "," << name << "," << radar::target_state_str(tout.state)
        << "," << (tout.valid() ? 1 : 0) << ",";
    if (tout.position_cm.has_value()) {
      oss << tout.position_cm->x << "," << tout.position_cm->y;
    } else {
      oss << ",";
    }
    oss << "," << tout.confidence << ",";
    if (tout.track_id.has_value()) oss << *tout.track_id;
    oss << "\n";
  }
  return oss.str();
}

nlohmann::json build_status_json(bool running,
                                 bool paused,
                                 const radar::RadarConfig& cfg,
                                 const radar::RadarVisionPipeline& pipeline,
                                 const radar::FrameSource& source,
                                 const radar::AlgorithmFrameResult& res,
                                 int frame_idx,
                                 int64_t source_frame_idx,
                                 uint64_t stream_gen,
                                 double fps,
                                 const std::string& clock_domain,
                                 bool publish_disabled,
                                 uint64_t drops,
                                 const std::vector<std::string>& warnings) {
  nlohmann::json targets_j = nlohmann::json::object();
  for (const auto& [name, tout] : res.targets) {
    targets_j[name] = {
        {"state", radar::target_state_str(tout.state)},
        {"valid", tout.valid()},
        {"position_cm", tout.position_cm.has_value()
                            ? nlohmann::json::array({tout.position_cm->x, tout.position_cm->y})
                            : nlohmann::json(nullptr)},
        {"confidence", tout.confidence},
        {"data_age_s", tout.data_age_s.has_value() ? nlohmann::json(*tout.data_age_s) : nlohmann::json(nullptr)},
        {"track_id", tout.track_id.has_value() ? nlohmann::json(*tout.track_id) : nlohmann::json(nullptr)},
    };
  }
  return {
      {"running", running},
      {"paused", paused},
      {"playback_speed", source.playback_speed()},
      {"loop", source.loop_enabled()},
      {"schedule_mode", cfg.schedule_mode},
      {"camera_mode", cfg.camera_mode},
      {"side", std::string(1, cfg.side)},
      {"clock_domain", clock_domain},
      {"frame_idx", frame_idx},
      {"source_frame_idx", source_frame_idx},
      {"total_frames", source.total_frames()},
      {"stream_generation", stream_gen},
      {"fps", fps},
      {"car_ms", res.diagnostics.car_ms},
      {"armor_ms", res.diagnostics.armor_ms},
      {"post_ms", res.diagnostics.post_ms},
      {"total_ms", res.diagnostics.total_ms},
      {"cars", res.diagnostics.vehicle_detections},
      {"active_tracks", res.diagnostics.active_tracks},
      {"visible_tracks", res.diagnostics.visible_tracks},
      {"armors", res.diagnostics.armor_detections},
      {"out_of_roster_armors", res.diagnostics.out_of_roster_armors},
      {"resolved_car_device", pipeline.car_device()},
      {"resolved_armor_device", pipeline.armor_device()},
      {"same_device_contention", pipeline.same_device_contention()},
      {"publish_disabled", publish_disabled},
      {"telemetry_ready", frame_idx > 0},
      {"has_ground_truth", false},
      {"drops", drops},
      {"warnings", warnings},
      {"targets", std::move(targets_j)},
  };
}

std::string require_arg(int& i, int argc, char** argv, const std::string& opt) {
  if (i + 1 >= argc) {
    throw std::invalid_argument("Missing value for option: " + opt);
  }
  std::string v = argv[++i];
  if (v.empty()) {
    throw std::invalid_argument("Empty value for option: " + opt);
  }
  return v;
}

int parse_int_strict(const std::string& opt, const std::string& val, int min_v, int max_v) {
  if (val.empty() || std::isspace(static_cast<unsigned char>(val.front()))) {
    throw std::invalid_argument("Invalid integer for " + opt + ": '" + val + "'");
  }
  size_t pos = 0;
  long parsed = 0;
  try {
    parsed = std::stol(val, &pos, 10);
  } catch (const std::exception&) {
    throw std::invalid_argument("Invalid integer for " + opt + ": '" + val + "'");
  }
  if (pos != val.size() || parsed < static_cast<long>(min_v) || parsed > static_cast<long>(max_v)) {
    throw std::invalid_argument("Out-of-range integer for " + opt + ": '" + val + "' (expected " +
                                std::to_string(min_v) + ".." + std::to_string(max_v) + ")");
  }
  return static_cast<int>(parsed);
}

double parse_double_strict(const std::string& opt, const std::string& val) {
  if (val.empty() || std::isspace(static_cast<unsigned char>(val.front()))) {
    throw std::invalid_argument("Invalid number for " + opt + ": '" + val + "'");
  }
  size_t pos = 0;
  double parsed = 0.0;
  try {
    parsed = std::stod(val, &pos);
  } catch (const std::exception&) {
    throw std::invalid_argument("Invalid number for " + opt + ": '" + val + "'");
  }
  if (pos != val.size() || !std::isfinite(parsed)) {
    throw std::invalid_argument("Invalid finite number for " + opt + ": '" + val + "'");
  }
  return parsed;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, signal_handler);
  std::signal(SIGTERM, signal_handler);

  std::string config_path = "config.yaml";
  bool config_explicit = false;
  bool headless = false;
  bool probe_devices = false;
  bool cli_strict_device = false;
  bool cli_offline_det = false;
  bool record_raw = false;
  bool record_overlay = false;
  bool sim_diag_save_crops = false;
  bool sim_diag_no_jpg = false;
  int cli_occlusion_aware = -1;
  bool saw_occ_aware = false;
  bool saw_no_occ_aware = false;
  std::string cli_occlusion_mode;
  bool cli_proj_diag_details = false;
  int max_frames = 0;
  int debug_delay_ms = 0;
  int cli_armor_pool_size = -1;
  int cli_start_frame = -1;
  int cli_loop = -1;
  double cli_speed = -1.0;
  std::string cli_video;
  std::string cli_image;
  bool has_cli_video = false;
  bool has_cli_image = false;
  std::string cli_schedule;
  std::string cli_car_device;
  std::string cli_armor_device;
  std::string cli_side;
  std::string save_dir;
  std::string session_dir;
  std::string timeline_jsonl_path;
  std::string control_file_path;
  std::string status_json_path;
  std::string preview_dir;
  std::string sim_eval_topic;
  std::string sim_run_id;
  std::string sim_diag_dir;
  std::string diag_jsonl_path;

  try {
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--config") { config_path = require_arg(i, argc, argv, arg); config_explicit = true; }
      else if (arg == "--headless") headless = true;
      else if (arg == "--probe-devices") probe_devices = true;
      else if (arg == "--strict-device") cli_strict_device = true;
      else if (arg == "--offline-deterministic") cli_offline_det = true;
      else if (arg == "--record-raw") record_raw = true;
      else if (arg == "--record-overlay") record_overlay = true;
      else if (arg == "--video") { cli_video = require_arg(i, argc, argv, arg); has_cli_video = true; }
      else if (arg == "--image") { cli_image = require_arg(i, argc, argv, arg); has_cli_image = true; }
      else if (arg == "--schedule") cli_schedule = require_arg(i, argc, argv, arg);
      else if (arg == "--car-device") cli_car_device = require_arg(i, argc, argv, arg);
      else if (arg == "--armor-device") cli_armor_device = require_arg(i, argc, argv, arg);
      else if (arg == "--armor-pool-size") cli_armor_pool_size = parse_int_strict(arg, require_arg(i, argc, argv, arg), 0, 64);
      else if (arg == "--side") cli_side = require_arg(i, argc, argv, arg);
      else if (arg == "--start-frame") cli_start_frame = parse_int_strict(arg, require_arg(i, argc, argv, arg), 0, std::numeric_limits<int>::max());
      else if (arg == "--speed") {
        cli_speed = parse_double_strict(arg, require_arg(i, argc, argv, arg));
        if (cli_speed <= 0.0) {
          throw std::invalid_argument("--speed must be > 0, got " + std::to_string(cli_speed));
        }
      }
      else if (arg == "--loop") cli_loop = parse_int_strict(arg, require_arg(i, argc, argv, arg), 0, 1);
      else if (arg == "--frames") max_frames = parse_int_strict(arg, require_arg(i, argc, argv, arg), 0, std::numeric_limits<int>::max());
      else if (arg == "--save-dir") save_dir = require_arg(i, argc, argv, arg);
      else if (arg == "--session-dir") session_dir = require_arg(i, argc, argv, arg);
      else if (arg == "--timeline-jsonl") timeline_jsonl_path = require_arg(i, argc, argv, arg);
      else if (arg == "--control-file") control_file_path = require_arg(i, argc, argv, arg);
      else if (arg == "--status-json") status_json_path = require_arg(i, argc, argv, arg);
      else if (arg == "--preview-dir") preview_dir = require_arg(i, argc, argv, arg);
      else if (arg == "--sim-eval-topic") sim_eval_topic = require_arg(i, argc, argv, arg);
      else if (arg == "--sim-run-id") sim_run_id = require_arg(i, argc, argv, arg);
      else if (arg == "--sim-diag-dir") sim_diag_dir = require_arg(i, argc, argv, arg);
      else if (arg == "--diag-jsonl") diag_jsonl_path = require_arg(i, argc, argv, arg);
      else if (arg == "--debug-delay-ms") debug_delay_ms = parse_int_strict(arg, require_arg(i, argc, argv, arg), 0, 60000);
      else if (arg == "--sim-diag-save-crops") sim_diag_save_crops = true;
      else if (arg == "--sim-diag-no-jpg") sim_diag_no_jpg = true;
      else if (arg == "--occlusion-aware") { cli_occlusion_aware = 1; saw_occ_aware = true; }
      else if (arg == "--no-occlusion-aware") { cli_occlusion_aware = 0; saw_no_occ_aware = true; }
      else if (arg == "--occlusion-mode") cli_occlusion_mode = require_arg(i, argc, argv, arg);
      else if (arg == "--proj-diag-details") cli_proj_diag_details = true;
      else if (arg == "--help" || arg == "-h") {
        std::cout << "Usage: " << argv[0]
                  << " [--config config.yaml] [--video PATH | --image PATH]"
                  << " [--probe-devices] [--headless] [--frames N]"
                  << " [--schedule serial|pipeline] [--car-device DEV] [--armor-device DEV]"
                  << " [--strict-device] [--armor-pool-size N] [--side R|B]"
                  << " [--occlusion-aware | --no-occlusion-aware]"
                  << " [--occlusion-mode full|assoc_only|layer_only|plate_depth_only] [--proj-diag-details]"
                  << " [--start-frame N] [--speed X] [--loop 0|1] [--offline-deterministic]"
                  << " [--session-dir DIR] [--record-raw] [--record-overlay]"
                  << " [--timeline-jsonl PATH] [--control-file PATH] [--status-json PATH]"
                  << " [--preview-dir DIR] [--save-dir DIR] [--diag-jsonl PATH]"
                  << " [--debug-delay-ms N] [--sim-eval-topic TOPIC] [--sim-run-id ID]"
                  << " [--sim-diag-dir DIR] [--sim-diag-save-crops] [--sim-diag-no-jpg]\n";
        return 0;
      } else {
        throw std::invalid_argument("Unknown option: " + arg + " (run with --help for usage)");
      }
    }
    if (has_cli_video && has_cli_image) {
      throw std::invalid_argument("Conflicting options: --video and --image are mutually exclusive");
    }
    if (saw_occ_aware && saw_no_occ_aware) {
      throw std::invalid_argument("Conflicting options: --occlusion-aware and --no-occlusion-aware cannot be used together");
    }
  } catch (const std::exception& e) {
    std::cerr << "[CLI] Error: " << e.what() << "\n";
    return 2;
  }

  try {
    radar::RadarConfig cfg = radar::load_radar_config(config_path);
    if (probe_devices) {
      auto report = radar::probe_openvino_devices(cfg.openvino_cache_dir);
      std::cout << radar::probe_report_to_json(report).dump(2) << "\n";
      return 0;
    }
    if (!config_explicit && (cfg.runtime_profile == "competition" || cfg.referee_transport != "disabled")) {
      std::cerr << "[StartupCheck] FAILED: Default bare launch (config.yaml) forbids referee publish "
                   "(profile=" << cfg.runtime_profile << ", transport=" << cfg.referee_transport
                << "). Set referee.transport='disabled' in config.yaml, or pass --config explicitly.\n";
      return 2;
    }
    if (has_cli_video || has_cli_image) {
      if (cfg.runtime_profile == "competition" || cfg.referee_transport != "disabled" || cfg.camera_mode != "test") {
        std::cerr << "[CLI] Error: --video/--image require offline zero-publish mode "
                     "(runtime.profile!=competition, referee.transport=disabled, global.camera_mode=test); got profile="
                  << cfg.runtime_profile << " transport=" << cfg.referee_transport
                  << " camera_mode=" << cfg.camera_mode << "\n";
        return 2;
      }
      if (has_cli_video) {
        cfg.test_video_path = cli_video;
      } else {
        cfg.test_video_path.clear();
        cfg.test_img = cli_image;
      }
    }
    if (!cli_schedule.empty()) {
      std::string s = cli_schedule;
      std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (s != "serial" && s != "pipeline") {
        throw std::invalid_argument("Invalid --schedule value: " + cli_schedule);
      }
      cfg.schedule_mode = s;
    }
    if (!cli_car_device.empty()) cfg.car_openvino_device = cli_car_device;
    if (!cli_armor_device.empty()) cfg.armor_openvino_device = cli_armor_device;
    if (cli_strict_device) cfg.strict_device = true;
    if (cli_armor_pool_size >= 0) cfg.armor_pool_size = cli_armor_pool_size;
    if (cli_occlusion_aware >= 0) {
      cfg.projection_occlusion_aware = (cli_occlusion_aware != 0);
      cfg.projection_occlusion_aware_explicit = true;
    }
    if (!cli_occlusion_mode.empty()) {
      if (cli_occlusion_mode != "full" && cli_occlusion_mode != "assoc_only" &&
          cli_occlusion_mode != "layer_only" && cli_occlusion_mode != "plate_depth_only") {
        throw std::invalid_argument("Invalid --occlusion-mode value: " + cli_occlusion_mode);
      }
      cfg.projection_occlusion_mode = cli_occlusion_mode;
    }
    if (cli_proj_diag_details) cfg.projection_diag_details = true;
    if (!cli_side.empty()) {
      char c = static_cast<char>(std::toupper(static_cast<unsigned char>(cli_side[0])));
      if (cli_side.size() != 1 || (c != 'R' && c != 'B')) {
        throw std::invalid_argument("Invalid --side value: " + cli_side + " (expected R or B)");
      }
      cfg.side = c;
    }
    if (cli_start_frame >= 0) cfg.test_start_frame = cli_start_frame;
    if (cli_speed > 0.0) cfg.test_playback_speed = cli_speed;
    if (cli_loop >= 0) cfg.test_loop = (cli_loop != 0);
    if (!sim_eval_topic.empty()) cfg.sim_eval_topic = sim_eval_topic;
    if (!sim_run_id.empty()) cfg.sim_run_id = sim_run_id;

    const bool publish_disabled = (cfg.referee_transport == "disabled");
    radar::RadarVisionPipeline pipeline(cfg);
    radar::FrameSource source(cfg);
    source.set_static_image_deterministic(cli_offline_det);
    source.set_headless_no_throttle(headless && (control_file_path.empty() || cli_offline_det));
    radar::TelemetryPublisher telemetry(cfg);
    radar::FrameClockTracker clock_tracker;
    radar::ControlFileReader control_reader(control_file_path);

    const std::string ov_label = pipeline.car_device() + "+" + pipeline.armor_device();
    const bool need_visuals = (!headless || !save_dir.empty() || !preview_dir.empty() || record_overlay);

    std::vector<std::string> warnings;
    if (pipeline.same_device_contention()) {
      warnings.push_back("same_device_contention:" + pipeline.car_device());
    }
    if (pipeline.car_compile_report().requested_device != pipeline.car_device()) {
      warnings.push_back("car_device_fallback:" + pipeline.car_compile_report().requested_device + "->" + pipeline.car_device());
    }
    if (pipeline.armor_compile_report().requested_device != pipeline.armor_device()) {
      warnings.push_back("armor_device_fallback:" + pipeline.armor_compile_report().requested_device + "->" + pipeline.armor_device());
    }

    const std::string active_calib = (cfg.side == 'R') ? cfg.calib_red : cfg.calib_blue;
    std::cout << "[Startup] config=" << config_path
              << " input=" << source.mode_description()
              << " start_frame=" << cfg.test_start_frame
              << " side=" << cfg.side
              << " map_season=" << (cfg.map_season.empty() ? "custom" : cfg.map_season)
              << " map=" << cfg.map_backup
              << " calib=" << active_calib
              << " openvino=" << ov_label
              << " schedule=" << cfg.schedule_mode
              << " referee=" << cfg.referee_transport
              << " publish_disabled=" << (publish_disabled ? "true" : "false") << "\n";
    std::cout << "Loaded config: " << config_path
              << " | side=" << cfg.side
              << " | camera_mode=" << cfg.camera_mode
              << " | schedule=" << cfg.schedule_mode
              << " | openvino=" << ov_label
              << " | pool=" << pipeline.armor_detector().pool_size()
              << " | armor_refresh=" << cfg.armor_roi.refresh_interval
              << " | map_season=" << (cfg.map_season.empty() ? "custom" : cfg.map_season)
              << " | map=" << cfg.map_backup << "\n";
    std::cout << "FrameSource ready: " << source.mode_description() << "\n";

    std::ofstream diag_jsonl;
    if (!sim_diag_dir.empty()) {
      fs::create_directories(sim_diag_dir);
      diag_jsonl.open(fs::path(sim_diag_dir) / "diag_frames.jsonl", std::ios::trunc);
    }
    std::ofstream monocular_diag_ofs;
    if (!diag_jsonl_path.empty()) {
      fs::path dp(diag_jsonl_path);
      if (!dp.parent_path().empty()) fs::create_directories(dp.parent_path());
      monocular_diag_ofs.open(diag_jsonl_path, std::ios::out | std::ios::trunc);
      if (!monocular_diag_ofs.is_open()) {
        throw std::runtime_error("Cannot open --diag-jsonl path: " + diag_jsonl_path);
      }
    }
    std::ofstream timeline_ofs;
    // A session already owns timeline.jsonl. Never open it with two truncating writers.
    if (!timeline_jsonl_path.empty() && (session_dir.empty() ||
        fs::weakly_canonical(fs::absolute(timeline_jsonl_path)) !=
        fs::weakly_canonical(fs::absolute(fs::path(session_dir) / "timeline.jsonl")))) {
      fs::path tp(timeline_jsonl_path);
      if (!tp.parent_path().empty()) fs::create_directories(tp.parent_path());
      timeline_ofs.open(timeline_jsonl_path, std::ios::out | std::ios::trunc);
      if (!timeline_ofs.is_open()) {
        throw std::runtime_error("Cannot open --timeline-jsonl path: " + timeline_jsonl_path);
      }
    }

    std::unique_ptr<radar::SessionWriter> session_writer;
    if (!session_dir.empty()) {
      radar::SessionWriterConfig swc;
      swc.session_dir = session_dir;
      swc.max_queue = 16;
      swc.record_raw = record_raw;
      swc.record_overlay = record_overlay;
      swc.video_fps = (source.fps() > 0.0) ? source.fps() : 25.0;
      session_writer = std::make_unique<radar::SessionWriter>(swc);
      if (!session_writer->start()) {
        warnings.push_back("session_writer_start_failed");
        session_writer.reset();
      }
    }

    // Shared emission state (mutated only by single-threaded emit_frame())
    double steady_total_ms = 0.0;
    double steady_car_ms = 0.0;
    double steady_armor_ms = 0.0;
    double steady_post_ms = 0.0;
    int steady_count = 0;
    int frame_idx = 0;
    int64_t last_src_idx = -1;
    uint64_t last_emitted_gen = 1;
    double prev_diag_write_wall_ms = 0.0;
    double last_status_write_mono = 0.0;
    double last_preview_write_mono = 0.0;
    std::string last_clock_domain = (cfg.camera_mode == "ros2") ? "sim_ros_clock" : "offline_replay";
    radar::AlgorithmFrameResult last_res;
    std::atomic<bool> paused{false};
    std::atomic<int> step_budget{0};
    std::atomic<bool> snap_requested{false};
    std::string snap_tag;
    std::mutex snap_mtx;

    // UI sharing (HighGUI strictly called on main thread!)
    std::mutex vis_mtx;
    cv::Mat ui_cam_disp;
    cv::Mat ui_map_disp;
    radar::AlgorithmFrameResult ui_res;
    double ui_fps = 0.0;
    int64_t ui_src_idx = -1;
    uint64_t ui_gen = 1;
    bool ui_dirty = false;
    bool windows_initialized = false;
    bool windows_rendered = false;
    bool map_window_rendered = false;
    bool img_seen_visible = false;
    bool map_seen_visible = false;

    std::mutex result_mtx;
    struct SimEnvelope : radar::FrameEnvelope {
      radar::FrameMeta meta;
      int64_t clock_at_read_ns = -1;
      int64_t proc_start_sim_ns = -1;
    };
    auto emit_frame = [&](const SimEnvelope& env,
                          const radar::AlgorithmFrameResult& res,
                          const radar::PipelineTimelineEntry& tl,
                          double proc_start_mono,
                          int64_t proc_start_sim_ns,
                          double proc_done_mono) {
      std::lock_guard<std::mutex> result_lock(result_mtx);
      ++frame_idx;
      last_res = res;
      last_src_idx = env.source_frame_idx;
      last_emitted_gen = env.stream_generation;
      if (!env.clock_domain.empty()) last_clock_domain = env.clock_domain;

      const double fps = (res.diagnostics.total_ms > 0.0) ? (1000.0 / res.diagnostics.total_ms) : 0.0;
      telemetry.publish(res, fps, res.diagnostics.total_ms);

      std::string mono_row_str;
      if (monocular_diag_ofs.is_open() || session_writer) {
        const bool need_sha = monocular_diag_ofs.is_open();
        auto row = build_monocular_row_json(frame_idx, env, source.mode_description(), cfg, res, fps, need_sha);
        mono_row_str = row.dump();
        if (monocular_diag_ofs.is_open()) {
          monocular_diag_ofs << mono_row_str << "\n";
        }
      }

      std::string tl_str;
      if (timeline_ofs.is_open() || session_writer) {
        tl_str = radar::timeline_entry_to_json(tl).dump();
        if (timeline_ofs.is_open()) {
          timeline_ofs << tl_str << "\n";
        }
      }

      if (!cfg.sim_eval_topic.empty()) {
        radar::SimEvalFrameInfo eval_info;
        eval_info.meta = env.meta;
        eval_info.sim_epoch = env.sim_epoch;
        eval_info.fps = fps;
        eval_info.inference_ms = res.diagnostics.total_ms;
        eval_info.proc_start_mono_sec = proc_start_mono;
        eval_info.proc_start_sim_stamp_ns = proc_start_sim_ns;
        eval_info.diag_write_wall_ms = prev_diag_write_wall_ms;
        eval_info.proc_done_mono_sec = proc_done_mono;
        eval_info.source_time = std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        int64_t done_clock_ns = -1;
        if (!source.latest_clock_ns(done_clock_ns)) {
          eval_info.has_avail_sim_stamp = false;
          eval_info.avail_time_source = "no_ros_clock";
        } else if (env.capture_time_ns < 0) {
          eval_info.has_avail_sim_stamp = false;
          eval_info.avail_time_source = "missing_image_stamp";
        } else if (env.clock_at_read_ns >= 0 &&
                   done_clock_ns < env.clock_at_read_ns - 500000000LL) {
          eval_info.has_avail_sim_stamp = false;
          eval_info.avail_time_source = "clock_rollback_during_infer";
        } else if (done_clock_ns < env.capture_time_ns) {
          eval_info.has_avail_sim_stamp = false;
          eval_info.avail_time_source = "clock_before_image_invalid";
        } else {
          eval_info.has_avail_sim_stamp = true;
          eval_info.avail_sim_stamp_ns = done_clock_ns;
          eval_info.avail_sim_epoch = env.sim_epoch;
          eval_info.avail_time_source = "ros_clock_proc_done";
        }
        telemetry.publish_sim_eval(res, eval_info);
      }

      if (!sim_diag_dir.empty() && diag_jsonl.is_open()) {
        const double diag_t0 = steady_now_sec();
        char fname_buf[64];
        if (!sim_diag_no_jpg && !env.frame.empty()) {
          std::snprintf(fname_buf, sizeof(fname_buf), "frame_%06llu.jpg",
                        static_cast<unsigned long long>(env.seq));
          cv::imwrite((fs::path(sim_diag_dir) / fname_buf).string(), env.frame);
        } else {
          fname_buf[0] = '\0';
        }
        const auto& armor_names = pipeline.armor_detector().class_names();
        const bool write_crops = (sim_diag_save_crops || frame_idx <= 5);
        if (write_crops) fs::create_directories(fs::path(sim_diag_dir) / "crops");
        std::map<int, const radar::TrackTrace*> trace_by_tid;
        for (const auto& ttr : res.trace.tracks) trace_by_tid[ttr.track_id] = &ttr;
        auto target_to_json = [&](const std::string& tname, const radar::TargetOutput& tout) {
          nlohmann::json tj = {
              {"state", radar::target_state_str(tout.state)},
              {"confidence", tout.confidence},
              {"track_id", tout.track_id.has_value() ? nlohmann::json(*tout.track_id) : nlohmann::json(nullptr)},
              {"in_roster", radar::is_official_roster_role(tname)},
              {"referee_xy", tout.position_cm.has_value()
                                 ? nlohmann::json::array({tout.position_cm->x, tout.position_cm->y})
                                 : nlohmann::json(nullptr)},
              {"display_xy", tout.display_xy.has_value()
                                 ? nlohmann::json::array({tout.display_xy->x, tout.display_xy->y})
                                 : nlohmann::json(nullptr)},
          };
          const radar::TrackTrace* ttr = tout.track_id.has_value()
                                             ? (trace_by_tid.count(*tout.track_id) ? trace_by_tid[*tout.track_id] : nullptr)
                                             : nullptr;
          if (ttr && ttr->has_projection) {
            tj["proj_input_px"] = {ttr->proj_input_px.x, ttr->proj_input_px.y};
            tj["proj_layer"] = ttr->proj_layer;
            tj["proj_clamped"] = ttr->proj_clamped;
            tj["raw_proj_map_xy"] = {ttr->raw_proj_map_xy.x, ttr->raw_proj_map_xy.y};
            tj["raw_clipped_map_xy"] = {ttr->raw_clipped_map_xy.x, ttr->raw_clipped_map_xy.y};
            tj["raw_proj_referee_xy"] = {ttr->raw_proj_referee_xy.x, ttr->raw_proj_referee_xy.y};
            tj["raw_clipped_referee_xy"] = {ttr->raw_clipped_referee_xy.x, ttr->raw_clipped_referee_xy.y};
            tj["box_bottom_foot_px"] = {ttr->box_bottom_px.x, ttr->box_bottom_px.y};
            tj["box_bottom_proj_referee_xy"] = {ttr->box_bottom_proj_referee_xy.x, ttr->box_bottom_proj_referee_xy.y};
            tj["projection_source"] = ttr->projection_source;
            tj["plate_assoc_compatible"] = ttr->plate_assoc_compatible;
            tj["plate_assoc_reason"] = ttr->plate_assoc_reason;
            if (ttr->has_plate_center_px) {
              tj["plate_center_px"] = {ttr->plate_center_px.x, ttr->plate_center_px.y};
            }
            if (ttr->has_proj_hypotheses) {
              tj["ground_car_ref_xy"] = {ttr->ground_car_ref_xy.x, ttr->ground_car_ref_xy.y};
              tj["elevated_car_ref_xy"] = {ttr->elevated_car_ref_xy.x, ttr->elevated_car_ref_xy.y};
              tj["ground_car_margin"] = ttr->ground_car_margin;
              tj["elevated_car_margin"] = ttr->elevated_car_margin;
            }
            if (ttr->has_plate_hypotheses) {
              tj["ground_plate_ref_xy"] = {ttr->ground_plate_ref_xy.x, ttr->ground_plate_ref_xy.y};
              tj["elevated_plate_ref_xy"] = {ttr->elevated_plate_ref_xy.x, ttr->elevated_plate_ref_xy.y};
              tj["ground_plate_margin"] = ttr->ground_plate_margin;
              tj["elevated_plate_margin"] = ttr->elevated_plate_margin;
            }
            if (ttr->has_depth_metrics) {
              tj["lateral_residual_cm"] = ttr->lateral_residual_cm;
              tj["along_ray_delta_cm"] = ttr->along_ray_delta_cm;
              tj["depth_correction_cm"] = ttr->depth_correction_cm;
              tj["depth_refined"] = ttr->depth_refined;
              tj["depth_reject_reason"] = ttr->depth_reject_reason;
            }
          } else if (tout.car_box.has_value()) {
            const auto& cb = *tout.car_box;
            const double px = 0.5 * (cb.x1 + cb.x2);
            const double py = cb.y1 + (cb.y2 - cb.y1) * cfg.car_y_ratio;
            auto det = pipeline.projector().project_image_point_detailed(px, py, env.frame.cols, env.frame.rows);
            auto bot = pipeline.projector().project_image_point_detailed(
                static_cast<double>(cb.cx()), static_cast<double>(cb.y2), env.frame.cols, env.frame.rows);
            tj["proj_input_px"] = {det.input_px.x, det.input_px.y};
            tj["proj_layer"] = det.layer;
            tj["proj_clamped"] = det.clamped;
            tj["raw_proj_map_xy"] = {det.raw_map_xy.x, det.raw_map_xy.y};
            tj["raw_clipped_map_xy"] = {det.clipped_map_xy.x, det.clipped_map_xy.y};
            tj["raw_proj_referee_xy"] = {det.raw_referee_xy.x, det.raw_referee_xy.y};
            tj["raw_clipped_referee_xy"] = {det.referee_xy.x, det.referee_xy.y};
            tj["box_bottom_foot_px"] = {bot.input_px.x, bot.input_px.y};
            tj["box_bottom_proj_referee_xy"] = {bot.referee_xy.x, bot.referee_xy.y};
          }
          if (tout.car_box.has_value()) tj["car_box"] = {tout.car_box->x1, tout.car_box->y1, tout.car_box->x2, tout.car_box->y2};
          if (tout.armor_box.has_value()) tj["armor_box"] = {tout.armor_box->x1, tout.armor_box->y1, tout.armor_box->x2, tout.armor_box->y2};
          return tj;
        };
        nlohmann::json diag_targets = nlohmann::json::object();
        nlohmann::json out_of_roster = nlohmann::json::object();
        for (const auto& [tname, tout] : res.targets) {
          if (tout.state == radar::TargetState::MISSING) continue;
          nlohmann::json tj = target_to_json(tname, tout);
          if (!radar::is_official_roster_role(tname)) out_of_roster[tname] = tj;
          diag_targets[tname] = std::move(tj);
        }
        nlohmann::json raw_cars = nlohmann::json::array();
        for (const auto& cd : res.trace.raw_car_detections) {
          raw_cars.push_back({{"box", {cd.box.x1, cd.box.y1, cd.box.x2, cd.box.y2}}, {"confidence", cd.confidence}});
        }
        nlohmann::json diag_tracks = nlohmann::json::array();
        for (const auto& ttr : res.trace.tracks) {
          std::string crop_file;
          if (write_crops && ttr.armor_queried && !env.frame.empty()) {
            int cx1 = std::clamp(static_cast<int>(std::floor(ttr.roi_crop_box.x1)), 0, env.frame.cols);
            int cy1 = std::clamp(static_cast<int>(std::floor(ttr.roi_crop_box.y1)), 0, env.frame.rows);
            int cx2 = std::clamp(static_cast<int>(std::ceil(ttr.roi_crop_box.x2)), 0, env.frame.cols);
            int cy2 = std::clamp(static_cast<int>(std::ceil(ttr.roi_crop_box.y2)), 0, env.frame.rows);
            if (cx2 > cx1 && cy2 > cy1) {
              char cbuf[80];
              std::snprintf(cbuf, sizeof(cbuf), "crops/f%06llu_t%d.png",
                            static_cast<unsigned long long>(env.seq), ttr.track_id);
              cv::imwrite((fs::path(sim_diag_dir) / cbuf).string(), env.frame(cv::Rect(cx1, cy1, cx2 - cx1, cy2 - cy1)));
              crop_file = cbuf;
            }
          }
          nlohmann::json armors_j = nlohmann::json::array();
          for (size_t ai = 0; ai < ttr.armors.size(); ++ai) {
            const auto& at = ttr.armors[ai];
            std::string acrop_file;
            if (write_crops && !env.frame.empty()) {
              int ax1 = std::clamp(static_cast<int>(std::floor(at.box.x1)), 0, env.frame.cols);
              int ay1 = std::clamp(static_cast<int>(std::floor(at.box.y1)), 0, env.frame.rows);
              int ax2 = std::clamp(static_cast<int>(std::ceil(at.box.x2)), 0, env.frame.cols);
              int ay2 = std::clamp(static_cast<int>(std::ceil(at.box.y2)), 0, env.frame.rows);
              if (ax2 > ax1 && ay2 > ay1) {
                char abuf[96];
                std::snprintf(abuf, sizeof(abuf), "crops/f%06llu_t%d_a%zu.png",
                              static_cast<unsigned long long>(env.seq), ttr.track_id, ai);
                cv::imwrite((fs::path(sim_diag_dir) / abuf).string(), env.frame(cv::Rect(ax1, ay1, ax2 - ax1, ay2 - ay1)));
                acrop_file = abuf;
              }
            }
            nlohmann::json topk_j = nlohmann::json::array();
            for (const auto& [cid, cscore] : at.top_k_classes) {
              std::string cname = (cid >= 0 && cid < static_cast<int>(armor_names.size()))
                                      ? armor_names[cid] : ("class" + std::to_string(cid));
              topk_j.push_back({{"class_id", cid}, {"class_name", cname}, {"score", cscore}});
            }
            armors_j.push_back({
                {"roi_request_idx", at.roi_request_idx}, {"class_id", at.class_id},
                {"raw_class_name", at.raw_class_name}, {"confidence", at.confidence},
                {"top_k", std::move(topk_j)}, {"box", {at.box.x1, at.box.y1, at.box.x2, at.box.y2}},
                {"armor_crop_file", acrop_file},
                {"light_color", at.light_color ? std::string(1, at.light_color) : ""},
                {"light_confidence", at.light_confidence}, {"light_kind", at.light_kind},
                {"light_bars", at.light_bars}, {"used_color_hold", at.used_color_hold},
                {"color_committed", at.color_committed}, {"resolved_label", at.resolved_label},
                {"in_roster", at.in_roster}, {"digit_verify_triggered", at.digit_verify_triggered},
                {"digit_verify_reason", at.digit_verify_reason}, {"digit_verify_pred", at.digit_verify_pred},
                {"digit_verify_conf", at.digit_verify_conf}, {"digit_verify_applied", at.digit_verify_applied},
                {"digit_verify_bypassed", at.digit_verify_bypassed},
                {"digit_verify_non_publishable", at.digit_verify_non_publishable},
            });
          }
          diag_tracks.push_back({
              {"track_id", ttr.track_id}, {"state", radar::track_state_str(ttr.state)},
              {"hits", ttr.hits}, {"misses", ttr.misses}, {"observed", ttr.observed},
              {"assoc_cost", ttr.has_assoc_cost ? nlohmann::json(ttr.assoc_cost) : nlohmann::json(nullptr)},
              {"car_box", {ttr.car_box.x1, ttr.car_box.y1, ttr.car_box.x2, ttr.car_box.y2}},
              {"armor_queried", ttr.armor_queried}, {"armor_skip_reason", ttr.armor_skip_reason},
              {"roi_request_idx", ttr.roi_request_idx},
              {"roi_crop_box", {ttr.roi_crop_box.x1, ttr.roi_crop_box.y1, ttr.roi_crop_box.x2, ttr.roi_crop_box.y2}},
              {"roi_scale", ttr.roi_scale}, {"roi_pad", {ttr.roi_pad_x, ttr.roi_pad_y}},
              {"roi_crop_file", crop_file}, {"armors", std::move(armors_j)},
              {"raw_scores", ttr.raw_scores}, {"total_evidence", ttr.total_evidence},
              {"last_evidence_frame", ttr.last_evidence_frame},
              {"last_confirmed_label_evidence_frame", ttr.last_confirmed_label_evidence_frame},
              {"last_confirmed_label_age_s", ttr.last_confirmed_label_age_s},
              {"last_reacq_gap_s", ttr.last_reacq_gap_s},
              {"reacq_unverified", ttr.reacq_unverified},
              {"conflict_paused", ttr.conflict_paused},
              {"proposed_label", ttr.proposed_label},
              {"confirmed_before", ttr.confirmed_before}, {"confirmed_after", ttr.confirmed_after},
              {"candidate_label", ttr.candidate_label}, {"candidate_count", ttr.candidate_count},
              {"identity_reject_reason", ttr.identity_reject_reason}, {"has_projection", ttr.has_projection},
              {"proj_input_px", {ttr.proj_input_px.x, ttr.proj_input_px.y}}, {"proj_layer", ttr.proj_layer},
              {"proj_clamped", ttr.proj_clamped},
              {"raw_proj_referee_xy", {ttr.raw_proj_referee_xy.x, ttr.raw_proj_referee_xy.y}},
              {"raw_clipped_referee_xy", {ttr.raw_clipped_referee_xy.x, ttr.raw_clipped_referee_xy.y}},
              {"box_bottom_foot_px", {ttr.box_bottom_px.x, ttr.box_bottom_px.y}},
              {"box_bottom_proj_referee_xy", {ttr.box_bottom_proj_referee_xy.x, ttr.box_bottom_proj_referee_xy.y}},
              {"projection_source", ttr.projection_source},
              {"plate_assoc_compatible", ttr.plate_assoc_compatible},
              {"plate_assoc_reason", ttr.plate_assoc_reason},
              {"plate_center_px", ttr.has_plate_center_px
                                      ? nlohmann::json::array({ttr.plate_center_px.x, ttr.plate_center_px.y})
                                      : nlohmann::json(nullptr)},
              {"ground_car_ref_xy", ttr.has_proj_hypotheses
                                        ? nlohmann::json::array({ttr.ground_car_ref_xy.x, ttr.ground_car_ref_xy.y})
                                        : nlohmann::json(nullptr)},
              {"elevated_car_ref_xy", ttr.has_proj_hypotheses
                                          ? nlohmann::json::array({ttr.elevated_car_ref_xy.x, ttr.elevated_car_ref_xy.y})
                                          : nlohmann::json(nullptr)},
              {"ground_car_margin", ttr.ground_car_margin},
              {"elevated_car_margin", ttr.elevated_car_margin},
              {"ground_plate_ref_xy", ttr.has_plate_hypotheses
                                          ? nlohmann::json::array({ttr.ground_plate_ref_xy.x, ttr.ground_plate_ref_xy.y})
                                          : nlohmann::json(nullptr)},
              {"elevated_plate_ref_xy", ttr.has_plate_hypotheses
                                            ? nlohmann::json::array({ttr.elevated_plate_ref_xy.x, ttr.elevated_plate_ref_xy.y})
                                            : nlohmann::json(nullptr)},
              {"ground_plate_margin", ttr.ground_plate_margin},
              {"elevated_plate_margin", ttr.elevated_plate_margin},
              {"has_depth_metrics", ttr.has_depth_metrics},
              {"lateral_residual_cm", ttr.lateral_residual_cm},
              {"along_ray_delta_cm", ttr.along_ray_delta_cm},
              {"depth_correction_cm", ttr.depth_correction_cm},
              {"depth_refined", ttr.depth_refined},
              {"depth_reject_reason", ttr.depth_reject_reason},
              {"plate_candidates_summary", ttr.plate_candidates_summary},
              {"final_target", ttr.final_target}, {"final_state", radar::target_state_str(ttr.final_state)},
              {"final_confidence", ttr.final_confidence},
              {"filtered_referee_xy", ttr.filtered_referee_xy.has_value()
                                          ? nlohmann::json::array({ttr.filtered_referee_xy->x, ttr.filtered_referee_xy->y})
                                          : nlohmann::json(nullptr)},
          });
        }
        nlohmann::json row = {
            {"proc_seq", env.seq}, {"rx_seq", env.meta.rx_seq}, {"sim_epoch", env.sim_epoch},
            {"image_stamp_ns", env.capture_time_ns}, {"run_id", cfg.sim_run_id},
            {"side", (cfg.side == 'R') ? "red" : "blue"}, {"image_file", fname_buf},
            {"point_source", cfg.point_source}, {"car_x_ratio", cfg.car_x_ratio},
            {"car_y_ratio", cfg.car_y_ratio}, {"armor_class_names", armor_names},
            {"roi_pool_capacity", res.trace.roi_pool_capacity},
            {"roi_queries_requested", res.trace.roi_queries_requested},
            {"roi_queries_executed", res.trace.roi_queries_executed},
            {"armors_identity_voted", res.diagnostics.armors_identity_voted},
            {"armors_identity_accepted", res.diagnostics.armors_identity_accepted},
            {"armors_identity_rejected", res.diagnostics.armors_identity_rejected},
            {"raw_car_detections", std::move(raw_cars)}, {"tracks", std::move(diag_tracks)},
            {"out_of_roster_targets", std::move(out_of_roster)},
            {"raw_out_of_roster_counts", res.trace.raw_out_of_roster_counts},
            {"verifier_non_publishable_counts", res.trace.verifier_non_publishable_counts},
            {"bound_illegal_role_counts", res.trace.bound_illegal_role_counts},
            {"serialization_blocked_counts", radar::count_serialization_blocked_targets(res)},
            {"targets", std::move(diag_targets)},
        };
        diag_jsonl << row.dump() << "\n";
        diag_jsonl.flush();
        prev_diag_write_wall_ms = (steady_now_sec() - diag_t0) * 1000.0;
      } else {
        prev_diag_write_wall_ms = 0.0;
      }

      if (session_writer) {
        radar::SessionFrameRecord srec;
        srec.frame_idx = frame_idx;
        srec.source_frame_idx = env.source_frame_idx;
        srec.capture_time_ns = env.capture_time_ns;
        srec.stream_generation = env.stream_generation;
        srec.row_json = mono_row_str;
        srec.csv_rows = build_targets_csv_rows(frame_idx, env, res);
        srec.timeline_json = tl_str;
        if (record_raw && !env.frame.empty()) srec.raw_frame = env.frame.clone();
        if (record_overlay && !res.annotated_camera.empty()) {
          srec.overlay_frame = res.annotated_camera.clone();
          draw_hud_overlay(srec.overlay_frame, cfg, ov_label, cfg.schedule_mode, res, fps,
                           paused.load(), env.source_frame_idx, env.stream_generation);
        }
        if (snap_requested.exchange(false)) {
          srec.save_snapshot = true;
          std::lock_guard<std::mutex> slk(snap_mtx);
          srec.snapshot_tag = snap_tag;
          snap_tag.clear();
          if (srec.overlay_frame.empty() && !res.annotated_camera.empty()) {
            srec.overlay_frame = res.annotated_camera.clone();
          } else if (srec.overlay_frame.empty() && !env.frame.empty()) {
            srec.overlay_frame = env.frame.clone();
          }
        }
        session_writer->enqueue(std::move(srec));
      }

      if (frame_idx > 1) {
        steady_total_ms += res.diagnostics.total_ms;
        steady_car_ms += res.diagnostics.car_ms;
        steady_armor_ms += res.diagnostics.armor_ms;
        steady_post_ms += res.diagnostics.post_ms;
        ++steady_count;
      }

      if (headless || frame_idx % 10 == 0 || frame_idx == max_frames) {
        std::printf(
            "[Frame %d] car=%.1fms armor_async=%.1fms post=%.1fms total=%.1fms (%.2f FPS) | "
            "cars=%d tracks=%d(%d vis) armors=%d\n",
            frame_idx, res.diagnostics.car_ms, res.diagnostics.armor_ms,
            res.diagnostics.post_ms, res.diagnostics.total_ms, fps,
            res.diagnostics.vehicle_detections, res.diagnostics.active_tracks,
            res.diagnostics.visible_tracks, res.diagnostics.armor_detections);
      }

      const double now_m = steady_now_sec();
      if (!preview_dir.empty() && !res.annotated_camera.empty() &&
          (now_m - last_preview_write_mono >= 0.12 || frame_idx == 1 || frame_idx == max_frames)) {
        cv::Mat cam_p;
        cv::resize(res.annotated_camera, cam_p, cv::Size(cfg.img_display_size[0], cfg.img_display_size[1]));
        draw_hud_overlay(cam_p, cfg, ov_label, cfg.schedule_mode, res, fps,
                         paused.load(), env.source_frame_idx, env.stream_generation);
        atomic_write_jpg(fs::path(preview_dir) / "camera.jpg", cam_p, 82);
        if (!res.annotated_map.empty()) {
          cv::Mat map_p;
          cv::resize(res.annotated_map, map_p, cv::Size(cfg.map_display_size[0], cfg.map_display_size[1]));
          atomic_write_jpg(fs::path(preview_dir) / "map.jpg", map_p, 82);
        }
        last_preview_write_mono = now_m;
      }

      if (!status_json_path.empty() &&
          (frame_idx % 5 == 0 || frame_idx == 1 || frame_idx == max_frames || now_m - last_status_write_mono >= 0.2)) {
        const uint64_t drops = session_writer ? session_writer->stats().dropped_frames : 0;
        auto sj = build_status_json(true, paused.load(), cfg, pipeline, source, res,
                                    frame_idx, env.source_frame_idx, env.stream_generation,
                                    fps, last_clock_domain, publish_disabled, drops, warnings);
        atomic_write_text(status_json_path, sj.dump());
        last_status_write_mono = now_m;
      }

      if (!headless && !res.annotated_camera.empty()) {
        std::lock_guard<std::mutex> lk(vis_mtx);
        cv::resize(res.annotated_camera, ui_cam_disp, cv::Size(cfg.img_display_size[0], cfg.img_display_size[1]));
        if (!res.annotated_map.empty()) {
          cv::resize(res.annotated_map, ui_map_disp, cv::Size(cfg.map_display_size[0], cfg.map_display_size[1]));
        }
        ui_res = res;
        ui_fps = fps;
        ui_src_idx = env.source_frame_idx;
        ui_gen = env.stream_generation;
        ui_dirty = true;
      }
    };

    uint64_t active_gen = 1;
    bool pending_reset_flag = false;
    auto handle_control_action = [&](const radar::ControlCommand& cmd,
                                     std::function<void(uint64_t)> on_gen_reset) {
      const std::string& act = cmd.action;
      if (act == "pause") {
        paused.store(true);
      } else if (act == "resume") {
        paused.store(false);
      } else if (act == "step") {
        paused.store(true);
        step_budget.fetch_add(1);
      } else if (act == "seek") {
        if (source.seek_frame(cmd.frame)) {
          ++active_gen;
          pending_reset_flag = true;
          if (on_gen_reset) on_gen_reset(active_gen);
          step_budget.store(paused.load() ? 1 : 0);
          std::cout << "[Control] seek frame=" << cmd.frame << " gen=" << active_gen << "\n";
        }
      } else if (act == "set_speed") {
        source.set_playback_speed(cmd.speed);
        cfg.test_playback_speed = source.playback_speed();
      } else if (act == "set_loop") {
        source.set_loop(cmd.loop);
        cfg.test_loop = source.loop_enabled();
      } else if (act == "snapshot") {
        {
          std::lock_guard<std::mutex> slk(snap_mtx);
          snap_tag = cmd.tag;
        }
        snap_requested.store(true);
      } else if (act == "restart") {
        if (source.reset_stream()) {
          ++active_gen;
          pending_reset_flag = true;
          if (on_gen_reset) on_gen_reset(active_gen);
          paused.store(false);
          std::cout << "[Control] restart stream gen=" << active_gen << "\n";
        }
      } else if (act == "stop") {
        g_stop.store(true);
      }
    };

    auto refresh_ui_and_keys = [&](std::function<void(uint64_t)> on_gen_reset) {
      if (headless) return;
      if (!windows_initialized) {
        cv::namedWindow("img", cv::WINDOW_NORMAL);
        cv::namedWindow("map_main", cv::WINDOW_NORMAL);
        cv::resizeWindow("img", cfg.img_display_size[0], cfg.img_display_size[1]);
        cv::resizeWindow("map_main", cfg.map_display_size[0], cfg.map_display_size[1]);
        cv::moveWindow("img", 20, 40);
        cv::moveWindow("map_main", cfg.img_display_size[0] + 40, 40);
        windows_initialized = true;
      }
      bool show = false;
      cv::Mat cam_c, map_c;
      radar::AlgorithmFrameResult res_c;
      double fps_c = 0.0;
      int64_t src_c = -1;
      uint64_t gen_c = 1;
      {
        std::lock_guard<std::mutex> lk(vis_mtx);
        if (ui_dirty) {
          cam_c = ui_cam_disp.clone();
          if (!ui_map_disp.empty()) map_c = ui_map_disp.clone();
          res_c = ui_res;
          fps_c = ui_fps;
          src_c = ui_src_idx;
          gen_c = ui_gen;
          ui_dirty = false;
          show = true;
        }
      }
      if (show) {
        draw_hud_overlay(cam_c, cfg, ov_label, cfg.schedule_mode, res_c, fps_c,
                         paused.load(), src_c, gen_c);
        cv::imshow("img", cam_c);
        if (!map_c.empty()) {
          cv::imshow("map_main", map_c);
          map_window_rendered = true;
        }
        windows_rendered = true;
      }
      int key = cv::waitKey(1) & 0xFF;
      if (windows_rendered) {
        auto is_window_closed = [](const char* name, bool& seen_visible) -> bool {
          const double vis = cv::getWindowProperty(name, cv::WND_PROP_VISIBLE);
          if (vis >= 1.0) {
            seen_visible = true;
            return false;
          }
          if (seen_visible && vis < 1.0) return true;
          if (vis < 0.0 && cv::getWindowProperty(name, cv::WND_PROP_AUTOSIZE) < 0.0) return true;
          return false;
        };
        if (is_window_closed("img", img_seen_visible) ||
            (map_window_rendered && is_window_closed("map_main", map_seen_visible))) {
          g_stop.store(true);
        }
      }
      if (key == 27 || key == 'q') g_stop.store(true);
      else if (key == ' ') paused.store(!paused.load());
      else if (key == 'n' || key == '.') handle_control_action({"step", 0, 1.0, false, ""}, on_gen_reset);
      else if (key == '[') handle_control_action({"seek", std::max<int64_t>(0, last_src_idx - 30), 1.0, false, ""}, on_gen_reset);
      else if (key == ']') handle_control_action({"seek", std::max<int64_t>(0, last_src_idx + 30), 1.0, false, ""}, on_gen_reset);
      else if (key == 'r') handle_control_action({"restart", 0, 1.0, false, ""}, on_gen_reset);
      else if (key == '+' || key == '=') {
        source.set_playback_speed(source.playback_speed() * 1.25);
        cfg.test_playback_speed = source.playback_speed();
      } else if (key == '-') {
        source.set_playback_speed(source.playback_speed() * 0.8);
        cfg.test_playback_speed = source.playback_speed();
      } else if (key == 'l') {
        source.set_loop(!source.loop_enabled());
        cfg.test_loop = source.loop_enabled();
      } else if (key == 's') handle_control_action({"snapshot", 0, 1.0, false, "manual"}, on_gen_reset);
    };

    auto read_next_envelope = [&](SimEnvelope& env,
                                  std::function<void(uint64_t)> on_gen_reset) -> bool {
      cv::Mat raw_frame;
      radar::FrameMeta meta;
      std::vector<int64_t> clock_ticks;
      while (!g_stop.load()) {
        if (!source.next_frame(raw_frame, &meta)) return false;
        const double now_mono = steady_now_sec();
        double ts = now_mono;
        uint64_t sim_epoch = clock_tracker.sim_epoch();
        int64_t capture_ns = meta.has_image_stamp ? meta.image_stamp_ns : static_cast<int64_t>(now_mono * 1e9);
        std::string clock_dom = (cfg.camera_mode == "ros2")
                                    ? "sim_ros_clock"
                                    : (meta.clock_domain.empty() ? "offline_replay" : meta.clock_domain);
        bool reset_req = pending_reset_flag;
        if (cfg.camera_mode == "ros2") {
          if (!cfg.sim_eval_topic.empty()) {
            source.drain_clock_ns(clock_ticks);
            for (int64_t cns : clock_ticks) clock_tracker.on_clock(cns);
            sim_epoch = clock_tracker.sim_epoch();
          }
          auto upd = clock_tracker.on_frame(meta, now_mono);
          sim_epoch = upd.sim_epoch;
          if (upd.decision == radar::ClockDecision::DUPLICATE_STAMP ||
              upd.decision == radar::ClockDecision::OUT_OF_ORDER) {
            continue;
          }
          if (upd.decision == radar::ClockDecision::MISSING_STAMP &&
              (!cfg.sim_eval_topic.empty() || clock_tracker.has_last_stamp())) {
            continue;
          }
          if (upd.decision == radar::ClockDecision::CLOCK_ROLLBACK) {
            std::cout << "[FrameClock] Simulation clock rollback detected; resetting tracking state (epoch="
                      << sim_epoch << ")\n";
            ++active_gen;
            reset_req = true;
            if (on_gen_reset) on_gen_reset(active_gen);
          }
          if (upd.decision == radar::ClockDecision::ACCEPT ||
              upd.decision == radar::ClockDecision::CLOCK_ROLLBACK) {
            ts = upd.track_ts_sec;
          }
        } else if (meta.has_image_stamp) {
          if (meta.reset_required && !pending_reset_flag) {
            ++active_gen;
            reset_req = true;
            if (on_gen_reset) on_gen_reset(active_gen);
          }
          ts = static_cast<double>(meta.image_stamp_ns) * 1e-9;
        }
        pending_reset_flag = false;
        env.stream_generation = active_gen;
        env.seq = meta.proc_seq;
        env.source_frame_idx = meta.source_frame_idx;
        env.capture_time_ns = capture_ns;
        env.track_ts_sec = ts;
        env.meta = meta;
        env.clock_at_read_ns = clock_tracker.has_clock() ? clock_tracker.last_clock_ns() : -1;
        env.capture_mono_sec = meta.rx_mono_sec > 0.0 ? meta.rx_mono_sec : now_mono;
        env.sim_epoch = sim_epoch;
        env.reset_required = reset_req;
        env.clock_domain = clock_dom;
        env.media_time_source = meta.media_time_source;
        env.media_time_fallback_reason = meta.media_time_fallback_reason;
        env.frame = (cfg.schedule_mode == "pipeline") ? raw_frame.clone() : raw_frame;
        return true;
      }
      return false;
    };

    radar::AsyncPipelineStats async_stats{};
    int submitted_count = 0;

    if (cfg.schedule_mode == "pipeline") {
      radar::AsyncPipelineConfig acfg;
      acfg.enabled = true;
      acfg.offline_deterministic = cli_offline_det || (cfg.camera_mode == "test");
      acfg.max_inflight_frames = static_cast<size_t>(std::max(1, cfg.max_inflight_frames));
      acfg.prefetch_car_frames = static_cast<size_t>(std::max(1, cfg.prefetch_car_frames));
      acfg.realtime_latest_queue = static_cast<size_t>(std::max(1, cfg.realtime_latest_queue));

      uint64_t last_stateful_gen = active_gen;
      std::mutex gen_mtx;
      const bool collect_diag = !sim_diag_dir.empty() || cfg.projection_diag_details;

      radar::AsyncPipelineRunner<std::vector<radar::CarDetection>, radar::AlgorithmFrameResult, SimEnvelope> runner(
          acfg,
          [&](SimEnvelope& env) -> std::vector<radar::CarDetection> {
            source.latest_clock_ns(env.proc_start_sim_ns);
            if (debug_delay_ms > 0) {
              std::this_thread::sleep_for(std::chrono::milliseconds(debug_delay_ms));
            }
            return pipeline.detect_cars(env.frame, nullptr);
          },
          [&](const SimEnvelope& env,
              const std::vector<radar::CarDetection>& car_dets,
              double car_ms) -> radar::AlgorithmFrameResult {
            bool need_reset = env.reset_required;
            {
              std::lock_guard<std::mutex> lk(gen_mtx);
              if (env.stream_generation != last_stateful_gen) {
                need_reset = true;
                last_stateful_gen = env.stream_generation;
              }
            }
            if (need_reset) pipeline.reset_tracking_state();
            const bool render_this = need_visuals || snap_requested.load();
            return pipeline.process_with_cars(env.frame, car_dets, car_ms, env.track_ts_sec, render_this, collect_diag);
          },
          [&](const SimEnvelope& env,
              const radar::AlgorithmFrameResult& res,
              const radar::PipelineTimelineEntry& tl) {
            emit_frame(env, res, tl, tl.car_start_mono_ms * 1e-3,
                       env.proc_start_sim_ns,
                       tl.stateful_end_mono_ms * 1e-3);
          });

      auto on_gen_reset = [&](uint64_t new_gen) { runner.reset_generation(new_gen); };
      runner.start();
      double last_paused_status_mono = 0.0;
      while (!g_stop.load()) {
        for (const auto& cmd : control_reader.poll()) {
          handle_control_action(cmd, on_gen_reset);
        }
        refresh_ui_and_keys(on_gen_reset);
        if (g_stop.load() || runner.has_runtime_error()) break;
        if (paused.load() && step_budget.load() <= 0) {
          const double nm = steady_now_sec();
          if (!status_json_path.empty() && nm - last_paused_status_mono >= 0.25) {
            std::lock_guard<std::mutex> result_lock(result_mtx);
            auto sj = build_status_json(true, true, cfg, pipeline, source, last_res,
                                        frame_idx, last_src_idx, active_gen, 0.0,
                                        last_clock_domain, publish_disabled, 0, warnings);
            atomic_write_text(status_json_path, sj.dump());
            last_paused_status_mono = nm;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          continue;
        }
        if (step_budget.load() > 0) step_budget.fetch_sub(1);
        SimEnvelope env;
        if (!read_next_envelope(env, on_gen_reset)) break;
        runner.submit(std::move(env));
        ++submitted_count;
        if (max_frames > 0 && submitted_count >= max_frames) break;
      }
      runner.drain_and_stop();
      async_stats = runner.stats();
      if (async_stats.runtime_errors > 0) {
        warnings.push_back("async_pipeline_error:" + async_stats.last_error);
      }
    } else {
      const bool collect_diag = !sim_diag_dir.empty() || cfg.projection_diag_details;
      auto on_gen_reset = [&](uint64_t) { pipeline.reset_tracking_state(); };
      double last_paused_status_mono = 0.0;
      while (!g_stop.load()) {
        for (const auto& cmd : control_reader.poll()) {
          handle_control_action(cmd, on_gen_reset);
        }
        refresh_ui_and_keys(on_gen_reset);
        if (g_stop.load()) break;
        if (paused.load() && step_budget.load() <= 0) {
          const double nm = steady_now_sec();
          if (!status_json_path.empty() && nm - last_paused_status_mono >= 0.25) {
            std::lock_guard<std::mutex> result_lock(result_mtx);
            auto sj = build_status_json(true, true, cfg, pipeline, source, last_res,
                                        frame_idx, last_src_idx, active_gen, 0.0,
                                        last_clock_domain, publish_disabled, 0, warnings);
            atomic_write_text(status_json_path, sj.dump());
            last_paused_status_mono = nm;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          continue;
        }
        if (step_budget.load() > 0) step_budget.fetch_sub(1);
        SimEnvelope env;
        if (!read_next_envelope(env, on_gen_reset)) break;
        if (debug_delay_ms > 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(debug_delay_ms));
        }
        if (env.reset_required) pipeline.reset_tracking_state();

        radar::PipelineTimelineEntry tl;
        tl.stream_generation = env.stream_generation;
        tl.seq = env.seq;
        tl.source_frame_idx = env.source_frame_idx;
        tl.capture_mono_ms = env.capture_mono_sec * 1000.0;
        tl.inflight_at_car_start = 1;
        tl.car_start_mono_ms = steady_now_sec() * 1000.0;

        const double proc_start_mono = steady_now_sec();
        int64_t proc_start_sim_ns = -1;
        source.latest_clock_ns(proc_start_sim_ns);

        double car_ms = 0.0;
        auto car_dets = pipeline.detect_cars(env.frame, &car_ms);
        tl.car_end_mono_ms = steady_now_sec() * 1000.0;
        tl.stateful_start_mono_ms = tl.car_end_mono_ms;
        const bool render_this = need_visuals || snap_requested.load();
        auto res = pipeline.process_with_cars(env.frame, car_dets, car_ms, env.track_ts_sec, render_this, collect_diag);
        tl.stateful_end_mono_ms = steady_now_sec() * 1000.0;
        tl.publish_mono_ms = tl.stateful_end_mono_ms;
        tl.e2e_wall_ms = tl.publish_mono_ms - tl.capture_mono_ms;
        const double proc_done_mono = steady_now_sec();

        emit_frame(env, res, tl, proc_start_mono, proc_start_sim_ns, proc_done_mono);
        refresh_ui_and_keys(on_gen_reset);
        if (max_frames > 0 && frame_idx >= max_frames) break;
      }
    }

    if (steady_count > 0) {
      double avg_total = steady_total_ms / steady_count;
      std::printf(
          "\n=== Summary (%d steady-state frames) ===\n"
          "avg car=%.1f ms | avg armor_async=%.1f ms | avg post=%.1f ms | avg total=%.1f ms (%.2f FPS)\n",
          steady_count,
          steady_car_ms / steady_count,
          steady_armor_ms / steady_count,
          steady_post_ms / steady_count,
          avg_total,
          1000.0 / avg_total);
    }

    std::cout << "Confirmed targets on final frame:\n";
    for (const auto& [name, tout] : last_res.targets) {
      if (tout.valid() && tout.position_cm.has_value()) {
        std::printf("  - %s: state=%s pos=(%.1f, %.1f) conf=%.3f\n",
                    name.c_str(), radar::target_state_str(tout.state),
                    tout.position_cm->x, tout.position_cm->y, tout.confidence);
      }
    }

    if (!save_dir.empty() && !last_res.annotated_camera.empty()) {
      fs::create_directories(save_dir);
      fs::path cam_out = fs::path(save_dir) / "cpp_camera.jpg";
      fs::path map_out = fs::path(save_dir) / "cpp_map.jpg";
      cv::Mat cam_save = last_res.annotated_camera.clone();
      double final_fps = (last_res.diagnostics.total_ms > 0.0)
                             ? (1000.0 / last_res.diagnostics.total_ms) : 0.0;
      draw_hud_overlay(cam_save, cfg, ov_label, cfg.schedule_mode, last_res, final_fps,
                       false, last_src_idx, last_emitted_gen);
      cv::imwrite(cam_out.string(), cam_save);
      if (!last_res.annotated_map.empty()) cv::imwrite(map_out.string(), last_res.annotated_map);
      std::cout << "Saved visualizations to: " << cam_out << " and " << map_out << "\n";
    }

    radar::SessionWriterStats wstats{};
    if (session_writer) {
      wstats = session_writer->stats();
      nlohmann::json manifest = {
          {"schema", "rm27.session_manifest.v1"},
          {"session_id", fs::path(session_dir).filename().string()},
          {"git_sha", read_git_sha_best_effort()},
          {"config_path", config_path},
          {"source", source.mode_description()},
          {"source_type", source.source_type()},
          {"camera_mode", cfg.camera_mode},
          {"side", std::string(1, cfg.side)},
          {"clock_domain", last_clock_domain},
          {"schedule_mode", cfg.schedule_mode},
          {"resolved_car_device", pipeline.car_device()},
          {"resolved_armor_device", pipeline.armor_device()},
          {"requested_armor_pool_size", cfg.armor_pool_size},
          {"effective_armor_pool_size", pipeline.armor_detector().pool_size()},
          {"strict_device", cfg.strict_device},
          {"record_raw", record_raw},
          {"record_overlay", record_overlay},
#ifdef RADAR_HAS_ROS2
          {"ros2_enabled", true},
#else
          {"ros2_enabled", false},
#endif
          {"same_device_contention", pipeline.same_device_contention()},
          {"car_compile_report", radar::compile_report_to_json(pipeline.car_compile_report())},
          {"armor_compile_report", radar::compile_report_to_json(pipeline.armor_compile_report())},
          {"publish_disabled", publish_disabled},
          {"frames_processed", frame_idx},
          {"has_ground_truth", false},
          {"async_stats", radar::async_stats_to_json(async_stats)},
          {"drops", wstats.dropped_frames},
          {"warnings", warnings},
      };
      session_writer->close(manifest.dump(2));
      wstats = session_writer->stats();
    }

    if (!status_json_path.empty()) {
      const double final_fps = (last_res.diagnostics.total_ms > 0.0)
                                   ? (1000.0 / last_res.diagnostics.total_ms) : 0.0;
      auto sj = build_status_json(false, paused.load(), cfg, pipeline, source, last_res,
                                  frame_idx, last_src_idx, last_emitted_gen, final_fps,
                                  last_clock_domain, publish_disabled, wstats.dropped_frames, warnings);
      if (async_stats.runtime_errors > 0) {
        sj["error"] = async_stats.last_error;
        sj["runtime_errors"] = async_stats.runtime_errors;
      }
      atomic_write_text(status_json_path, sj.dump());
    }

    if (!headless) cv::destroyAllWindows();

    if (async_stats.runtime_errors > 0) {
      std::cerr << "[AsyncPipeline] ERROR: runtime failure (" << async_stats.runtime_errors
                << "): " << async_stats.last_error << "\n";
      return 2;
    }

    if (!g_stop.load()) {
      if (max_frames > 0 && frame_idx < max_frames) {
        std::cerr << "[FrameSource] ERROR: early EOF or decode failure (got "
                  << frame_idx << "/" << max_frames << " frames)\n";
        return 3;
      }
      if (!diag_jsonl_path.empty() && frame_idx == 0) {
        std::cerr << "[FrameSource] ERROR: zero frames written to --diag-jsonl "
                  << diag_jsonl_path << "\n";
        return 3;
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "Fatal error: " << e.what() << "\n";
    if (!status_json_path.empty()) {
      nlohmann::json err_j = {{"running", false}, {"error", e.what()}, {"telemetry_ready", false}};
      atomic_write_text(status_json_path, err_j.dump());
    }
    return 1;
  }
  return 0;
}
