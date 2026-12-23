#include "radar/config.hpp"
#include "radar/frame_source.hpp"
#include "radar/pipeline.hpp"
#include "radar/sha256.hpp"
#include "radar/telemetry.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_stop{false};

void signal_handler(int) {
  g_stop.store(true);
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
                      const radar::AlgorithmFrameResult& res,
                      double fps) {
  if (img.empty() || img.cols < 40 || img.rows < 40) return;

  const double s = std::clamp(img.cols / 980.0, 0.75, 2.2);
  std::vector<HudLine> lines;
  char buf[160];

  std::snprintf(buf, sizeof(buf), "RM27 Radar C++ | Side: %c | Mode: %s | OV: %s",
                cfg.side, cfg.camera_mode.c_str(), ov_label.c_str());
  if (!cfg.sim_dotmatrix_dir.empty()) {
    std::snprintf(buf, sizeof(buf), "SIM ONLY | Side %c | Optical dot-matrix reader", cfg.side);
  }
  lines.push_back({buf, cv::Scalar(0, 225, 255), 0.56 * s, std::max(1, static_cast<int>(std::round(1.6 * s)))});

  std::snprintf(buf, sizeof(buf), "FPS: %.1f | Total: %.1fms (Car %.1f | Armor %.1f | Post %.1f)",
                fps, res.diagnostics.total_ms,
                res.diagnostics.car_ms, res.diagnostics.armor_ms, res.diagnostics.post_ms);
  lines.push_back({buf, cv::Scalar(90, 255, 130), 0.48 * s, std::max(1, static_cast<int>(std::round(1.3 * s)))});

  std::snprintf(buf, sizeof(buf), "Tracks: %d active/%d vis | Armors: %d",
                res.diagnostics.active_tracks, res.diagnostics.visible_tracks,
                res.diagnostics.armor_detections);
  lines.push_back({buf, cv::Scalar(220, 220, 225), 0.46 * s, std::max(1, static_cast<int>(std::round(1.1 * s)))});

  for (const auto& [name, tout] : res.targets) {
    if (!tout.valid() || !tout.position_cm.has_value()) continue;
    cv::Scalar col = (name[0] == 'R') ? cv::Scalar(90, 90, 255) : cv::Scalar(255, 190, 60);
    std::snprintf(buf, sizeof(buf), "%s: (%4d, %4d) [%s]",
                  name.c_str(),
                  static_cast<int>(tout.position_cm->x),
                  static_cast<int>(tout.position_cm->y),
                  radar::target_state_str(tout.state));
    lines.push_back({buf, col, 0.46 * s, std::max(1, static_cast<int>(std::round(1.2 * s)))});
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
    for (auto& line : lines) {
      line.font_scale *= shrink;
    }
  }

  std::vector<int> heights;
  std::vector<int> baselines;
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

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, signal_handler);
  std::signal(SIGTERM, signal_handler);

  std::string config_path = "config.yaml";
  bool headless = false;
  int max_frames = 0;
  std::string save_dir;
  std::string sim_eval_topic;
  std::string sim_run_id;
  std::string sim_dotmatrix_dir;
  std::string sim_diag_dir;
  std::string diag_jsonl_path;
  int debug_delay_ms = 0;
  bool sim_diag_save_crops = false;
  bool sim_diag_no_jpg = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (arg == "--headless") {
      headless = true;
    } else if (arg == "--frames" && i + 1 < argc) {
      max_frames = std::stoi(argv[++i]);
    } else if (arg == "--save-dir" && i + 1 < argc) {
      save_dir = argv[++i];
    } else if (arg == "--sim-eval-topic" && i + 1 < argc) {
      sim_eval_topic = argv[++i];
    } else if (arg == "--sim-run-id" && i + 1 < argc) {
      sim_run_id = argv[++i];
    } else if (arg == "--sim-dotmatrix-dir" && i + 1 < argc) {
      sim_dotmatrix_dir = argv[++i];
    } else if (arg == "--sim-diag-dir" && i + 1 < argc) {
      sim_diag_dir = argv[++i];
    } else if (arg == "--diag-jsonl" && i + 1 < argc) {
      diag_jsonl_path = argv[++i];
    } else if (arg == "--debug-delay-ms" && i + 1 < argc) {
      debug_delay_ms = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--sim-diag-save-crops") {
      sim_diag_save_crops = true;
    } else if (arg == "--sim-diag-no-jpg") {
      sim_diag_no_jpg = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: " << argv[0]
                << " [--config config.yaml] [--headless] [--frames N] [--save-dir DIR]"
                << " [--sim-eval-topic TOPIC] [--sim-run-id ID] [--sim-diag-dir DIR]"
                << " [--diag-jsonl PATH] [--debug-delay-ms N]"
                << " [--sim-diag-save-crops] [--sim-diag-no-jpg] [--sim-dotmatrix-dir DIR]\n";
      return 0;
    }
  }

  try {
    radar::RadarConfig cfg = radar::load_radar_config(config_path);
    if (!sim_eval_topic.empty()) cfg.sim_eval_topic = sim_eval_topic;
    if (!sim_run_id.empty()) cfg.sim_run_id = sim_run_id;
    if (!sim_dotmatrix_dir.empty()) {
      if (cfg.camera_mode != "ros2" || sim_eval_topic.empty())
        throw std::runtime_error("Synthetic dot-matrix reader requires ROS2 simulation evaluation");
      cfg.sim_dotmatrix_dir = sim_dotmatrix_dir;
      // Shared 125 mm plate, measured from the top. Aim 100 mm below its
      // center as a compromise between ground contact and chassis depth.
      cfg.car_y_ratio = 0.5 + 100.0 / 125.0;
      cfg.point_source = "sim_plate_anchor";
      std::cout << "[SIM ONLY] Tracking optical dot-matrix plates. OpenVINO inference disabled.\n";
    }
    radar::RadarVisionPipeline pipeline(cfg);
    radar::FrameSource source(cfg);
    source.set_headless_no_throttle(headless);
    radar::TelemetryPublisher telemetry(cfg);
    radar::FrameClockTracker clock_tracker;
    const std::string ov_label = pipeline.car_device() + "+" + pipeline.armor_device();
    const bool render_visuals = (!headless || !save_dir.empty());
    std::cout << "Loaded config: " << config_path
              << " | side=" << cfg.side
              << " | camera_mode=" << cfg.camera_mode
              << " | openvino=" << ov_label
              << " | armor_refresh=" << cfg.armor_roi.refresh_interval
              << " | map_season=" << (cfg.map_season.empty() ? "custom" : cfg.map_season)
              << " | map=" << cfg.map_backup << "\n";
    std::cout << "FrameSource ready: " << source.mode_description() << "\n";

    cv::Mat frame;
    radar::FrameMeta meta;
    radar::AlgorithmFrameResult last_res;
    std::vector<int64_t> clock_ticks;
    std::ofstream diag_jsonl;
    if (!sim_diag_dir.empty()) {
      fs::create_directories(sim_diag_dir);
      diag_jsonl.open(fs::path(sim_diag_dir) / "diag_frames.jsonl", std::ios::trunc);
    }

    double steady_total_ms = 0.0;
    double steady_car_ms = 0.0;
    double steady_armor_ms = 0.0;
    double steady_post_ms = 0.0;
    int steady_count = 0;
    int frame_idx = 0;
    double prev_diag_write_wall_ms = 0.0;
    bool windows_initialized = false;
    std::ofstream monocular_diag_ofs;
    if (!diag_jsonl_path.empty()) {
      fs::path dp(diag_jsonl_path);
      if (!dp.parent_path().empty()) fs::create_directories(dp.parent_path());
      monocular_diag_ofs.open(diag_jsonl_path, std::ios::out | std::ios::trunc);
      if (!monocular_diag_ofs.is_open()) {
        throw std::runtime_error("Cannot open --diag-jsonl path: " + diag_jsonl_path);
      }
    }

    while (!g_stop.load()) {
      if (!source.next_frame(frame, &meta)) break;
      double now_mono = std::chrono::duration<double>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      double ts = now_mono;
      uint64_t sim_epoch = clock_tracker.sim_epoch();

      if (cfg.camera_mode == "ros2") {
        if (!cfg.sim_eval_topic.empty()) {
          source.drain_clock_ns(clock_ticks);
          for (int64_t cns : clock_ticks) {
            clock_tracker.on_clock(cns);
          }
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
          pipeline.reset_tracking_state();
        }
        if (upd.decision == radar::ClockDecision::ACCEPT ||
            upd.decision == radar::ClockDecision::CLOCK_ROLLBACK) {
          ts = upd.track_ts_sec;
        }
      } else if (meta.has_image_stamp) {
        if (meta.reset_required) {
          pipeline.reset_tracking_state();
        }
        ts = static_cast<double>(meta.image_stamp_ns) * 1e-9;
      }

      if (debug_delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(debug_delay_ms));
      }

      ++frame_idx;
      const bool collect_diag = !sim_diag_dir.empty();
      double proc_start_mono = std::chrono::duration<double>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      int64_t proc_start_sim_ns = -1;
      source.latest_clock_ns(proc_start_sim_ns);
      last_res = pipeline.process(frame, ts, render_visuals, collect_diag);
      double proc_done_mono = std::chrono::duration<double>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      double fps = (last_res.diagnostics.total_ms > 0.0)
                       ? (1000.0 / last_res.diagnostics.total_ms)
                       : 0.0;

      telemetry.publish(last_res, fps, last_res.diagnostics.total_ms);
      if (monocular_diag_ofs.is_open()) {
        auto pt_j = [](const std::optional<radar::Point2d>& p) -> nlohmann::json {
          if (!p.has_value()) return nullptr;
          return nlohmann::json::array({p->x, p->y});
        };
        nlohmann::json targets_j = nlohmann::json::object();
        for (const auto& [tname, tout] : last_res.targets) {
          targets_j[tname] = {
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
        }
        const std::string frame_sha =
            (!frame.empty() && frame.isContinuous())
                ? radar::sha256_bytes(frame.data, frame.total() * frame.elemSize())
                : "";
        nlohmann::json row = {
            {"frame_idx", frame_idx},
            {"seq", meta.proc_seq},
            {"source_frame_idx", meta.source_frame_idx >= 0 ? nlohmann::json(meta.source_frame_idx) : nlohmann::json(nullptr)},
            {"start_frame", cfg.test_start_frame},
            {"stream_generation", meta.stream_generation},
            {"source", source.mode_description()},
            {"capture_time_ns", meta.has_image_stamp ? meta.image_stamp_ns : static_cast<int64_t>(now_mono * 1e9)},
            {"clock_domain", (cfg.camera_mode == "ros2") ? "sim_ros_clock" : (meta.clock_domain.empty() ? "steady_mono" : meta.clock_domain)},
            {"media_time_source", meta.media_time_source},
            {"media_time_fallback_reason", meta.media_time_fallback_reason},
            {"frame_sha256", frame_sha},
            {"point_source", cfg.point_source},
            {"position_filter", cfg.position_filter.type},
            {"blind_zone_mode", cfg.blind_zone.mode},
            {"car_ms", last_res.diagnostics.car_ms},
            {"armor_ms", last_res.diagnostics.armor_ms},
            {"post_ms", last_res.diagnostics.post_ms},
            {"total_ms", last_res.diagnostics.total_ms},
            {"fps", fps},
            {"cars", last_res.diagnostics.vehicle_detections},
            {"car_dets_high", last_res.diagnostics.car_dets_high},
            {"car_dets_low", last_res.diagnostics.car_dets_low},
            {"active_tracks", last_res.diagnostics.active_tracks},
            {"visible_tracks", last_res.diagnostics.visible_tracks},
            {"confirmed_tracks", last_res.diagnostics.confirmed_tracks},
            {"roi_requests", last_res.diagnostics.roi_requests},
            {"armors", last_res.diagnostics.armor_detections},
            {"armors_raw", last_res.diagnostics.armors_raw},
            {"armors_post_topk", last_res.diagnostics.armors_post_topk},
            {"armors_in_roster", last_res.diagnostics.armors_in_roster},
            {"armors_color_committed", last_res.diagnostics.armors_color_committed},
            {"armors_identity_voted", last_res.diagnostics.armors_identity_voted},
            {"armors_used_for_projection", last_res.diagnostics.armors_used_for_projection},
            {"out_of_roster_armors", last_res.diagnostics.out_of_roster_armors},
            {"out_of_roster_labels", last_res.diagnostics.out_of_roster_labels},
            {"targets", std::move(targets_j)},
        };
        monocular_diag_ofs << row.dump() << "\n";
      }
      if (!cfg.sim_eval_topic.empty()) {
        radar::SimEvalFrameInfo eval_info;
        eval_info.meta = meta;
        eval_info.sim_epoch = sim_epoch;
        eval_info.fps = fps;
        eval_info.inference_ms = last_res.diagnostics.total_ms;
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
        } else if (!meta.has_image_stamp) {
          eval_info.has_avail_sim_stamp = false;
          eval_info.avail_time_source = "missing_image_stamp";
        } else if (clock_tracker.has_clock() &&
                   done_clock_ns < clock_tracker.last_clock_ns() - 500000000LL) {
          eval_info.has_avail_sim_stamp = false;
          eval_info.avail_time_source = "clock_rollback_during_infer";
        } else if (done_clock_ns < meta.image_stamp_ns) {
          eval_info.has_avail_sim_stamp = false;
          eval_info.avail_time_source = "clock_before_image_invalid";
        } else {
          eval_info.has_avail_sim_stamp = true;
          eval_info.avail_sim_stamp_ns = done_clock_ns;
          eval_info.avail_sim_epoch = sim_epoch;
          eval_info.avail_time_source = "ros_clock_proc_done";
        }
        telemetry.publish_sim_eval(last_res, eval_info);
      }
      if (collect_diag && diag_jsonl.is_open()) {
        const double diag_t0 = std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        char fname_buf[64];
        if (!sim_diag_no_jpg) {
          std::snprintf(fname_buf, sizeof(fname_buf), "frame_%06llu.jpg",
                        static_cast<unsigned long long>(meta.proc_seq));
          fs::path img_path = fs::path(sim_diag_dir) / fname_buf;
          cv::imwrite(img_path.string(), frame);
        } else {
          fname_buf[0] = '\0';
        }

        const auto& armor_names = pipeline.armor_detector().class_names();
        const bool write_crops = (sim_diag_save_crops || frame_idx <= 5);
        fs::path crops_dir = fs::path(sim_diag_dir) / "crops";
        if (write_crops) {
          fs::create_directories(crops_dir);
        }

        std::map<int, const radar::TrackTrace*> trace_by_tid;
        for (const auto& ttr : last_res.trace.tracks) {
          trace_by_tid[ttr.track_id] = &ttr;
        }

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
          } else if (tout.car_box.has_value()) {
            const auto& cb = *tout.car_box;
            const double px = 0.5 * (cb.x1 + cb.x2);
            const double py = cb.y1 + (cb.y2 - cb.y1) * cfg.car_y_ratio;
            auto det = pipeline.projector().project_image_point_detailed(px, py, frame.cols, frame.rows);
            auto bot = pipeline.projector().project_image_point_detailed(
                static_cast<double>(cb.cx()), static_cast<double>(cb.y2), frame.cols, frame.rows);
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
          if (tout.car_box.has_value()) {
            const auto& cb = *tout.car_box;
            tj["car_box"] = {cb.x1, cb.y1, cb.x2, cb.y2};
          }
          if (tout.armor_box.has_value()) {
            const auto& ab = *tout.armor_box;
            tj["armor_box"] = {ab.x1, ab.y1, ab.x2, ab.y2};
          }
          return tj;
        };

        nlohmann::json diag_targets = nlohmann::json::object();
        nlohmann::json out_of_roster = nlohmann::json::object();
        for (const auto& [tname, tout] : last_res.targets) {
          if (tout.state == radar::TargetState::MISSING) continue;
          nlohmann::json tj = target_to_json(tname, tout);
          if (!radar::is_official_roster_role(tname)) {
            out_of_roster[tname] = tj;
          }
          diag_targets[tname] = std::move(tj);
        }

        nlohmann::json raw_cars = nlohmann::json::array();
        for (const auto& cd : last_res.trace.raw_car_detections) {
          raw_cars.push_back({
              {"box", {cd.box.x1, cd.box.y1, cd.box.x2, cd.box.y2}},
              {"confidence", cd.confidence},
          });
        }

        nlohmann::json diag_tracks = nlohmann::json::array();
        for (const auto& ttr : last_res.trace.tracks) {
          std::string crop_file;
          if (write_crops && ttr.armor_queried) {
            int cx1 = std::clamp(static_cast<int>(std::floor(ttr.roi_crop_box.x1)), 0, frame.cols);
            int cy1 = std::clamp(static_cast<int>(std::floor(ttr.roi_crop_box.y1)), 0, frame.rows);
            int cx2 = std::clamp(static_cast<int>(std::ceil(ttr.roi_crop_box.x2)), 0, frame.cols);
            int cy2 = std::clamp(static_cast<int>(std::ceil(ttr.roi_crop_box.y2)), 0, frame.rows);
            if (cx2 > cx1 && cy2 > cy1) {
              char cbuf[80];
              std::snprintf(cbuf, sizeof(cbuf), "crops/f%06llu_t%d.png",
                            static_cast<unsigned long long>(meta.proc_seq), ttr.track_id);
              cv::imwrite((fs::path(sim_diag_dir) / cbuf).string(), frame(cv::Rect(cx1, cy1, cx2 - cx1, cy2 - cy1)));
              crop_file = cbuf;
            }
          }

          nlohmann::json armors_j = nlohmann::json::array();
          for (size_t ai = 0; ai < ttr.armors.size(); ++ai) {
            const auto& at = ttr.armors[ai];
            std::string acrop_file;
            if (write_crops) {
              int ax1 = std::clamp(static_cast<int>(std::floor(at.box.x1)), 0, frame.cols);
              int ay1 = std::clamp(static_cast<int>(std::floor(at.box.y1)), 0, frame.rows);
              int ax2 = std::clamp(static_cast<int>(std::ceil(at.box.x2)), 0, frame.cols);
              int ay2 = std::clamp(static_cast<int>(std::ceil(at.box.y2)), 0, frame.rows);
              if (ax2 > ax1 && ay2 > ay1) {
                char abuf[96];
                std::snprintf(abuf, sizeof(abuf), "crops/f%06llu_t%d_a%zu.png",
                              static_cast<unsigned long long>(meta.proc_seq), ttr.track_id, ai);
                cv::imwrite((fs::path(sim_diag_dir) / abuf).string(), frame(cv::Rect(ax1, ay1, ax2 - ax1, ay2 - ay1)));
                acrop_file = abuf;
              }
            }
            nlohmann::json topk_j = nlohmann::json::array();
            for (const auto& [cid, cscore] : at.top_k_classes) {
              std::string cname = (cid >= 0 && cid < static_cast<int>(armor_names.size()))
                                      ? armor_names[cid]
                                      : ("class" + std::to_string(cid));
              topk_j.push_back({{"class_id", cid}, {"class_name", cname}, {"score", cscore}});
            }
            armors_j.push_back({
                {"roi_request_idx", at.roi_request_idx},
                {"class_id", at.class_id},
                {"raw_class_name", at.raw_class_name},
                {"confidence", at.confidence},
                {"top_k", std::move(topk_j)},
                {"box", {at.box.x1, at.box.y1, at.box.x2, at.box.y2}},
                {"armor_crop_file", acrop_file},
                {"light_color", at.light_color ? std::string(1, at.light_color) : ""},
                {"light_confidence", at.light_confidence},
                {"light_kind", at.light_kind},
                {"light_bars", at.light_bars},
                {"used_color_hold", at.used_color_hold},
                {"color_committed", at.color_committed},
                {"resolved_label", at.resolved_label},
                {"in_roster", at.in_roster},
                {"digit_verify_triggered", at.digit_verify_triggered},
                {"digit_verify_reason", at.digit_verify_reason},
                {"digit_verify_pred", at.digit_verify_pred},
                {"digit_verify_conf", at.digit_verify_conf},
                {"digit_verify_applied", at.digit_verify_applied},
                {"digit_verify_bypassed", at.digit_verify_bypassed},
                {"digit_verify_non_publishable", at.digit_verify_non_publishable},
            });
          }

          diag_tracks.push_back({
              {"track_id", ttr.track_id},
              {"state", radar::track_state_str(ttr.state)},
              {"hits", ttr.hits},
              {"misses", ttr.misses},
              {"observed", ttr.observed},
              {"assoc_cost", ttr.has_assoc_cost ? nlohmann::json(ttr.assoc_cost) : nlohmann::json(nullptr)},
              {"car_box", {ttr.car_box.x1, ttr.car_box.y1, ttr.car_box.x2, ttr.car_box.y2}},
              {"armor_queried", ttr.armor_queried},
              {"armor_skip_reason", ttr.armor_skip_reason},
              {"roi_request_idx", ttr.roi_request_idx},
              {"roi_crop_box", {ttr.roi_crop_box.x1, ttr.roi_crop_box.y1, ttr.roi_crop_box.x2, ttr.roi_crop_box.y2}},
              {"roi_scale", ttr.roi_scale},
              {"roi_pad", {ttr.roi_pad_x, ttr.roi_pad_y}},
              {"roi_crop_file", crop_file},
              {"armors", std::move(armors_j)},
              {"raw_scores", ttr.raw_scores},
              {"total_evidence", ttr.total_evidence},
              {"last_evidence_frame", ttr.last_evidence_frame},
              {"proposed_label", ttr.proposed_label},
              {"confirmed_before", ttr.confirmed_before},
              {"confirmed_after", ttr.confirmed_after},
              {"candidate_label", ttr.candidate_label},
              {"candidate_count", ttr.candidate_count},
              {"identity_reject_reason", ttr.identity_reject_reason},
              {"has_projection", ttr.has_projection},
              {"proj_input_px", {ttr.proj_input_px.x, ttr.proj_input_px.y}},
              {"proj_layer", ttr.proj_layer},
              {"proj_clamped", ttr.proj_clamped},
              {"raw_proj_referee_xy", {ttr.raw_proj_referee_xy.x, ttr.raw_proj_referee_xy.y}},
              {"raw_clipped_referee_xy", {ttr.raw_clipped_referee_xy.x, ttr.raw_clipped_referee_xy.y}},
              {"box_bottom_foot_px", {ttr.box_bottom_px.x, ttr.box_bottom_px.y}},
              {"box_bottom_proj_referee_xy", {ttr.box_bottom_proj_referee_xy.x, ttr.box_bottom_proj_referee_xy.y}},
              {"final_target", ttr.final_target},
              {"final_state", radar::target_state_str(ttr.final_state)},
              {"final_confidence", ttr.final_confidence},
              {"filtered_referee_xy", ttr.filtered_referee_xy.has_value()
                                          ? nlohmann::json::array({ttr.filtered_referee_xy->x, ttr.filtered_referee_xy->y})
                                          : nlohmann::json(nullptr)},
          });
        }

        nlohmann::json row = {
            {"proc_seq", meta.proc_seq},
            {"rx_seq", meta.rx_seq},
            {"sim_epoch", sim_epoch},
            {"image_stamp_ns", meta.image_stamp_ns},
            {"run_id", cfg.sim_run_id},
            {"side", (cfg.side == 'R') ? "red" : "blue"},
            {"image_file", fname_buf},
            {"point_source", cfg.point_source},
            {"car_x_ratio", cfg.car_x_ratio},
            {"car_y_ratio", cfg.car_y_ratio},
            {"armor_class_names", armor_names},
            {"roi_pool_capacity", last_res.trace.roi_pool_capacity},
            {"roi_queries_requested", last_res.trace.roi_queries_requested},
            {"roi_queries_executed", last_res.trace.roi_queries_executed},
            {"raw_car_detections", std::move(raw_cars)},
            {"tracks", std::move(diag_tracks)},
            {"out_of_roster_targets", std::move(out_of_roster)},
            {"raw_out_of_roster_counts", last_res.trace.raw_out_of_roster_counts},
            {"verifier_non_publishable_counts", last_res.trace.verifier_non_publishable_counts},
            {"bound_illegal_role_counts", last_res.trace.bound_illegal_role_counts},
            {"serialization_blocked_counts", radar::count_serialization_blocked_targets(last_res)},
            {"targets", std::move(diag_targets)},
        };
        if (!cfg.sim_dotmatrix_dir.empty()) {
          row["detector"] = "sim_dotmatrix";
          row["track_box_kind"] = "armor_plate";
        }
        diag_jsonl << row.dump() << "\n";
        diag_jsonl.flush();
        const double diag_t1 = std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        prev_diag_write_wall_ms = (diag_t1 - diag_t0) * 1000.0;
      } else {
        prev_diag_write_wall_ms = 0.0;
      }

      if (frame_idx > 1) {
        steady_total_ms += last_res.diagnostics.total_ms;
        steady_car_ms += last_res.diagnostics.car_ms;
        steady_armor_ms += last_res.diagnostics.armor_ms;
        steady_post_ms += last_res.diagnostics.post_ms;
        ++steady_count;
      }

      if (headless || frame_idx % 10 == 0 || frame_idx == max_frames) {
        std::printf(
            "[Frame %d] car=%.1fms armor_async=%.1fms post=%.1fms total=%.1fms (%.2f FPS) | "
            "cars=%d tracks=%d(%d vis) armors=%d\n",
            frame_idx,
            last_res.diagnostics.car_ms,
            last_res.diagnostics.armor_ms,
            last_res.diagnostics.post_ms,
            last_res.diagnostics.total_ms,
            fps,
            last_res.diagnostics.vehicle_detections,
            last_res.diagnostics.active_tracks,
            last_res.diagnostics.visible_tracks,
            last_res.diagnostics.armor_detections);
      }

      if (!headless) {
        if (!windows_initialized) {
          cv::namedWindow("img", cv::WINDOW_NORMAL);
          cv::namedWindow("map_main", cv::WINDOW_NORMAL);
          cv::resizeWindow("img", cfg.img_display_size[0], cfg.img_display_size[1]);
          cv::resizeWindow("map_main", cfg.map_display_size[0], cfg.map_display_size[1]);
          cv::moveWindow("img", 20, 40);
          cv::moveWindow("map_main", cfg.img_display_size[0] + 40, 40);
          windows_initialized = true;
        }
        cv::Mat map_disp, cam_disp;
        cv::resize(last_res.annotated_map, map_disp,
                   cv::Size(cfg.map_display_size[0], cfg.map_display_size[1]));
        cv::resize(last_res.annotated_camera, cam_disp,
                   cv::Size(cfg.img_display_size[0], cfg.img_display_size[1]));
        draw_hud_overlay(cam_disp, cfg, ov_label, last_res, fps);
        cv::imshow("map_main", map_disp);
        cv::imshow("img", cam_disp);
        int key = cv::waitKey(1) & 0xFF;
        if (key == 27 || key == 'q') break;
      }

      if (max_frames > 0 && frame_idx >= max_frames) break;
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
                             ? (1000.0 / last_res.diagnostics.total_ms)
                             : 0.0;
      draw_hud_overlay(cam_save, cfg, ov_label, last_res, final_fps);
      cv::imwrite(cam_out.string(), cam_save);
      cv::imwrite(map_out.string(), last_res.annotated_map);
      std::cout << "Saved visualizations to: " << cam_out << " and " << map_out << "\n";
    }

    if (!headless) cv::destroyAllWindows();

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
    return 1;
  }
  return 0;
}
