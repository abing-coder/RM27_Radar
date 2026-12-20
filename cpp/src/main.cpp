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
  std::string profile_override;
  int warmup_override = -1;
  bool headless = false;
  int max_frames = 0;
  std::string save_dir;
  std::string diag_jsonl_path;
  int debug_delay_ms = 0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (arg == "--profile" && i + 1 < argc) {
      profile_override = argv[++i];
    } else if (arg == "--warmup-frames" && i + 1 < argc) {
      warmup_override = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--headless") {
      headless = true;
    } else if (arg == "--frames" && i + 1 < argc) {
      max_frames = std::stoi(argv[++i]);
    } else if (arg == "--save-dir" && i + 1 < argc) {
      save_dir = argv[++i];
    } else if (arg == "--diag-jsonl" && i + 1 < argc) {
      diag_jsonl_path = argv[++i];
    } else if (arg == "--debug-delay-ms" && i + 1 < argc) {
      debug_delay_ms = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: " << argv[0]
                << " [--config config.yaml] [--profile competition|demo|offline]"
                << " [--warmup-frames N] [--headless] [--frames N] [--save-dir DIR]"
                << " [--diag-jsonl PATH] [--debug-delay-ms N]\n";
      return 0;
    }
  }

  try {
    radar::RadarConfig cfg = radar::load_radar_config(config_path);
    if (!profile_override.empty()) cfg.runtime_profile = profile_override;
    if (warmup_override >= 0) cfg.warmup_frames = warmup_override;

#ifdef RADAR_HAS_ROS2
    constexpr bool kHasRos2 = true;
#else
    constexpr bool kHasRos2 = false;
#endif
#ifdef RADAR_HAS_HIK_MVS
    constexpr bool kHasHikMvs = true;
#else
    constexpr bool kHasHikMvs = false;
#endif
    auto cfg_errors = radar::validate_startup_config(cfg, kHasRos2, kHasHikMvs);
    if (!cfg_errors.empty()) {
      for (const auto& err : cfg_errors) {
        std::cerr << "[StartupCheck] FAILED: " << err << "\n";
      }
      return 2;
    }

    radar::RadarVisionPipeline pipeline(cfg);
    if (cfg.warmup_frames > 0) {
      pipeline.warmup(cfg.warmup_frames);
      std::cout << "[Warmup] Completed " << cfg.warmup_frames << " isolated warmup frames and reset state\n";
    }
    radar::FrameSource source(cfg);
    source.set_headless_no_throttle(headless);
    radar::TelemetryPublisher telemetry(cfg);
    if (cfg.runtime_profile == "competition" && !telemetry.is_ready()) {
      std::cerr << "[StartupCheck] FAILED: telemetry publisher not ready ("
                << telemetry.last_error() << ")\n";
      return 2;
    }
    const std::string ov_label = pipeline.car_device() + "+" + pipeline.armor_device();
    const bool render_visuals = (!headless || !save_dir.empty());
    std::cout << "Loaded config: " << config_path
              << " | profile=" << cfg.runtime_profile
              << " | side=" << cfg.side
              << " | camera_mode=" << cfg.camera_mode
              << " | openvino=" << ov_label
              << " | publish_policy=" << cfg.publish_policy
              << " | armor_refresh=" << cfg.armor_roi.refresh_interval
              << " | map_season=" << (cfg.map_season.empty() ? "custom" : cfg.map_season)
              << " | map=" << cfg.map_backup << "\n";
    std::cout << "Readiness: vision_running=true"
              << " | telemetry_publisher_ready=" << (telemetry.is_ready() ? "true" : "false")
              << " | referee_transport=" << cfg.referee_transport
              << " | external_bridge_online=unknown(external)"
              << " | external_tx_written=unknown(external)"
              << " | external_referee_confirmed=unknown(external)\n";
    std::cout << "FrameSource ready: " << source.mode_description() << "\n";

    cv::Mat frame;
    radar::FrameMetadata meta;
    radar::AlgorithmFrameResult last_res;
    std::ofstream diag_ofs;
    if (!diag_jsonl_path.empty()) {
      fs::path dp(diag_jsonl_path);
      if (!dp.parent_path().empty()) fs::create_directories(dp.parent_path());
      diag_ofs.open(diag_jsonl_path, std::ios::out | std::ios::trunc);
      if (!diag_ofs.is_open()) {
        throw std::runtime_error("Cannot open --diag-jsonl path: " + diag_jsonl_path);
      }
    }

    double steady_total_ms = 0.0;
    double steady_car_ms = 0.0;
    double steady_armor_ms = 0.0;
    double steady_post_ms = 0.0;
    int steady_count = 0;
    int frame_idx = 0;

    while (!g_stop.load()) {
      if (!source.next_frame(frame, meta)) break;
      if (meta.reset_required) {
        pipeline.reset();
      }
      if (debug_delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(debug_delay_ms));
      }
      ++frame_idx;
      double ts = static_cast<double>(meta.capture_time_ns) * 1e-9;

      last_res = pipeline.process(frame, ts, render_visuals);
      double fps = (last_res.diagnostics.total_ms > 0.0)
                       ? (1000.0 / last_res.diagnostics.total_ms)
                       : 0.0;

      telemetry.publish(last_res, fps, last_res.diagnostics.total_ms);

      if (diag_ofs.is_open()) {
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
            {"seq", meta.seq},
            {"source_frame_idx", meta.source_frame_idx >= 0 ? nlohmann::json(meta.source_frame_idx) : nlohmann::json(nullptr)},
            {"start_frame", cfg.test_start_frame},
            {"stream_generation", meta.stream_generation},
            {"source", meta.source},
            {"capture_time_ns", meta.capture_time_ns},
            {"clock_domain", meta.clock_domain},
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
        diag_ofs << row.dump() << "\n";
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
