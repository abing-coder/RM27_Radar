#include "radar/config.hpp"
#include "radar/frame_source.hpp"
#include "radar/pipeline.hpp"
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
  bool headless = false;
  int max_frames = 0;
  std::string save_dir;
  std::string sim_eval_topic;
  std::string sim_run_id;
  std::string sim_diag_dir;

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
    } else if (arg == "--sim-diag-dir" && i + 1 < argc) {
      sim_diag_dir = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: " << argv[0]
                << " [--config config.yaml] [--headless] [--frames N] [--save-dir DIR]"
                << " [--sim-eval-topic TOPIC] [--sim-run-id ID] [--sim-diag-dir DIR]\n";
      return 0;
    }
  }

  try {
    radar::RadarConfig cfg = radar::load_radar_config(config_path);
    if (!sim_eval_topic.empty()) cfg.sim_eval_topic = sim_eval_topic;
    if (!sim_run_id.empty()) cfg.sim_run_id = sim_run_id;
    radar::RadarVisionPipeline pipeline(cfg);
    radar::FrameSource source(cfg);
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
    bool windows_initialized = false;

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
      }

      ++frame_idx;
      last_res = pipeline.process(frame, ts, render_visuals);
      double proc_done_mono = std::chrono::duration<double>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      double fps = (last_res.diagnostics.total_ms > 0.0)
                       ? (1000.0 / last_res.diagnostics.total_ms)
                       : 0.0;

      telemetry.publish(last_res, fps, last_res.diagnostics.total_ms);
      if (!cfg.sim_eval_topic.empty()) {
        radar::SimEvalFrameInfo eval_info;
        eval_info.meta = meta;
        eval_info.sim_epoch = sim_epoch;
        eval_info.fps = fps;
        eval_info.inference_ms = last_res.diagnostics.total_ms;
        eval_info.proc_done_mono_sec = proc_done_mono;
        eval_info.source_time = std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        telemetry.publish_sim_eval(last_res, eval_info);
      }
      if (!sim_diag_dir.empty() && diag_jsonl.is_open()) {
        char fname_buf[64];
        std::snprintf(fname_buf, sizeof(fname_buf), "frame_%06llu.jpg",
                      static_cast<unsigned long long>(meta.proc_seq));
        fs::path img_path = fs::path(sim_diag_dir) / fname_buf;
        cv::imwrite(img_path.string(), frame);
        nlohmann::json diag_targets = nlohmann::json::object();
        for (const auto& [tname, tout] : last_res.targets) {
          if (tout.state == radar::TargetState::MISSING) continue;
          nlohmann::json tj = {
              {"state", radar::target_state_str(tout.state)},
              {"confidence", tout.confidence},
              {"track_id", tout.track_id.has_value() ? nlohmann::json(*tout.track_id) : nlohmann::json(nullptr)},
              {"referee_xy", tout.position_cm.has_value()
                                 ? nlohmann::json::array({tout.position_cm->x, tout.position_cm->y})
                                 : nlohmann::json(nullptr)},
              {"display_xy", tout.display_xy.has_value()
                                 ? nlohmann::json::array({tout.display_xy->x, tout.display_xy->y})
                                 : nlohmann::json(nullptr)},
          };
          if (tout.car_box.has_value()) {
            const auto& cb = *tout.car_box;
            const double fx = static_cast<double>(cb.cx());
            const double fy = static_cast<double>(cb.y2);
            radar::Point2d mpt = pipeline.projector().project_image_point(fx, fy, frame.cols, frame.rows);
            auto [dpt, rpt] = pipeline.projector().convert_map_point(mpt);
            tj["car_box"] = {cb.x1, cb.y1, cb.x2, cb.y2};
            tj["car_foot_px"] = {fx, fy};
            tj["raw_proj_map_xy"] = {mpt.x, mpt.y};
            tj["raw_proj_referee_xy"] = {rpt.x, rpt.y};
          }
          if (tout.armor_box.has_value()) {
            const auto& ab = *tout.armor_box;
            tj["armor_box"] = {ab.x1, ab.y1, ab.x2, ab.y2};
          }
          diag_targets[tname] = std::move(tj);
        }
        nlohmann::json row = {
            {"proc_seq", meta.proc_seq},
            {"rx_seq", meta.rx_seq},
            {"sim_epoch", sim_epoch},
            {"image_stamp_ns", meta.image_stamp_ns},
            {"image_file", fname_buf},
            {"targets", std::move(diag_targets)},
        };
        diag_jsonl << row.dump() << "\n";
        diag_jsonl.flush();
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
  } catch (const std::exception& e) {
    std::cerr << "Fatal error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
