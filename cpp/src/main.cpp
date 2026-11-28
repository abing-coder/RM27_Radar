#include "radar/config.hpp"
#include "radar/frame_source.hpp"
#include "radar/pipeline.hpp"
#include "radar/telemetry.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_stop{false};

void signal_handler(int) {
  g_stop.store(true);
}

void draw_info_panel(cv::Mat& panel,
                     const radar::RadarConfig& cfg,
                     const radar::AlgorithmFrameResult& res,
                     double fps) {
  panel.setTo(cv::Scalar(24, 24, 28));
  cv::putText(panel, "RM27 Radar C++ (OpenVINO)", cv::Point(14, 34),
              cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(0, 225, 255), 2);

  char buf[128];
  std::snprintf(buf, sizeof(buf), "Side: %c | Mode: %s | OV: %s",
                cfg.side, cfg.camera_mode.c_str(), cfg.openvino_device.c_str());
  cv::putText(panel, buf, cv::Point(14, 68),
              cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(220, 220, 220), 1);

  std::snprintf(buf, sizeof(buf), "FPS: %.1f | Total: %.1f ms", fps, res.diagnostics.total_ms);
  cv::putText(panel, buf, cv::Point(14, 100),
              cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(80, 255, 120), 2);

  std::snprintf(buf, sizeof(buf), "Car: %.1fms | ArmorAsync: %.1fms | Post: %.1fms",
                res.diagnostics.car_ms, res.diagnostics.armor_ms, res.diagnostics.post_ms);
  cv::putText(panel, buf, cv::Point(14, 130),
              cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(200, 200, 200), 1);

  std::snprintf(buf, sizeof(buf), "Tracks: %d active / %d visible | Armors: %d",
                res.diagnostics.active_tracks, res.diagnostics.visible_tracks,
                res.diagnostics.armor_detections);
  cv::putText(panel, buf, cv::Point(14, 158),
              cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(200, 200, 200), 1);

  int y = 198;
  for (const auto& [name, tout] : res.targets) {
    if (!tout.valid() || !tout.position_cm.has_value()) continue;
    cv::Scalar col = (name[0] == 'R') ? cv::Scalar(90, 90, 255) : cv::Scalar(255, 160, 60);
    std::snprintf(buf, sizeof(buf), "%s: (%4d, %4d) cm [%s]",
                  name.c_str(),
                  static_cast<int>(tout.position_cm->x),
                  static_cast<int>(tout.position_cm->y),
                  radar::target_state_str(tout.state));
    cv::putText(panel, buf, cv::Point(14, y), cv::FONT_HERSHEY_SIMPLEX, 0.52, col, 1);
    y += 26;
    if (y > panel.rows - 16) break;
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
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: " << argv[0]
                << " [--config config.yaml] [--headless] [--frames N] [--save-dir DIR]\n";
      return 0;
    }
  }

  try {
    radar::RadarConfig cfg = radar::load_radar_config(config_path);
    std::cout << "Loaded config: " << config_path
              << " | side=" << cfg.side
              << " | camera_mode=" << cfg.camera_mode
              << " | openvino_device=" << cfg.openvino_device << "\n";

    radar::RadarVisionPipeline pipeline(cfg);
    radar::FrameSource source(cfg);
    radar::TelemetryPublisher telemetry(cfg);
    std::cout << "FrameSource ready: " << source.mode_description() << "\n";

    cv::Mat frame;
    cv::Mat info_panel(cfg.info_panel_size[1], cfg.info_panel_size[0], CV_8UC3);
    radar::AlgorithmFrameResult last_res;

    double steady_total_ms = 0.0;
    double steady_car_ms = 0.0;
    double steady_armor_ms = 0.0;
    double steady_post_ms = 0.0;
    int steady_count = 0;
    int frame_idx = 0;

    while (!g_stop.load()) {
      if (!source.next_frame(frame)) break;
      ++frame_idx;
      double ts = std::chrono::duration<double>(
          std::chrono::steady_clock::now().time_since_epoch()).count();

      last_res = pipeline.process(frame, ts);
      double fps = (last_res.diagnostics.total_ms > 0.0)
                       ? (1000.0 / last_res.diagnostics.total_ms)
                       : 0.0;

      telemetry.publish(last_res, fps, last_res.diagnostics.total_ms);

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
        draw_info_panel(info_panel, cfg, last_res, fps);
        cv::Mat map_disp, cam_disp;
        cv::resize(last_res.annotated_map, map_disp,
                   cv::Size(cfg.map_display_size[0], cfg.map_display_size[1]));
        cv::resize(last_res.annotated_camera, cam_disp,
                   cv::Size(cfg.img_display_size[0], cfg.img_display_size[1]));
        cv::imshow("information_ui", info_panel);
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
      cv::imwrite(cam_out.string(), last_res.annotated_camera);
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
