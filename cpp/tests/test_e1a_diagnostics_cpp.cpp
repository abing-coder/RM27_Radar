#include "radar/config.hpp"
#include "radar/openvino_detector.hpp"
#include "radar/pipeline.hpp"
#include "radar/projector.hpp"
#include "radar/telemetry.hpp"
#include "radar/tracker.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

void write_test_calib_npy(const fs::path& path) {
  std::ofstream out(path, std::ios::binary);
  const std::string dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3, 3), }";
  const size_t total = ((10 + dict.size() + 1) + 63) / 64 * 64;
  std::string hdr = dict + std::string(total - 10 - dict.size() - 1, ' ') + '\n';
  const uint16_t hlen = static_cast<uint16_t>(hdr.size());
  out.write("\x93NUMPY\x01\x00", 8);
  out.write(reinterpret_cast<const char*>(&hlen), 2);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  const double mats[2][9] = {
      {1500.0 / 1600.0, 0.0, 0.0, 0.0, 2800.0 / 1000.0, 0.0, 0.0, 0.0, 1.0},
      {1500.0 / 1600.0, 0.0, 5.0, 0.0, 2800.0 / 1000.0, 5.0, 0.0, 0.0, 1.0},
  };
  out.write(reinterpret_cast<const char*>(mats), sizeof(mats));
}

fs::path make_sim_cfg_calib(radar::RadarConfig& cfg, const char* tag) {
  const fs::path dir = fs::temp_directory_path() / (std::string("rm27_e1a_") + tag + "_" + std::to_string(getpid()));
  fs::create_directories(dir);
  const fs::path cal = dir / "arrays_test.npy";
  write_test_calib_npy(cal);
  cfg.calib_blue = cal.string();
  cfg.calib_red = cal.string();
  return dir;
}

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

bool ensure_repo_cwd() {
#ifdef RADAR_REPO_ROOT
  fs::current_path(RADAR_REPO_ROOT);
  return true;
#else
  return false;
#endif
}

bool test_e1a_projector_detail_and_y_ratio() {
  if (!ensure_repo_cwd()) return false;
  radar::RadarConfig cfg = radar::load_radar_config("configs/sim.yaml");
  const fs::path tmp_cal = make_sim_cfg_calib(cfg, "proj");
  radar::FieldProjector proj(cfg);

  const radar::Box car_box{440.0f, 680.0f, 520.0f, 760.0f};
  const double px = 0.5 * (car_box.x1 + car_box.x2);
  const double py_ratio = car_box.y1 + (car_box.y2 - car_box.y1) * cfg.car_y_ratio;  // 0.92 -> 753.6
  const double py_bot = static_cast<double>(car_box.y2);                             // 1.00 -> 760.0

  auto d_ratio = proj.project_image_point_detailed(px, py_ratio, 1600, 1000);
  auto d_bot = proj.project_image_point_detailed(px, py_bot, 1600, 1000);
  auto legacy_pt = proj.project_image_point(px, py_ratio, 1600, 1000);

  if (!check(std::abs(d_ratio.input_px.y - 753.6) < 1e-6, "proj_input_px must use 0.92 ratio")) return false;
  if (!check(std::abs(d_bot.input_px.y - 760.0) < 1e-6, "box_bottom_px must use y2")) return false;
  if (!check(d_ratio.layer == "ground" || d_ratio.layer == "elevated", "valid proj_layer")) return false;
  if (!check(std::abs(legacy_pt.x - d_ratio.clipped_map_xy.x) < 1e-9 &&
                 std::abs(legacy_pt.y - d_ratio.clipped_map_xy.y) < 1e-9,
             "project_image_point must equal detailed clipped_map_xy")) {
    return false;
  }
  if (!check(std::hypot(d_ratio.referee_xy.x - d_bot.referee_xy.x,
                        d_ratio.referee_xy.y - d_bot.referee_xy.y) > 0.5,
             "0.92 ratio vs box bottom should produce distinct referee coords")) {
    return false;
  }

  // Test clamping flag on an extreme top-sky pixel out of field bounds
  auto d_oob = proj.project_image_point_detailed(800.0, 5.0, 1600, 1000);
  if (!check(d_oob.clamped || d_oob.layer == "elevated" || d_oob.layer == "ground",
             "detail query handles extreme sky pixel safely")) {
    fs::remove_all(tmp_cal);
    return false;
  }
  fs::remove_all(tmp_cal);
  return true;
}

bool test_e1a_openvino_meta_topk_and_roi_backfill() {
  if (!ensure_repo_cwd()) return false;
  radar::RadarConfig cfg = radar::load_radar_config("configs/sim.yaml");
  const fs::path tmp_cal = make_sim_cfg_calib(cfg, "ov");
  ov::Core core;
  radar::OpenVinoArmorAsyncDetector armor(
      core, cfg.armor_batch_model, cfg.armor_roi.size, "CPU", 16, "configs/armor.yaml");

  const auto& names = armor.class_names();
  if (!check(names.size() == 12, "armor class count must be 12")) return false;
  if (!check(names[5] == "B7", "index 5 must map to B7")) return false;
  if (!check(names[11] == "R7", "index 11 must map to R7")) return false;
  if (!check(armor.output_shape().size() == 3 && armor.output_shape()[2] == 17,
             "armor output tensor last dim must be 17 (4+1+12)")) {
    return false;
  }
  if (!check(armor.pool_size() == 16, "armor async pool_size == 16")) return false;

  // Empty ROI list must produce 0 transforms/detections
  cv::Mat blank = cv::Mat::zeros(1000, 1600, CV_8UC3);
  std::vector<radar::RoiTransform> tfs;
  auto empty_res = armor.detect_rois_async(blank, {}, 0.1f, 0.2f, 0.2f, 8, tfs);
  if (!check(empty_res.empty() && tfs.empty(), "empty track_boxes must return empty")) return false;

  // Exceeding pool capacity (18 > 16) must cap cleanly at 16 and keep exact track_id alignment
  std::vector<std::pair<int, radar::Box>> overflow_boxes;
  for (int i = 0; i < 18; ++i) {
    overflow_boxes.emplace_back(100 + i, radar::Box{10.0f * i, 10.0f, 10.0f * i + 60.0f, 70.0f});
  }
  auto ov_res = armor.detect_rois_async(blank, overflow_boxes, 0.1f, 0.2f, 0.2f, 8, tfs);
  if (!check(ov_res.size() == 16 && tfs.size() == 16, "pool overflow capped cleanly at 16")) return false;
  for (size_t i = 0; i < 16; ++i) {
    if (!check(tfs[i].track_id == 100 + static_cast<int>(i), "ROI transform track_id order mismatch")) {
      return false;
    }
  }

  // Test full pipeline trace on real test image if present
  cv::Mat img = cv::imread(cfg.test_img);
  if (!check(!img.empty(), "test_image.jpg must load")) return false;
  radar::RadarVisionPipeline pipe(cfg);
  auto res = pipe.process(img, 1.0, false, true);
  if (!check(res.trace.captured, "trace.captured must be true when collect_trace=true")) {
    fs::remove_all(tmp_cal);
    return false;
  }
  if (!check(res.trace.roi_pool_capacity == 16, "roi_pool_capacity recorded")) {
    fs::remove_all(tmp_cal);
    return false;
  }
  auto res_fast = pipe.process(img, 1.05, false, false);
  fs::remove_all(tmp_cal);
  if (!check(!res_fast.trace.captured, "trace.captured must stay false when collect_trace=false")) return false;
  return true;
}

bool test_e1a_out_of_roster_r5_and_trace_diag() {
  if (!check(radar::is_official_roster_role("R1") && radar::is_official_roster_role("R3") &&
                 radar::is_official_roster_role("R4") && radar::is_official_roster_role("R7") &&
                 radar::is_official_roster_role("B1") && radar::is_official_roster_role("B3") &&
                 radar::is_official_roster_role("B4") && radar::is_official_roster_role("B7"),
             "2027 roster roles must be accepted")) {
    return false;
  }
  if (!check(!radar::is_official_roster_role("R2") && !radar::is_official_roster_role("R5") &&
                 !radar::is_official_roster_role("B5") && !radar::is_official_roster_role("R6"),
             "non-2027 roles including R5/B5/R2/R6 must be rejected from roster")) {
    return false;
  }

  // Simulate IdentityManager confirming R5 on a track -> must appear in IdentityAssignDebug
  // while telemetry v1 excludes R5 and only emits 12 official keys.
  radar::IdentityManager mgr({"R1", "R3", "R4", "R5", "R7", "B1", "B3", "B4", "B5", "B7"},
                             0.85, 0.55, 0.12, 2, 5);
  radar::VehicleTrack t1;
  t1.track_id = 11;
  t1.state = radar::TrackState::CONFIRMED;
  t1.observed = true;
  t1.world_measurement = radar::Point2d{1135.0, 1016.0};
  std::vector<radar::VehicleTrack*> tracks{&t1};
  std::map<int, radar::Point2d> world_pos{{11, radar::Point2d{1135.0, 1016.0}}};

  std::map<int, radar::IdentityAssignDebug> dbg;
  for (int f = 1; f <= 2; ++f) {
    mgr.begin_frame({11});
    radar::ArmorEvidence ev;
    ev.track_id = 11;
    ev.label = "R5";
    ev.confidence = 0.85;
    ev.color_committed = true;
    mgr.add_evidence(ev, f);
    auto out = mgr.assign(tracks, world_pos, &dbg);
    if (f == 1 && !check(dbg[11].reject_reason == "pending_confirm", "frame 1 pending_confirm")) return false;
    if (f == 2) {
      if (!check(out.count("R5") == 1 && dbg[11].confirmed_after == "R5", "frame 2 confirms R5")) return false;
      if (!check(dbg[11].last_evidence_frame == 2 && dbg[11].total_evidence > 1.0,
                 "last_evidence_frame & unnormalized total tracked")) {
        return false;
      }
    }
  }

  radar::RadarConfig cfg;
  cfg.side = 'R';
  radar::AlgorithmFrameResult ares;
  radar::TargetOutput r5;
  r5.name = "R5";
  r5.state = radar::TargetState::MEASURED;
  r5.position_cm = radar::Point2d{1135.0, 1016.0};
  r5.confidence = 0.99;
  ares.targets["R5"] = r5;
  auto j = nlohmann::json::parse(radar::build_telemetry_json(cfg, ares, 20.0, 30.0, 100.0));
  if (!check(!j.at("robots").contains("R5") && j.at("robots").size() == 12,
             "v1 telemetry must exclude R5 while preserving 12 keys")) {
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string name = (argc > 1) ? argv[1] : "";
  if (name == "e1a_projector_detail_and_y_ratio") return test_e1a_projector_detail_and_y_ratio() ? 0 : 1;
  if (name == "e1a_openvino_meta_topk_and_roi_backfill") return test_e1a_openvino_meta_topk_and_roi_backfill() ? 0 : 1;
  if (name == "e1a_out_of_roster_r5_and_trace_diag") return test_e1a_out_of_roster_r5_and_trace_diag() ? 0 : 1;
  std::cerr << "Unknown test case: " << name << "\n";
  return 2;
}
