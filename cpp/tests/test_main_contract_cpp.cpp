#include "radar/config.hpp"
#include "radar/frame_buffer.hpp"
#include "radar/telemetry.hpp"
#include "radar/types.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

radar::TargetOutput make_target(const std::string& name,
                                 radar::TargetState state,
                                 double x,
                                 double y,
                                 double conf,
                                 double observed_at,
                                 double captured_at) {
  radar::TargetOutput t;
  t.name = name;
  t.state = state;
  t.position_cm = radar::Point2d{x, y};
  t.confidence = conf;
  t.observed_at = observed_at;
  t.captured_at = captured_at;
  return t;
}

int test_telemetry_v1_2027_reserved_roles_zeroed() {
  radar::RadarConfig cfg;
  cfg.side = 'R';
  radar::AlgorithmFrameResult res;
  res.targets["R2"] = make_target("R2", radar::TargetState::MEASURED, 999.0, 500.0, 0.99, 100.0, 100.0);
  res.targets["R6"] = make_target("R6", radar::TargetState::MEASURED, 888.0, 400.0, 0.99, 100.0, 100.0);
  res.targets["B2"] = make_target("B2", radar::TargetState::MEASURED, 777.0, 300.0, 0.99, 100.0, 100.0);
  res.targets["B6"] = make_target("B6", radar::TargetState::MEASURED, 666.0, 200.0, 0.99, 100.0, 100.0);
  res.targets["B1"] = make_target("B1", radar::TargetState::MEASURED, 1234.0, 678.0, 0.95, 100.0, 100.0);
  res.targets["B3"] = make_target("B3", radar::TargetState::MEASURED, 0.0, 450.0, 0.90, 100.0, 100.0);

  auto parsed = nlohmann::json::parse(radar::build_telemetry_json(cfg, res, 20.0, 15.0, 100.0));
  bool ok = true;
  ok &= check(parsed["schema"] == "uprising.radar.telemetry.v1", "schema must remain v1");
  ok &= check(parsed["robots"].size() == 12, "12 v1 keys required");
  for (const char* r : {"R2", "R6", "B2", "B6"}) {
    ok &= check(parsed["robots"][r]["valid"] == false, std::string(r) + " must be invalid");
    ok &= check(parsed["robots"][r]["state"] == "missing", std::string(r) + " must be missing");
    ok &= check(parsed["robots"][r]["position_cm"]["x"] == 0 && parsed["robots"][r]["position_cm"]["y"] == 0,
                std::string(r) + " position must be zeroed");
  }
  ok &= check(parsed["robots"]["B1"]["valid"] == true, "B1 must be valid");
  ok &= check(parsed["robots"]["B3"]["valid"] == true && parsed["robots"]["B3"]["position_cm"]["x"] == 0 &&
              parsed["robots"]["B3"]["position_cm"]["y"] == 450,
              "single-axis zero (0, 450) must stay valid");
  return ok ? 0 : 1;
}

int test_telemetry_fresh_measured_only_and_observed_at_preserved() {
  radar::RadarConfig cfg;
  cfg.side = 'B';
  cfg.publish_policy = "fresh_measured_only";
  radar::AlgorithmFrameResult res;
  res.targets["R1"] = make_target("R1", radar::TargetState::MEASURED, 500.0, 600.0, 0.91, 100.0, 100.0);
  res.targets["R3"] = make_target("R3", radar::TargetState::OCCLUSION_HOLD, 700.0, 800.0, 0.88, 98.2, 100.0);
  res.targets["R7"] = make_target("R7", radar::TargetState::BLIND_PREDICTION, 670.0, 758.0, 0.0, 94.0, 100.0);

  auto parsed = nlohmann::json::parse(radar::build_telemetry_json(cfg, res, 20.0, 12.0, 100.0));
  bool ok = true;
  ok &= check(parsed["robots"]["R1"]["valid"] == true && parsed["robots"]["R1"]["age_s"] == 0.0,
              "fresh measured R1 should be valid with age_s=0");
  ok &= check(parsed["robots"]["R3"]["state"] == "occlusion_hold", "R3 state preserved");
  ok &= check(parsed["robots"]["R3"]["valid"] == false, "hold invalid under fresh_measured_only");
  ok &= check(std::abs(parsed["robots"]["R3"]["observed_at"].get<double>() - 98.2) < 1e-6,
              "hold must not refresh observed_at");
  ok &= check(std::abs(parsed["robots"]["R3"]["age_s"].get<double>() - 1.8) < 1e-3,
              "hold age_s must equal 1.8");
  ok &= check(parsed["robots"]["R7"]["state"] == "blind_prediction" && parsed["robots"]["R7"]["valid"] == false,
              "blind prediction invalid under default policy");

  cfg.publish_policy = "allow_hold_valid";
  auto opt_in = nlohmann::json::parse(radar::build_telemetry_json(cfg, res, 20.0, 12.0, 100.0));
  ok &= check(opt_in["robots"]["R3"]["valid"] == true, "allow_hold_valid enables hold valid");
  ok &= check(std::abs(opt_in["robots"]["R3"]["observed_at"].get<double>() - 98.2) < 1e-6,
              "allow_hold_valid still preserves original observed_at");
  return ok ? 0 : 1;
}

int test_armor_class_name_mapping_2027() {
  bool ok = true;
  for (const char* valid : {"R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7"}) {
    auto r = radar::map_armor_class_name(valid);
    ok &= check(r.accepted && r.role_name == valid && r.reason == "ok", std::string("accept ") + valid);
  }
  auto r5 = radar::map_armor_class_name("B5");
  ok &= check(!r5.accepted && r5.role_name.empty() && r5.reason == "deprecated_role_5",
              "B5 rejected cleanly, never mapped to 6/7");
  auto r2 = radar::map_armor_class_name("R2");
  ok &= check(!r2.accepted && r2.reason == "reserved_role_2", "R2 rejected cleanly");
  auto r6 = radar::map_armor_class_name("B6");
  ok &= check(!r6.accepted && r6.reason == "reserved_role_6", "B6 rejected cleanly");
  return ok ? 0 : 1;
}

int test_startup_validation_competition_vs_demo() {
  fs::path tmp_dir = fs::temp_directory_path() / "rm27_main_contract_test";
  fs::create_directories(tmp_dir);
  fs::path fake_calib = tmp_dir / "calib_2027.npy";
  fs::path fake_img = tmp_dir / "test.jpg";
  {
    std::ofstream(fake_calib) << "dummy";
    std::ofstream(fake_img) << "dummy";
  }

  radar::RadarConfig comp;
  comp.runtime_profile = "competition";
  comp.side = 'B';
  comp.camera_mode = "hik";
  comp.camera_serial = "DA7873943";
  comp.map_season = "2027";
  comp.calib_blue = fake_calib.string();
  comp.referee_transport = "radio_ros";

  bool ok = true;
  ok &= check(radar::validate_startup_config(comp, true, true).empty(),
              "valid competition config passes with ROS2+HIK");
  ok &= check(!radar::validate_startup_config(comp, false, true).empty(),
              "competition must fail when ROS2 disabled");
  ok &= check(!radar::validate_startup_config(comp, true, false).empty(),
              "competition must fail without Hik MVS SDK");

  radar::RadarConfig bad = comp;
  bad.camera_mode = "test";
  ok &= check(!radar::validate_startup_config(bad, true, true).empty(), "reject camera_mode=test");
  bad = comp;
  bad.map_season = "2026";
  ok &= check(!radar::validate_startup_config(bad, true, true).empty(), "reject old 2026 season");
  bad = comp;
  bad.camera_serial = "";
  ok &= check(!radar::validate_startup_config(bad, true, true).empty(), "reject empty camera serial");
  bad = comp;
  bad.allow_serial_fallback = true;
  ok &= check(!radar::validate_startup_config(bad, true, true).empty(), "reject serial fallback");

  radar::RadarConfig demo;
  demo.runtime_profile = "demo";
  demo.referee_transport = "disabled";
  demo.test_img = fake_img.string();
  ok &= check(radar::validate_startup_config(demo, false, false).empty(),
              "demo config passes without ROS2 or HIK SDK");
  demo.referee_transport = "radio_ros";
  ok &= check(!radar::validate_startup_config(demo, true, false).empty(),
              "demo config forbids enabled ROS publish");

  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  return ok ? 0 : 1;
}

int test_latest_frame_hub_seq_single_frame_disconnect_dup() {
  radar::LatestFrameHub hub;
  hub.register_consumer("infer");
  hub.register_consumer("record");

  // 1-frame camera source + duplicate rejection across consumers
  cv::Mat f1(16, 16, CV_8UC3, cv::Scalar(10, 20, 30));
  radar::FrameMetadata m1{"hik", 1, 1000, "hik_host_mono", 1000, "hik_host_clock"};
  hub.push(f1, m1);

  radar::LatestFrameItem out_inf, out_rec;
  bool ok = true;
  ok &= check(hub.get_latest("infer", out_inf, 10) && out_inf.meta.seq == 1, "infer reads frame 1");
  ok &= check(!hub.get_latest("infer", out_inf, 5), "infer must not re-read stale frame 1");
  ok &= check(hub.get_latest("record", out_rec, 10) && out_rec.meta.seq == 1, "record independently reads frame 1");

  // Simulated wrap/monotonic fix if caller repeats seq=1
  hub.push(f1, m1);
  ok &= check(hub.current_seq() == 2, "hub enforces strictly increasing seq even if caller repeats seq");

  // Disconnect wakes up/blocks reads, reconnect resumes cleanly
  hub.mark_disconnected();
  ok &= check(!hub.get_latest("infer", out_inf, 5), "disconnected hub returns false");
  radar::FrameMetadata m3{"hik", 3, 2000, "hik_host_mono", 2000, "hik_host_clock"};
  hub.push(f1, m3);
  ok &= check(hub.get_latest("infer", out_inf, 10) && out_inf.meta.seq == 3, "reconnected hub delivers seq 3");
  return ok ? 0 : 1;
}

int test_bounded_frame_queue_drops_and_eof() {
  radar::BoundedFrameQueue q(2);
  cv::Mat img(8, 8, CV_8UC3, cv::Scalar(1, 2, 3));
  bool ok = true;
  ok &= check(q.push({img, radar::FrameMetadata{"t", 1, 10, "s", 10, "s"}}), "push 1");
  ok &= check(q.push({img, radar::FrameMetadata{"t", 2, 20, "s", 20, "s"}}), "push 2");
  ok &= check(!q.push({img, radar::FrameMetadata{"t", 3, 30, "s", 30, "s"}}), "push 3 drops cleanly when full");
  ok &= check(q.dropped_frames() == 1 && q.size() == 2, "drop count=1, size stays bounded at 2");
  q.close();

  radar::LatestFrameItem item;
  ok &= check(q.pop(item, 5) && item.meta.seq == 1, "drain seq 1 after close");
  ok &= check(q.pop(item, 5) && item.meta.seq == 2, "drain seq 2 after close");
  ok &= check(!q.pop(item, 5), "EOF returns false cleanly");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string which = (argc > 1) ? argv[1] : "all";
  if (which == "telemetry_v1_2027_reserved_roles_zeroed") return test_telemetry_v1_2027_reserved_roles_zeroed();
  if (which == "telemetry_fresh_measured_only_and_observed_at_preserved") return test_telemetry_fresh_measured_only_and_observed_at_preserved();
  if (which == "armor_class_name_mapping_2027") return test_armor_class_name_mapping_2027();
  if (which == "startup_validation_competition_vs_demo") return test_startup_validation_competition_vs_demo();
  if (which == "latest_frame_hub_seq_single_frame_disconnect_dup") return test_latest_frame_hub_seq_single_frame_disconnect_dup();
  if (which == "bounded_frame_queue_drops_and_eof") return test_bounded_frame_queue_drops_and_eof();

  int rc = 0;
  rc |= test_telemetry_v1_2027_reserved_roles_zeroed();
  rc |= test_telemetry_fresh_measured_only_and_observed_at_preserved();
  rc |= test_armor_class_name_mapping_2027();
  rc |= test_startup_validation_competition_vs_demo();
  rc |= test_latest_frame_hub_seq_single_frame_disconnect_dup();
  rc |= test_bounded_frame_queue_drops_and_eof();
  return rc;
}
