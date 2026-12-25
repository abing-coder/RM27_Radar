#include "radar/config.hpp"
#include "radar/digit_verifier.hpp"
#include "radar/pipeline.hpp"
#include "radar/telemetry.hpp"
#include "radar/types.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>

namespace {

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

bool test_role_01_telemetry_blocks_reserved_and_illegal_roles() {
  radar::RadarConfig cfg;
  cfg.side = 'B';
  cfg.sim_eval_topic = "/rm_radar_sim/eval_frame";
  cfg.sim_run_id = "role-contract";

  radar::AlgorithmFrameResult res;
  auto inject = [&](const std::string& name, double x, double y) {
    radar::TargetOutput t;
    t.name = name;
    t.state = radar::TargetState::MEASURED;
    t.position_cm = radar::Point2d{x, y};
    t.confidence = 0.95;
    res.targets[name] = t;
  };
  // Valid official 2027 roles + reserved 2/6 + illegal 5 + NaN
  inject("R1", 500.0, 600.0);
  inject("B7", 2100.0, 500.0);
  inject("R2", 700.0, 700.0);
  inject("B2", 1800.0, 700.0);
  inject("R6", 800.0, 800.0);
  inject("B6", 1900.0, 800.0);
  inject("R5", 1135.0, 1016.0);
  inject("B5", 1600.0, 500.0);
  inject("R3", std::numeric_limits<double>::quiet_NaN(), 500.0);

  auto blocked = radar::count_serialization_blocked_targets(res);
  if (!check(blocked.count("R2") == 1 && blocked.count("B2") == 1 &&
                 blocked.count("R6") == 1 && blocked.count("B6") == 1 &&
                 blocked.count("R5") == 1 && blocked.count("B5") == 1 &&
                 blocked.count("R3:non_finite") == 1,
             "serialization blocker count must explicitly account all reserved/illegal/non-finite targets")) {
    return false;
  }

  auto j_v1 = nlohmann::json::parse(radar::build_telemetry_json(cfg, res, 20.0, 30.0, 100.0));
  radar::SimEvalFrameInfo info;
  info.meta.has_image_stamp = true;
  info.meta.image_stamp_ns = 1000000000LL;
  info.meta.rx_seq = 1;
  info.meta.proc_seq = 1;
  info.sim_epoch = 1;
  auto j_sim = nlohmann::json::parse(radar::build_sim_eval_json(cfg, res, info));

  for (const auto& j : {j_v1, j_sim}) {
    const auto& robots = j.at("robots");
    if (!check(robots.size() == 12, "v1 robots dict must keep exact 12 compatibility keys")) return false;
    if (!check(robots.at("R1").at("valid") == true && robots.at("B7").at("valid") == true,
               "official 2027 roles R1/B7 must remain valid")) {
      return false;
    }
    for (const char* reserved : {"R2", "B2", "R6", "B6"}) {
      const auto& slot = robots.at(reserved);
      if (!check(slot.at("valid") == false, "reserved slot 2/6 must be valid=false")) return false;
      if (!check(slot.at("state") == "missing", "reserved slot 2/6 must have state=missing")) return false;
      if (!check(slot.at("position_cm").at("x") == 0 && slot.at("position_cm").at("y") == 0,
                 "reserved slot 2/6 must have zero position_cm")) {
        return false;
      }
    }
    if (!check(!robots.contains("R5") && !robots.contains("B5"), "R5/B5 must never exist in serialized robots")) {
      return false;
    }
    if (!check(robots.at("R3").at("valid") == false && robots.at("R3").at("state") == "missing",
               "NaN coordinate must serialize as missing/invalid")) {
      return false;
    }
  }
  return true;
}

bool test_role_02_digit_verifier_rejects_reserved_2_and_nonfinite() {
  // Digit "2" is reserved/non-publishable under RMUC 2027 and must NOT emit R2/B2
  {
    radar::DigitPrediction p{"2", 0.95, {}, true};
    bool suppress = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("R3", 0.80, 'R', 'R', p, 0.65, &suppress);
    (void)conf;
    if (!check(suppress && lbl.empty() && applied,
               "non-publishable class '2' must be suppressed and never produce R2")) {
      return false;
    }
  }
  // Digit "5" must NOT map to "3" or produce "R5"
  {
    radar::DigitPrediction p{"5", 0.95, {}, true};
    bool suppress = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("R3", 0.80, 'R', 'R', p, 0.65, &suppress);
    (void)conf;
    if (!check(lbl != "R5" && (!applied || suppress),
               "illegal class '5' must never produce R5")) {
      return false;
    }
  }
  // Non-finite confidence must never apply
  {
    radar::DigitPrediction p{"7", std::numeric_limits<double>::quiet_NaN(), {}, true};
    bool suppress = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("R1", 0.80, 'R', 'R', p, 0.65, &suppress);
    (void)conf;
    if (!check(!applied && !suppress && lbl == "R1",
               "NaN verifier confidence must be ignored safely")) {
      return false;
    }
  }
  // Unconfirmed low-conf valid official digit 7 keeps working cleanly
  {
    radar::DigitPrediction p{"7", 0.91, {}, true};
    bool suppress = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("B1", 0.25, 'B', 'B', p, 0.65, &suppress);
    (void)conf;
    if (!check(applied && !suppress && lbl == "B7", "valid RM27 digit 7 still resolves B7")) return false;
  }
  return true;
}

bool test_role_03_pipeline_never_binds_r5_slot_and_preserves_raw_diag() {
#ifdef RADAR_REPO_ROOT
  std::filesystem::current_path(RADAR_REPO_ROOT);
#endif
  const std::vector<std::string> full12 = {
      "B1", "B2", "B3", "B4", "B5", "B7", "R1", "R2", "R3", "R4", "R5", "R7"};
  const auto filtered = radar::filter_official_roster_names(full12);
  if (!check(filtered.size() == 8, "filter_official_roster_names must leave exactly 8 official 2027 roles")) {
    return false;
  }
  for (const auto& s : filtered) {
    if (!check(radar::is_official_roster_role(s) && !radar::is_reserved_telemetry_role(s),
               "filtered roster contains non-official role")) {
      return false;
    }
  }

  // Verify pipeline does not register out-of-roster roles (R2/B2/R5/B5/R6/B6) in IdentityManager slots
  radar::RadarConfig cfg = radar::load_radar_config("configs/sim.yaml");
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / ("rm27_role03_" + std::to_string(getpid()));
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path cal_path = tmp_dir / "arrays_test.npy";
  {
    std::ofstream out(cal_path, std::ios::binary);
    const std::string dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3, 3), }";
    const size_t total = ((10 + dict.size() + 1) + 63) / 64 * 64;
    std::string hdr = dict + std::string(total - 10 - dict.size() - 1, ' ') + '\n';
    const uint16_t hlen = static_cast<uint16_t>(hdr.size());
    out.write("\x93NUMPY\x01\x00", 8);
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    const double mats[2][9] = {
        {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
        {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
    };
    out.write(reinterpret_cast<const char*>(mats), sizeof(mats));
  }
  cfg.calib_blue = cal_path.string();
  cfg.calib_red = cal_path.string();
  cfg.digit_verifier.mode = "conditional";
  cfg.digit_verifier.model_path = "/nonexistent/model_should_not_crash.xml";
  // Must gracefully fall back instead of throwing/crashing or generating phantom votes
  bool constructed = false;
  try {
    radar::RadarVisionPipeline pipe(cfg);
    constructed = true;
    if (!check(!pipe.has_digit_verifier(), "failed model load must leave digit_verifier null")) {
      std::filesystem::remove_all(tmp_dir);
      return false;
    }
    const auto& names = pipe.armor_detector().class_names();
    if (!check(names.size() == 12, "raw armor class names must still retain all 12 classes")) {
      std::filesystem::remove_all(tmp_dir);
      return false;
    }
    cv::Mat img = cv::imread(cfg.test_img);
    if (img.empty()) img = cv::Mat::zeros(1000, 1600, CV_8UC3);
    auto res = pipe.process(img, 1.0, false, true);
    if (!check(res.targets.size() <= 8, "res.targets must only contain official 2027 roster keys")) {
      std::filesystem::remove_all(tmp_dir);
      return false;
    }
    for (const char* illegal : {"R2", "B2", "R5", "B5", "R6", "B6"}) {
      if (!check(res.targets.count(illegal) == 0,
                 "pipeline targets must never even instantiate non-2027 role slot")) {
        std::filesystem::remove_all(tmp_dir);
        return false;
      }
    }
  } catch (const std::exception& e) {
    std::filesystem::remove_all(tmp_dir);
    std::cerr << "[FAIL] missing digit_verifier model crashed pipeline constructor: " << e.what() << "\n";
    return false;
  }
  std::filesystem::remove_all(tmp_dir);
  return constructed;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string name = (argc > 1) ? argv[1] : "";
  if (name == "role_01_telemetry_blocks_reserved_and_illegal_roles") {
    return test_role_01_telemetry_blocks_reserved_and_illegal_roles() ? 0 : 1;
  }
  if (name == "role_02_digit_verifier_rejects_reserved_2_and_nonfinite") {
    return test_role_02_digit_verifier_rejects_reserved_2_and_nonfinite() ? 0 : 1;
  }
  if (name == "role_03_pipeline_never_binds_r5_slot_and_preserves_raw_diag") {
    return test_role_03_pipeline_never_binds_r5_slot_and_preserves_raw_diag() ? 0 : 1;
  }
  std::cerr << "Unknown test case: " << name << "\n";
  return 2;
}
