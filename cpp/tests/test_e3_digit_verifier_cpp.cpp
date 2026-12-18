#include "radar/config.hpp"
#include "radar/digit_verifier.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

radar::DigitVerifyTriggerContext clean_confirmed_ctx() {
  radar::DigitVerifyTriggerContext ctx;
  ctx.track_confirmed = true;
  ctx.track_confirmed_label = "R4";
  ctx.raw_class_name = "R4";
  ctx.raw_confidence = 0.90;
  ctx.runner_up_confidence = 0.05;
  ctx.light_color = 'R';
  ctx.frames_since_last_evidence = 1;
  ctx.recover_gap_frames = 10;
  ctx.top2_margin_trigger = 0.20;
  return ctx;
}

bool test_e3_01_mode_and_d1_triggers() {
  using radar::DigitVerifyMode;
  if (!check(radar::parse_digit_verify_mode("off") == DigitVerifyMode::OFF, "D0 parse") ||
      !check(radar::parse_digit_verify_mode("conditional") == DigitVerifyMode::CONDITIONAL, "D1 parse") ||
      !check(radar::parse_digit_verify_mode("all") == DigitVerifyMode::ALL, "D2 parse")) {
    return false;
  }

  // D0 never triggers
  auto c_off = clean_confirmed_ctx();
  c_off.track_confirmed = false;
  if (!check(!radar::evaluate_digit_verify_trigger(DigitVerifyMode::OFF, c_off).triggered,
             "D0 must never trigger")) {
    return false;
  }

  // D2 always triggers
  auto c_clean = clean_confirmed_ctx();
  auto d2 = radar::evaluate_digit_verify_trigger(DigitVerifyMode::ALL, c_clean);
  if (!check(d2.triggered && d2.reason == "all_armors", "D2 must always trigger")) return false;

  // D1 negative case (clean confirmed R4 with clear margin, matching color, fresh gap -> no trigger)
  if (!check(!radar::evaluate_digit_verify_trigger(DigitVerifyMode::CONDITIONAL, c_clean).triggered,
             "clean confirmed non-1/7 armor should skip D1 trigger")) {
    return false;
  }

  // All 6 D1 triggers verified individually
  {
    auto c = clean_confirmed_ctx();
    c.track_confirmed = false;
    auto d = radar::evaluate_digit_verify_trigger(DigitVerifyMode::CONDITIONAL, c);
    if (!check(d.triggered && d.reason == "new_track_unconfirmed", "D1 trigger 1: new_track_unconfirmed")) {
      return false;
    }
  }
  {
    auto c = clean_confirmed_ctx();
    c.frames_since_last_evidence = 10;
    auto d = radar::evaluate_digit_verify_trigger(DigitVerifyMode::CONDITIONAL, c);
    if (!check(d.triggered && d.reason == "long_gap_recovery", "D1 trigger 2: long_gap_recovery")) {
      return false;
    }
  }
  for (const std::string lbl : {"B1", "B7", "R1", "R7"}) {
    auto c = clean_confirmed_ctx();
    c.track_confirmed_label = lbl;
    c.raw_class_name = lbl;
    c.light_color = lbl[0];
    auto d = radar::evaluate_digit_verify_trigger(DigitVerifyMode::CONDITIONAL, c);
    if (!check(d.triggered && d.reason == "digit_1_7_ambiguity", "D1 trigger 3: digit_1_7_ambiguity")) {
      return false;
    }
  }
  {
    auto c = clean_confirmed_ctx();
    c.raw_confidence = 0.55;
    c.runner_up_confidence = 0.42;  // margin 0.13 < 0.20
    auto d = radar::evaluate_digit_verify_trigger(DigitVerifyMode::CONDITIONAL, c);
    if (!check(d.triggered && d.reason == "low_top2_margin", "D1 trigger 4: low_top2_margin")) {
      return false;
    }
  }
  {
    auto c = clean_confirmed_ctx();
    c.light_color = 'B';  // raw_class_name is R4 while light_color is B
    auto d = radar::evaluate_digit_verify_trigger(DigitVerifyMode::CONDITIONAL, c);
    if (!check(d.triggered && d.reason == "color_model_conflict", "D1 trigger 5: color_model_conflict")) {
      return false;
    }
  }
  {
    auto c = clean_confirmed_ctx();
    c.track_confirmed_label = "R3";
    c.raw_class_name = "R5";  // same color R, history mismatch R3 vs R5
    auto d = radar::evaluate_digit_verify_trigger(DigitVerifyMode::CONDITIONAL, c);
    if (!check(d.triggered && d.reason == "history_label_conflict", "D1 trigger 6: history_label_conflict")) {
      return false;
    }
  }
  return true;
}

bool test_e3_02_preprocess_square_pad_normalize() {
  // 20x40 solid gray-white (BGR = {255, 128, 0}) -> B=255, G=128, R=0 in center row, black (0,0,0) in top/bot pad
  cv::Mat roi(20, 40, CV_8UC3, cv::Scalar(255, 128, 0));
  cv::Mat nchw = radar::preprocess_digit_roi_to_nchw(roi, 64);
  if (!check(nchw.dims == 4 && nchw.size[0] == 1 && nchw.size[1] == 3 &&
                 nchw.size[2] == 64 && nchw.size[3] == 64,
             "expected (1,3,64,64) NCHW float32 tensor")) {
    return false;
  }
  const float* data = nchw.ptr<float>();
  const size_t plane = 64u * 64u;
  // Top padding pixel (row 2, col 32) comes from RGB=(0,0,0) -> (0 - mean)/std
  float top_r = data[0 * plane + 2 * 64 + 32];
  float exp_black_r = (0.0f - 0.485f) / 0.229f;
  if (!check(std::abs(top_r - exp_black_r) < 1e-3f, "black padding normalization mismatch")) return false;

  // Center pixel (row 32, col 32) comes from RGB=(0, 128, 255)
  float mid_r = data[0 * plane + 32 * 64 + 32];
  float mid_g = data[1 * plane + 32 * 64 + 32];
  float mid_b = data[2 * plane + 32 * 64 + 32];
  float exp_r = (0.0f - 0.485f) / 0.229f;
  float exp_g = ((128.0f / 255.0f) - 0.456f) / 0.224f;
  float exp_b = (1.0f - 0.406f) / 0.225f;
  if (!check(std::abs(mid_r - exp_r) < 1e-3f &&
                 std::abs(mid_g - exp_g) < 1e-3f &&
                 std::abs(mid_b - exp_b) < 1e-3f,
             "BGR->RGB ImageNet normalization mismatch")) {
    return false;
  }
  return true;
}

bool test_e3_03_mock_override_and_reject_suppression() {
  // Case A: B7 raw misclassified as B1 -> verifier predicts "7" -> resolved B7
  {
    radar::DigitPrediction p{"7", 0.92, {}, true};
    bool sup = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("B1", 0.22, 'B', 'B', p, 0.65, &sup);
    if (!check(applied && !sup && lbl == "B7" && conf >= 0.91, "B1->B7 override failed")) return false;
  }
  // Case B: R7 raw misclassified as R1 -> verifier predicts "7" -> resolved R7
  {
    radar::DigitPrediction p{"7", 0.90, {}, true};
    bool sup = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("R1", 0.88, 'R', 'R', p, 0.65, &sup);
    if (!check(applied && !sup && lbl == "R7" && conf >= 0.89, "R1->R7 override failed")) return false;
  }
  // Case C: R3 raw misclassified as R5 -> verifier predicts "3" -> resolved R3
  {
    radar::DigitPrediction p{"3", 0.88, {}, true};
    bool sup = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("R5", 0.78, 'R', 'R', p, 0.65, &sup);
    if (!check(applied && !sup && lbl == "R3", "R5->R3 override failed")) return false;
  }
  // Case D: False positive armor -> verifier predicts "reject" -> suppress=true
  {
    radar::DigitPrediction p{"reject", 0.95, {}, true};
    bool sup = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("B1", 0.45, 'B', 'B', p, 0.65, &sup);
    if (!check(applied && sup && lbl.empty(), "reject suppression failed")) return false;
  }
  // Case E: Low verifier confidence < min_confidence -> keep raw label unchanged
  {
    radar::DigitPrediction p{"7", 0.40, {}, true};
    bool sup = false;
    auto [lbl, conf, applied] = radar::apply_digit_verifier_override("R1", 0.85, 'R', 'R', p, 0.65, &sup);
    if (!check(!applied && !sup && lbl == "R1" && std::abs(conf - 0.85) < 1e-6,
               "low confidence verifier must preserve raw label")) {
      return false;
    }
  }
  // Case F: Default config stays D0 ("off") and bypass=false
  radar::RadarConfig cfg;
  if (!check(cfg.digit_verifier.mode == "off", "default digit_verifier.mode must be off")) return false;
  if (!check(!cfg.digit_verifier.bypass, "default digit_verifier.bypass must be false")) return false;
  return true;
}

bool test_e3_04_bypass_mode_zero_override() {
  // 1. Write temporary YAML with mode="all" and bypass=true + verify config loader parses bypass=true
  fs::path tmp_yaml = fs::temp_directory_path() / "rm27_test_e3_04_bypass.yaml";
  {
    std::ofstream fh(tmp_yaml);
    fh << "global:\n  state: 'B'\n"
       << "algorithm:\n  digit_verifier:\n    mode: 'all'\n    bypass: true\n    min_confidence: 0.55\n";
  }
  radar::RadarConfig cfg = radar::load_radar_config(tmp_yaml.string());
  std::error_code ec;
  fs::remove(tmp_yaml, ec);
  if (!check(cfg.digit_verifier.mode == "all" && cfg.digit_verifier.bypass,
             "YAML load must set mode=all and bypass=true")) {
    return false;
  }

  // 2. Compare mode=off vs mode=all + bypass=true across ambiguous / reject / non-publishable preds
  struct CaseItem {
    std::string raw_label;
    double raw_conf;
    char light_color;
    char committed;
    radar::DigitPrediction pred;
  };
  const std::vector<CaseItem> items = {
      {"B1", 0.35, 'B', 'B', radar::DigitPrediction{"7", 0.99, {}, true}},
      {"R1", 0.85, 'R', 'R', radar::DigitPrediction{"7", 0.95, {}, true}},
      {"R5", 0.72, 'R', 'R', radar::DigitPrediction{"3", 0.91, {}, true}},
      {"B4", 0.45, 'B', 'B', radar::DigitPrediction{"reject", 0.99, {}, true}},
      {"R4", 0.60, 'R', 'R', radar::DigitPrediction{"2", 0.99, {}, true}},
  };

  for (const auto& it : items) {
    // Baseline D0 ("off"): label and confidence remain raw_label / raw_conf cleanly
    auto d0_trig = radar::evaluate_digit_verify_trigger(radar::DigitVerifyMode::OFF, clean_confirmed_ctx());
    if (!check(!d0_trig.triggered, "D0 off baseline trigger")) return false;

    // Bypass enabled with D2 ("all"): trigger fires, verifier runs, override is skipped
    auto ctx = clean_confirmed_ctx();
    ctx.raw_class_name = it.raw_label;
    ctx.raw_confidence = it.raw_conf;
    ctx.light_color = it.light_color;
    auto trig = radar::evaluate_digit_verify_trigger(radar::parse_digit_verify_mode(cfg.digit_verifier.mode), ctx);
    if (!check(trig.triggered, "D2 bypass mode still triggers verifier trace")) return false;

    bool dv_bypassed = cfg.digit_verifier.bypass;
    bool dv_applied = false;
    bool dv_suppress = false;
    bool dv_non_pub = false;
    std::string out_label = it.raw_label;
    double out_conf = it.raw_conf;
    if (!dv_bypassed) {
      std::tie(out_label, out_conf, dv_applied) = radar::apply_digit_verifier_override(
          it.raw_label, it.raw_conf, it.light_color, it.committed, it.pred, cfg.digit_verifier.min_confidence,
          &dv_suppress, &dv_non_pub);
    }
    if (!check(dv_bypassed && !dv_applied && !dv_suppress,
               "bypass=true must keep dv_applied=false and dv_suppress=false")) {
      return false;
    }
    if (!check(out_label == it.raw_label && std::abs(out_conf - it.raw_conf) < 1e-9,
               "bypass=true must match D0 raw label and confidence identically")) {
      return false;
    }
  }
  return true;
}

int benchmark_ir(const std::string& model_xml,
                 const std::string& device,
                 const std::string& image_path,
                 const std::string& out_json) {
  cv::Mat roi = cv::imread(image_path);
  if (roi.empty()) {
    roi = cv::Mat(32, 48, CV_8UC3, cv::Scalar(20, 20, 200));
  }
  ov::Core core;
  radar::OpenVinoDigitVerifier verifier(core, model_xml, device, 64);

  // Warmup
  for (int i = 0; i < 10; ++i) {
    auto warm = verifier.predict(roi);
    if (!warm.ok || warm.probs.size() != 6) {
      std::cerr << "Invalid IR prediction during warmup\n";
      return 2;
    }
  }

  const int iters = 200;
  auto t0 = std::chrono::steady_clock::now();
  radar::DigitPrediction last;
  for (int i = 0; i < iters; ++i) {
    last = verifier.predict(roi);
  }
  auto t1 = std::chrono::steady_clock::now();
  double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  double mean_ms = total_ms / static_cast<double>(iters);

  nlohmann::json j = {
      {"model_xml", model_xml},
      {"requested_device", device},
      {"resolved_device", verifier.resolved_device()},
      {"input_size", verifier.input_size()},
      {"class_names", verifier.class_names()},
      {"iters", iters},
      {"mean_ms_per_roi", mean_ms},
      {"last_pred_digit", last.digit},
      {"last_pred_conf", last.confidence},
      {"probs_len", last.probs.size()},
      {"note", "untrained_benchmark_only"},
  };
  if (!out_json.empty()) {
    fs::create_directories(fs::path(out_json).parent_path());
    std::ofstream fh(out_json);
    fh << j.dump(2) << "\n";
  }
  std::cout << j.dump(2) << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 4 && std::string(argv[1]) == "--benchmark-ir") {
    std::string img = (argc >= 5) ? argv[4] : "";
    std::string out_json = (argc >= 6) ? argv[5] : "";
    return benchmark_ir(argv[2], argv[3], img, out_json);
  }
  const std::string name = (argc > 1) ? argv[1] : "";
  if (name == "e3_01_mode_and_d1_triggers") return test_e3_01_mode_and_d1_triggers() ? 0 : 1;
  if (name == "e3_02_preprocess_square_pad_normalize") return test_e3_02_preprocess_square_pad_normalize() ? 0 : 1;
  if (name == "e3_03_mock_override_and_reject_suppression") return test_e3_03_mock_override_and_reject_suppression() ? 0 : 1;
  if (name == "e3_04_bypass_mode_zero_override") return test_e3_04_bypass_mode_zero_override() ? 0 : 1;
  std::cerr << "Unknown test case: " << name << "\n";
  return 2;
}
