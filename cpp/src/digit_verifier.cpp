#include "radar/digit_verifier.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <tuple>

namespace radar {

namespace {

char extract_digit_char(const std::string& label) {
  for (auto it = label.rbegin(); it != label.rend(); ++it) {
    if (std::isdigit(static_cast<unsigned char>(*it))) return *it;
  }
  return '\0';
}

char extract_team_char(const std::string& label) {
  if (label.empty()) return '\0';
  char c = static_cast<char>(std::toupper(static_cast<unsigned char>(label[0])));
  return (c == 'R' || c == 'B') ? c : '\0';
}

bool is_valid_rm27_digit(const std::string& d) {
  return d == "1" || d == "3" || d == "4" || d == "7";
}

std::vector<std::string> fallback_devices(const std::string& req) {
  std::string up = req;
  for (auto& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (up.empty()) up = "CPU";
  std::vector<std::string> order;
  auto push_unique = [&](const std::string& d) {
    if (std::find(order.begin(), order.end(), d) == order.end()) order.push_back(d);
  };
  push_unique(up);
  if (up == "NPU") {
    push_unique("GPU");
    push_unique("CPU");
  } else if (up == "GPU") {
    push_unique("CPU");
  } else {
    push_unique("CPU");
  }
  return order;
}

}  // namespace

DigitVerifyMode parse_digit_verify_mode(const std::string& mode) {
  std::string low = mode;
  for (auto& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (low == "conditional" || low == "d1") return DigitVerifyMode::CONDITIONAL;
  if (low == "all" || low == "d2") return DigitVerifyMode::ALL;
  return DigitVerifyMode::OFF;
}

DigitVerifyTriggerDecision evaluate_digit_verify_trigger(
    DigitVerifyMode mode,
    const DigitVerifyTriggerContext& ctx) {
  if (mode == DigitVerifyMode::OFF) {
    return {false, ""};
  }
  if (mode == DigitVerifyMode::ALL) {
    return {true, "all_armors"};
  }
  if (!ctx.track_confirmed) {
    return {true, "new_track_unconfirmed"};
  }
  if (ctx.recover_gap_frames > 0 && ctx.frames_since_last_evidence >= ctx.recover_gap_frames) {
    return {true, "long_gap_recovery"};
  }
  char raw_digit = extract_digit_char(ctx.raw_class_name);
  if (raw_digit == '1' || raw_digit == '7') {
    return {true, "digit_1_7_ambiguity"};
  }
  if ((ctx.raw_confidence - ctx.runner_up_confidence) < ctx.top2_margin_trigger) {
    return {true, "low_top2_margin"};
  }
  char lc = static_cast<char>(std::toupper(static_cast<unsigned char>(ctx.light_color)));
  char raw_team = extract_team_char(ctx.raw_class_name);
  if ((lc == 'R' || lc == 'B') && (raw_team == 'R' || raw_team == 'B') && lc != raw_team) {
    return {true, "color_model_conflict"};
  }
  if (!ctx.track_confirmed_label.empty() && !ctx.raw_class_name.empty() &&
      ctx.raw_class_name != ctx.track_confirmed_label) {
    return {true, "history_label_conflict"};
  }
  return {false, ""};
}

cv::Mat preprocess_digit_roi_to_nchw(const cv::Mat& roi_bgr, int input_size) {
  if (roi_bgr.empty() || input_size <= 0) {
    return cv::Mat();
  }
  int h = roi_bgr.rows;
  int w = roi_bgr.cols;
  int side = std::max(w, h);
  int pad_w = side - w;
  int pad_h = side - h;
  int left = pad_w / 2;
  int right = pad_w - left;
  int top = pad_h / 2;
  int bottom = pad_h - top;

  cv::Mat square;
  cv::copyMakeBorder(roi_bgr, square, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  cv::Mat resized;
  cv::resize(square, resized, cv::Size(input_size, input_size), 0.0, 0.0, cv::INTER_LINEAR);

  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

  const int dims[4] = {1, 3, input_size, input_size};
  cv::Mat nchw(4, dims, CV_32F);
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float stdv[3] = {0.229f, 0.224f, 0.225f};
  const size_t plane = static_cast<size_t>(input_size) * static_cast<size_t>(input_size);
  float* dst = nchw.ptr<float>();

  for (int y = 0; y < input_size; ++y) {
    const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
    for (int x = 0; x < input_size; ++x) {
      size_t off = static_cast<size_t>(y) * input_size + static_cast<size_t>(x);
      for (int c = 0; c < 3; ++c) {
        float val = static_cast<float>(row[x][c]) / 255.0f;
        dst[static_cast<size_t>(c) * plane + off] = (val - mean[c]) / stdv[c];
      }
    }
  }
  return nchw;
}

std::tuple<std::string, double, bool> apply_digit_verifier_override(
    const std::string& raw_label,
    double raw_confidence,
    char light_color,
    char committed_color,
    const DigitPrediction& pred,
    double min_confidence,
    bool* out_suppress,
    bool* out_non_publishable) {
  if (out_suppress) *out_suppress = false;
  if (out_non_publishable) *out_non_publishable = false;
  if (!pred.ok || !std::isfinite(pred.confidence) || !std::isfinite(min_confidence) ||
      pred.confidence < min_confidence) {
    return {raw_label, raw_confidence, false};
  }
  if (pred.digit == "reject") {
    if (out_suppress) *out_suppress = true;
    return {"", pred.confidence, true};
  }
  if (!is_valid_rm27_digit(pred.digit)) {
    // Non-publishable / reserved class (e.g. "2", "5", "6"): never emit or remap into active slot.
    if (out_suppress) *out_suppress = true;
    if (out_non_publishable) *out_non_publishable = true;
    return {"", pred.confidence, true};
  }

  char team = '\0';
  char lc = static_cast<char>(std::toupper(static_cast<unsigned char>(light_color)));
  char cc = static_cast<char>(std::toupper(static_cast<unsigned char>(committed_color)));
  if (lc == 'R' || lc == 'B') team = lc;
  else if (cc == 'R' || cc == 'B') team = cc;
  else team = extract_team_char(raw_label);

  if (team != 'R' && team != 'B') {
    return {raw_label, raw_confidence, false};
  }
  std::string override_label = std::string(1, team) + pred.digit;
  double base_conf = std::isfinite(raw_confidence) ? raw_confidence : 0.0;
  double combined_conf = std::max(base_conf, pred.confidence);
  return {override_label, combined_conf, true};
}

OpenVinoDigitVerifier::OpenVinoDigitVerifier(ov::Core& core,
                                             const std::string& model_path,
                                             const std::string& device,
                                             int input_size,
                                             const std::vector<std::string>& class_names)
    : input_size_(std::max(16, input_size)),
      class_names_(class_names) {
  auto model = core.read_model(model_path);
  auto candidates = fallback_devices(device);
  std::string last_err;
  for (const auto& dev : candidates) {
    try {
      ov::AnyMap cfg;
      if (dev != "GPU" && dev != "NPU") {
        cfg[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::LATENCY;
      }
      compiled_ = core.compile_model(model, dev, cfg);
      request_ = compiled_.create_infer_request();
      resolved_device_ = dev;
      break;
    } catch (const std::exception& e) {
      last_err = e.what();
      std::cerr << "[OpenVINO DigitVerifier] Device " << dev << " unavailable (" << e.what() << ")\n";
    }
  }
  if (resolved_device_.empty()) {
    throw std::runtime_error("Failed to compile digit verifier model " + model_path + ": " + last_err);
  }
}

DigitPrediction OpenVinoDigitVerifier::predict(const cv::Mat& roi_bgr) {
  DigitPrediction out;
  if (roi_bgr.empty()) return out;
  cv::Mat nchw = preprocess_digit_roi_to_nchw(roi_bgr, input_size_);
  if (nchw.empty()) return out;

  const ov::Shape shape{1, 3, static_cast<size_t>(input_size_), static_cast<size_t>(input_size_)};
  ov::Tensor input_tensor(ov::element::f32, shape, nchw.data);
  request_.set_input_tensor(input_tensor);
  request_.infer();

  ov::Tensor out_tensor = request_.get_output_tensor();
  const size_t ncls = out_tensor.get_size();
  if (ncls == 0 || (!class_names_.empty() && ncls != class_names_.size())) return out;

  std::vector<double> logits(ncls);
  if (out_tensor.get_element_type() == ov::element::f16) {
    const ov::float16* p = out_tensor.data<ov::float16>();
    for (size_t i = 0; i < ncls; ++i) logits[i] = static_cast<double>(static_cast<float>(p[i]));
  } else {
    const float* p = out_tensor.data<float>();
    for (size_t i = 0; i < ncls; ++i) logits[i] = static_cast<double>(p[i]);
  }
  for (double v : logits) {
    if (!std::isfinite(v)) return out;
  }

  double max_l = *std::max_element(logits.begin(), logits.end());
  double sum_exp = 0.0;
  out.probs.resize(ncls);
  for (size_t i = 0; i < ncls; ++i) {
    out.probs[i] = std::exp(logits[i] - max_l);
    sum_exp += out.probs[i];
  }
  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) return out;
  size_t best_idx = 0;
  for (size_t i = 0; i < ncls; ++i) {
    out.probs[i] /= sum_exp;
    if (!std::isfinite(out.probs[i])) return out;
    if (out.probs[i] > out.probs[best_idx]) best_idx = i;
  }
  out.confidence = out.probs[best_idx];
  out.digit = (best_idx < class_names_.size()) ? class_names_[best_idx] : std::to_string(best_idx);
  out.ok = true;
  return out;
}

}  // namespace radar
