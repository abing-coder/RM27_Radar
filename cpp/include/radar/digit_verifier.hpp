#pragma once

#include "radar/config.hpp"

#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>

#include <memory>
#include <string>
#include <vector>

namespace radar {

enum class DigitVerifyMode {
  OFF,
  CONDITIONAL,
  ALL,
};

DigitVerifyMode parse_digit_verify_mode(const std::string& mode);

struct DigitVerifyTriggerContext {
  bool track_confirmed = false;
  std::string track_confirmed_label;
  std::string raw_class_name;
  double raw_confidence = 0.0;
  double runner_up_confidence = 0.0;
  char light_color = '\0';
  int frames_since_last_evidence = 0;
  int recover_gap_frames = 10;
  double top2_margin_trigger = 0.20;
};

struct DigitVerifyTriggerDecision {
  bool triggered = false;
  std::string reason;
};

DigitVerifyTriggerDecision evaluate_digit_verify_trigger(
    DigitVerifyMode mode,
    const DigitVerifyTriggerContext& ctx);

struct DigitPrediction {
  std::string digit;
  double confidence = 0.0;
  std::vector<double> probs;
  bool ok = false;
};

class IDigitVerifier {
 public:
  virtual ~IDigitVerifier() = default;
  virtual DigitPrediction predict(const cv::Mat& roi_bgr) = 0;
  virtual const std::string& resolved_device() const = 0;
};

/// Preprocess BGR ROI crop into NCHW float32 tensor (1, 3, input_size, input_size)
/// using square black padding + resize + RGB + ImageNet mean/std normalization.
cv::Mat preprocess_digit_roi_to_nchw(const cv::Mat& roi_bgr, int input_size = 64);

/// Combine optional digit verifier prediction with team color / raw class name.
/// Returns adjusted {label, confidence, applied}. Sets out_suppress=true when digit=="reject"
/// or non-publishable (e.g. "2" / illegal role), and out_non_publishable=true for reserved/illegal classes.
std::tuple<std::string, double, bool> apply_digit_verifier_override(
    const std::string& raw_label,
    double raw_confidence,
    char light_color,
    char committed_color,
    const DigitPrediction& pred,
    double min_confidence,
    bool* out_suppress = nullptr,
    bool* out_non_publishable = nullptr);

class OpenVinoDigitVerifier final : public IDigitVerifier {
 public:
  OpenVinoDigitVerifier(ov::Core& core,
                        const std::string& model_path,
                        const std::string& device = "CPU",
                        int input_size = 64,
                        const std::vector<std::string>& class_names = {"1", "2", "3", "4", "7", "reject"});

  DigitPrediction predict(const cv::Mat& roi_bgr) override;
  const std::string& resolved_device() const override { return resolved_device_; }
  int input_size() const { return input_size_; }
  const std::vector<std::string>& class_names() const { return class_names_; }

 private:
  int input_size_;
  std::vector<std::string> class_names_;
  ov::CompiledModel compiled_;
  ov::InferRequest request_;
  std::string resolved_device_;
};

}  // namespace radar
