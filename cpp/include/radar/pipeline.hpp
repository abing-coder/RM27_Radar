#pragma once

#include "radar/config.hpp"
#include "radar/digit_verifier.hpp"
#include "radar/openvino_detector.hpp"
#include "radar/projector.hpp"
#include "radar/roi_scheduler.hpp"
#include "radar/sim_dotmatrix.hpp"
#include "radar/tracker.hpp"
#include "radar/types.hpp"
#include "radar/vehicle_color.hpp"

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace radar {

class RadarVisionPipeline {
 public:
  explicit RadarVisionPipeline(const RadarConfig& cfg);

  std::vector<CarDetection> detect_cars(const cv::Mat& frame, double* out_car_ms = nullptr);
  AlgorithmFrameResult process_with_cars(const cv::Mat& frame,
                                         const std::vector<CarDetection>& car_dets,
                                         double car_ms,
                                         double timestamp,
                                         bool render_visuals = true,
                                         bool collect_trace = false);
  AlgorithmFrameResult process(const cv::Mat& frame,
                               double timestamp,
                               bool render_visuals = true,
                               bool collect_trace = false);
  void reset_tracking_state();
  void set_blind_progress(const std::map<std::string, double>& progress) {
    blind_progress_ = progress;
  }
  void set_digit_verifier_for_test(std::shared_ptr<IDigitVerifier> verifier) {
    digit_verifier_ = std::move(verifier);
  }
  bool has_digit_verifier() const { return digit_verifier_ != nullptr; }
  bool is_sim_dotmatrix() const { return sim_reader_ != nullptr; }

  const std::string& car_device() const { return car_detector_.resolved_device(); }
  const std::string& armor_device() const { return armor_detector_.resolved_device(); }
  const DeviceCompileReport& car_compile_report() const { return car_detector_.compile_report(); }
  const DeviceCompileReport& armor_compile_report() const { return armor_detector_.compile_report(); }
  bool same_device_contention() const { return car_device() == armor_device(); }
  const FieldProjector& projector() const { return projector_; }
  const OpenVinoArmorAsyncDetector& armor_detector() const { return armor_detector_; }
  const RadarConfig& config() const { return cfg_; }

 private:
  std::optional<Point2d> blind_point(const std::string& name, double timestamp);
  static Point2d display_from_referee(const Point2d& pt);

  RadarConfig cfg_;
  std::unique_ptr<SimDotMatrix> sim_reader_;
  std::map<std::string, VehicleTrack> sim_plate_tracks_;
  int next_plate_track_id_ = 1;
  ov::Core ov_core_;
  OpenVinoCarDetector car_detector_;
  OpenVinoArmorAsyncDetector armor_detector_;
  FieldProjector projector_;
  VehicleTracker tracker_;
  RoiScheduler roi_scheduler_;
  std::unique_ptr<IdentityManager> identity_;
  std::map<int, VehicleColorMemory> color_memories_;
  std::map<std::string, double> blind_progress_;
  std::map<std::string, std::deque<cv::Point>> map_trails_;
  std::shared_ptr<IDigitVerifier> digit_verifier_;
  int frame_index_ = 0;
};

}  // namespace radar
