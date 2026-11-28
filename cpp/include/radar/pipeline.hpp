#pragma once

#include "radar/config.hpp"
#include "radar/openvino_detector.hpp"
#include "radar/projector.hpp"
#include "radar/tracker.hpp"
#include "radar/types.hpp"
#include "radar/vehicle_color.hpp"

#include <map>
#include <memory>
#include <string>

namespace radar {

class RadarVisionPipeline {
 public:
  explicit RadarVisionPipeline(const RadarConfig& cfg);

  AlgorithmFrameResult process(const cv::Mat& frame, double timestamp);
  void set_blind_progress(const std::map<std::string, double>& progress) {
    blind_progress_ = progress;
  }

 private:
  std::optional<Point2d> blind_point(const std::string& name, double timestamp);
  static Point2d display_from_referee(const Point2d& pt);

  RadarConfig cfg_;
  OpenVinoCarDetector car_detector_;
  OpenVinoArmorAsyncDetector armor_detector_;
  FieldProjector projector_;
  VehicleTracker tracker_;
  std::unique_ptr<IdentityManager> identity_;
  std::map<int, VehicleColorMemory> color_memories_;
  std::map<std::string, double> blind_progress_;
  int frame_index_ = 0;
};

}  // namespace radar
