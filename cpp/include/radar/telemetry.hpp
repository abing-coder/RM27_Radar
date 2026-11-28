#pragma once

#include "radar/config.hpp"
#include "radar/types.hpp"

#include <string>

namespace radar {

std::string build_telemetry_json(const RadarConfig& cfg,
                                 const AlgorithmFrameResult& result,
                                 double fps,
                                 double inference_ms,
                                 double source_time);

class TelemetryPublisher {
 public:
  explicit TelemetryPublisher(const RadarConfig& cfg);
  ~TelemetryPublisher();

  void publish(const AlgorithmFrameResult& result, double fps, double inference_ms);

 private:
  RadarConfig cfg_;
  double min_interval_sec_ = 0.05;
  double last_pub_time_ = 0.0;
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace radar
