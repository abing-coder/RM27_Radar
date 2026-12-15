#pragma once

#include "radar/config.hpp"
#include "radar/types.hpp"

#include <cstdint>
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
  bool is_ready() const { return ready_; }
  const std::string& last_error() const { return last_error_; }
  uint64_t published_count() const { return published_count_; }

 private:
  RadarConfig cfg_;
  double min_interval_sec_ = 0.05;
  double last_pub_time_ = 0.0;
  bool ready_ = false;
  std::string last_error_;
  uint64_t published_count_ = 0;
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace radar
