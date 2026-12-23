#pragma once

#include "radar/config.hpp"
#include "radar/frame_clock.hpp"
#include "radar/types.hpp"

#include <cstdint>
#include <map>
#include <string>

namespace radar {

struct SimEvalFrameInfo {
  FrameMeta meta;
  uint64_t sim_epoch = 1;
  double fps = 0.0;
  double inference_ms = 0.0;
  double proc_start_mono_sec = 0.0;
  int64_t proc_start_sim_stamp_ns = -1;
  double diag_write_wall_ms = 0.0;
  double proc_done_mono_sec = 0.0;
  double source_time = 0.0;
  bool has_avail_sim_stamp = false;
  int64_t avail_sim_stamp_ns = 0;
  uint64_t avail_sim_epoch = 0;
  std::string avail_time_source = "none";
};

std::map<std::string, int> count_serialization_blocked_targets(const AlgorithmFrameResult& result);

std::string build_telemetry_json(const RadarConfig& cfg,
                                 const AlgorithmFrameResult& result,
                                 double fps,
                                 double inference_ms,
                                 double source_time);

std::string build_sim_eval_json(const RadarConfig& cfg,
                                const AlgorithmFrameResult& result,
                                const SimEvalFrameInfo& info);

class TelemetryPublisher {
 public:
  explicit TelemetryPublisher(const RadarConfig& cfg);
  ~TelemetryPublisher();

  void publish(const AlgorithmFrameResult& result, double fps, double inference_ms);
  void publish_sim_eval(const AlgorithmFrameResult& result, const SimEvalFrameInfo& info);

 private:
  RadarConfig cfg_;
  double min_interval_sec_ = 0.05;
  double last_pub_time_ = 0.0;
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace radar
