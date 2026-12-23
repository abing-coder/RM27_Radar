#pragma once

#include <cstdint>
#include <string>

namespace radar {

struct FrameMeta {
  uint64_t rx_seq = 0;
  uint64_t proc_seq = 0;
  int64_t image_stamp_ns = 0;
  bool has_image_stamp = false;
  double rx_mono_sec = 0.0;
  int64_t rx_sim_stamp_ns = -1;
  double decode_wall_ms = 0.0;
  double clock_hz_est = 0.0;
  uint64_t clock_msg_count = 0;
  std::string frame_id;
  int64_t source_frame_idx = -1;
  uint64_t stream_generation = 1;
  bool reset_required = false;
  std::string clock_domain;
  std::string media_time_source;
  std::string media_time_fallback_reason;
};

int64_t ros_stamp_to_ns(int32_t sec, uint32_t nanosec);

enum class ClockDecision {
  ACCEPT,
  DUPLICATE_STAMP,
  OUT_OF_ORDER,
  CLOCK_ROLLBACK,
  MISSING_STAMP,
};

struct ClockUpdate {
  ClockDecision decision = ClockDecision::ACCEPT;
  uint64_t sim_epoch = 1;
  double track_ts_sec = 0.0;
  int64_t dt_ns = 0;
};

class FrameClockTracker {
 public:
  explicit FrameClockTracker(int64_t rollback_threshold_ns = 500000000LL,
                             int64_t max_clock_lead_ns = 500000000LL);

  void on_clock(int64_t clock_ns);
  ClockUpdate on_frame(const FrameMeta& meta, double fallback_mono_sec);
  uint64_t sim_epoch() const { return sim_epoch_; }
  bool has_last_stamp() const { return has_last_stamp_; }
  bool has_clock() const { return has_clock_; }
  bool clock_rollback_pending() const { return clock_rollback_pending_; }
  int64_t last_stamp_ns() const { return last_stamp_ns_; }
  int64_t last_clock_ns() const { return last_clock_ns_; }
  int64_t max_clock_lead_ns() const { return max_clock_lead_ns_; }

 private:
  int64_t rollback_threshold_ns_;
  int64_t max_clock_lead_ns_;
  uint64_t sim_epoch_ = 1;
  bool has_last_stamp_ = false;
  int64_t last_stamp_ns_ = 0;
  bool has_clock_ = false;
  int64_t last_clock_ns_ = 0;
  bool clock_rollback_pending_ = false;
};

}  // namespace radar
