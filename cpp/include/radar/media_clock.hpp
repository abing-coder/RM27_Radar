#pragma once

#include <cstdint>
#include <string>

namespace radar {

struct MediaClockSample {
  int64_t capture_time_ns = 0;
  int64_t source_frame_idx = 0;
  uint64_t stream_generation = 1;
  bool reset_required = false;
  std::string clock_domain = "video_media_time";
  std::string media_time_source;          // "pts_msec" or "frame_index_fps"
  std::string media_time_fallback_reason; // "", "pts_unavailable", "pts_stuck_zero", "pts_non_monotonic", "fps_invalid_default_30"
};

/// Deterministic offline video clock shared by main and sim/gazebo.
/// Uses monotonic PTS when reliable; once PTS stalls/regresses/invalidates, latches to
/// source_frame_idx / effective_fps for the remainder of the stream generation (no oscillation).
class VideoMediaClock {
 public:
  explicit VideoMediaClock(double nominal_fps = 30.0);

  void set_nominal_fps(double nominal_fps);
  double effective_fps() const { return effective_fps_; }
  uint64_t generation() const { return generation_; }
  bool fallback_latched() const { return fallback_latched_; }

  /// Advance clock for a decoded frame. Set boundary_reset=true on loop wrap, seek, or reconnect.
  MediaClockSample on_frame(int64_t source_frame_idx, double pos_msec, bool boundary_reset = false);

 private:
  int64_t fallback_ts_ns(int64_t source_frame_idx) const;

  double effective_fps_ = 30.0;
  bool fps_invalid_ = false;
  uint64_t generation_ = 1;
  bool has_prev_ = false;
  int64_t prev_src_idx_ = 0;
  double prev_pos_msec_ = 0.0;
  int64_t prev_ts_ns_ = 0;
  bool fallback_latched_ = false;
  std::string fallback_reason_;
  int64_t fallback_base_src_idx_ = 0;
  int64_t fallback_base_ts_ns_ = 0;
};

}  // namespace radar
