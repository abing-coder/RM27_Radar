#include "radar/media_clock.hpp"

#include <cmath>

namespace radar {

VideoMediaClock::VideoMediaClock(double nominal_fps) {
  set_nominal_fps(nominal_fps);
}

void VideoMediaClock::set_nominal_fps(double nominal_fps) {
  if (std::isfinite(nominal_fps) && nominal_fps > 0.0 && nominal_fps <= 240.0) {
    effective_fps_ = nominal_fps;
    fps_invalid_ = false;
  } else {
    effective_fps_ = 30.0;
    fps_invalid_ = true;
  }
}

int64_t VideoMediaClock::fallback_ts_ns(int64_t source_frame_idx) const {
  const int64_t delta_frames = source_frame_idx - fallback_base_src_idx_;
  const double step_ns = 1e9 / effective_fps_;
  return fallback_base_ts_ns_ + static_cast<int64_t>(std::llround(static_cast<double>(delta_frames) * step_ns));
}

MediaClockSample VideoMediaClock::on_frame(int64_t source_frame_idx, double pos_msec, bool boundary_reset) {
  MediaClockSample out;
  out.source_frame_idx = source_frame_idx;
  out.clock_domain = "video_media_time";

  bool is_new_gen = false;
  if (has_prev_ && (boundary_reset || source_frame_idx < prev_src_idx_)) {
    ++generation_;
    is_new_gen = true;
    has_prev_ = false;
    fallback_latched_ = false;
    fallback_reason_.clear();
  }
  out.stream_generation = generation_;
  out.reset_required = is_new_gen;

  const bool pts_valid_value = std::isfinite(pos_msec) && pos_msec >= 0.0;

  if (!has_prev_) {
    has_prev_ = true;
    prev_src_idx_ = source_frame_idx;
    if (pts_valid_value) {
      prev_pos_msec_ = pos_msec;
      prev_ts_ns_ = static_cast<int64_t>(std::llround(pos_msec * 1e6));
      out.capture_time_ns = prev_ts_ns_;
      out.media_time_source = "pts_msec";
      out.media_time_fallback_reason = fps_invalid_ ? "fps_invalid_default_30" : "";
    } else {
      fallback_latched_ = true;
      fallback_reason_ = "pts_unavailable";
      fallback_base_src_idx_ = source_frame_idx;
      fallback_base_ts_ns_ = static_cast<int64_t>(std::llround(static_cast<double>(source_frame_idx) * 1e9 / effective_fps_));
      prev_pos_msec_ = 0.0;
      prev_ts_ns_ = fallback_base_ts_ns_;
      out.capture_time_ns = prev_ts_ns_;
      out.media_time_source = "frame_index_fps";
      out.media_time_fallback_reason = fallback_reason_;
    }
    return out;
  }

  if (!fallback_latched_) {
    if (!pts_valid_value) {
      fallback_latched_ = true;
      fallback_reason_ = "pts_unavailable";
    } else if (pos_msec <= 0.0 && prev_pos_msec_ <= 0.0) {
      fallback_latched_ = true;
      fallback_reason_ = "pts_stuck_zero";
    } else if (pos_msec <= prev_pos_msec_) {
      fallback_latched_ = true;
      fallback_reason_ = "pts_non_monotonic";
    }
    if (fallback_latched_) {
      // Anchor fallback right after prev_ts_ns_ so transition stays strictly monotonic.
      const int64_t step_ns = static_cast<int64_t>(std::llround(1e9 / effective_fps_));
      fallback_base_src_idx_ = prev_src_idx_;
      fallback_base_ts_ns_ = prev_ts_ns_;
      if (source_frame_idx == prev_src_idx_) {
        fallback_base_ts_ns_ += step_ns;
      }
    }
  }

  if (fallback_latched_) {
    int64_t ts = fallback_ts_ns(source_frame_idx);
    if (ts <= prev_ts_ns_) {
      ts = prev_ts_ns_ + static_cast<int64_t>(std::llround(1e9 / effective_fps_));
    }
    prev_src_idx_ = source_frame_idx;
    prev_ts_ns_ = ts;
    out.capture_time_ns = ts;
    out.media_time_source = "frame_index_fps";
    out.media_time_fallback_reason = fallback_reason_;
  } else {
    const int64_t ts = static_cast<int64_t>(std::llround(pos_msec * 1e6));
    prev_src_idx_ = source_frame_idx;
    prev_pos_msec_ = pos_msec;
    prev_ts_ns_ = ts;
    out.capture_time_ns = ts;
    out.media_time_source = "pts_msec";
    out.media_time_fallback_reason = fps_invalid_ ? "fps_invalid_default_30" : "";
  }
  return out;
}

}  // namespace radar
