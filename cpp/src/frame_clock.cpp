#include "radar/frame_clock.hpp"

namespace radar {

int64_t ros_stamp_to_ns(int32_t sec, uint32_t nanosec) {
  if (sec < 0 || nanosec >= 1000000000u) {
    return -1;
  }
  return static_cast<int64_t>(sec) * 1000000000LL + static_cast<int64_t>(nanosec);
}

FrameClockTracker::FrameClockTracker(int64_t rollback_threshold_ns,
                                     int64_t max_clock_lead_ns)
    : rollback_threshold_ns_(rollback_threshold_ns > 0 ? rollback_threshold_ns : 500000000LL),
      max_clock_lead_ns_(max_clock_lead_ns > 0 ? max_clock_lead_ns : 500000000LL) {}

void FrameClockTracker::on_clock(int64_t clock_ns) {
  if (clock_ns < 0) return;
  if (!has_clock_) {
    has_clock_ = true;
    last_clock_ns_ = clock_ns;
    return;
  }
  if (clock_ns < last_clock_ns_ - rollback_threshold_ns_) {
    ++sim_epoch_;
    last_clock_ns_ = clock_ns;
    clock_rollback_pending_ = true;
    return;
  }
  if (clock_ns >= last_clock_ns_) {
    last_clock_ns_ = clock_ns;
  }
}

ClockUpdate FrameClockTracker::on_frame(const FrameMeta& meta, double fallback_mono_sec) {
  ClockUpdate out;
  out.sim_epoch = sim_epoch_;
  if (!meta.has_image_stamp || meta.image_stamp_ns < 0) {
    out.decision = ClockDecision::MISSING_STAMP;
    out.track_ts_sec = fallback_mono_sec;
    return out;
  }

  const int64_t stamp = meta.image_stamp_ns;
  if (stamp == 0 && !has_last_stamp_ && !has_clock_ && !clock_rollback_pending_) {
    out.decision = ClockDecision::MISSING_STAMP;
    out.track_ts_sec = fallback_mono_sec;
    return out;
  }

  // Whenever authoritative /clock is active, reject images far ahead of /clock
  // (whether before or after the first new-epoch frame) so late pre-reset frames
  // cannot advance last_stamp_ns_ back into the pre-rollback timeline.
  if (has_clock_ && stamp > last_clock_ns_ + max_clock_lead_ns_) {
    out.decision = ClockDecision::OUT_OF_ORDER;
    out.track_ts_sec = static_cast<double>(stamp) * 1e-9;
    return out;
  }

  if (clock_rollback_pending_) {
    clock_rollback_pending_ = false;
    has_last_stamp_ = true;
    last_stamp_ns_ = stamp;
    out.decision = ClockDecision::CLOCK_ROLLBACK;
    out.sim_epoch = sim_epoch_;
    out.track_ts_sec = static_cast<double>(stamp) * 1e-9;
    return out;
  }

  if (!has_last_stamp_) {
    has_last_stamp_ = true;
    last_stamp_ns_ = stamp;
    out.decision = ClockDecision::ACCEPT;
    out.track_ts_sec = static_cast<double>(stamp) * 1e-9;
    return out;
  }

  if (stamp == last_stamp_ns_) {
    out.decision = ClockDecision::DUPLICATE_STAMP;
    out.track_ts_sec = static_cast<double>(stamp) * 1e-9;
    return out;
  }

  if (stamp < last_stamp_ns_) {
    // When /clock is authoritative and did NOT roll back, older frames are late/out-of-order.
    if (!has_clock_ && stamp < last_stamp_ns_ - rollback_threshold_ns_) {
      ++sim_epoch_;
      last_stamp_ns_ = stamp;
      out.decision = ClockDecision::CLOCK_ROLLBACK;
      out.sim_epoch = sim_epoch_;
      out.track_ts_sec = static_cast<double>(stamp) * 1e-9;
      return out;
    }
    out.decision = ClockDecision::OUT_OF_ORDER;
    out.track_ts_sec = static_cast<double>(stamp) * 1e-9;
    return out;
  }

  out.dt_ns = stamp - last_stamp_ns_;
  last_stamp_ns_ = stamp;
  out.decision = ClockDecision::ACCEPT;
  out.track_ts_sec = static_cast<double>(stamp) * 1e-9;
  return out;
}

}  // namespace radar
