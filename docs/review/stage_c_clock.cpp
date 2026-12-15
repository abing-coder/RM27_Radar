// Regression probe for a late pre-reset image AFTER the first good new image.
#include "radar/frame_clock.hpp"
#include <iostream>

int main() {
  using radar::ClockDecision;
  radar::FrameClockTracker tracker;
  auto frame = [&](int64_t ms) {
    radar::FrameMeta meta;
    meta.has_image_stamp = true;
    meta.image_stamp_ns = ms * 1000000LL;
    return tracker.on_frame(meta, 0.0);
  };
  tracker.on_clock(10100000000LL);
  if (frame(10000).decision != ClockDecision::ACCEPT) return 2;
  tracker.on_clock(1000000000LL);
  if (frame(1000).decision != ClockDecision::CLOCK_ROLLBACK) return 2;
  tracker.on_clock(1100000000LL);
  const auto late = frame(10050);
  const auto last_ms = tracker.last_stamp_ns() / 1000000LL;
  const auto good = frame(1100);
  std::cout << "epoch=" << tracker.sim_epoch()
            << " late_accepted=" << (late.decision == ClockDecision::ACCEPT)
            << " after_late_ms=" << last_ms
            << " good_accepted=" << (good.decision == ClockDecision::ACCEPT) << "\n";
  return (tracker.sim_epoch() == 2 && late.decision == ClockDecision::OUT_OF_ORDER &&
          last_ms == 1000 && good.decision == ClockDecision::ACCEPT) ? 0 : 1;
}
