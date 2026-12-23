#include "radar/async_pipeline.hpp"

namespace radar {

nlohmann::json timeline_entry_to_json(const PipelineTimelineEntry& e) {
  return {
      {"stream_generation", e.stream_generation},
      {"seq", e.seq},
      {"source_frame_idx", e.source_frame_idx},
      {"capture_mono_ms", e.capture_mono_ms},
      {"car_start_mono_ms", e.car_start_mono_ms},
      {"car_end_mono_ms", e.car_end_mono_ms},
      {"stateful_start_mono_ms", e.stateful_start_mono_ms},
      {"stateful_end_mono_ms", e.stateful_end_mono_ms},
      {"publish_mono_ms", e.publish_mono_ms},
      {"e2e_wall_ms", e.e2e_wall_ms},
      {"inflight_at_car_start", e.inflight_at_car_start},
      {"overlapped_with_prev", e.overlapped_with_prev},
  };
}

nlohmann::json async_stats_to_json(const AsyncPipelineStats& s) {
  return {
      {"submitted", s.submitted},
      {"published", s.published},
      {"inflight_peak", s.inflight_peak},
      {"overlapped_frames", s.overlapped_frames},
      {"queue_waits", s.queue_waits},
      {"queue_replacements", s.queue_replacements},
      {"stale_gen_dropped", s.stale_gen_dropped},
      {"late_callbacks_dropped", s.late_callbacks_dropped},
      {"runtime_errors", s.runtime_errors},
      {"last_error", s.last_error},
  };
}

}  // namespace radar
