#pragma once

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace radar {

struct FrameEnvelope {
  uint64_t stream_generation = 1;
  uint64_t seq = 0;
  int64_t source_frame_idx = -1;
  int64_t capture_time_ns = 0;
  double track_ts_sec = 0.0;
  double capture_mono_sec = 0.0;
  uint64_t sim_epoch = 1;
  bool reset_required = false;
  std::string clock_domain;
  std::string media_time_source;
  std::string media_time_fallback_reason;
  cv::Mat frame;
};

struct PipelineTimelineEntry {
  uint64_t stream_generation = 1;
  uint64_t seq = 0;
  int64_t source_frame_idx = -1;
  double capture_mono_ms = 0.0;
  double car_start_mono_ms = 0.0;
  double car_end_mono_ms = 0.0;
  double stateful_start_mono_ms = 0.0;
  double stateful_end_mono_ms = 0.0;
  double publish_mono_ms = 0.0;
  double e2e_wall_ms = 0.0;
  int inflight_at_car_start = 0;
  bool overlapped_with_prev = false;
};

struct AsyncPipelineConfig {
  bool enabled = false;
  bool offline_deterministic = true;
  size_t max_inflight_frames = 2;
  size_t prefetch_car_frames = 1;
  size_t realtime_latest_queue = 1;
};

struct AsyncPipelineStats {
  uint64_t submitted = 0;
  uint64_t published = 0;
  uint64_t inflight_peak = 0;
  uint64_t overlapped_frames = 0;
  uint64_t queue_waits = 0;
  uint64_t queue_replacements = 0;
  uint64_t stale_gen_dropped = 0;
  uint64_t late_callbacks_dropped = 0;
  uint64_t runtime_errors = 0;
  std::string last_error;
};

nlohmann::json timeline_entry_to_json(const PipelineTimelineEntry& e);
nlohmann::json async_stats_to_json(const AsyncPipelineStats& s);

// Two-stage bounded cross-frame async pipeline:
//   - Car worker thread executes stateless car detection for frame n+1 concurrently
//     with stateful tracking/ROI/identity/filter writeback for frame n.
//   - Stateful stage strictly executes in capture order, one frame at a time, and
//     only for the current stream_generation.
//   - Callbacks never mutate shared tracker/identity state.
template <typename CarResultT, typename FrameResultT, typename EnvelopeT = FrameEnvelope>
class AsyncPipelineRunner {
 public:
  using DetectFn = std::function<CarResultT(EnvelopeT&)>;
  using StatefulFn = std::function<FrameResultT(const EnvelopeT&, const CarResultT&, double)>;
  using PublishFn = std::function<void(const EnvelopeT&, const FrameResultT&, const PipelineTimelineEntry&)>;

  AsyncPipelineRunner(AsyncPipelineConfig cfg,
                      DetectFn detect_fn,
                      StatefulFn stateful_fn,
                      PublishFn publish_fn)
      : cfg_(cfg),
        detect_fn_(std::move(detect_fn)),
        stateful_fn_(std::move(stateful_fn)),
        publish_fn_(std::move(publish_fn)) {
    cfg_.max_inflight_frames = std::max<size_t>(1, cfg_.max_inflight_frames);
    cfg_.prefetch_car_frames = std::max<size_t>(1, cfg_.prefetch_car_frames);
    cfg_.realtime_latest_queue = std::max<size_t>(1, cfg_.realtime_latest_queue);
  }

  ~AsyncPipelineRunner() { drain_and_stop(); }

  void start() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (running_) return;
    running_ = true;
    accepting_ = true;
    car_thread_ = std::thread(&AsyncPipelineRunner::car_loop, this);
    stateful_thread_ = std::thread(&AsyncPipelineRunner::stateful_loop, this);
  }

  void submit(EnvelopeT env) {
    std::unique_lock<std::mutex> lk(mtx_);
    if (!running_ || !accepting_) return;
    if (env.stream_generation > current_gen_) {
      lk.unlock();
      reset_generation(env.stream_generation);
      lk.lock();
      if (!accepting_) return;
    }
    if (env.stream_generation < current_gen_) {
      ++stats_.stale_gen_dropped;
      return;
    }
    if (cfg_.offline_deterministic) {
      while (running_ && accepting_ && (in_q_.size() + inflight_ >= cfg_.max_inflight_frames)) {
        ++stats_.queue_waits;
        cv_.wait(lk);
      }
      if (!running_ || !accepting_) return;
      if (env.stream_generation < current_gen_) {
        ++stats_.stale_gen_dropped;
        return;
      }
      in_q_.push_back(std::move(env));
    } else {
      if (in_q_.size() >= cfg_.realtime_latest_queue) {
        in_q_.pop_front();
        ++stats_.queue_replacements;
      }
      in_q_.push_back(std::move(env));
    }
    ++stats_.submitted;
    cv_.notify_all();
  }

  void reset_generation(uint64_t new_gen) {
    std::lock_guard<std::mutex> fence(publish_mtx_);
    std::lock_guard<std::mutex> lk(mtx_);
    if (new_gen <= current_gen_) return;
    current_gen_ = new_gen;
    // Completed car requests remain counted until consumed or discarded.
    inflight_ -= car_done_q_.size();
    stats_.stale_gen_dropped += in_q_.size() + car_done_q_.size();
    in_q_.clear();
    car_done_q_.clear();
    prev_stateful_start_ms_ = prev_stateful_end_ms_ = -1.0;
    cv_.notify_all();
  }

  bool has_runtime_error() const { return runtime_error_flag_.load(); }

  void drain_and_stop() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!running_) return;
      accepting_ = false;
      cv_.notify_all();
    }
    if (car_thread_.joinable()) car_thread_.join();
    if (stateful_thread_.joinable()) stateful_thread_.join();
    std::lock_guard<std::mutex> lk(mtx_);
    running_ = false;
  }

  AsyncPipelineStats stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return stats_;
  }

 private:
  struct CarDoneItem {
    EnvelopeT env;
    CarResultT car_res;
    PipelineTimelineEntry tl;
    double car_ms = 0.0;
  };

  double now_ms() const {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void car_loop() {
    while (true) {
      EnvelopeT env;
      uint64_t gen_at_start = 0;
      int inflight_snap = 0;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&]() {
          return (!accepting_ && in_q_.empty()) ||
                 (!in_q_.empty() && inflight_ < cfg_.max_inflight_frames && car_done_q_.size() < cfg_.prefetch_car_frames);
        });
        if (in_q_.empty() && !accepting_) {
          car_done_eof_ = true;
          cv_.notify_all();
          return;
        }
        env = std::move(in_q_.front());
        in_q_.pop_front();
        gen_at_start = current_gen_;
        if (env.stream_generation < gen_at_start) {
          ++stats_.stale_gen_dropped;
          cv_.notify_all();
          continue;
        }
        ++inflight_;
        inflight_snap = static_cast<int>(inflight_);
        stats_.inflight_peak = std::max<uint64_t>(stats_.inflight_peak, inflight_);
        cv_.notify_all();
      }

      PipelineTimelineEntry tl;
      tl.stream_generation = env.stream_generation;
      tl.seq = env.seq;
      tl.source_frame_idx = env.source_frame_idx;
      tl.capture_mono_ms = (env.capture_mono_sec > 0.0)
                               ? (env.capture_mono_sec * 1000.0)
                               : now_ms();
      tl.inflight_at_car_start = inflight_snap;
      tl.car_start_mono_ms = now_ms();

      CarResultT cres{};
      bool ok = true;
      std::string err;
      try {
        cres = detect_fn_(env);
      } catch (const std::exception& e) {
        ok = false;
        err = e.what();
      }
      tl.car_end_mono_ms = now_ms();
      const double car_ms = tl.car_end_mono_ms - tl.car_start_mono_ms;

      {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!ok) {
          ++stats_.runtime_errors;
          stats_.last_error = err;
          runtime_error_flag_.store(true);
          accepting_ = false;
          stats_.stale_gen_dropped += in_q_.size() + car_done_q_.size();
          inflight_ -= car_done_q_.size();
          in_q_.clear();
          car_done_q_.clear();
          car_done_eof_ = true;
          --inflight_;
          cv_.notify_all();
          return;
        }
        if (env.stream_generation < current_gen_ || runtime_error_flag_.load()) {
          ++stats_.stale_gen_dropped;
          ++stats_.late_callbacks_dropped;
          --inflight_;
          cv_.notify_all();
          continue;
        }
        car_done_q_.push_back(CarDoneItem{std::move(env), std::move(cres), std::move(tl), car_ms});
        // Keep strict capture order per generation.
        std::sort(car_done_q_.begin(), car_done_q_.end(), [](const CarDoneItem& a, const CarDoneItem& b) {
          if (a.env.stream_generation != b.env.stream_generation) {
            return a.env.stream_generation < b.env.stream_generation;
          }
          return a.env.seq < b.env.seq;
        });
        cv_.notify_all();
      }
    }
  }

  void stateful_loop() {
    while (true) {
      CarDoneItem item;
      double prev_start = -1.0, prev_end = -1.0;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&]() { return !car_done_q_.empty() || (car_done_eof_ && car_done_q_.empty()); });
        if (car_done_q_.empty() && car_done_eof_) {
          return;
        }
        item = std::move(car_done_q_.front());
        car_done_q_.pop_front();
        if (item.env.stream_generation < current_gen_) {
          ++stats_.stale_gen_dropped;
          --inflight_;
          cv_.notify_all();
          continue;
        }
        prev_start = prev_stateful_start_ms_;
        prev_end = prev_stateful_end_ms_;
        cv_.notify_all();
      }

      item.tl.stateful_start_mono_ms = now_ms();
      if (prev_end >= 0.0 && item.tl.car_start_mono_ms < prev_end && item.tl.car_end_mono_ms > prev_start) {
        item.tl.overlapped_with_prev = true;
      }

      FrameResultT fres{};
      bool ok = true;
      std::string err;
      try {
        fres = stateful_fn_(item.env, item.car_res, item.car_ms);
      } catch (const std::exception& e) {
        ok = false;
        err = e.what();
      }
      item.tl.stateful_end_mono_ms = now_ms();

      // The old generation must finish publishing before a seek returns.
      std::lock_guard<std::mutex> fence(publish_mtx_);
      bool stale_after = false;
      {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!ok) {
          ++stats_.runtime_errors;
          stats_.last_error = err;
          runtime_error_flag_.store(true);
          accepting_ = false;
          stats_.stale_gen_dropped += in_q_.size() + car_done_q_.size();
          inflight_ -= car_done_q_.size();
          in_q_.clear();
          car_done_q_.clear();
          car_done_eof_ = true;
          --inflight_;
          cv_.notify_all();
          return;
        }
        if (item.env.stream_generation < current_gen_) {
          ++stats_.stale_gen_dropped;
          stale_after = true;
        } else {
          prev_stateful_start_ms_ = item.tl.stateful_start_mono_ms;
          prev_stateful_end_ms_ = item.tl.stateful_end_mono_ms;
          if (item.tl.overlapped_with_prev) ++stats_.overlapped_frames;
          ++stats_.published;
        }
        --inflight_;
        cv_.notify_all();
      }
      if (!stale_after) {
        item.tl.publish_mono_ms = now_ms();
        item.tl.e2e_wall_ms = item.tl.publish_mono_ms - item.tl.capture_mono_ms;
        publish_fn_(item.env, fres, item.tl);
      }
    }
  }

  AsyncPipelineConfig cfg_;
  DetectFn detect_fn_;
  StatefulFn stateful_fn_;
  PublishFn publish_fn_;

  mutable std::mutex mtx_;
  std::mutex publish_mtx_;
  std::condition_variable cv_;
  std::atomic<bool> runtime_error_flag_{false};
  bool running_ = false;
  bool accepting_ = false;
  bool car_done_eof_ = false;
  uint64_t current_gen_ = 1;
  size_t inflight_ = 0;
  double prev_stateful_start_ms_ = -1.0, prev_stateful_end_ms_ = -1.0;
  std::deque<EnvelopeT> in_q_;
  std::deque<CarDoneItem> car_done_q_;
  AsyncPipelineStats stats_;

  std::thread car_thread_;
  std::thread stateful_thread_;
};

}  // namespace radar
