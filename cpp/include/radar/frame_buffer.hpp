#pragma once

#include "radar/types.hpp"

#include <opencv2/core.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>

namespace radar {

struct LatestFrameItem {
  cv::Mat frame;
  FrameMetadata meta;
};

/**
 * Consumer-group latest-frame hub inspired by HKUST ENTERPRIZE hik.py
 * RingBuffer, upgraded to strict monotonic uint64_t sequence comparison so
 * buffer wrap never aliases a stale slot as a new frame.
 */
class LatestFrameHub {
 public:
  void register_consumer(const std::string& group_id) {
    std::lock_guard<std::mutex> lk(mu_);
    consumer_last_seq_.emplace(group_id, 0);
  }

  uint64_t push(cv::Mat frame, FrameMetadata meta) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) return current_seq_;
    if (meta.seq <= current_seq_) {
      meta.seq = current_seq_ + 1;
    }
    current_seq_ = meta.seq;
    latest_.frame = std::move(frame);
    latest_.meta = std::move(meta);
    disconnected_ = false;
    cv_.notify_all();
    return current_seq_;
  }

  bool get_latest(const std::string& group_id, LatestFrameItem& out, int timeout_ms = 100) {
    std::unique_lock<std::mutex> lk(mu_);
    if (consumer_last_seq_.find(group_id) == consumer_last_seq_.end()) {
      consumer_last_seq_[group_id] = 0;
    }
    auto ready = [&]() {
      return closed_ || (!disconnected_ && current_seq_ > consumer_last_seq_[group_id]);
    };
    if (!ready()) {
      if (timeout_ms <= 0) return false;
      cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    if (!disconnected_ && current_seq_ > consumer_last_seq_[group_id]) {
      consumer_last_seq_[group_id] = current_seq_;
      out.frame = latest_.frame.clone();
      out.meta = latest_.meta;
      return true;
    }
    return false;
  }

  void mark_disconnected() {
    std::lock_guard<std::mutex> lk(mu_);
    disconnected_ = true;
    cv_.notify_all();
  }

  void close() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    cv_.notify_all();
  }

  bool is_closed() const {
    std::lock_guard<std::mutex> lk(mu_);
    return closed_;
  }

  bool is_disconnected() const {
    std::lock_guard<std::mutex> lk(mu_);
    return disconnected_;
  }

  uint64_t current_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return current_seq_;
  }

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  LatestFrameItem latest_;
  uint64_t current_seq_ = 0;
  bool disconnected_ = false;
  bool closed_ = false;
  std::map<std::string, uint64_t> consumer_last_seq_;
};

/**
 * Bounded queue for video recording so heavy I/O never backs up inference,
 * tracking exact drop counts and draining cleanly on EOF.
 */
class BoundedFrameQueue {
 public:
  explicit BoundedFrameQueue(size_t capacity = 4) : capacity_(capacity > 0 ? capacity : 1) {}

  bool push(LatestFrameItem item) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) return false;
    if (queue_.size() >= capacity_) {
      ++dropped_;
      return false;
    }
    queue_.push_back(std::move(item));
    cv_.notify_one();
    return true;
  }

  bool pop(LatestFrameItem& out, int timeout_ms = 100) {
    std::unique_lock<std::mutex> lk(mu_);
    auto ready = [&]() { return !queue_.empty() || closed_; };
    if (!ready()) {
      if (timeout_ms <= 0) return false;
      cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    if (queue_.empty()) return false;
    out = std::move(queue_.front());
    queue_.pop_front();
    return true;
  }

  void close() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    cv_.notify_all();
  }

  uint64_t dropped_frames() const {
    std::lock_guard<std::mutex> lk(mu_);
    return dropped_;
  }

  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
  }

 private:
  size_t capacity_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<LatestFrameItem> queue_;
  uint64_t dropped_ = 0;
  bool closed_ = false;
};

}  // namespace radar
