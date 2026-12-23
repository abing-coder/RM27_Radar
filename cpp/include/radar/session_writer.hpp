#pragma once

#include <opencv2/core.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

namespace radar {

struct SessionWriterConfig {
  std::string session_dir;
  size_t max_queue = 16;
  bool record_raw = false;
  bool record_overlay = false;
  double video_fps = 25.0;
};

struct SessionFrameRecord {
  int frame_idx = 0;
  int64_t source_frame_idx = -1;
  int64_t capture_time_ns = 0;
  uint64_t stream_generation = 1;
  std::string row_json;
  std::string csv_rows;
  std::string timeline_json;
  cv::Mat raw_frame;
  cv::Mat overlay_frame;
  bool save_snapshot = false;
  std::string snapshot_tag;
};

struct SessionWriterStats {
  uint64_t written_frames = 0;
  uint64_t dropped_frames = 0;
  uint64_t snapshots_saved = 0;
  uint64_t write_errors = 0;
  std::string last_error;
};

class SessionWriter {
 public:
  explicit SessionWriter(SessionWriterConfig cfg);
  ~SessionWriter();

  bool start();
  void enqueue(SessionFrameRecord rec);
  void close(const std::string& manifest_json);
  SessionWriterStats stats() const;
  std::string session_dir() const { return cfg_.session_dir; }

 private:
  void worker_loop();

  SessionWriterConfig cfg_;
  mutable std::mutex mtx_;
  std::condition_variable cv_;
  std::deque<SessionFrameRecord> queue_;
  bool running_ = false;
  bool stopping_ = false;
  SessionWriterStats stats_;
  std::thread worker_;
};

}  // namespace radar
