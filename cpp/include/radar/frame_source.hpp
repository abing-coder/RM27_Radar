#pragma once

#include "radar/config.hpp"
#include "radar/media_clock.hpp"
#include "radar/types.hpp"

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cstdint>
#include <string>

namespace radar {

class FrameSource {
 public:
  explicit FrameSource(const RadarConfig& cfg);
  ~FrameSource();

  /// Reads the next frame and immutable capture metadata. Returns false on permanent end/failure.
  bool next_frame(cv::Mat& out_frame, FrameMetadata& out_meta);
  bool next_frame(cv::Mat& out_frame);
  void set_headless_no_throttle(bool enabled) { headless_no_throttle_ = enabled; }
  const std::string& mode_description() const { return mode_desc_; }

 private:
  RadarConfig cfg_;
  std::string mode_desc_;
  bool use_static_image_ = false;
  cv::Mat static_image_;
  cv::VideoCapture cap_;
  double frame_interval_ms_ = 0.0;
  std::chrono::steady_clock::time_point last_frame_time_;
  bool has_last_frame_ = false;
  bool headless_no_throttle_ = false;
  bool is_test_video_ = false;
  int64_t next_video_src_idx_ = 0;
  bool video_boundary_reset_ = false;
  VideoMediaClock media_clock_;
  uint64_t seq_counter_ = 0;

#ifdef RADAR_HAS_HIK_MVS
  void* hik_handle_ = nullptr;
  unsigned int hik_payload_size_ = 0;
  std::vector<unsigned char> hik_raw_buf_;
  void init_hik();
  bool read_hik(cv::Mat& out_frame);
  void close_hik();
#endif
};

}  // namespace radar
