#include "radar/frame_source.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

#ifdef RADAR_HAS_HIK_MVS
#include <MvCameraControl.h>
#endif

namespace fs = std::filesystem;

namespace radar {

FrameSource::FrameSource(const RadarConfig& cfg) : cfg_(cfg) {
  if (cfg_.camera_mode == "test") {
    if (!cfg_.test_video_path.empty()) {
      std::error_code ec;
      if (!fs::is_regular_file(cfg_.test_video_path, ec) || ec) {
        throw std::runtime_error("Test video file not found or not a regular file: " + cfg_.test_video_path);
      }
      if (fs::file_size(cfg_.test_video_path, ec) == 0 || ec) {
        throw std::runtime_error("Test video file is empty: " + cfg_.test_video_path);
      }
      if (!cap_.open(cfg_.test_video_path)) {
        throw std::runtime_error("Failed to open test video: " + cfg_.test_video_path);
      }
      const double total_frames = cap_.get(cv::CAP_PROP_FRAME_COUNT);
      total_frames_ = (total_frames > 0.0) ? static_cast<int64_t>(total_frames) : 0;
      if (total_frames_ <= 0) {
        cap_.release();
        throw std::runtime_error("Test video has zero readable frames: " + cfg_.test_video_path);
      }
      if (cfg_.test_start_frame < 0 ||
          static_cast<double>(cfg_.test_start_frame) >= static_cast<double>(total_frames_)) {
        cap_.release();
        throw std::runtime_error(
            "Test video start_frame out of range: " + std::to_string(cfg_.test_start_frame) +
            " (total=" + std::to_string(total_frames_) + ")");
      }
      if (cfg_.test_start_frame > 0) {
        const bool seek_ok = cap_.set(cv::CAP_PROP_POS_FRAMES, cfg_.test_start_frame);
        const double actual_pos = cap_.get(cv::CAP_PROP_POS_FRAMES);
        if (!seek_ok || std::abs(actual_pos - static_cast<double>(cfg_.test_start_frame)) > 1.5) {
          cap_.release();
          throw std::runtime_error(
              "Test video seek failed: requested=" + std::to_string(cfg_.test_start_frame) +
              " actual=" + std::to_string(actual_pos));
        }
      }
      double fps = cap_.get(cv::CAP_PROP_FPS);
      media_clock_.set_nominal_fps(fps);
      frame_interval_ms_ = 1000.0 / (media_clock_.effective_fps() * std::max(cfg_.test_playback_speed, 1e-3));
      is_test_video_ = true;
      next_video_src_idx_ = cfg_.test_start_frame;
      video_boundary_reset_ = false;
      mode_desc_ = "test_video:" + cfg_.test_video_path;
      return;
    }
    {
      std::error_code ec;
      if (cfg_.test_img.empty() || !fs::is_regular_file(cfg_.test_img, ec) || ec) {
        throw std::runtime_error("Test image file not found or not a regular file: " + cfg_.test_img);
      }
      if (fs::file_size(cfg_.test_img, ec) == 0 || ec) {
        throw std::runtime_error("Test image file is empty: " + cfg_.test_img);
      }
    }
    static_image_ = cv::imread(cfg_.test_img, cv::IMREAD_COLOR);
    if (static_image_.empty()) {
      throw std::runtime_error("Failed to load test image: " + cfg_.test_img);
    }
    use_static_image_ = true;
    mode_desc_ = "test_image:" + cfg_.test_img;
  } else if (cfg_.camera_mode == "video") {
    if (!cap_.open(0)) {
      throw std::runtime_error("Failed to open USB camera index 0");
    }
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    mode_desc_ = "usb_video:0";
  } else if (cfg_.camera_mode == "hik") {
#ifdef RADAR_HAS_HIK_MVS
    init_hik();
    mode_desc_ = "hik_mvs";
#else
    throw std::runtime_error(
        "Binary built without Hikvision MVS SDK (/opt/MVS not present). Use camera_mode='test' or 'video', or install MVS SDK and rebuild.");
#endif
  } else {
    throw std::runtime_error("Unknown camera_mode: " + cfg_.camera_mode);
  }
}

FrameSource::~FrameSource() {
  if (cap_.isOpened()) cap_.release();
#ifdef RADAR_HAS_HIK_MVS
  close_hik();
#endif
}

bool FrameSource::next_frame(cv::Mat& out_frame) {
  FrameMetadata meta;
  return next_frame(out_frame, meta);
}

bool FrameSource::seek_frame(int64_t target_frame) {
  if (!is_test_video_ || !cap_.isOpened()) return false;
  int64_t clamped = std::max<int64_t>(0, target_frame);
  if (total_frames_ > 0) clamped = std::min<int64_t>(clamped, total_frames_ - 1);
  const bool ok = cap_.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(clamped));
  const double actual_pos = cap_.get(cv::CAP_PROP_POS_FRAMES);
  if (!ok || std::abs(actual_pos - static_cast<double>(clamped)) > 2.5) return false;
  next_video_src_idx_ = clamped;
  video_boundary_reset_ = true;
  has_last_frame_ = false;
  return true;
}

bool FrameSource::reset_stream() {
  if (is_test_video_) return seek_frame(cfg_.test_start_frame);
  ++non_video_generation_;
  static_image_frame_idx_ = 0;
  has_last_frame_ = false;
  return true;
}

void FrameSource::set_static_image_deterministic(bool enabled, double fps) {
  static_image_deterministic_ = enabled;
  const double eff_fps = (std::isfinite(fps) && fps > 0.0) ? fps : 25.0;
  static_image_step_ns_ = std::max<int64_t>(1, static_cast<int64_t>(std::llround(1e9 / eff_fps)));
}

void FrameSource::set_playback_speed(double speed) {
  cfg_.test_playback_speed = std::clamp(speed, 0.1, 16.0);
  if (is_test_video_) {
    frame_interval_ms_ = 1000.0 / (media_clock_.effective_fps() * cfg_.test_playback_speed);
  }
}

std::string FrameSource::source_type() const {
  if (is_test_video_) return "video";
  if (use_static_image_) return "image";
  return cfg_.camera_mode;
}

bool FrameSource::next_frame(cv::Mat& out_frame, FrameMetadata& out_meta) {
  auto fill_meta = [&](const std::string& src, const std::string& domain, const std::string& fallback) {
    int64_t mono_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
    out_meta.source = src;
    out_meta.seq = ++seq_counter_;
    out_meta.capture_time_ns = mono_ns;
    out_meta.clock_domain = domain;
    out_meta.recv_mono_ns = mono_ns;
    out_meta.time_fallback_source = fallback;
    out_meta.stream_generation = non_video_generation_;
  };

  if (use_static_image_) {
    out_frame = static_image_.clone();
    if (static_image_deterministic_) {
      const int64_t mono_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
      out_meta.source = mode_desc_;
      out_meta.seq = ++seq_counter_;
      out_meta.capture_time_ns = static_image_frame_idx_++ * static_image_step_ns_;
      out_meta.clock_domain = "offline_deterministic_image";
      out_meta.recv_mono_ns = mono_ns;
      out_meta.source_frame_idx = -1;
      out_meta.stream_generation = non_video_generation_;
      out_meta.reset_required = false;
      out_meta.media_time_source = "synthetic_fixed_fps";
      out_meta.media_time_fallback_reason = "static_image_deterministic_clock";
      out_meta.time_fallback_source = "static_image_deterministic_clock";
    } else {
      fill_meta(mode_desc_, "steady_mono", "static_image_steady_clock");
      out_meta.media_time_source = "steady_clock";
      out_meta.media_time_fallback_reason = "static_image_steady_clock";
    }
    return true;
  }
#ifdef RADAR_HAS_HIK_MVS
  if (cfg_.camera_mode == "hik") {
    if (!read_hik(out_frame)) return false;
    fill_meta(mode_desc_, "hik_host_mono", "hik_host_clock");
    return true;
  }
#endif
  if (!cap_.isOpened()) return false;

  if (!headless_no_throttle_ && frame_interval_ms_ > 0.0 && has_last_frame_) {
    auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - last_frame_time_).count();
    if (elapsed < frame_interval_ms_) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(static_cast<int>(frame_interval_ms_ - elapsed)));
    }
  }

  bool looped = false;
  if (!cap_.read(out_frame) || out_frame.empty()) {
    if (cfg_.camera_mode == "test" && cfg_.test_loop) {
      cap_.set(cv::CAP_PROP_POS_FRAMES, cfg_.test_start_frame);
      if (!cap_.read(out_frame) || out_frame.empty()) return false;
      next_video_src_idx_ = cfg_.test_start_frame;
      looped = true;
    } else {
      return false;
    }
  }
  last_frame_time_ = std::chrono::steady_clock::now();
  has_last_frame_ = true;
  if (is_test_video_) {
    const double pos_msec = cap_.get(cv::CAP_PROP_POS_MSEC);
    const auto sample = media_clock_.on_frame(next_video_src_idx_, pos_msec, looped || video_boundary_reset_);
    video_boundary_reset_ = false;
    ++next_video_src_idx_;
    const int64_t mono_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
    out_meta.source = mode_desc_;
    out_meta.seq = ++seq_counter_;
    out_meta.capture_time_ns = sample.capture_time_ns;
    out_meta.clock_domain = sample.clock_domain;
    out_meta.recv_mono_ns = mono_ns;
    out_meta.time_fallback_source = sample.media_time_fallback_reason;
    out_meta.source_frame_idx = sample.source_frame_idx;
    out_meta.stream_generation = sample.stream_generation;
    out_meta.reset_required = sample.reset_required;
    out_meta.media_time_source = sample.media_time_source;
    out_meta.media_time_fallback_reason = sample.media_time_fallback_reason;
  } else {
    fill_meta(mode_desc_, "steady_mono", "video_capture_steady_clock");
  }
  return true;
}

#ifdef RADAR_HAS_HIK_MVS
void FrameSource::init_hik() {
  auto fmt_ret = [](int ret) {
    std::ostringstream oss;
    oss << "0x" << std::hex << static_cast<unsigned int>(ret);
    return oss.str();
  };
  auto fail = [&](const std::string& msg) {
    close_hik();
    throw std::runtime_error(msg);
  };

  MV_CC_DEVICE_INFO_LIST dev_list{};
  int ret = MV_CC_EnumDevices(MV_USB_DEVICE | MV_GIGE_DEVICE, &dev_list);
  if (ret != MV_OK || dev_list.nDeviceNum == 0) {
    throw std::runtime_error("No Hikvision camera detected (ret=" + fmt_ret(ret) + ")");
  }
  unsigned int idx = 0;
  if (!cfg_.camera_serial.empty()) {
    bool found = false;
    for (unsigned int i = 0; i < dev_list.nDeviceNum; ++i) {
      auto* info = dev_list.pDeviceInfo[i];
      const char* serial = (info->nTLayerType == MV_USB_DEVICE)
                               ? reinterpret_cast<const char*>(info->SpecialInfo.stUsb3VInfo.chSerialNumber)
                               : reinterpret_cast<const char*>(info->SpecialInfo.stGigEInfo.chSerialNumber);
      if (serial && cfg_.camera_serial == serial) {
        idx = i;
        found = true;
        break;
      }
    }
    if (!found && !cfg_.allow_serial_fallback) {
      throw std::runtime_error("Configured Hikvision camera serial not found: " + cfg_.camera_serial);
    }
  }
  ret = MV_CC_CreateHandle(&hik_handle_, dev_list.pDeviceInfo[idx]);
  if (ret != MV_OK) {
    hik_handle_ = nullptr;
    throw std::runtime_error("MV_CC_CreateHandle failed (ret=" + fmt_ret(ret) + ")");
  }
  ret = MV_CC_OpenDevice(hik_handle_);
  if (ret != MV_OK) fail("MV_CC_OpenDevice failed (ret=" + fmt_ret(ret) + ")");
  ret = MV_CC_SetEnumValue(hik_handle_, "TriggerMode", 0);
  if (ret != MV_OK) fail("MV_CC_SetEnumValue(TriggerMode) failed (ret=" + fmt_ret(ret) + ")");
  ret = MV_CC_SetFloatValue(hik_handle_, "ExposureTime", static_cast<float>(cfg_.camera_exposure_us));
  if (ret != MV_OK) fail("MV_CC_SetFloatValue(ExposureTime) failed (ret=" + fmt_ret(ret) + ")");
  ret = MV_CC_SetFloatValue(hik_handle_, "Gain", static_cast<float>(cfg_.camera_gain));
  if (ret != MV_OK) fail("MV_CC_SetFloatValue(Gain) failed (ret=" + fmt_ret(ret) + ")");
  MVCC_INTVALUE stParam{};
  ret = MV_CC_GetIntValue(hik_handle_, "PayloadSize", &stParam);
  if (ret != MV_OK || stParam.nCurValue == 0) {
    fail("MV_CC_GetIntValue(PayloadSize) failed or returned 0 (ret=" + fmt_ret(ret) + ")");
  }
  hik_payload_size_ = stParam.nCurValue;
  hik_raw_buf_.resize(hik_payload_size_);
  hik_first_frame_logged_ = false;
  hik_consecutive_timeouts_ = 0;
  ret = MV_CC_StartGrabbing(hik_handle_);
  if (ret != MV_OK) fail("MV_CC_StartGrabbing failed (ret=" + fmt_ret(ret) + ")");
}

bool FrameSource::read_hik(cv::Mat& out_frame) {
  MV_FRAME_OUT_INFO_EX stInfo{};
  int ret = MV_CC_GetOneFrameTimeout(hik_handle_, hik_raw_buf_.data(), hik_payload_size_, &stInfo, 1000);
  if (ret != MV_OK) {
    ++hik_consecutive_timeouts_;
    return false;
  }
  if (stInfo.nWidth == 0 || stInfo.nHeight == 0 || stInfo.nFrameLen == 0 ||
      stInfo.nFrameLen > hik_payload_size_) {
    ++hik_consecutive_timeouts_;
    return false;
  }
  hik_consecutive_timeouts_ = 0;
  if (!hik_first_frame_logged_) {
    std::cout << "[HikMVS] First frame " << stInfo.nWidth << "x" << stInfo.nHeight
              << " pixel_type=0x" << std::hex << stInfo.enPixelType << std::dec
              << " len=" << stInfo.nFrameLen << "\n";
    hik_first_frame_logged_ = true;
  }
  const size_t pixels = static_cast<size_t>(stInfo.nWidth) * static_cast<size_t>(stInfo.nHeight);
  if (stInfo.enPixelType == PixelType_Gvsp_BGR8_Packed) {
    if (stInfo.nFrameLen < pixels * 3) return false;
    out_frame = cv::Mat(stInfo.nHeight, stInfo.nWidth, CV_8UC3, hik_raw_buf_.data()).clone();
    return true;
  }
  if (stInfo.enPixelType == PixelType_Gvsp_BayerRG8) {
    if (stInfo.nFrameLen < pixels) return false;
    cv::Mat bayer(stInfo.nHeight, stInfo.nWidth, CV_8UC1, hik_raw_buf_.data());
    cv::cvtColor(bayer, out_frame, cv::COLOR_BayerRG2BGR);
    return true;
  }
  out_frame = cv::Mat(stInfo.nHeight, stInfo.nWidth, CV_8UC3);
  MV_CC_PIXEL_CONVERT_PARAM conv{};
  conv.nWidth = stInfo.nWidth;
  conv.nHeight = stInfo.nHeight;
  conv.pSrcData = hik_raw_buf_.data();
  conv.nSrcDataLen = stInfo.nFrameLen;
  conv.enSrcPixelType = stInfo.enPixelType;
  conv.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
  conv.pDstBuffer = out_frame.data;
  conv.nDstBufferSize = static_cast<unsigned int>(out_frame.total() * out_frame.elemSize());
  return MV_CC_ConvertPixelType(hik_handle_, &conv) == MV_OK;
}

void FrameSource::close_hik() {
  if (hik_handle_) {
    MV_CC_StopGrabbing(hik_handle_);
    MV_CC_CloseDevice(hik_handle_);
    MV_CC_DestroyHandle(hik_handle_);
    hik_handle_ = nullptr;
  }
}
#endif

}  // namespace radar
