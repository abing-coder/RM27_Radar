#include "radar/config.hpp"
#include "radar/frame_source.hpp"

#include <opencv2/core.hpp>

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

#ifdef RADAR_HAS_HIK_MVS
#include <MvCameraControl.h>
#endif

namespace {

bool check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

#ifdef RADAR_HAS_HIK_MVS
MV_CC_DEVICE_INFO make_usb_device(const char* serial) {
  MV_CC_DEVICE_INFO dev{};
  dev.nTLayerType = MV_USB_DEVICE;
  std::strncpy(reinterpret_cast<char*>(dev.SpecialInfo.stUsb3VInfo.chSerialNumber),
               serial, sizeof(dev.SpecialInfo.stUsb3VInfo.chSerialNumber) - 1);
  return dev;
}

void reset_mock() {
  mock_mvs_state() = MockMvsState{};
}

int test_mock_hik_failures_and_recovery() {
  bool ok = true;
  radar::RadarConfig cfg;
  cfg.camera_mode = "hik";
  cfg.camera_serial = "SN_TARGET";
  cfg.allow_serial_fallback = false;
  cfg.camera_exposure_us = 12345.0;
  cfg.camera_gain = 8.5;

  // 1. No device
  reset_mock();
  bool threw = false;
  try {
    radar::FrameSource src(cfg);
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("No Hikvision camera") != std::string::npos;
  }
  ok &= check(threw, "no device throws explicit error");

  // 2. Wrong serial must never fall back to device 0
  reset_mock();
  mock_mvs_state().devices = {make_usb_device("SN_WRONG")};
  threw = false;
  try {
    radar::FrameSource src(cfg);
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("SN_TARGET") != std::string::npos;
  }
  ok &= check(threw && mock_mvs_state().opened_idx == -1, "wrong serial refused without falling back to device 0");

  // 3. SDK setter failures must throw and clean up handle
  for (int which = 0; which < 5; ++which) {
    reset_mock();
    mock_mvs_state().devices = {make_usb_device("SN_TARGET")};
    if (which == 0) mock_mvs_state().set_enum_ret = MV_E_PARAMETER;
    if (which == 1) mock_mvs_state().set_exposure_ret = MV_E_PARAMETER;
    if (which == 2) mock_mvs_state().set_gain_ret = MV_E_PARAMETER;
    if (which == 3) mock_mvs_state().get_payload_ret = MV_E_PARAMETER;
    if (which == 4) mock_mvs_state().start_grab_ret = MV_E_HANDLE;
    threw = false;
    try {
      radar::FrameSource src(cfg);
    } catch (const std::exception&) {
      threw = true;
    }
    ok &= check(threw && mock_mvs_state().destroy_count == 1 && !mock_mvs_state().handle_open,
                "SDK failure " + std::to_string(which) + " throws and cleans up handle");
  }

  // 4. Zero PayloadSize rejected
  reset_mock();
  mock_mvs_state().devices = {make_usb_device("SN_TARGET")};
  mock_mvs_state().payload_size = 0;
  threw = false;
  try {
    radar::FrameSource src(cfg);
  } catch (const std::exception&) {
    threw = true;
  }
  ok &= check(threw && mock_mvs_state().destroy_count == 1, "zero payload size rejected cleanly");

  // 5. Exact serial match (index 1), parameter application, zero-size guard, timeout & recovery
  reset_mock();
  mock_mvs_state().devices = {make_usb_device("SN_OTHER"), make_usb_device("SN_TARGET")};
  mock_mvs_state().payload_size = 16 * 12 * 3;
  int call_n = 0;
  mock_mvs_state().frame_fn = [&](unsigned char* buf, unsigned int buf_size, MV_FRAME_OUT_INFO_EX* info, unsigned int) -> int {
    ++call_n;
    if (call_n == 1) {
      info->nWidth = 0;
      info->nHeight = 12;
      info->enPixelType = PixelType_Gvsp_BGR8_Packed;
      info->nFrameLen = 0;
      return MV_OK;
    }
    if (call_n == 2) return MV_E_NODATA;
    if (call_n == 3) {
      info->nWidth = 16;
      info->nHeight = 12;
      info->enPixelType = PixelType_Gvsp_BGR8_Packed;
      info->nFrameLen = 16 * 12 * 3;
      std::memset(buf, 42, std::min(buf_size, info->nFrameLen));
      return MV_OK;
    }
    info->nWidth = 16;
    info->nHeight = 12;
    info->enPixelType = PixelType_Gvsp_BayerRG8;
    info->nFrameLen = 16 * 12;
    std::memset(buf, 100, std::min(buf_size, info->nFrameLen));
    return MV_OK;
  };

  {
    radar::FrameSource src(cfg);
    ok &= check(mock_mvs_state().opened_idx == 1, "opens exact matched serial index 1");
    ok &= check(mock_mvs_state().trigger_mode == 0, "TriggerMode set to 0");
    ok &= check(std::abs(mock_mvs_state().exposure - 12345.0f) < 0.1f, "ExposureTime applied");
    ok &= check(std::abs(mock_mvs_state().gain - 8.5f) < 0.01f, "Gain applied");

    cv::Mat frm;
    radar::FrameMetadata meta;
    ok &= check(!src.next_frame(frm, meta), "zero-width frame rejected");
    ok &= check(!src.next_frame(frm, meta), "transient timeout returns false");
    ok &= check(src.next_frame(frm, meta) && frm.cols == 16 && frm.rows == 12 && frm.at<cv::Vec3b>(0, 0)[0] == 42,
                "recovers cleanly with valid BGR8 frame");
    ok &= check(src.next_frame(frm, meta) && frm.cols == 16 && frm.rows == 12 && frm.channels() == 3,
                "decodes BayerRG8 frame");
  }
  ok &= check(mock_mvs_state().destroy_count == 1 && !mock_mvs_state().handle_open, "destructor closes handle cleanly");
  return ok ? 0 : 1;
}
#else
int test_hik_disabled_rejects_cleanly() {
  radar::RadarConfig cfg;
  cfg.camera_mode = "hik";
  bool threw = false;
  try {
    radar::FrameSource src(cfg);
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("MVS SDK") != std::string::npos;
  }
  return check(threw, "non-MVS build rejects camera_mode=hik with explicit MVS SDK error") ? 0 : 1;
}
#endif

}  // namespace

int main() {
#ifdef RADAR_HAS_HIK_MVS
  return test_mock_hik_failures_and_recovery();
#else
  return test_hik_disabled_rejects_cleanly();
#endif
}
