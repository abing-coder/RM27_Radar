#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define MV_OK 0
#define MV_E_HANDLE (-2147483648)
#define MV_E_NODATA (-2147483641)
#define MV_E_PARAMETER (-2147483640)
#define MV_USB_DEVICE 4
#define MV_GIGE_DEVICE 1

#define PixelType_Gvsp_BGR8_Packed 0x02180015
#define PixelType_Gvsp_BayerRG8 0x01080009

struct MV_USB3_DEVICE_INFO {
  unsigned char chSerialNumber[64];
};

struct MV_GIGE_DEVICE_INFO {
  unsigned char chSerialNumber[16];
};

struct MV_CC_DEVICE_INFO {
  unsigned int nTLayerType = 0;
  union {
    MV_USB3_DEVICE_INFO stUsb3VInfo;
    MV_GIGE_DEVICE_INFO stGigEInfo;
  } SpecialInfo{};
};

struct MV_CC_DEVICE_INFO_LIST {
  unsigned int nDeviceNum = 0;
  MV_CC_DEVICE_INFO* pDeviceInfo[16]{};
};

struct MVCC_INTVALUE {
  unsigned int nCurValue = 0;
};

struct MV_FRAME_OUT_INFO_EX {
  unsigned short nWidth = 0;
  unsigned short nHeight = 0;
  int enPixelType = PixelType_Gvsp_BGR8_Packed;
  unsigned int nFrameLen = 0;
};

struct MV_CC_PIXEL_CONVERT_PARAM {
  unsigned short nWidth = 0;
  unsigned short nHeight = 0;
  unsigned char* pSrcData = nullptr;
  unsigned int nSrcDataLen = 0;
  int enSrcPixelType = 0;
  int enDstPixelType = 0;
  unsigned char* pDstBuffer = nullptr;
  unsigned int nDstBufferSize = 0;
};

struct MockMvsState {
  int enum_ret = MV_OK;
  std::vector<MV_CC_DEVICE_INFO> devices;
  int create_ret = MV_OK;
  int open_ret = MV_OK;
  int set_enum_ret = MV_OK;
  int set_exposure_ret = MV_OK;
  int set_gain_ret = MV_OK;
  int get_payload_ret = MV_OK;
  unsigned int payload_size = 64 * 48 * 3;
  int start_grab_ret = MV_OK;
  int opened_idx = -1;
  unsigned int trigger_mode = 99;
  float exposure = -1.0f;
  float gain = -1.0f;
  bool handle_open = false;
  bool grabbing = false;
  int destroy_count = 0;
  int close_count = 0;
  int stop_count = 0;
  std::function<int(unsigned char*, unsigned int, MV_FRAME_OUT_INFO_EX*, unsigned int)> frame_fn;
};

inline MockMvsState& mock_mvs_state() {
  static MockMvsState st;
  return st;
}

inline int MV_CC_EnumDevices(unsigned int, MV_CC_DEVICE_INFO_LIST* list) {
  auto& st = mock_mvs_state();
  if (st.enum_ret != MV_OK) return st.enum_ret;
  list->nDeviceNum = static_cast<unsigned int>(st.devices.size());
  for (size_t i = 0; i < st.devices.size() && i < 16; ++i) {
    list->pDeviceInfo[i] = &st.devices[i];
  }
  return MV_OK;
}

inline int MV_CC_CreateHandle(void** handle, MV_CC_DEVICE_INFO* info) {
  auto& st = mock_mvs_state();
  if (st.create_ret != MV_OK) return st.create_ret;
  st.opened_idx = -1;
  for (size_t i = 0; i < st.devices.size(); ++i) {
    if (&st.devices[i] == info) st.opened_idx = static_cast<int>(i);
  }
  *handle = reinterpret_cast<void*>(0x1234);
  return MV_OK;
}

inline int MV_CC_OpenDevice(void*) {
  auto& st = mock_mvs_state();
  if (st.open_ret != MV_OK) return st.open_ret;
  st.handle_open = true;
  return MV_OK;
}

inline int MV_CC_SetEnumValue(void*, const char* key, unsigned int val) {
  auto& st = mock_mvs_state();
  if (st.set_enum_ret != MV_OK) return st.set_enum_ret;
  if (std::string(key) == "TriggerMode") st.trigger_mode = val;
  return MV_OK;
}

inline int MV_CC_SetFloatValue(void*, const char* key, float val) {
  auto& st = mock_mvs_state();
  if (std::string(key) == "ExposureTime") {
    if (st.set_exposure_ret != MV_OK) return st.set_exposure_ret;
    st.exposure = val;
  } else if (std::string(key) == "Gain") {
    if (st.set_gain_ret != MV_OK) return st.set_gain_ret;
    st.gain = val;
  }
  return MV_OK;
}

inline int MV_CC_GetIntValue(void*, const char* key, MVCC_INTVALUE* out) {
  auto& st = mock_mvs_state();
  if (st.get_payload_ret != MV_OK) return st.get_payload_ret;
  if (std::string(key) == "PayloadSize") out->nCurValue = st.payload_size;
  return MV_OK;
}

inline int MV_CC_StartGrabbing(void*) {
  auto& st = mock_mvs_state();
  if (st.start_grab_ret != MV_OK) return st.start_grab_ret;
  st.grabbing = true;
  return MV_OK;
}

inline int MV_CC_GetOneFrameTimeout(void*, unsigned char* buf, unsigned int buf_size,
                                    MV_FRAME_OUT_INFO_EX* info, unsigned int timeout_ms) {
  auto& st = mock_mvs_state();
  if (!st.frame_fn) return MV_E_NODATA;
  return st.frame_fn(buf, buf_size, info, timeout_ms);
}

inline int MV_CC_ConvertPixelType(void*, MV_CC_PIXEL_CONVERT_PARAM*) {
  return MV_OK;
}

inline int MV_CC_StopGrabbing(void*) {
  auto& st = mock_mvs_state();
  st.grabbing = false;
  ++st.stop_count;
  return MV_OK;
}

inline int MV_CC_CloseDevice(void*) {
  auto& st = mock_mvs_state();
  st.handle_open = false;
  ++st.close_count;
  return MV_OK;
}

inline int MV_CC_DestroyHandle(void*) {
  auto& st = mock_mvs_state();
  ++st.destroy_count;
  return MV_OK;
}
