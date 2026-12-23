#pragma once

#include "radar/ov_runtime.hpp"
#include "radar/types.hpp"

#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>

#include <array>
#include <condition_variable>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace radar {

struct RoiTransform {
  int track_id = -1;
  Box crop_box;
  float scale = 1.0f;
  float pad_x = 0.0f;
  float pad_y = 0.0f;

  Box tile_box_to_image(const Box& tile_box) const {
    return Box{
        (tile_box.x1 - pad_x) / scale + crop_box.x1,
        (tile_box.y1 - pad_y) / scale + crop_box.y1,
        (tile_box.x2 - pad_x) / scale + crop_box.x1,
        (tile_box.y2 - pad_y) / scale + crop_box.y1,
    };
  }
};

class OpenVinoCarDetector {
 public:
  OpenVinoCarDetector(ov::Core& core,
                       const std::string& model_path,
                       int input_w,
                       int input_h,
                       const std::string& device = "CPU",
                       const std::string& fallback_yaml = "configs/car.yaml",
                       bool strict_device = false,
                       const std::string& cache_root = "");

  std::vector<CarDetection> detect(const cv::Mat& frame,
                                   float conf_thres,
                                   float iou_thres,
                                   int max_det);

  const std::vector<std::string>& class_names() const { return class_names_; }
  const std::string& resolved_device() const { return resolved_device_; }
  const std::string& loaded_yaml_path() const { return loaded_yaml_path_; }
  const std::vector<size_t>& output_shape() const { return output_shape_; }
  const DeviceCompileReport& compile_report() const { return compile_report_; }
  void set_same_device_contention(bool v) { compile_report_.same_device_contention = v; }

 private:
  ov::Core& core_;
  ov::CompiledModel compiled_;
  static constexpr size_t kCarSlots = 2;
  std::array<ov::InferRequest, kCarSlots> requests_;
  std::array<ov::Tensor, kCarSlots> input_tensors_;
  std::array<bool, kCarSlots> slot_busy_{false, false};
  std::mutex slot_mtx_;
  std::condition_variable slot_cv_;
  int input_w_ = 640;
  int input_h_ = 640;
  std::string resolved_device_;
  std::string loaded_yaml_path_;
  std::vector<size_t> output_shape_;
  std::vector<std::string> class_names_;
  DeviceCompileReport compile_report_;
};

class OpenVinoArmorAsyncDetector {
 public:
  OpenVinoArmorAsyncDetector(ov::Core& core,
                              const std::string& model_path,
                              int roi_size,
                              const std::string& device = "CPU",
                              size_t pool_size = 16,
                              const std::string& fallback_yaml = "configs/armor.yaml",
                              bool strict_device = false,
                              const std::string& cache_root = "");

  std::vector<std::vector<ArmorDetection>> detect_rois_async(
      const cv::Mat& frame,
      const std::vector<std::pair<int, Box>>& track_boxes,
      float margin_ratio,
      float conf_thres,
      float iou_thres,
      int max_det,
      std::vector<RoiTransform>& out_transforms,
      bool drain_all = false);

  const std::vector<std::string>& class_names() const { return class_names_; }
  const std::string& resolved_device() const { return resolved_device_; }
  const std::string& loaded_yaml_path() const { return loaded_yaml_path_; }
  const std::vector<size_t>& output_shape() const { return output_shape_; }
  size_t pool_size() const { return requests_.size(); }
  const DeviceCompileReport& compile_report() const { return compile_report_; }
  void set_same_device_contention(bool v) { compile_report_.same_device_contention = v; }

 private:
  ov::Core& core_;
  ov::CompiledModel compiled_;
  std::vector<ov::InferRequest> requests_;
  std::vector<ov::Tensor> input_tensors_;
  int roi_size_ = 320;
  std::string resolved_device_;
  std::string loaded_yaml_path_;
  std::vector<size_t> output_shape_;
  std::vector<std::string> class_names_;
  DeviceCompileReport compile_report_;
};

}  // namespace radar
