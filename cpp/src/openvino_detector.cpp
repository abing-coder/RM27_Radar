#include "radar/openvino_detector.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace radar {

namespace {

std::string resolve_xml_path(const std::string& model_path) {
  fs::path p(model_path);
  if (fs::is_regular_file(p) && p.extension() == ".xml") {
    return p.string();
  }
  if (fs::is_directory(p)) {
    for (const auto& entry : fs::directory_iterator(p)) {
      if (entry.is_regular_file() && entry.path().extension() == ".xml") {
        return entry.path().string();
      }
    }
  }
  throw std::runtime_error("OpenVINO .xml model not found at: " + model_path);
}

std::vector<std::string> load_class_names(const fs::path& xml_path,
                                         const std::string& fallback_yaml,
                                         std::string* out_loaded_yaml = nullptr) {
  auto try_yaml = [](const fs::path& ypath) -> std::vector<std::string> {
    if (!fs::is_regular_file(ypath)) return {};
    YAML::Node doc = YAML::LoadFile(ypath.string());
    auto names = doc["names"];
    if (!names) return {};
    std::vector<std::string> out;
    if (names.IsSequence()) {
      for (const auto& item : names) out.push_back(item.as<std::string>());
    } else if (names.IsMap()) {
      std::vector<std::pair<int, std::string>> pairs;
      for (const auto& kv : names) {
        pairs.emplace_back(kv.first.as<int>(), kv.second.as<std::string>());
      }
      std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (const auto& p : pairs) out.push_back(p.second);
    }
    return out;
  };

  fs::path meta_yaml = xml_path;
  meta_yaml.replace_extension(".yaml");
  auto names = try_yaml(meta_yaml);
  if (!names.empty()) {
    if (out_loaded_yaml) *out_loaded_yaml = meta_yaml.string();
    return names;
  }
  names = try_yaml(fs::path(fallback_yaml));
  if (!names.empty() && out_loaded_yaml) {
    *out_loaded_yaml = fallback_yaml;
  }
  return names;
}

std::string upper_trim(std::string s) {
  std::string out;
  for (unsigned char c : s) {
    if (!std::isspace(c)) out.push_back(static_cast<char>(std::toupper(c)));
  }
  return out.empty() ? "CPU" : out;
}

std::vector<std::string> device_fallback_chain(const std::string& requested_device) {
  std::string dev = upper_trim(requested_device);
  if (dev == "NPU") return {"NPU", "GPU", "CPU"};
  if (dev == "CPU") return {"CPU"};
  return {dev, "CPU"};
}

ov::CompiledModel compile_with_fallback(ov::Core& core,
                                        const std::shared_ptr<ov::Model>& model,
                                        const std::string& requested_device,
                                        ov::hint::PerformanceMode mode,
                                        std::string& out_resolved_device) {
  auto candidates = device_fallback_chain(requested_device);
  std::string last_err;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const std::string& dev = candidates[i];
    try {
      if (dev == "CPU" && mode == ov::hint::PerformanceMode::LATENCY) {
        try {
          auto compiled = core.compile_model(
              model, dev,
              ov::hint::performance_mode(mode),
              ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::PCORE_ONLY));
          out_resolved_device = dev;
          return compiled;
        } catch (const std::exception&) {
          // Fall through to plain CPU LATENCY if scheduling_core_type is unsupported.
        }
      }
      auto compiled = core.compile_model(model, dev, ov::hint::performance_mode(mode));
      out_resolved_device = dev;
      return compiled;
    } catch (const std::exception& e) {
      last_err = e.what();
      if (i + 1 < candidates.size()) {
        std::cerr << "[OpenVINO] Device " << dev << " unavailable (" << last_err
                  << "), falling back to " << candidates[i + 1] << "\n";
      }
    }
  }
  throw std::runtime_error("Failed to compile OpenVINO model on " + requested_device + ": " + last_err);
}

void apply_bgr_u8_preprocess(std::shared_ptr<ov::Model>& model) {
  ov::preprocess::PrePostProcessor ppp(model);
  ppp.input().tensor()
      .set_element_type(ov::element::u8)
      .set_layout("NHWC")
      .set_color_format(ov::preprocess::ColorFormat::BGR);
  ppp.input().preprocess()
      .convert_element_type(ov::element::f32)
      .convert_color(ov::preprocess::ColorFormat::RGB)
      .scale(255.0f);
  ppp.input().model().set_layout("NCHW");
  model = ppp.build();
}

struct LetterboxMeta {
  float scale = 1.0f;
  int pad_w = 0;
  int pad_h = 0;
};

LetterboxMeta letterbox_bgr_to_nhwc_u8(const cv::Mat& src,
                                       int target_w,
                                       int target_h,
                                       std::uint8_t* dst_nhwc) {
  float r = std::min(static_cast<float>(target_w) / static_cast<float>(src.cols),
                     static_cast<float>(target_h) / static_cast<float>(src.rows));
  int new_w = std::max(1, static_cast<int>(std::round(src.cols * r)));
  int new_h = std::max(1, static_cast<int>(std::round(src.rows * r)));
  new_w = std::min(new_w, target_w);
  new_h = std::min(new_h, target_h);
  int dw = target_w - new_w;
  int dh = target_h - new_h;
  int left = dw / 2;
  int top = dh / 2;
  int right = dw - left;
  int bottom = dh - top;

  cv::Mat dst(target_h, target_w, CV_8UC3, dst_nhwc);
  const cv::Scalar pad_color(114, 114, 114);
  if (top > 0) dst(cv::Rect(0, 0, target_w, top)).setTo(pad_color);
  if (bottom > 0) dst(cv::Rect(0, top + new_h, target_w, bottom)).setTo(pad_color);
  if (left > 0) dst(cv::Rect(0, top, left, new_h)).setTo(pad_color);
  if (right > 0) dst(cv::Rect(left + new_w, top, right, new_h)).setTo(pad_color);

  cv::Mat roi = dst(cv::Rect(left, top, new_w, new_h));
  if (src.cols != new_w || src.rows != new_h) {
    cv::resize(src, roi, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
  } else {
    src.copyTo(roi);
  }

  return LetterboxMeta{r, left, top};
}

struct RawDet {
  int class_id = 0;
  float conf = 0.0f;
  Box box;
  std::vector<std::pair<int, float>> top_k_classes;
};

std::vector<RawDet> decode_and_nms(const float* data,
                                   int rows,
                                   int cols,
                                   float conf_thres,
                                   float iou_thres,
                                   int max_det,
                                   const LetterboxMeta& lb,
                                   int orig_w,
                                   int orig_h) {
  const int num_classes = cols - 5;
  if (num_classes <= 0) return {};

  // Group per class to match YOLOv5 non_max_suppression(..., agnostic=False)
  std::vector<std::vector<cv::Rect2d>> class_boxes(num_classes);
  std::vector<std::vector<float>> class_scores(num_classes);
  std::vector<std::vector<std::vector<std::pair<int, float>>>> class_top_k(num_classes);

  for (int i = 0; i < rows; ++i) {
    const float* row = data + i * cols;
    float obj = row[4];
    if (obj <= conf_thres) continue;

    int best_cls = 0;
    float best_cls_prob = row[5];
    for (int c = 1; c < num_classes; ++c) {
      if (row[5 + c] > best_cls_prob) {
        best_cls_prob = row[5 + c];
        best_cls = c;
      }
    }
    float score = obj * best_cls_prob;
    if (score <= conf_thres) continue;

    float cx = row[0];
    float cy = row[1];
    float w = row[2];
    float h = row[3];
    float x1 = ((cx - 0.5f * w) - static_cast<float>(lb.pad_w)) / lb.scale;
    float y1 = ((cy - 0.5f * h) - static_cast<float>(lb.pad_h)) / lb.scale;
    float x2 = ((cx + 0.5f * w) - static_cast<float>(lb.pad_w)) / lb.scale;
    float y2 = ((cy + 0.5f * h) - static_cast<float>(lb.pad_h)) / lb.scale;

    x1 = std::clamp(x1, 0.0f, static_cast<float>(orig_w));
    y1 = std::clamp(y1, 0.0f, static_cast<float>(orig_h));
    x2 = std::clamp(x2, 0.0f, static_cast<float>(orig_w));
    y2 = std::clamp(y2, 0.0f, static_cast<float>(orig_h));
    if (x2 <= x1 || y2 <= y1) continue;

    std::vector<std::pair<int, float>> topk;
    topk.reserve(num_classes);
    for (int c = 0; c < num_classes; ++c) {
      topk.emplace_back(c, obj * row[5 + c]);
    }
    const size_t keep_k = std::min<size_t>(3, topk.size());
    std::partial_sort(topk.begin(), topk.begin() + keep_k, topk.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
    topk.resize(keep_k);

    class_boxes[best_cls].emplace_back(x1, y1, x2 - x1, y2 - y1);
    class_scores[best_cls].push_back(score);
    class_top_k[best_cls].push_back(std::move(topk));
  }

  std::vector<RawDet> all_kept;
  for (int c = 0; c < num_classes; ++c) {
    if (class_boxes[c].empty()) continue;
    std::vector<int> indices;
    cv::dnn::NMSBoxes(class_boxes[c], class_scores[c], conf_thres, iou_thres, indices);
    for (int idx : indices) {
      const auto& r = class_boxes[c][idx];
      RawDet det;
      det.class_id = c;
      det.conf = class_scores[c][idx];
      det.box = Box{
          static_cast<float>(r.x),
          static_cast<float>(r.y),
          static_cast<float>(r.x + r.width),
          static_cast<float>(r.y + r.height),
      };
      det.top_k_classes = class_top_k[c][idx];
      all_kept.push_back(std::move(det));
    }
  }

  std::sort(all_kept.begin(), all_kept.end(),
            [](const RawDet& a, const RawDet& b) { return a.conf > b.conf; });
  if (static_cast<int>(all_kept.size()) > max_det) {
    all_kept.resize(max_det);
  }
  return all_kept;
}

}  // namespace

OpenVinoCarDetector::OpenVinoCarDetector(ov::Core& core,
                                         const std::string& model_path,
                                         int input_w,
                                         int input_h,
                                         const std::string& device,
                                         const std::string& fallback_yaml)
    : core_(core), input_w_(input_w), input_h_(input_h) {
  std::string xml = resolve_xml_path(model_path);
  class_names_ = load_class_names(xml, fallback_yaml, &loaded_yaml_path_);
  auto model = core_.read_model(xml);
  apply_bgr_u8_preprocess(model);
  compiled_ = compile_with_fallback(core_, model, device, ov::hint::PerformanceMode::LATENCY, resolved_device_);
  request_ = compiled_.create_infer_request();
  input_tensor_ = ov::Tensor(ov::element::u8, {1, static_cast<size_t>(input_h_), static_cast<size_t>(input_w_), 3});
  std::cout << "[OpenVINO] Car detector ready on " << resolved_device_ << "\n";

  // Warmup once
  std::fill_n(input_tensor_.data<std::uint8_t>(), input_tensor_.get_size(), static_cast<std::uint8_t>(0));
  request_.set_input_tensor(input_tensor_);
  request_.infer();
  {
    auto sh = request_.get_output_tensor(0).get_shape();
    output_shape_.assign(sh.begin(), sh.end());
  }
}

std::vector<CarDetection> OpenVinoCarDetector::detect(const cv::Mat& frame,
                                                      float conf_thres,
                                                      float iou_thres,
                                                      int max_det) {
  if (frame.empty()) return {};
  LetterboxMeta lb = letterbox_bgr_to_nhwc_u8(frame, input_w_, input_h_, input_tensor_.data<std::uint8_t>());
  request_.set_input_tensor(input_tensor_);
  request_.infer();
  ov::Tensor out = request_.get_output_tensor(0);
  auto shape = out.get_shape();
  auto kept = decode_and_nms(out.data<const float>(),
                             static_cast<int>(shape[1]),
                             static_cast<int>(shape[2]),
                             conf_thres, iou_thres, max_det,
                             lb, frame.cols, frame.rows);

  std::vector<CarDetection> result;
  for (const auto& det : kept) {
    std::string cname = (det.class_id < static_cast<int>(class_names_.size()))
                            ? class_names_[det.class_id]
                            : "";
    if (cname == "car") {
      result.push_back(CarDetection{det.box, det.conf});
    }
  }
  return result;
}

OpenVinoArmorAsyncDetector::OpenVinoArmorAsyncDetector(ov::Core& core,
                                                       const std::string& model_path,
                                                       int roi_size,
                                                       const std::string& device,
                                                       size_t pool_size,
                                                       const std::string& fallback_yaml)
    : core_(core), roi_size_(roi_size) {
  std::string xml = resolve_xml_path(model_path);
  class_names_ = load_class_names(xml, fallback_yaml, &loaded_yaml_path_);
  auto model = core_.read_model(xml);
  // Reshape dynamic batch to static batch=1 so THROUGHPUT multi-stream async requests run in parallel
  model->reshape({1, 3, static_cast<int64_t>(roi_size_), static_cast<int64_t>(roi_size_)});
  apply_bgr_u8_preprocess(model);
  compiled_ = compile_with_fallback(core_, model, device, ov::hint::PerformanceMode::THROUGHPUT, resolved_device_);
  std::cout << "[OpenVINO] Armor async detector ready on " << resolved_device_ << "\n";

  requests_.reserve(pool_size);
  input_tensors_.reserve(pool_size);
  for (size_t i = 0; i < pool_size; ++i) {
    requests_.push_back(compiled_.create_infer_request());
    input_tensors_.emplace_back(
        ov::element::u8,
        ov::Shape{1, static_cast<size_t>(roi_size_), static_cast<size_t>(roi_size_), 3});
  }

  // Warmup first request
  std::fill_n(input_tensors_[0].data<std::uint8_t>(), input_tensors_[0].get_size(), static_cast<std::uint8_t>(0));
  requests_[0].set_input_tensor(input_tensors_[0]);
  requests_[0].infer();
  {
    auto sh = requests_[0].get_output_tensor(0).get_shape();
    output_shape_.assign(sh.begin(), sh.end());
    std::cout << "[OpenVINO] Armor meta=" << (loaded_yaml_path_.empty() ? "none" : loaded_yaml_path_)
              << " | classes=" << class_names_.size()
              << " | idx5=" << (class_names_.size() > 5 ? class_names_[5] : "n/a")
              << " | idx11=" << (class_names_.size() > 11 ? class_names_[11] : "n/a")
              << " | shape=[";
    for (size_t si = 0; si < output_shape_.size(); ++si) {
      std::cout << output_shape_[si] << (si + 1 < output_shape_.size() ? "," : "");
    }
    std::cout << "]\n";
  }
}

std::vector<std::vector<ArmorDetection>> OpenVinoArmorAsyncDetector::detect_rois_async(
    const cv::Mat& frame,
    const std::vector<std::pair<int, Box>>& track_boxes,
    float margin_ratio,
    float conf_thres,
    float iou_thres,
    int max_det,
    std::vector<RoiTransform>& out_transforms) {
  out_transforms.clear();
  std::vector<std::vector<ArmorDetection>> grouped;
  if (frame.empty() || track_boxes.empty()) return grouped;

  const size_t n_rois = std::min(track_boxes.size(), requests_.size());
  out_transforms.reserve(n_rois);
  grouped.resize(n_rois);

  std::vector<LetterboxMeta> lb_metas(n_rois);
  std::vector<cv::Size> crop_sizes(n_rois);

  // Preprocess & fire async OpenVINO requests across device streams
  for (size_t i = 0; i < n_rois; ++i) {
    int track_id = track_boxes[i].first;
    const Box& b = track_boxes[i].second;
    float bw = std::max(0.0f, b.x2 - b.x1);
    float bh = std::max(0.0f, b.y2 - b.y1);
    float mx = bw * margin_ratio;
    float my = bh * margin_ratio;
    int x1 = std::max(0, static_cast<int>(std::floor(b.x1 - mx)));
    int y1 = std::max(0, static_cast<int>(std::floor(b.y1 - my)));
    int x2 = std::min(frame.cols, static_cast<int>(std::ceil(b.x2 + mx)));
    int y2 = std::min(frame.rows, static_cast<int>(std::ceil(b.y2 + my)));
    if (x2 <= x1 || y2 <= y1) {
      x1 = 0; y1 = 0; x2 = 1; y2 = 1;
    }

    cv::Mat crop = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    crop_sizes[i] = crop.size();
    lb_metas[i] = letterbox_bgr_to_nhwc_u8(crop, roi_size_, roi_size_, input_tensors_[i].data<std::uint8_t>());

    RoiTransform tf;
    tf.track_id = track_id;
    tf.crop_box = Box{static_cast<float>(x1), static_cast<float>(y1),
                      static_cast<float>(x2), static_cast<float>(y2)};
    tf.scale = lb_metas[i].scale;
    tf.pad_x = static_cast<float>(lb_metas[i].pad_w);
    tf.pad_y = static_cast<float>(lb_metas[i].pad_h);
    out_transforms.push_back(tf);

    requests_[i].set_input_tensor(input_tensors_[i]);
    requests_[i].start_async();
  }

  for (size_t i = 0; i < n_rois; ++i) {
    requests_[i].wait();
    ov::Tensor out = requests_[i].get_output_tensor(0);
    auto shape = out.get_shape();
    // decode_and_nms maps back to crop coordinates; transform to full image coordinates
    auto kept = decode_and_nms(out.data<const float>(),
                               static_cast<int>(shape[1]),
                               static_cast<int>(shape[2]),
                               conf_thres, iou_thres, max_det,
                               lb_metas[i], crop_sizes[i].width, crop_sizes[i].height);
    const auto& cbox = out_transforms[i].crop_box;
    for (const auto& det : kept) {
      ArmorDetection ad;
      ad.class_id = det.class_id;
      ad.class_name = (det.class_id < static_cast<int>(class_names_.size()))
                          ? class_names_[det.class_id]
                          : ("class" + std::to_string(det.class_id));
      ad.confidence = det.conf;
      ad.top_k_classes = det.top_k_classes;
      ad.box = Box{
          std::clamp(det.box.x1 + cbox.x1, 0.0f, static_cast<float>(frame.cols)),
          std::clamp(det.box.y1 + cbox.y1, 0.0f, static_cast<float>(frame.rows)),
          std::clamp(det.box.x2 + cbox.x1, 0.0f, static_cast<float>(frame.cols)),
          std::clamp(det.box.y2 + cbox.y1, 0.0f, static_cast<float>(frame.rows)),
      };
      grouped[i].push_back(std::move(ad));
    }
  }
  return grouped;
}

}  // namespace radar
