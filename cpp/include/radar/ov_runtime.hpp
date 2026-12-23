#pragma once

#include <openvino/openvino.hpp>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace radar {

struct DeviceFallbackStep {
  std::string device;
  std::string error;
};

struct DeviceCompileReport {
  std::string model_tag;
  std::string model_path;
  std::string requested_device = "CPU";
  std::string resolved_device;
  bool strict_device = false;
  bool compiled_ok = false;
  bool same_device_contention = false;
  std::string cache_dir;
  std::string input_layout = "NHWC_u8_BGR";
  std::vector<size_t> output_shape;
  std::string execution_devices;
  int optimal_requests = 1;
  int effective_pool_size = 1;
  double compile_ms = 0.0;
  double warmup_ms = 0.0;
  std::vector<DeviceFallbackStep> fallback_steps;
  std::string error;
};

struct DeviceInfoEntry {
  std::string device;
  std::string full_name;
  std::string plugin_version;
  int optimal_requests = 0;
  std::string supported_properties;
};

struct OpenVinoProbeReport {
  std::string ov_version;
  std::string ov_build;
  std::vector<std::string> available_devices;
  std::vector<DeviceInfoEntry> device_details;
  std::string cache_root;
  bool cache_writable = false;
  std::string cache_error;
};

std::string normalize_ov_device(const std::string& raw);
std::vector<std::string> build_device_fallback_chain(const std::string& requested_device,
                                                     bool strict_device);
std::string sanitize_cache_token(const std::string& raw);
std::string build_isolated_cache_key(const std::string& model_tag,
                                     const std::string& shape_tag,
                                     const std::string& precision_tag,
                                     const std::string& device_tag,
                                     const std::string& ov_version_tag);
std::string ensure_isolated_cache_dir(const std::string& cache_root,
                                      const std::string& key,
                                      bool* out_writable = nullptr,
                                      std::string* out_error = nullptr);

OpenVinoProbeReport probe_openvino_devices(const std::string& cache_root);

nlohmann::json probe_report_to_json(const OpenVinoProbeReport& report);
nlohmann::json compile_report_to_json(const DeviceCompileReport& report);

ov::CompiledModel compile_model_with_report(ov::Core& core,
                                            const std::shared_ptr<ov::Model>& model,
                                            const std::string& model_tag,
                                            const std::string& model_path,
                                            const std::string& shape_tag,
                                            const std::string& precision_tag,
                                            const std::string& requested_device,
                                            bool strict_device,
                                            ov::hint::PerformanceMode mode,
                                            const std::string& cache_root,
                                            DeviceCompileReport& out_report);

}  // namespace radar
