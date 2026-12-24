#include "radar/ov_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace radar {

namespace {

double steady_ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string query_prop_str(const ov::Core& core, const std::string& dev, const std::string& key) {
  try {
    return core.get_property(dev, key).as<std::string>();
  } catch (...) {
    return "";
  }
}

std::string query_compiled_exec_devices(const ov::CompiledModel& compiled) {
  try {
    auto devs = compiled.get_property(ov::execution_devices);
    std::ostringstream oss;
    for (size_t i = 0; i < devs.size(); ++i) {
      if (i > 0) oss << ",";
      oss << devs[i];
    }
    return oss.str();
  } catch (...) {
    return "";
  }
}

int query_compiled_optimal_requests(const ov::CompiledModel& compiled) {
  try {
    uint32_t opt = compiled.get_property(ov::optimal_number_of_infer_requests);
    return std::max(1, static_cast<int>(opt));
  } catch (...) {
    return 1;
  }
}

}  // namespace

std::string normalize_ov_device(const std::string& raw) {
  std::string out;
  for (unsigned char c : raw) {
    if (!std::isspace(c)) out.push_back(static_cast<char>(std::toupper(c)));
  }
  return out.empty() ? "CPU" : out;
}

std::vector<std::string> build_device_fallback_chain(const std::string& requested_device,
                                                     bool strict_device) {
  const std::string dev = normalize_ov_device(requested_device);
  if (strict_device) return {dev};
  if (dev == "CPU") return {"CPU"};
  if (dev == "NPU") return {"NPU", "GPU", "CPU"};
  if (dev == "GPU") return {"GPU", "CPU"};
  if (dev.rfind("AUTO", 0) == 0 || dev.rfind("HETERO", 0) == 0) {
    return {dev, "CPU"};
  }
  return {dev, "CPU"};
}

std::string sanitize_cache_token(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char c : raw) {
    if (std::isalnum(c) || c == '-' || c == '_') {
      out.push_back(static_cast<char>(c));
    } else if (c == '.' || c == ':' || c == '/' || c == ',' || c == ' ') {
      out.push_back('_');
    }
  }
  return out.empty() ? "default" : out;
}

std::string build_isolated_cache_key(const std::string& model_tag,
                                     const std::string& shape_tag,
                                     const std::string& precision_tag,
                                     const std::string& device_tag,
                                     const std::string& ov_version_tag) {
  return sanitize_cache_token(model_tag) + "_" +
         sanitize_cache_token(shape_tag) + "_" +
         sanitize_cache_token(precision_tag) + "_" +
         sanitize_cache_token(normalize_ov_device(device_tag)) + "_" +
         sanitize_cache_token(ov_version_tag);
}

std::string ensure_isolated_cache_dir(const std::string& cache_root,
                                      const std::string& key,
                                      bool* out_writable,
                                      std::string* out_error) {
  if (cache_root.empty()) {
    if (out_writable) *out_writable = false;
    if (out_error) *out_error = "empty cache root";
    return "";
  }
  fs::path dir = fs::path(cache_root) / key;
  try {
    fs::create_directories(dir);
    fs::path probe = dir / ".write_probe";
    {
      std::ofstream ofs(probe, std::ios::out | std::ios::trunc);
      if (!ofs.is_open()) throw std::runtime_error("cannot open write probe");
      ofs << "ok";
    }
    std::error_code ec;
    fs::remove(probe, ec);
    if (out_writable) *out_writable = true;
    if (out_error) out_error->clear();
    return dir.string();
  } catch (const std::exception& e) {
    if (out_writable) *out_writable = false;
    if (out_error) *out_error = e.what();
    return "";
  }
}

OpenVinoProbeReport probe_openvino_devices(const std::string& cache_root) {
  OpenVinoProbeReport rep;
  auto ver = ov::get_openvino_version();
  rep.ov_version = ver.buildNumber ? std::string(ver.buildNumber) : "";
  rep.ov_build = ver.description ? std::string(ver.description) : "";
  rep.cache_root = cache_root;

  bool writable = false;
  std::string cache_err;
  ensure_isolated_cache_dir(cache_root, "_probe", &writable, &cache_err);
  rep.cache_writable = writable;
  rep.cache_error = cache_err;

  try {
    ov::Core core;
    rep.available_devices = core.get_available_devices();
    for (const auto& dev : rep.available_devices) {
      DeviceInfoEntry entry;
      entry.device = dev;
      entry.full_name = query_prop_str(core, dev, ov::device::full_name.name());
      entry.plugin_version = rep.ov_version;
      try {
        auto versions = core.get_versions(dev);
        auto it = versions.find(dev);
        if (it == versions.end() && !versions.empty()) it = versions.begin();
        if (it != versions.end() && it->second.buildNumber && std::string(it->second.buildNumber).size() > 0) {
          entry.plugin_version = std::string(it->second.buildNumber);
        }
      } catch (...) {
      }
      try {
        auto props = core.get_property(dev, ov::supported_properties);
        std::ostringstream oss;
        for (size_t i = 0; i < props.size(); ++i) {
          if (i > 0) oss << ",";
          oss << props[i];
        }
        entry.supported_properties = oss.str();
      } catch (...) {
        entry.supported_properties = "";
      }
      rep.device_details.push_back(std::move(entry));
    }
  } catch (const std::exception& e) {
    rep.cache_error = std::string(rep.cache_error.empty() ? "" : rep.cache_error + "; ") + e.what();
  }
  return rep;
}

nlohmann::json probe_report_to_json(const OpenVinoProbeReport& report) {
  nlohmann::json details = nlohmann::json::array();
  for (const auto& d : report.device_details) {
    details.push_back({
        {"device", d.device},
        {"full_name", d.full_name},
        {"plugin_version", d.plugin_version},
        {"supported_properties", d.supported_properties},
    });
  }
  return {
      {"ov_version", report.ov_version},
      {"ov_build", report.ov_build},
      {"available_devices", report.available_devices},
      {"device_details", std::move(details)},
      {"cache_root", report.cache_root},
      {"cache_writable", report.cache_writable},
      {"cache_error", report.cache_error},
#ifdef RADAR_ENABLE_ROS2
      {"ros2_enabled", true},
#else
      {"ros2_enabled", false},
#endif
  };
}

nlohmann::json compile_report_to_json(const DeviceCompileReport& r) {
  nlohmann::json fb = nlohmann::json::array();
  for (const auto& step : r.fallback_steps) {
    fb.push_back({{"device", step.device}, {"error", step.error}});
  }
  return {
      {"model_tag", r.model_tag},
      {"model_path", r.model_path},
      {"requested_device", r.requested_device},
      {"resolved_device", r.resolved_device},
      {"strict_device", r.strict_device},
      {"compiled_ok", r.compiled_ok},
      {"same_device_contention", r.same_device_contention},
      {"cache_dir", r.cache_dir},
      {"input_layout", r.input_layout},
      {"output_shape", r.output_shape},
      {"execution_devices", r.execution_devices},
      {"optimal_requests", r.optimal_requests},
      {"effective_pool_size", r.effective_pool_size},
      {"compile_ms", r.compile_ms},
      {"warmup_ms", r.warmup_ms},
      {"fallback_steps", std::move(fb)},
      {"error", r.error},
  };
}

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
                                            DeviceCompileReport& out_report) {
  out_report = DeviceCompileReport{};
  out_report.model_tag = model_tag;
  out_report.model_path = model_path;
  out_report.requested_device = normalize_ov_device(requested_device);
  out_report.strict_device = strict_device;

  const auto ver = ov::get_openvino_version();
  const std::string ov_ver = ver.buildNumber ? std::string(ver.buildNumber) : "ov";
  const auto candidates = build_device_fallback_chain(out_report.requested_device, strict_device);

  std::string last_err;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const std::string& dev = candidates[i];
    const auto t0 = std::chrono::steady_clock::now();
    try {
      std::string cache_dir;
      if (!cache_root.empty()) {
        const std::string key = build_isolated_cache_key(model_tag, shape_tag, precision_tag, dev, ov_ver);
        bool writable = false;
        std::string cerr;
        cache_dir = ensure_isolated_cache_dir(cache_root, key, &writable, &cerr);
        if (writable && !cache_dir.empty()) {
          core.set_property(ov::cache_dir(cache_dir));
        }
      }
      ov::CompiledModel compiled;
      if (dev == "CPU" && mode == ov::hint::PerformanceMode::LATENCY) {
        try {
          compiled = core.compile_model(
              model, dev,
              ov::hint::performance_mode(mode),
              ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::PCORE_ONLY));
        } catch (const std::exception&) {
          compiled = core.compile_model(model, dev, ov::hint::performance_mode(mode));
        }
      } else {
        compiled = core.compile_model(model, dev, ov::hint::performance_mode(mode));
      }
      out_report.compile_ms = steady_ms_since(t0);
      out_report.resolved_device = dev;
      out_report.compiled_ok = true;
      out_report.cache_dir = cache_dir;
      out_report.execution_devices = query_compiled_exec_devices(compiled);
      out_report.optimal_requests = query_compiled_optimal_requests(compiled);
      out_report.effective_pool_size = out_report.optimal_requests;
      return compiled;
    } catch (const std::exception& e) {
      last_err = e.what();
      out_report.fallback_steps.push_back(DeviceFallbackStep{dev, last_err});
      if (i + 1 < candidates.size()) {
        std::cerr << "[OpenVINO] " << model_tag << " device " << dev << " unavailable (" << last_err
                  << "), falling back to " << candidates[i + 1] << "\n";
      }
    }
  }
  out_report.error =
      "device_unavailable: failed to compile " + model_tag + " on " + out_report.requested_device +
      (strict_device ? " (strict_device=true)" : "") + ": " + last_err;
  throw std::runtime_error(out_report.error);
}

}  // namespace radar
