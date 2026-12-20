#include "radar/npy_loader.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace radar {

namespace {

double read_finite_double(const json& obj, const char* key, double fallback) {
  if (!obj.contains(key) || obj[key].is_null()) return fallback;
  const double v = obj[key].get<double>();
  if (!std::isfinite(v)) {
    throw std::runtime_error(std::string("calibration_metadata_invalid: non-finite field ") + key);
  }
  return v;
}

}  // namespace

std::string calibration_meta_path_for(const std::string& calib_path) {
  if (calib_path.size() >= 4 && calib_path.substr(calib_path.size() - 4) == ".npy") {
    return calib_path.substr(0, calib_path.size() - 4) + ".meta.json";
  }
  return calib_path + ".meta.json";
}

CalibrationMetadata load_calibration_metadata(const std::string& calib_path) {
  CalibrationMetadata meta;
  const std::string meta_path = calibration_meta_path_for(calib_path);
  meta.source_path = meta_path;
  if (!fs::exists(meta_path)) {
    return meta;
  }

  std::ifstream ifs(meta_path);
  if (!ifs.is_open()) {
    throw std::runtime_error("calibration_metadata_invalid: cannot open " + meta_path);
  }
  json doc;
  try {
    ifs >> doc;
  } catch (const std::exception& e) {
    throw std::runtime_error("calibration_metadata_invalid: bad JSON in " + meta_path + ": " + e.what());
  }
  if (!doc.is_object()) {
    throw std::runtime_error("calibration_metadata_invalid: root must be object in " + meta_path);
  }

  meta.schema_version = doc.value("schema_version", 1);
  meta.side = doc.value("side", "");
  if (!meta.side.empty() && meta.side != "R" && meta.side != "B") {
    throw std::runtime_error("calibration_metadata_invalid: side must be R or B in " + meta_path);
  }
  meta.generation_id = doc.value("generation_id", "");
  meta.npy_sha256 = doc.value("npy_sha256", "");
  meta.npz_sha256 = doc.value("npz_sha256", "");
  meta.map_season = doc.value("map_season", "");
  meta.map_mask_sha256 = doc.value("map_mask_sha256", "");
  meta.image_width = doc.value("image_width", 0);
  meta.image_height = doc.value("image_height", 0);
  meta.crop_x = read_finite_double(doc, "crop_x", 0.0);
  meta.crop_y = read_finite_double(doc, "crop_y", 0.0);
  meta.scale_x = read_finite_double(doc, "scale_x", 1.0);
  meta.scale_y = read_finite_double(doc, "scale_y", 1.0);
  meta.intrinsics_source = doc.value("intrinsics_source", "");
  meta.distortion_source = doc.value("distortion_source", "");
  meta.undistorted = doc.value("undistorted", false);

  // Support both flat origin_x/origin_y/span_x/span_y and nested roi/span objects.
  if (doc.contains("portrait_roi") && doc["portrait_roi"].is_object()) {
    const auto& roi = doc["portrait_roi"];
    meta.origin_x = read_finite_double(roi, "origin_x", 0.0);
    meta.origin_y = read_finite_double(roi, "origin_y", 0.0);
    meta.span_x = read_finite_double(roi, "span_x", -1.0);
    meta.span_y = read_finite_double(roi, "span_y", -1.0);
  } else {
    meta.origin_x = read_finite_double(doc, "origin_x", 0.0);
    meta.origin_y = read_finite_double(doc, "origin_y", 0.0);
    meta.span_x = read_finite_double(doc, "span_x", -1.0);
    meta.span_y = read_finite_double(doc, "span_y", -1.0);
  }
  if (!(meta.span_x > 0.0) || !(meta.span_y > 0.0)) {
    throw std::runtime_error("calibration_scale_mismatch: span_x and span_y must be positive in " + meta_path);
  }
  meta.unit = doc.value("unit", "cm");
  meta.ground_height_cm = read_finite_double(doc, "ground_height_cm", 0.0);
  meta.elevated_height_cm = read_finite_double(doc, "elevated_height_cm", 30.0);
  if (doc.contains("calibration_points") && doc["calibration_points"].is_object()) {
    const auto& cp = doc["calibration_points"];
    meta.ground_points_count = cp.value("ground_count", 0);
    meta.elevated_points_count = cp.value("elevated_count", 0);
  } else {
    meta.ground_points_count = doc.value("ground_points_count", 0);
    meta.elevated_points_count = doc.value("elevated_points_count", 0);
  }
  meta.metadata_known = true;
  return meta;
}

bool load_homography_pair_npy(const std::string& path, cv::Mat& M_ground, cv::Mat& M_height_r) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open .npy file: " + path);
  }

  char magic[6] = {};
  ifs.read(magic, 6);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("Invalid .npy magic header: " + path);
  }

  uint8_t major = 0, minor = 0;
  ifs.read(reinterpret_cast<char*>(&major), 1);
  ifs.read(reinterpret_cast<char*>(&minor), 1);

  uint32_t header_len = 0;
  if (major == 1) {
    uint16_t len16 = 0;
    ifs.read(reinterpret_cast<char*>(&len16), 2);
    header_len = len16;
  } else if (major == 2 || major == 3) {
    ifs.read(reinterpret_cast<char*>(&header_len), 4);
  } else {
    throw std::runtime_error("Unsupported .npy version in: " + path);
  }

  std::string header(header_len, '\0');
  ifs.read(header.data(), header_len);

  const bool is_f8 = header.find("'<f8'") != std::string::npos || header.find("\"<f8\"") != std::string::npos;
  const bool is_f4 = header.find("'<f4'") != std::string::npos || header.find("\"<f4\"") != std::string::npos;
  if (!is_f8 && !is_f4) {
    throw std::runtime_error("Unsupported dtype in .npy (expected <f8 or <f4): " + path);
  }

  if (header.find("(2, 3, 3)") == std::string::npos && header.find("(2,3,3)") == std::string::npos) {
    throw std::runtime_error("Unexpected shape in .npy (expected (2, 3, 3)): " + path);
  }

  M_ground = cv::Mat(3, 3, CV_64F);
  M_height_r = cv::Mat(3, 3, CV_64F);

  if (is_f8) {
    double buf[18] = {};
    ifs.read(reinterpret_cast<char*>(buf), sizeof(buf));
    if (!ifs) throw std::runtime_error("Truncated .npy payload: " + path);
    std::memcpy(M_ground.ptr<double>(), buf, 9 * sizeof(double));
    std::memcpy(M_height_r.ptr<double>(), buf + 9, 9 * sizeof(double));
  } else {
    float buf[18] = {};
    ifs.read(reinterpret_cast<char*>(buf), sizeof(buf));
    if (!ifs) throw std::runtime_error("Truncated .npy payload: " + path);
    for (int i = 0; i < 9; ++i) {
      M_ground.at<double>(i / 3, i % 3) = static_cast<double>(buf[i]);
      M_height_r.at<double>(i / 3, i % 3) = static_cast<double>(buf[9 + i]);
    }
  }
  return true;
}

}  // namespace radar
