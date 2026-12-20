#pragma once

#include <opencv2/core.hpp>

#include <string>

namespace radar {

struct CalibrationMetadata {
  bool metadata_known = false;
  int schema_version = 1;
  std::string side;  // "R", "B", or ""
  std::string generation_id;
  std::string npy_sha256;
  std::string npz_sha256;
  std::string map_season;
  std::string map_mask_sha256;
  int image_width = 0;
  int image_height = 0;
  double crop_x = 0.0;
  double crop_y = 0.0;
  double scale_x = 1.0;
  double scale_y = 1.0;
  std::string intrinsics_source;
  std::string distortion_source;
  bool undistorted = false;
  double origin_x = 0.0;
  double origin_y = 0.0;
  double span_x = 1500.0;
  double span_y = 2800.0;
  std::string unit = "cm";
  double ground_height_cm = 0.0;
  double elevated_height_cm = 30.0;
  int ground_points_count = 0;
  int elevated_points_count = 0;
  std::string source_path;
};

/// Return the canonical sidecar metadata path (<stem>.meta.json) for a .npy calibration file.
std::string calibration_meta_path_for(const std::string& calib_path);

/// Load optional calibration sidecar metadata (<stem>.meta.json).
/// Returns metadata_known=false for legacy .npy files without a sidecar.
/// Throws std::runtime_error if a sidecar exists but is invalid or corrupt.
CalibrationMetadata load_calibration_metadata(const std::string& calib_path);

/// Load a NumPy .npy array of shape (2, 3, 3) (float64 or float32) into two 3x3 CV_64F matrices.
bool load_homography_pair_npy(const std::string& path, cv::Mat& M_ground, cv::Mat& M_height_r);

}  // namespace radar
