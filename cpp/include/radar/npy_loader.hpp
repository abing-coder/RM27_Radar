#pragma once

#include <opencv2/core.hpp>

#include <string>

namespace radar {

/// Load a NumPy .npy array of shape (2, 3, 3) (float64 or float32) into two 3x3 CV_64F matrices.
bool load_homography_pair_npy(const std::string& path, cv::Mat& M_ground, cv::Mat& M_height_r);

}  // namespace radar
