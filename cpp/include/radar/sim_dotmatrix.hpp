#pragma once

#include "radar/types.hpp"

namespace radar {

// Optical reference reader for the synthetic Gazebo screens only. No scene,
// track, vehicle position, time or ground truth is available to this reader.
class SimDotMatrix {
 public:
  explicit SimDotMatrix(const std::string& texture_dir);
  std::vector<ArmorDetection> read(const cv::Mat& bgr) const;

 private:
  std::map<char, cv::Mat> glyphs_;
};

}  // namespace radar
