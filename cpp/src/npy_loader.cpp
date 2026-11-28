#include "radar/npy_loader.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace radar {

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
