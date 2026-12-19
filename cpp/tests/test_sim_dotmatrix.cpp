#include "radar/sim_dotmatrix.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

int main() {
  const auto dir = fs::temp_directory_path() /
      ("rm27_glyph_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  if (!fs::create_directory(dir)) return 1;
  try {
    // Deliberately use a different font from the real simulation.
    std::map<char, cv::Mat> screens;
    for (char digit : std::string("1347")) {
      cv::Mat glyph = cv::Mat::zeros(136, 132, CV_8UC1);
      cv::putText(glyph, std::string(1, digit), {22, 112}, cv::FONT_HERSHEY_SIMPLEX, 4, 245, 12);
      cv::imwrite((dir / ("rm27_dotmatrix_" + std::string(1, digit) + ".png")).string(), glyph);
      cv::Mat small;
      cv::resize(glyph, small, {33, 34}, 0, 0, cv::INTER_AREA);
      cv::cvtColor(small, screens[digit], cv::COLOR_GRAY2BGR);
    }
    radar::SimDotMatrix reader(dir.string());
    for (char side : std::string("BR")) {
      const cv::Scalar color = side == 'B' ? cv::Scalar(230, 8, 8) : cv::Scalar(8, 8, 230);
      for (const auto& [digit, screen] : screens) {
        cv::Mat image = cv::Mat::zeros(90, 120, CV_8UC3);
        image(cv::Rect(37, 36, 5, 18)).setTo(color);
        image(cv::Rect(79, 36, 5, 18)).setTo(color);
        if (!reader.read(image).empty()) throw std::runtime_error("Blank screen accepted");
        screen.copyTo(image(cv::Rect(44, 28, 33, 34)));
        auto plates = reader.read(image);
        if (plates.size() != 1 || plates.front().class_name != std::string{side, digit})
          throw std::runtime_error("Wrong side or number");
        image(cv::Rect(79, 36, 5, 18)).setTo(cv::Scalar::all(0));
        if (!reader.read(image).empty()) throw std::runtime_error("Single light accepted");
      }
    }
  } catch (const std::exception& e) {
    fs::remove_all(dir);
    std::cerr << e.what() << '\n';
    return 1;
  }
  fs::remove_all(dir);
  return 0;
}
