#include "radar/sim_dotmatrix.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace radar {

SimDotMatrix::SimDotMatrix(const std::string& texture_dir) {
  for (char digit : std::string("1347")) {
    auto file = texture_dir + "/rm27_dotmatrix_" + digit + ".png";
    auto glyph = cv::imread(file, cv::IMREAD_GRAYSCALE);
    if (glyph.empty()) throw std::runtime_error("Missing simulated glyph: " + file);
    glyphs_.emplace(digit, glyph);
  }
}

std::vector<ArmorDetection> SimDotMatrix::read(const cv::Mat& bgr) const {
  std::vector<ArmorDetection> out;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  for (char side : std::string("BR")) {
    cv::Mat mask;
    if (side == 'B') {
      cv::inRange(bgr, cv::Scalar(120, 0, 0), cv::Scalar(255, 80, 80), mask);
    } else {
      cv::inRange(bgr, cv::Scalar(0, 0, 120), cv::Scalar(80, 80, 255), mask);
    }
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> bars;
    for (const auto& c : contours) {
      auto r = cv::boundingRect(c);
      if (r.height >= 4 && r.width <= 0.65 * r.height) bars.push_back(r);
    }
    for (auto a : bars) {
      for (auto b : bars) {
        const float d = b.x - a.x + 0.5f * (b.width - a.width);
        const float h = 0.5f * (a.height + b.height);
        const float dy = b.y - a.y + 0.5f * (b.height - a.height);
        // 131 mm bar spacing, 55 mm high bars. Reject foreshortened
        // side views instead of guessing the unreadable digit.
        if (d < 1.65f*h || d > 2.85f*h || std::abs(dy) > 0.5f*h ||
            std::abs(a.height - b.height) > 0.4f*h) continue;
        const float x = a.x + 0.5f * (a.width + d);
        const float y = a.y + 0.5f * (a.height + dy);
        const int w = cvRound(d * 104 / 131);
        const int height = cvRound(h * 104 / 55);
        if (w < 8 || height < 8 || x < w/2.f || x + w/2.f > bgr.cols ||
            y < height/2.f || y + height/2.f > bgr.rows) continue;
        cv::Mat patch;
        cv::getRectSubPix(gray, {w, height}, {x - 0.5f, y - 0.5f}, patch);
        double peak;
        cv::minMaxLoc(patch, nullptr, &peak);
        if (peak < 100) continue;

        char digit = 0;
        float best = -1, second = -1;
        for (const auto& [key, glyph] : glyphs_) {
          cv::Mat resized, score;
          cv::resize(glyph, resized, patch.size(), 0, 0, cv::INTER_AREA);
          cv::matchTemplate(patch, resized, score, cv::TM_CCOEFF_NORMED);
          float s = score.at<float>(0, 0);
          if (s > best) {
            second = best;
            best = s;
            digit = key;
          } else {
            second = std::max(second, s);
          }
        }
        if (best < 0.72f || best - second < 0.14f) continue;
        const float half_h = h * 62.5f / 55;
        const Box plate{float(a.x), std::max(0.f, y - half_h), float(b.x + b.width),
                        std::min(float(bgr.rows), y + half_h)};
        out.push_back({-1, std::string{side, digit}, plate, best, {}});
      }
    }
  }
  return out;
}

}  // namespace radar
