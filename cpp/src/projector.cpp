#include "radar/projector.hpp"
#include "radar/npy_loader.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>

namespace radar {

FieldProjector::FieldProjector(const RadarConfig& cfg) : side_(cfg.side) {
  const std::string& calib = (side_ == 'R') ? cfg.calib_red : cfg.calib_blue;
  load_homography_pair_npy(calib, M_ground_, M_height_r_);

  mask_image_ = cv::imread(cfg.map_mask, cv::IMREAD_COLOR);
  if (mask_image_.empty()) {
    throw std::runtime_error("Failed to load mask image: " + cfg.map_mask);
  }
  mask_max_x_ = mask_image_.cols - 1;
  mask_max_y_ = mask_image_.rows - 1;

  map_backup_ = cv::imread(cfg.map_backup, cv::IMREAD_COLOR);
  if (map_backup_.empty()) {
    map_backup_ = cv::Mat::zeros(cfg.map_size[1], cfg.map_size[0], CV_8UC3);
  }
}

Point2d FieldProjector::project_image_point(double px, double py, int img_w, int img_h) const {
  double cx = std::clamp(px, 0.0, static_cast<double>(img_w));
  double cy = std::clamp(py, 0.0, static_cast<double>(img_h));

  std::vector<cv::Point2f> src = {cv::Point2f(static_cast<float>(cx), static_cast<float>(cy))};
  std::vector<cv::Point2f> dst;
  cv::perspectiveTransform(src, dst, M_ground_);
  int xc = std::clamp(static_cast<int>(dst[0].x), 0, mask_max_x_);
  int yc = std::clamp(static_cast<int>(dst[0].y), 0, mask_max_y_);

  const cv::Vec3b color = mask_image_.at<cv::Vec3b>(yc, xc);
  if (color[0] == 0 && color[1] == 0 && color[2] == 0) {
    return Point2d{static_cast<double>(xc), static_cast<double>(yc)};
  }

  cv::perspectiveTransform(src, dst, M_height_r_);
  xc = std::clamp(static_cast<int>(dst[0].x), 0, mask_max_x_);
  yc = std::clamp(static_cast<int>(dst[0].y), 0, mask_max_y_);
  return Point2d{static_cast<double>(xc), static_cast<double>(yc)};
}

std::pair<Point2d, Point2d> FieldProjector::convert_map_point(const Point2d& xy) const {
  Point2d display;
  if (side_ == 'R') {
    display = Point2d{2800.0 - xy.y, xy.x};
  } else {
    display = Point2d{xy.y, 1500.0 - xy.x};
  }
  Point2d referee{display.x, 1500.0 - display.y};
  return {display, referee};
}

}  // namespace radar
