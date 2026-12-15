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

ProjectionDetail FieldProjector::project_image_point_detailed(
    double px, double py, int img_w, int img_h) const {
  ProjectionDetail detail;
  double cx = std::clamp(px, 0.0, static_cast<double>(img_w));
  double cy = std::clamp(py, 0.0, static_cast<double>(img_h));
  detail.input_px = Point2d{cx, cy};

  std::vector<cv::Point2f> src = {cv::Point2f(static_cast<float>(cx), static_cast<float>(cy))};
  std::vector<cv::Point2f> dst;
  cv::perspectiveTransform(src, dst, M_ground_);
  double raw_gx = static_cast<double>(dst[0].x);
  double raw_gy = static_cast<double>(dst[0].y);
  int xc = std::clamp(static_cast<int>(dst[0].x), 0, mask_max_x_);
  int yc = std::clamp(static_cast<int>(dst[0].y), 0, mask_max_y_);

  const cv::Vec3b color = mask_image_.at<cv::Vec3b>(yc, xc);
  if (color[0] == 0 && color[1] == 0 && color[2] == 0) {
    detail.layer = "ground";
    detail.raw_map_xy = Point2d{raw_gx, raw_gy};
    detail.clipped_map_xy = Point2d{static_cast<double>(xc), static_cast<double>(yc)};
  } else {
    cv::perspectiveTransform(src, dst, M_height_r_);
    double raw_hx = static_cast<double>(dst[0].x);
    double raw_hy = static_cast<double>(dst[0].y);
    int hxc = std::clamp(static_cast<int>(dst[0].x), 0, mask_max_x_);
    int hyc = std::clamp(static_cast<int>(dst[0].y), 0, mask_max_y_);
    detail.layer = "elevated";
    detail.raw_map_xy = Point2d{raw_hx, raw_hy};
    detail.clipped_map_xy = Point2d{static_cast<double>(hxc), static_cast<double>(hyc)};
  }
  detail.clamped = (static_cast<int>(detail.raw_map_xy.x) != static_cast<int>(detail.clipped_map_xy.x)) ||
                   (static_cast<int>(detail.raw_map_xy.y) != static_cast<int>(detail.clipped_map_xy.y));
  std::tie(detail.display_xy, detail.referee_xy) = convert_map_point(detail.clipped_map_xy);
  std::tie(detail.raw_display_xy, detail.raw_referee_xy) = convert_map_point(detail.raw_map_xy);
  return detail;
}

Point2d FieldProjector::project_image_point(double px, double py, int img_w, int img_h) const {
  return project_image_point_detailed(px, py, img_w, img_h).clipped_map_xy;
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
