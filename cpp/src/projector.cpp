#include "radar/projector.hpp"
#include "radar/npy_loader.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace radar {

namespace {
// The two isolated homographies intersect the same ray at z=0 and z=30 cm.
// In the vertical map, x is the transverse coordinate for both cameras.
struct CrownRay {
  cv::Point2d floor, delta;

  cv::Point2d intersect(double level_cm) const {
    constexpr double slope = 0.02618592156918693;  // tan(1.5 degrees)
    const double side = std::copysign(slope, floor.x - 750.);
    const double scale = (level_cm - .1 - side * (floor.x - 750.)) / (30. + side * delta.x);
    return floor + delta * scale;
  }
};

CrownRay make_ray(const cv::Point2d& px, const cv::Mat& ground, const cv::Mat& deck) {
  std::vector<cv::Point2d> src{px}, g, h;
  cv::perspectiveTransform(src, g, ground);
  cv::perspectiveTransform(src, h, deck);
  return {g.front(), h.front() - g.front()};
}

cv::Point2d refine_depth(const cv::Point2d& center, const cv::Point2d& direction,
                         const cv::Point2d& plate) {
  // shared_2026: mounting radius 39.2 cm plus the plate face.
  // The facing plate is nearer than the chassis. Preserve the car bearing.
  const double length = cv::norm(direction);
  if (length < 1e-6) return center;
  const auto axis = direction / length;
  const auto offset = plate - center;
  const double lateral = axis.cross(offset);
  if (std::abs(lateral) > 30.) return center;
  const double correction = axis.dot(offset) + std::sqrt(40. * 40. - lateral * lateral);
  if (!std::isfinite(correction) || std::abs(correction) > 35.) return center;
  return center + axis * correction;
}
}  // namespace

FieldProjector::FieldProjector(const RadarConfig& cfg) : side_(cfg.side) {
  const std::string& calib = (side_ == 'R') ? cfg.calib_red : cfg.calib_blue;
  load_homography_pair_npy(calib, M_ground_, M_height_r_);

  mask_image_ = cv::imread(cfg.map_mask, cv::IMREAD_COLOR);
  if (mask_image_.empty()) {
    throw std::runtime_error("Failed to load mask image: " + cfg.map_mask);
  }
  mask_max_x_ = mask_image_.cols - 1;
  mask_max_y_ = mask_image_.rows - 1;

  if (cfg.point_source == "shared_crown" || cfg.point_source == "shared_fused") {
    if (mask_image_.size() != cv::Size(1500, 2800)) {
      throw std::runtime_error("shared crown projection requires a 1500 x 2800 cm mask");
    }
    cv::Mat ground, inside, outside;
    cv::inRange(mask_image_, cv::Scalar::all(0), cv::Scalar::all(0), ground);
    cv::distanceTransform(~ground, inside, cv::DIST_L2, 5);
    cv::distanceTransform(ground, outside, cv::DIST_L2, 5);
    layer_margin_ = inside - outside;
  }
  map_backup_ = cv::imread(cfg.map_backup, cv::IMREAD_COLOR);
  if (map_backup_.empty()) {
    map_backup_ = cv::Mat::zeros(cfg.map_size[1], cfg.map_size[0], CV_8UC3);
  }
}

ProjectionDetail FieldProjector::project_image_point_detailed(
    double px, double py, int img_w, int img_h, std::optional<Point2d> plate_px) const {
  ProjectionDetail detail;
  double cx = std::clamp(px, 0.0, static_cast<double>(img_w));
  double cy = std::clamp(py, 0.0, static_cast<double>(img_h));
  detail.input_px = Point2d{cx, cy};
  if (!layer_margin_.empty()) {
    const auto ray = make_ray({cx, cy}, M_ground_, M_height_r_);
    const auto ground = ray.intersect(0.);
    const auto deck = ray.intersect(30.);
    auto margin = [&](cv::Point2d p) {
      return layer_margin_.at<float>(static_cast<int>(std::clamp(p.y, 0., double(mask_max_y_))),
                                     static_cast<int>(std::clamp(p.x, 0., double(mask_max_x_))));
    };
    // When both hypotheses fit, prefer the one farther inside its support
    // region. Never choose a layer by the target's role or route.
    const bool elevated = margin(deck) > -margin(ground);
    auto center = elevated ? deck : ground;
    if (plate_px && std::isfinite(plate_px->x) && std::isfinite(plate_px->y)) {
      const auto plate_ray = make_ray({plate_px->x, plate_px->y}, M_ground_, M_height_r_);
      center = refine_depth(center, -ray.delta, plate_ray.intersect((elevated ? 30. : 0.) + 17.5));
    }
    detail.layer = elevated ? "elevated" : "ground";
    detail.raw_map_xy = {center.x, center.y};
    detail.clipped_map_xy = {std::clamp(center.x, 0., double(mask_max_x_)),
                             std::clamp(center.y, 0., double(mask_max_y_))};
    detail.clamped = center.x != detail.clipped_map_xy.x || center.y != detail.clipped_map_xy.y;
    std::tie(detail.display_xy, detail.referee_xy) = convert_map_point(detail.clipped_map_xy);
    std::tie(detail.raw_display_xy, detail.raw_referee_xy) = convert_map_point(detail.raw_map_xy);
    return detail;
  }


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
