#include "radar/projector.hpp"
#include "radar/sha256.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace radar {

namespace {
constexpr double kSpanBoundEps = 1e-6;

// Simulation-only branch: the two isolated homographies intersect the same ray at z=0 and z=30 cm.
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
  meta_ = load_calibration_metadata(calib);

  mask_image_ = cv::imread(cfg.map_mask, cv::IMREAD_COLOR);
  if (mask_image_.empty()) {
    throw std::runtime_error("Failed to load mask image: " + cfg.map_mask);
  }
  mask_max_x_ = mask_image_.cols - 1;
  mask_max_y_ = mask_image_.rows - 1;

  if (meta_.metadata_known) {
    if (!meta_.side.empty() && meta_.side[0] != side_) {
      throw std::runtime_error("calibration_side_mismatch: metadata side=" + meta_.side +
                               " expected=" + std::string(1, side_));
    }
    if (!meta_.npy_sha256.empty()) {
      const std::string actual_npy_sha = sha256_file(calib);
      if (actual_npy_sha != meta_.npy_sha256) {
        throw std::runtime_error("calibration_generation_mismatch: npy_sha256 mismatch for " + calib);
      }
    }
    if (!meta_.map_mask_sha256.empty()) {
      const std::string actual_mask_sha = sha256_file(cfg.map_mask);
      if (actual_mask_sha != meta_.map_mask_sha256) {
        throw std::runtime_error("calibration_mask_hash_mismatch: map_mask_sha256 mismatch for " + cfg.map_mask);
      }
    }
    if (!meta_.map_season.empty() && !cfg.map_season.empty() && meta_.map_season != cfg.map_season) {
      throw std::runtime_error("calibration_season_mismatch: metadata season=" + meta_.map_season +
                               " config season=" + cfg.map_season);
    }
    if (!(meta_.scale_x > 0.0) || !(meta_.scale_y > 0.0) ||
        !std::isfinite(meta_.crop_x) || !std::isfinite(meta_.crop_y)) {
      throw std::runtime_error("calibration_crop_scale_invalid: invalid crop/scale in metadata");
    }
    if (meta_.undistorted && cfg.runtime_undistort) {
      throw std::runtime_error("double_undistortion: metadata already undistorted while runtime_undistort=true");
    }
    origin_x_ = meta_.origin_x;
    origin_y_ = meta_.origin_y;
    span_x_ = meta_.span_x;
    span_y_ = meta_.span_y;
    if (!std::isfinite(span_x_) || !std::isfinite(span_y_) || span_x_ <= 0.0 || span_y_ <= 0.0) {
      throw std::runtime_error("calibration_scale_mismatch: invalid span in metadata");
    }
  } else {
    if (cfg.runtime_profile == "competition") {
      throw std::runtime_error(
          "calibration_metadata_missing_in_competition: sidecar metadata required for competition profile: " + calib);
    }
    // Legacy .npy without sidecar is only accepted offline on the canonical 1500x2800 vertical map.
    if (mask_image_.cols == static_cast<int>(kFieldWidthCm) &&
        mask_image_.rows == static_cast<int>(kFieldLengthCm)) {
      origin_x_ = 0.0;
      origin_y_ = 0.0;
      span_x_ = kFieldWidthCm;
      span_y_ = kFieldLengthCm;
    } else {
      throw std::runtime_error(
          "calibration_scale_mismatch: missing sidecar metadata for non-1500x2800 mask (" +
          std::to_string(mask_image_.cols) + "x" + std::to_string(mask_image_.rows) + "): " + calib);
    }
  }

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

bool FieldProjector::apply_homography_double(const cv::Mat& H, double px, double py,
                                             double& out_x, double& out_y,
                                             std::string& reject_reason) {
  const double* h = H.ptr<double>();
  const double w = h[6] * px + h[7] * py + h[8];
  if (!std::isfinite(w) || std::abs(w) < kDegenerateWEps) {
    reject_reason = "degenerate_homography_w";
    return false;
  }
  const double x = (h[0] * px + h[1] * py + h[2]) / w;
  const double y = (h[3] * px + h[4] * py + h[5]) / w;
  if (!std::isfinite(x) || !std::isfinite(y)) {
    reject_reason = "non_finite_projection";
    return false;
  }
  out_x = x;
  out_y = y;
  return true;
}

bool FieldProjector::is_in_calibration_span(double x, double y) const {
  return std::isfinite(x) && std::isfinite(y) &&
         x >= origin_x_ - kSpanBoundEps && x <= origin_x_ + span_x_ + kSpanBoundEps &&
         y >= origin_y_ - kSpanBoundEps && y <= origin_y_ + span_y_ + kSpanBoundEps;
}

ProjectionDetail FieldProjector::project_image_point_detailed(
    double px, double py, int img_w, int img_h, std::optional<Point2d> plate_px) const {
  ProjectionDetail detail;
  detail.metadata_known = meta_.metadata_known;
  if (!std::isfinite(px) || !std::isfinite(py)) {
    detail.valid = false;
    detail.reject_reason = "non_finite_input";
    return detail;
  }
  if (meta_.metadata_known && meta_.image_width > 0 && meta_.image_height > 0 &&
      (img_w != meta_.image_width || img_h != meta_.image_height)) {
    detail.valid = false;
    detail.reject_reason = "calibration_resolution_mismatch";
    detail.input_px = Point2d{px, py};
    return detail;
  }
  if (px < 0.0 || px > static_cast<double>(img_w) || py < 0.0 || py > static_cast<double>(img_h)) {
    detail.valid = false;
    detail.clamped = true;
    detail.reject_reason = "image_out_of_bounds";
    detail.input_px = Point2d{px, py};
    return detail;
  }
  const double cx = px;
  const double cy = py;
  detail.input_px = Point2d{cx, cy};

  if (!layer_margin_.empty()) {
    double gx = 0.0, gy = 0.0, dx = 0.0, dy = 0.0;
    std::string err;
    if (!apply_homography_double(M_ground_, cx, cy, gx, gy, err) ||
        !apply_homography_double(M_height_r_, cx, cy, dx, dy, err)) {
      detail.valid = false;
      detail.reject_reason = err;
      return detail;
    }
    const auto ray = make_ray({cx, cy}, M_ground_, M_height_r_);
    const auto ground = ray.intersect(0.);
    const auto deck = ray.intersect(30.);
    auto margin = [&](cv::Point2d p) {
      return layer_margin_.at<float>(static_cast<int>(std::clamp(p.y, 0., double(mask_max_y_))),
                                     static_cast<int>(std::clamp(p.x, 0., double(mask_max_x_))));
    };
    const bool elevated = margin(deck) > -margin(ground);
    auto center = elevated ? deck : ground;
    if (plate_px && std::isfinite(plate_px->x) && std::isfinite(plate_px->y)) {
      const auto plate_ray = make_ray({plate_px->x, plate_px->y}, M_ground_, M_height_r_);
      center = refine_depth(center, -ray.delta, plate_ray.intersect((elevated ? 30. : 0.) + 17.5));
    }
    detail.layer = elevated ? "elevated" : "ground";
    detail.raw_map_xy = {center.x, center.y};
    std::tie(detail.raw_display_xy, detail.raw_referee_xy) = convert_map_point(detail.raw_map_xy);
    if (!is_in_calibration_span(center.x, center.y)) {
      detail.valid = false;
      detail.clamped = true;
      detail.reject_reason = "out_of_bounds";
      detail.clipped_map_xy = detail.raw_map_xy;
      detail.display_xy = detail.raw_display_xy;
      detail.referee_xy = detail.raw_referee_xy;
      return detail;
    }
    detail.valid = true;
    detail.clamped = false;
    detail.clipped_map_xy = detail.raw_map_xy;
    detail.display_xy = detail.raw_display_xy;
    detail.referee_xy = detail.raw_referee_xy;
    return detail;
  }

  double gx = 0.0, gy = 0.0;
  std::string err;
  if (!apply_homography_double(M_ground_, cx, cy, gx, gy, err)) {
    detail.layer = "ground";
    detail.valid = false;
    detail.reject_reason = err;
    return detail;
  }

  // Reject out-of-bounds ground projections BEFORE mask lookup so OOB points cannot
  // clamp onto an elevated border pixel and falsely invoke M_height_r_.
  if (!is_in_calibration_span(gx, gy)) {
    detail.layer = "ground";
    detail.raw_map_xy = Point2d{gx, gy};
    std::tie(detail.raw_display_xy, detail.raw_referee_xy) = convert_map_point(detail.raw_map_xy);
    detail.valid = false;
    detail.clamped = true;
    detail.reject_reason = "out_of_bounds";
    detail.clipped_map_xy = detail.raw_map_xy;
    detail.display_xy = detail.raw_display_xy;
    detail.referee_xy = detail.raw_referee_xy;
    return detail;
  }

  const int mx = std::clamp(static_cast<int>(std::floor(gx)), 0, mask_max_x_);
  const int my = std::clamp(static_cast<int>(std::floor(gy)), 0, mask_max_y_);
  const cv::Vec3b color = mask_image_.at<cv::Vec3b>(my, mx);

  double rx = gx, ry = gy;
  if (color[0] == 0 && color[1] == 0 && color[2] == 0) {
    detail.layer = "ground";
  } else {
    if (!apply_homography_double(M_height_r_, cx, cy, rx, ry, err)) {
      detail.layer = "elevated";
      detail.valid = false;
      detail.reject_reason = err;
      return detail;
    }
    detail.layer = "elevated";
  }

  detail.raw_map_xy = Point2d{rx, ry};
  std::tie(detail.raw_display_xy, detail.raw_referee_xy) = convert_map_point(detail.raw_map_xy);

  if (!is_in_calibration_span(rx, ry)) {
    detail.valid = false;
    detail.clamped = true;
    detail.reject_reason = "out_of_bounds";
    detail.clipped_map_xy = detail.raw_map_xy;
    detail.display_xy = detail.raw_display_xy;
    detail.referee_xy = detail.raw_referee_xy;
    return detail;
  }

  detail.valid = true;
  detail.clamped = false;
  detail.clipped_map_xy = detail.raw_map_xy;
  detail.display_xy = detail.raw_display_xy;
  detail.referee_xy = detail.raw_referee_xy;
  return detail;
}

Point2d FieldProjector::project_image_point(double px, double py, int img_w, int img_h) const {
  return project_image_point_detailed(px, py, img_w, img_h).raw_map_xy;
}

std::pair<Point2d, Point2d> FieldProjector::convert_map_point(const Point2d& xy) const {
  const double u = (xy.x - origin_x_) / span_x_;
  const double v = (xy.y - origin_y_) / span_y_;
  Point2d referee;
  if (side_ == 'R') {
    referee = Point2d{kFieldLengthCm * (1.0 - v), kFieldWidthCm * (1.0 - u)};
  } else {
    referee = Point2d{kFieldLengthCm * v, kFieldWidthCm * u};
  }
  Point2d display{referee.x, kFieldWidthCm - referee.y};
  return {display, referee};
}

std::pair<Point2d, Point2d> FieldProjector::convert_map_velocity(double vx, double vy) const {
  const double du = vx / span_x_;
  const double dv = vy / span_y_;
  Point2d referee_v;
  if (side_ == 'R') {
    referee_v = Point2d{-kFieldLengthCm * dv, -kFieldWidthCm * du};
  } else {
    referee_v = Point2d{kFieldLengthCm * dv, kFieldWidthCm * du};
  }
  Point2d display_v{referee_v.x, -referee_v.y};
  return {display_v, referee_v};
}

}  // namespace radar
