#pragma once

#include "radar/config.hpp"
#include "radar/types.hpp"

#include <opencv2/core.hpp>

#include <string>
#include <utility>

namespace radar {

struct ProjectionDetail {
  Point2d input_px;
  std::string layer;  // "ground" or "elevated"
  Point2d raw_map_xy;
  Point2d clipped_map_xy;
  bool clamped = false;
  Point2d display_xy;
  Point2d referee_xy;
  Point2d raw_display_xy;
  Point2d raw_referee_xy;
};

class FieldProjector {
 public:
  explicit FieldProjector(const RadarConfig& cfg);

  ProjectionDetail project_image_point_detailed(double px, double py, int img_w, int img_h,
                                                std::optional<Point2d> plate_px = std::nullopt) const;
  Point2d project_image_point(double px, double py, int img_w, int img_h) const;
  std::pair<Point2d, Point2d> convert_map_point(const Point2d& xy) const;
  const cv::Mat& map_background() const { return map_backup_; }

 private:
  char side_ = 'R';
  cv::Mat M_ground_;
  cv::Mat M_height_r_;
  cv::Mat mask_image_;
  cv::Mat map_backup_;
  cv::Mat layer_margin_;
  int mask_max_x_ = 2799;
  int mask_max_y_ = 1499;
};

}  // namespace radar
