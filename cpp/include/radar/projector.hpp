#pragma once

#include "radar/config.hpp"
#include "radar/npy_loader.hpp"
#include "radar/types.hpp"

#include <opencv2/core.hpp>

#include <optional>
#include <string>
#include <utility>

namespace radar {

struct ProjectionDetail {
  Point2d input_px;
  std::string layer;  // "ground" or "elevated"
  Point2d raw_map_xy;
  Point2d clipped_map_xy;
  bool clamped = false;
  bool valid = true;
  std::string reject_reason;
  bool metadata_known = false;
  Point2d display_xy;
  Point2d referee_xy;
  Point2d raw_display_xy;
  Point2d raw_referee_xy;

  // Additive structured occlusion/layer diagnostics (empty/false/NaN when unused).
  bool has_diag = false;
  std::string projection_source;
  bool has_plate_px = false;
  Point2d plate_center_px;
  bool has_ground_car = false;
  Point2d ground_car_ref_xy;
  double ground_car_margin = 0.0;
  bool has_elevated_car = false;
  Point2d elevated_car_ref_xy;
  double elevated_car_margin = 0.0;
  bool has_ground_plate = false;
  Point2d ground_plate_ref_xy;
  double ground_plate_margin = 0.0;
  bool has_elevated_plate = false;
  Point2d elevated_plate_ref_xy;
  double elevated_plate_margin = 0.0;
  bool has_depth_metrics = false;
  double lateral_residual_cm = 0.0;
  double along_ray_delta_cm = 0.0;
  double depth_correction_cm = 0.0;
  bool depth_refined = false;
  std::string depth_reject_reason;
};

class FieldProjector {
 public:
  explicit FieldProjector(const RadarConfig& cfg);

  ProjectionDetail project_image_point_detailed(
      double px, double py, int img_w, int img_h,
      std::optional<Point2d> plate_px = std::nullopt,
      bool car_plate_compatible = true,
      std::optional<Point2d> prev_ref_xy = std::nullopt,
      std::optional<bool> override_occlusion_aware = std::nullopt,
      std::optional<std::string> override_mode = std::nullopt) const;
  Point2d project_image_point(double px, double py, int img_w, int img_h) const;
  std::pair<Point2d, Point2d> convert_map_point(const Point2d& xy) const;
  /// Convert a vertical-map velocity vector (dxy / dt) into (display_vel, referee_vel) in cm/s.
  std::pair<Point2d, Point2d> convert_map_velocity(double vx, double vy) const;

  const CalibrationMetadata& calibration_metadata() const { return meta_; }
  bool metadata_known() const { return meta_.metadata_known; }
  double origin_x() const { return origin_x_; }
  double origin_y() const { return origin_y_; }
  double span_x() const { return span_x_; }
  double span_y() const { return span_y_; }
  const cv::Mat& map_background() const { return map_backup_; }

  static constexpr double kFieldLengthCm = 2800.0;
  static constexpr double kFieldWidthCm = 1500.0;
  static constexpr double kDegenerateWEps = 1e-9;

 private:
  static bool apply_homography_double(const cv::Mat& H, double px, double py,
                                      double& out_x, double& out_y, std::string& reject_reason);
  bool is_in_calibration_span(double x, double y) const;

  char side_ = 'R';
  CalibrationMetadata meta_;
  double origin_x_ = 0.0;
  double origin_y_ = 0.0;
  double span_x_ = 1500.0;
  double span_y_ = 2800.0;
  cv::Mat M_ground_;
  cv::Mat M_height_r_;
  cv::Mat mask_image_;
  cv::Mat map_backup_;
  cv::Mat layer_margin_;
  int mask_max_x_ = 1499;
  int mask_max_y_ = 2799;
  bool occlusion_aware_ = false;
  std::string occlusion_mode_ = "full";
};

}  // namespace radar
