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
                         const cv::Point2d& plate,
                         bool* out_refined = nullptr,
                         double* out_lat = nullptr,
                         double* out_along = nullptr,
                         double* out_corr = nullptr,
                         std::string* out_rej = nullptr) {
  // shared_2026: mounting radius 39.2 cm plus the plate face.
  // The facing plate is nearer than the chassis. Preserve the car bearing.
  const double length = cv::norm(direction);
  if (length < 1e-6) {
    if (out_rej) *out_rej = "degenerate_ray_direction";
    return center;
  }
  const auto axis = direction / length;
  const auto offset = plate - center;
  const double lateral = axis.cross(offset);
  const double along = axis.dot(offset);
  if (out_lat) *out_lat = lateral;
  if (out_along) *out_along = along;
  if (std::abs(lateral) > 30.) {
    if (out_rej) *out_rej = "lateral_residual_exceeded";
    return center;
  }
  const double correction = along + std::sqrt(40. * 40. - lateral * lateral);
  if (out_corr) *out_corr = correction;
  if (!std::isfinite(correction) || std::abs(correction) > 35.) {
    if (out_rej) *out_rej = "depth_correction_exceeded";
    return center;
  }
  if (out_refined) *out_refined = true;
  if (out_rej) out_rej->clear();
  return center + axis * correction;
}

cv::Point2d plate_only_chassis(const cv::Point2d& plate, const cv::Point2d& plate_direction) {
  const double length = cv::norm(plate_direction);
  if (length < 1e-6) return plate;
  return plate + (plate_direction / length) * 40.0;
}
}  // namespace

FieldProjector::FieldProjector(const RadarConfig& cfg)
    : side_(cfg.side),
      occlusion_aware_(cfg.projection_occlusion_aware_explicit
                           ? cfg.projection_occlusion_aware
                           : (cfg.point_source == "shared_fused" ? true : cfg.projection_occlusion_aware)),
      occlusion_mode_(cfg.projection_occlusion_mode) {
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
    double px, double py, int img_w, int img_h,
    std::optional<Point2d> plate_px,
    bool car_plate_compatible,
    std::optional<Point2d> prev_ref_xy,
    std::optional<bool> override_occlusion_aware,
    std::optional<std::string> override_mode) const {
  const bool occ_on = override_occlusion_aware.value_or(occlusion_aware_);
  const std::string occ_mode = override_mode.value_or(occlusion_mode_);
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
    const double gm_car = margin(ground);
    const double em_car = margin(deck);
    detail.has_diag = true;
    detail.has_ground_car = true;
    detail.ground_car_ref_xy = convert_map_point({ground.x, ground.y}).second;
    detail.ground_car_margin = gm_car;
    detail.has_elevated_car = true;
    detail.elevated_car_ref_xy = convert_map_point({deck.x, deck.y}).second;
    detail.elevated_car_margin = em_car;

    const bool has_plate = (plate_px && std::isfinite(plate_px->x) && std::isfinite(plate_px->y));
    bool elevated = em_car > -gm_car;
    cv::Point2d center = elevated ? deck : ground;
    detail.projection_source = elevated ? "crown_elevated" : "crown_ground";

    if (has_plate) {
      detail.has_plate_px = true;
      detail.plate_center_px = *plate_px;
      const auto plate_ray = make_ray({plate_px->x, plate_px->y}, M_ground_, M_height_r_);
      const auto pg = plate_ray.intersect(17.5);
      const auto pe = plate_ray.intersect(47.5);
      const double gm_plate = margin(pg);
      const double em_plate = margin(pe);
      detail.has_ground_plate = true;
      detail.ground_plate_ref_xy = convert_map_point({pg.x, pg.y}).second;
      detail.ground_plate_margin = gm_plate;
      detail.has_elevated_plate = true;
      detail.elevated_plate_ref_xy = convert_map_point({pe.x, pe.y}).second;
      detail.elevated_plate_margin = em_plate;

      const bool use_layer_opt = occ_on && (occ_mode == "full" || occ_mode == "layer_only");
      const bool use_plate_fallback = occ_on && (occ_mode == "full" || occ_mode == "plate_depth_only");
      const bool full_mode = occ_on && occ_mode == "full";

      auto prev_dist = [&](const cv::Point2d& map_pt) -> double {
        if (!prev_ref_xy.has_value()) return std::numeric_limits<double>::infinity();
        const auto ref = convert_map_point({map_pt.x, map_pt.y}).second;
        return std::hypot(ref.x - prev_ref_xy->x, ref.y - prev_ref_xy->y);
      };

      if (!occ_on || occ_mode == "assoc_only") {
        bool refined = false;
        double lat = 0.0, along = 0.0, corr = 0.0;
        std::string rej;
        center = refine_depth(center, -ray.delta, elevated ? pe : pg,
                              &refined, &lat, &along, &corr, &rej);
        detail.has_depth_metrics = true;
        detail.lateral_residual_cm = lat;
        detail.along_ray_delta_cm = along;
        detail.depth_correction_cm = corr;
        detail.depth_refined = refined;
        detail.depth_reject_reason = rej;
        if (refined) detail.projection_source = elevated ? "fused_elevated" : "fused_ground";
      } else if (use_layer_opt && !full_mode) {
        // Single-factor layer_only: joint (car, plate) terrain score, original refine_depth.
        const double score_e = em_car + 0.5 * em_plate;
        const double score_g = -gm_car + 0.5 * (-gm_plate);
        elevated = score_e > score_g;
        center = elevated ? deck : ground;
        detail.projection_source = elevated ? "layer_joint_elevated" : "layer_joint_ground";
        bool refined = false;
        double lat = 0.0, along = 0.0, corr = 0.0;
        std::string rej;
        center = refine_depth(center, -ray.delta, elevated ? pe : pg,
                              &refined, &lat, &along, &corr, &rej);
        detail.has_depth_metrics = true;
        detail.lateral_residual_cm = lat;
        detail.along_ray_delta_cm = along;
        detail.depth_correction_cm = corr;
        detail.depth_refined = refined;
        detail.depth_reject_reason = rej;
        if (refined) detail.projection_source = elevated ? "fused_elevated" : "fused_ground";
      } else if (use_plate_fallback && !full_mode) {
        // Single-factor plate_depth_only: keep car-only layer; fallback to plate-only chassis if incompatible.
        bool refined = false;
        double lat = 0.0, along = 0.0, corr = 0.0;
        std::string rej;
        const auto fused_pt = refine_depth(center, -ray.delta, elevated ? pe : pg,
                                           &refined, &lat, &along, &corr, &rej);
        detail.has_depth_metrics = true;
        detail.lateral_residual_cm = lat;
        detail.along_ray_delta_cm = along;
        detail.depth_correction_cm = corr;
        detail.depth_refined = refined;
        detail.depth_reject_reason = rej;
        if (car_plate_compatible && refined) {
          center = fused_pt;
          detail.projection_source = elevated ? "fused_elevated" : "fused_ground";
        } else {
          center = plate_only_chassis(elevated ? pe : pg, -plate_ray.delta);
          detail.projection_source = elevated ? "plate_fallback_elevated" : "plate_fallback_ground";
          if (!car_plate_compatible) detail.depth_reject_reason = "car_plate_incompatible";
        }
      } else {
        // Full two-hypothesis occlusion-aware fusion:
        // 1. Evaluate compatibility on both ground and elevated hypotheses.
        bool ref_g = false, ref_e = false;
        double lat_g = 0.0, along_g = 0.0, corr_g = 0.0;
        double lat_e = 0.0, along_e = 0.0, corr_e = 0.0;
        std::string rej_g, rej_e;
        const auto fused_g = refine_depth(ground, -ray.delta, pg, &ref_g, &lat_g, &along_g, &corr_g, &rej_g);
        const auto fused_e = refine_depth(deck, -ray.delta, pe, &ref_e, &lat_e, &along_e, &corr_e, &rej_e);
        const bool ok_g = car_plate_compatible && ref_g && is_in_calibration_span(fused_g.x, fused_g.y);
        const bool ok_e = car_plate_compatible && ref_e && is_in_calibration_span(fused_e.x, fused_e.y);
        const double sg_f = -margin(fused_g) + 0.5 * (-gm_plate);
        const double se_f = margin(fused_e) + 0.5 * em_plate;
        const bool single_e_ok = ok_e && !ok_g && margin(fused_e) > 0.0 && (se_f > sg_f);
        const bool single_g_ok = ok_g && !ok_e && margin(fused_g) < 0.0 && (sg_f > se_f);
        if ((ok_g && ok_e) || single_e_ok || single_g_ok) {
          if (single_g_ok) {
            elevated = false;
          } else if (single_e_ok) {
            elevated = true;
          } else if (std::abs(se_f - sg_f) < 20.0 && prev_ref_xy.has_value()) {
            elevated = prev_dist(fused_e) < prev_dist(fused_g);
          } else {
            elevated = se_f > sg_f;
          }
          center = elevated ? fused_e : fused_g;
          detail.has_depth_metrics = true;
          detail.lateral_residual_cm = elevated ? lat_e : lat_g;
          detail.along_ray_delta_cm = elevated ? along_e : along_g;
          detail.depth_correction_cm = elevated ? corr_e : corr_g;
          detail.depth_refined = true;
          detail.depth_reject_reason.clear();
          detail.projection_source = elevated ? "fused_elevated" : "fused_ground";
        } else {
          // 2. Check if this is only a mild compatible miss (keep car crown anchor without layer jump).
          const bool elev_car = em_car > -gm_car;
          const bool elev_plate = em_plate > -gm_plate;
          const double lat_sel = elev_car ? lat_e : lat_g;
          const double along_sel = elev_car ? along_e : along_g;
          const double corr_sel = elev_car ? corr_e : corr_g;
          const double eff_corr_sel =
              (std::abs(lat_sel) <= 30.0)
                  ? corr_sel
                  : (along_sel + std::sqrt(std::max(0.0, 1600.0 - lat_sel * lat_sel)));
          const double plate_margin_sel = elev_car ? em_plate : -gm_plate;
          const bool mild_compat_miss =
              car_plate_compatible &&
              std::isfinite(eff_corr_sel) &&
              std::abs(lat_sel) <= 50.0 &&
              std::abs(eff_corr_sel) <= 60.0 &&
              !(elev_car != elev_plate && std::abs(plate_margin_sel) >= 20.0);
          if (mild_compat_miss) {
            elevated = elev_car;
            center = elevated ? deck : ground;
            detail.has_depth_metrics = true;
            detail.lateral_residual_cm = lat_sel;
            detail.along_ray_delta_cm = along_sel;
            detail.depth_correction_cm = corr_sel;
            detail.depth_refined = false;
            detail.depth_reject_reason = elev_car ? rej_e : rej_g;
            detail.projection_source = elevated ? "crown_elevated" : "crown_ground";
          } else {
            // 3. Genuine conflict/incompatibility: evaluate terrain-consistent plate-only chassis on both layers.
            const auto pch_g = plate_only_chassis(pg, -plate_ray.delta);
            const auto pch_e = plate_only_chassis(pe, -plate_ray.delta);
            const bool in_g = is_in_calibration_span(pch_g.x, pch_g.y) && margin(pch_g) < 0.0;
            const bool in_e = is_in_calibration_span(pch_e.x, pch_e.y) && margin(pch_e) > 0.0;
            const double sg = in_g ? (-margin(pch_g) + 0.5 * (-gm_plate)) : -1e9;
            const double se = in_e ? (margin(pch_e) + 0.5 * em_plate) : -1e9;
            const double best_s = std::max(sg, se);
            const double gap_s = std::abs(se - sg);
            bool pick_valid = false;
            if (in_g || in_e) {
              if (best_s >= 15.0 && gap_s >= 15.0) {
                elevated = se > sg;
                pick_valid = true;
              } else if (prev_ref_xy.has_value()) {
                const double dg = in_g ? prev_dist(pch_g) : 1e9;
                const double de = in_e ? prev_dist(pch_e) : 1e9;
                if (std::min(dg, de) <= 120.0 && std::abs(dg - de) >= 30.0) {
                  elevated = de < dg;
                  pick_valid = true;
                }
              }
            }
            detail.has_depth_metrics = true;
            const bool show_e = (se >= sg);
            detail.lateral_residual_cm = show_e ? lat_e : lat_g;
            detail.along_ray_delta_cm = show_e ? along_e : along_g;
            detail.depth_correction_cm = show_e ? corr_e : corr_g;
            detail.depth_refined = false;
            if (!pick_valid) {
              detail.layer = elevated ? "elevated" : "ground";
              detail.projection_source = "ambiguous_car_plate_incompat";
              detail.depth_reject_reason = !car_plate_compatible ? "car_plate_incompatible" : (show_e ? rej_e : rej_g);
              detail.valid = false;
              detail.reject_reason = "ambiguous_car_plate_incompat";
              return detail;
            }
            center = elevated ? pch_e : pch_g;
            detail.depth_reject_reason = !car_plate_compatible ? "car_plate_incompatible" : (elevated ? rej_e : rej_g);
            detail.projection_source = elevated ? "plate_fallback_elevated" : "plate_fallback_ground";
          }
        }
      }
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

  detail.has_diag = true;
  detail.has_ground_car = true;
  detail.ground_car_ref_xy = convert_map_point(Point2d{gx, gy}).second;
  detail.projection_source = "homography_ground";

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
  double hx = 0.0, hy = 0.0;
  std::string h_err;
  if (apply_homography_double(M_height_r_, cx, cy, hx, hy, h_err)) {
    detail.has_elevated_car = true;
    detail.elevated_car_ref_xy = convert_map_point(Point2d{hx, hy}).second;
  }
  if (color[0] == 0 && color[1] == 0 && color[2] == 0) {
    detail.layer = "ground";
  } else {
    if (!detail.has_elevated_car) {
      detail.layer = "elevated";
      detail.valid = false;
      detail.reject_reason = h_err;
      return detail;
    }
    rx = hx;
    ry = hy;
    detail.layer = "elevated";
    detail.projection_source = "homography_elevated";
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
