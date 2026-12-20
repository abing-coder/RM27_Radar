#pragma once

#include "radar/types.hpp"

#include <optional>
#include <string>
#include <vector>

namespace radar {

struct AnchorConfig {
  std::string point_source = "car_bottom";
  double car_x_ratio = 0.5;
  double car_y_ratio = 0.92;
  double armor_x_ratio = 0.5;
  double armor_y_ratio = 1.5;
  double min_armor_width_px = 6.0;
  double min_armor_height_px = 5.0;
  double min_armor_aspect = 0.6;
  double max_armor_aspect = 5.0;
  double joint_armor_weight = 0.5;
};

struct AnchorSelection {
  Point2d px;
  std::string source_used;      // "car_bottom", "armor_bottom", "joint_armor_car"
  std::string fallback_reason;  // "" if primary source succeeded
  bool used_fallback = false;
  bool edge_clipped = false;
};

/// Normalize legacy point_source aliases and reject unknown values.
/// Simulation-only modes ("shared_crown", "shared_fused") are accepted only when allow_sim_modes=true.
std::string normalize_point_source(const std::string& raw, bool allow_sim_modes = false);

/// Map a detection box inside a letterboxed ROI tile back to original image coordinates.
/// Tile coords satisfy: tile_x = (img_x - crop_x) * scale + pad_x.
Box unmap_roi_box_to_image(const Box& tile_box,
                           double crop_x,
                           double crop_y,
                           double scale,
                           double pad_x,
                           double pad_y,
                           int img_w = 0,
                           int img_h = 0);

/// Deterministically choose the best same-frame armor detection for anchoring.
/// Ordering: highest confidence, then largest area, then lowest (x1, y1).
std::optional<ArmorDetection> select_best_same_frame_armor(
    const std::vector<ArmorDetection>& same_frame_armors);

/// Pure anchor selector shared across competition and simulation pipelines.
/// Caller MUST pass only same-frame armor boxes (never a stale last_armor_box).
AnchorSelection select_projection_anchor(const Box& car_box,
                                         const std::optional<Box>& same_frame_armor_box,
                                         const AnchorConfig& cfg,
                                         int img_w = 0,
                                         int img_h = 0);

}  // namespace radar
