#pragma once

#include "radar/types.hpp"

#include <optional>
#include <string>
#include <vector>

namespace radar {

struct PlateAssocConfig {
  float max_dx_ratio = 0.36f;
  float min_rel_y = 0.55f;
  float max_rel_y_overhang = 1.05f;
  float overhang_penalty = 0.80f;
  float cluster_iou_thres = 0.45f;
  float cluster_center_ratio = 0.55f;
  float conflict_conf_ratio = 0.75f;
  float lateral_edge_margin = 0.26f;
  float lateral_edge_min_rel_y = 0.96f;
  bool require_roster_for_conflict = true;
};

// Strictly causal prior-frame hint (never populated from future frames or GT).
struct PlatePriorHint {
  bool valid = false;
  std::string last_label;
  char last_team = 0;
  std::optional<Box> last_plate_box;
};

struct PlateCandidateDiag {
  std::string class_name;
  float confidence = 0.0f;
  Box box;
  float rel_x = 0.0f;
  float rel_y = 0.0f;
  bool kept = false;
  std::string reject_reason;
};

struct PlateAssocResult {
  std::optional<ArmorDetection> selected_plate;
  int selected_cluster_id = -1;
  bool compatible = true;
  std::string compat_reason = "no_plate";
  std::vector<PlateCandidateDiag> candidates;
};

/// Global 1-to-1 car-plate association with cross-ROI physical-plate deduplication
/// and car-plate geometric compatibility checks.
/// Contains zero camera-, field-, or simulation-specific constants.
std::vector<PlateAssocResult> associate_car_plates(
    const std::vector<Box>& car_boxes,
    const std::vector<std::vector<ArmorDetection>>& raw_roi_armors,
    const PlateAssocConfig& cfg = PlateAssocConfig{},
    const std::vector<PlatePriorHint>& prev_hints = {});

}  // namespace radar
