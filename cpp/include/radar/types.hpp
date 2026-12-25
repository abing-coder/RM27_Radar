#pragma once

#include <opencv2/core.hpp>

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace radar {

struct Box {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;

  float width() const { return std::max(0.0f, x2 - x1); }
  float height() const { return std::max(0.0f, y2 - y1); }
  float cx() const { return 0.5f * (x1 + x2); }
  float cy() const { return 0.5f * (y1 + y2); }
};

struct Point2d {
  double x = 0.0;
  double y = 0.0;
};

struct CarDetection {
  Box box;
  float confidence = 0.0f;
  int plate_request = -1;  // Per-frame index into the pre-association ROI batch.
  char plate_team = 0;     // Zero leaves geometric association unchanged.
  std::optional<Point2d> sim_position_cm = std::nullopt;  // Vision only, no Gazebo state.
  bool plate_assoc_compatible = true;
  std::string plate_assoc_reason = "legacy";
  std::vector<std::string> plate_candidates_summary;
};

struct ArmorDetection {
  int class_id = -1;
  std::string class_name;
  Box box;
  float confidence = 0.0f;
  std::vector<std::pair<int, float>> top_k_classes;
};

inline bool is_official_roster_role(const std::string& label) {
  if (label.size() != 2) return false;
  if (label[0] != 'R' && label[0] != 'B') return false;
  return label[1] == '1' || label[1] == '3' || label[1] == '4' || label[1] == '7';
}

inline bool is_valid_2027_robot_name(const std::string& label) {
  return is_official_roster_role(label);
}

inline bool is_reserved_telemetry_role(const std::string& label) {
  if (label.size() != 2) return false;
  if (label[0] != 'R' && label[0] != 'B') return false;
  return label[1] == '2' || label[1] == '6';
}

inline std::vector<std::string> filter_official_roster_names(const std::vector<std::string>& raw) {
  std::vector<std::string> out;
  out.reserve(raw.size());
  for (const auto& s : raw) {
    if (is_official_roster_role(s)) {
      out.push_back(s);
    }
  }
  return out;
}

struct LightColorEvidence {
  char color = '\0';  // 'R', 'B', or '\0'
  double confidence = 0.0;
  int red_pixels = 0;
  int blue_pixels = 0;
  int red_bars = 0;
  int blue_bars = 0;
  std::string kind;  // "pair", "compact_pair", "single", "pixels", or ""
};

struct ArmorEvidence {
  int track_id = -1;
  std::string label;
  double confidence = 0.0;
  Box box;
  char light_color = '\0';
  double light_confidence = 0.0;
  std::string light_kind;
  int light_bars = 0;
  bool color_committed = false;
};

enum class TrackState {
  TENTATIVE,
  CONFIRMED,
  LOST,
  REMOVED,
};

inline const char* track_state_str(TrackState s) {
  switch (s) {
    case TrackState::TENTATIVE: return "tentative";
    case TrackState::CONFIRMED: return "confirmed";
    case TrackState::LOST: return "lost";
    case TrackState::REMOVED: return "removed";
  }
  return "unknown";
}

enum class TargetState {
  MEASURED,
  OCCLUSION_HOLD,
  BLIND_PREDICTION,
  MISSING,
};

inline const char* target_state_str(TargetState s) {
  switch (s) {
    case TargetState::MEASURED: return "measured";
    case TargetState::OCCLUSION_HOLD: return "occlusion_hold";
    case TargetState::BLIND_PREDICTION: return "blind_prediction";
    case TargetState::MISSING: return "missing";
  }
  return "missing";
}

struct TargetOutput {
  std::string name;
  TargetState state = TargetState::MISSING;
  std::optional<Point2d> position_cm;
  std::optional<Point2d> raw_position_cm;
  std::optional<Point2d> filtered_position_cm;
  std::optional<Point2d> predicted_position_cm;
  std::optional<Point2d> display_xy;
  std::optional<Point2d> anchor_px;
  std::string source_used;
  std::string layer;
  std::string reject_reason;
  std::string fallback_reason;
  double confidence = 0.0;
  std::optional<double> observed_at;
  double captured_at = 0.0;
  std::optional<double> data_age_s;
  std::optional<int> track_id;
  std::optional<Box> car_box;
  std::optional<Box> armor_box;
  std::string blind_stop_reason;
  std::string blind_route_name;

  bool valid() const {
    return position_cm.has_value() && state != TargetState::MISSING;
  }
};

struct FrameDiagnostics {
  int vehicle_detections = 0;
  int car_dets_high = 0;
  int car_dets_low = 0;
  int active_tracks = 0;
  int visible_tracks = 0;
  int confirmed_tracks = 0;
  int roi_requests = 0;
  int armor_detections = 0;
  int armors_raw = 0;
  int armors_post_topk = 0;
  int armors_in_roster = 0;
  int armors_color_committed = 0;
  int armors_identity_voted = 0;
  int armors_identity_accepted = 0;
  std::map<std::string, int> armors_identity_rejected;
  int armors_used_for_projection = 0;
  int out_of_roster_armors = 0;
  std::map<std::string, int> out_of_roster_labels;
  double car_ms = 0.0;
  double armor_ms = 0.0;
  double post_ms = 0.0;
  double total_ms = 0.0;
};

struct ArmorTrace {
  int roi_request_idx = -1;
  int class_id = -1;
  std::string raw_class_name;
  float confidence = 0.0f;
  std::vector<std::pair<int, float>> top_k_classes;
  Box box;
  char light_color = '\0';
  double light_confidence = 0.0;
  std::string light_kind;
  int light_bars = 0;
  bool used_color_hold = false;
  bool color_committed = false;
  std::string resolved_label;
  bool in_roster = false;
  bool digit_verify_triggered = false;
  std::string digit_verify_reason;
  std::string digit_verify_pred;
  double digit_verify_conf = 0.0;
  bool digit_verify_applied = false;
  bool digit_verify_bypassed = false;
  bool digit_verify_non_publishable = false;
};

struct TrackTrace {
  int track_id = -1;
  TrackState state = TrackState::TENTATIVE;
  int hits = 0;
  int misses = 0;
  bool observed = false;
  double assoc_cost = -1.0;
  bool has_assoc_cost = false;
  Box car_box;

  bool armor_queried = false;
  std::string armor_skip_reason;
  int roi_request_idx = -1;
  Box roi_crop_box;
  float roi_scale = 1.0f;
  float roi_pad_x = 0.0f;
  float roi_pad_y = 0.0f;
  std::vector<ArmorTrace> armors;

  std::map<std::string, double> raw_scores;
  double total_evidence = 0.0;
  int last_evidence_frame = -1;
  int last_confirmed_label_evidence_frame = -1;
  double last_confirmed_label_age_s = -1.0;
  double last_reacq_gap_s = 0.0;
  bool reacq_unverified = false;
  bool conflict_paused = false;
  std::string proposed_label;
  std::string confirmed_before;
  std::string confirmed_after;
  std::string candidate_label;
  int candidate_count = 0;
  std::string identity_reject_reason;

  bool has_projection = false;
  Point2d proj_input_px;
  std::string proj_layer;
  bool proj_clamped = false;
  Point2d raw_proj_map_xy;
  Point2d raw_clipped_map_xy;
  Point2d raw_proj_referee_xy;
  Point2d raw_clipped_referee_xy;
  Point2d box_bottom_px;
  Point2d box_bottom_proj_referee_xy;
  std::string projection_source;
  bool plate_assoc_compatible = true;
  std::string plate_assoc_reason;
  bool has_plate_center_px = false;
  Point2d plate_center_px;
  bool has_proj_hypotheses = false;
  Point2d ground_car_ref_xy;
  Point2d elevated_car_ref_xy;
  double ground_car_margin = 0.0;
  double elevated_car_margin = 0.0;
  bool has_plate_hypotheses = false;
  Point2d ground_plate_ref_xy;
  Point2d elevated_plate_ref_xy;
  double ground_plate_margin = 0.0;
  double elevated_plate_margin = 0.0;
  bool has_depth_metrics = false;
  double lateral_residual_cm = 0.0;
  double along_ray_delta_cm = 0.0;
  double depth_correction_cm = 0.0;
  bool depth_refined = false;
  std::string depth_reject_reason;
  std::vector<std::string> plate_candidates_summary;

  std::string final_target;
  TargetState final_state = TargetState::MISSING;
  double final_confidence = 0.0;
  std::optional<Point2d> filtered_referee_xy;
};

struct FrameTrace {
  bool captured = false;
  size_t roi_pool_capacity = 0;
  size_t roi_queries_requested = 0;
  size_t roi_queries_executed = 0;
  std::vector<CarDetection> raw_car_detections;
  std::vector<TrackTrace> tracks;
  std::map<std::string, TargetOutput> out_of_roster_targets;
  std::map<std::string, int> raw_out_of_roster_counts;
  std::map<std::string, int> verifier_non_publishable_counts;
  std::map<std::string, int> bound_illegal_role_counts;
};

struct AlgorithmFrameResult {
  std::map<std::string, TargetOutput> targets;
  cv::Mat annotated_camera;
  cv::Mat annotated_map;
  FrameDiagnostics diagnostics;
  FrameTrace trace;
};

}  // namespace radar
