#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace radar {

struct FrameMetadata {
  std::string source;
  uint64_t seq = 0;
  int64_t capture_time_ns = 0;
  std::string clock_domain;
  int64_t recv_mono_ns = 0;
  std::string time_fallback_source;
  int64_t source_frame_idx = -1;
  uint64_t stream_generation = 1;
  bool reset_required = false;
  std::string media_time_source;
  std::string media_time_fallback_reason;
};

struct ArmorLabelMapResult {
  std::string raw_label;
  std::string role_name;
  bool accepted = false;
  std::string reason;
};

inline bool is_valid_2027_robot_name(const std::string& name) {
  if (name.size() != 2) return false;
  char side = static_cast<char>(std::toupper(static_cast<unsigned char>(name[0])));
  char role = name[1];
  return (side == 'R' || side == 'B') &&
         (role == '1' || role == '3' || role == '4' || role == '7');
}

inline bool is_official_roster_role(const std::string& name) {
  return is_valid_2027_robot_name(name);
}

inline std::vector<std::string> filter_official_roster_names(const std::vector<std::string>& raw) {
  std::vector<std::string> out;
  out.reserve(raw.size());
  for (const auto& s : raw) {
    if (is_official_roster_role(s)) out.push_back(s);
  }
  return out;
}

inline ArmorLabelMapResult map_armor_class_name(const std::string& label) {
  std::string clean;
  for (unsigned char ch : label) {
    if (!std::isspace(ch)) clean.push_back(static_cast<char>(std::toupper(ch)));
  }
  if (clean.size() == 2 && (clean[0] == 'R' || clean[0] == 'B')) {
    char role = clean[1];
    if (role == '1' || role == '3' || role == '4' || role == '7') {
      return ArmorLabelMapResult{clean, clean, true, "ok"};
    }
    if (role == '2') {
      return ArmorLabelMapResult{clean, "", false, "reserved_role_2"};
    }
    if (role == '5') {
      return ArmorLabelMapResult{clean, "", false, "deprecated_role_5"};
    }
    if (role == '6') {
      return ArmorLabelMapResult{clean, "", false, "reserved_role_6"};
    }
  }
  return ArmorLabelMapResult{clean, "", false, "unknown_label"};
}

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
  int plate_request = -1;
  char plate_team = 0;
  std::optional<Point2d> sim_position_cm = std::nullopt;
};

struct ArmorDetection {
  int class_id = -1;
  std::string class_name;
  Box box;
  float confidence = 0.0f;
};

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

struct AlgorithmFrameResult {
  std::map<std::string, TargetOutput> targets;
  cv::Mat annotated_camera;
  cv::Mat annotated_map;
  FrameDiagnostics diagnostics;
};

}  // namespace radar
