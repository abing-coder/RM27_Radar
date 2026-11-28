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
  std::optional<Point2d> display_xy;
  double confidence = 0.0;
  std::optional<int> track_id;
  std::optional<Box> car_box;
  std::optional<Box> armor_box;

  bool valid() const {
    return position_cm.has_value() && state != TargetState::MISSING;
  }
};

struct UnidentifiedTarget {
  int track_id = -1;
  char camp = '\0';  // 'R' or 'B'
  Point2d position_cm;
  Point2d display_xy;
  double confidence = 0.0;
  Box car_box;
};

struct FrameDiagnostics {
  int vehicle_detections = 0;
  int active_tracks = 0;
  int visible_tracks = 0;
  int armor_detections = 0;
  double car_ms = 0.0;
  double armor_ms = 0.0;
  double post_ms = 0.0;
  double total_ms = 0.0;
};

struct AlgorithmFrameResult {
  std::map<std::string, TargetOutput> targets;
  std::vector<UnidentifiedTarget> unidentified_targets;
  cv::Mat annotated_camera;
  cv::Mat annotated_map;
  FrameDiagnostics diagnostics;
};

}  // namespace radar
