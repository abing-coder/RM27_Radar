#pragma once

#include "radar/config.hpp"
#include "radar/types.hpp"

#include <opencv2/core.hpp>

#include <string>
#include <utility>
#include <vector>

namespace radar {

LightColorEvidence analyze_armor_light_color(const cv::Mat& armor_image,
                                             const RadarConfig& cfg);

class VehicleColorMemory {
 public:
  explicit VehicleColorMemory(const RadarConfig& cfg);

  /// Returns {resolved_label, used_hold, committed}.
  std::tuple<std::string, bool, bool> resolve(const std::string& model_label,
                                              char detected_color,
                                              const Box& car_box,
                                              int current_frame,
                                              double model_confidence = 0.0,
                                              double detected_confidence = 0.0,
                                              int detected_bars = 2,
                                              const std::string& detected_kind = "");
  char committed_color() const { return sticky_committed_color_; }

 private:
  struct TrackEntry {
    std::string number;
    char committed_color = '\0';
    char candidate_color = '\0';
    int candidate_count = 0;
    int candidate_required_count = 0;
    char fallback_color = '\0';
    double fallback_confidence = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double w = 0.0;
    double h = 0.0;
    Box box;
    int last_seen_frame = -1;
    int updated_frame = -1;
    std::vector<std::pair<int, char>> compact_window;
  };

  TrackEntry* find_track(double cx, double cy, double w, double h, const Box& box,
                         const std::string& number, int current_frame);

  double max_center_distance_;
  double max_size_change_ratio_;
  double min_box_iou_;
  int max_missed_frames_;
  int confirmation_count_;
  int switch_confirmation_count_;
  int single_bar_confirmation_count_;
  int compact_pair_confirmation_count_;
  bool compact_pair_window_enabled_;
  int compact_pair_window_frames_;
  int compact_pair_window_min_hits_;
  bool compact_pair_window_require_model_agreement_;
  int model_only_confirmation_count_;
  double model_only_min_confidence_;
  double model_only_max_conflicting_light_confidence_;
  bool require_model_agreement_;
  char sticky_committed_color_ = '\0';
  std::vector<TrackEntry> tracks_;
};

}  // namespace radar
