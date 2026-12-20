#pragma once

#include "radar/blind_zone.hpp"
#include "radar/kalman.hpp"
#include "radar/types.hpp"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace radar {

double box_iou(const Box& a, const Box& b);

struct VehicleTrack {
  int track_id = -1;
  BoxKalman filter;
  TrackState state = TrackState::TENTATIVE;
  int hits = 1;
  int misses = 0;
  double last_seen_time = 0.0;
  double last_update_time = 0.0;
  double confidence = 0.0;
  int plate_request = -1;  // Per-frame index into the pre-association ROI batch.
  char plate_team = 0;     // Zero leaves geometric association unchanged.
  std::optional<Point2d> sim_position_cm = std::nullopt;  // Vision only, no Gazebo state.
  bool observed = true;
  double last_assoc_cost = -1.0;
  bool has_last_assoc_cost = false;
  std::optional<Point2d> world_measurement;
  std::optional<Point2d> display_measurement;
  std::optional<Box> last_armor_box;
  std::optional<Point2d> last_armor_car_center;
  std::optional<Box> last_detection_box;

  Box box() const { return filter.box(); }
  Box measurement_box() const {
    if (observed && last_detection_box.has_value()) {
      return *last_detection_box;
    }
    return filter.box();
  }
};

class VehicleTracker {
 public:
  VehicleTracker(double high_confidence = 0.30,
                 double low_confidence = 0.10,
                 int confirm_hits = 2,
                 double remove_seconds = 3.0);

  std::vector<VehicleTrack*> update(const std::vector<CarDetection>& detections, double timestamp);
  void reset();

 private:
  static double pair_cost(const VehicleTrack& track, const CarDetection& det);
  void associate(const std::vector<VehicleTrack*>& tracks,
                 const std::vector<CarDetection>& detections,
                 double max_cost,
                 std::vector<std::pair<int, int>>& out_matches,
                 std::vector<int>& out_unmatched_tracks,
                 std::vector<int>& out_unmatched_dets) const;
  void apply_match(VehicleTrack& track,
                   const CarDetection& det,
                   double timestamp,
                   double assoc_cost = -1.0);
  void create_track(const CarDetection& det, double timestamp);

  double high_confidence_;
  double low_confidence_;
  int confirm_hits_;
  double remove_seconds_;
  std::map<int, VehicleTrack> tracks_;
  int next_track_id_ = 1;
};

struct IdentityVote {
  int frame_idx = -1;
  std::string label;
  double confidence = 0.0;
  double timestamp_s = -1.0;
};

struct IdentityTrackState {
  std::map<std::string, double> scores;
  std::string confirmed_label;
  std::string candidate_label;
  int candidate_count = 0;
  double confidence = 0.0;
  int last_evidence_frame = -1;
  double last_evidence_time_s = -1.0;
  bool has_last_evidence_time = false;
  std::set<std::string> fresh_labels;
  std::map<std::string, int> label_evidence_frames;
  std::map<std::string, int> label_last_frame;
  std::vector<IdentityVote> history_votes;

  std::map<std::string, double> probabilities() const;
  std::map<std::string, double> effective_probabilities(double prior = 0.0) const;
  double effective_probability(const std::string& label, double prior = 0.0) const;
  double total_evidence() const;
};

struct IdentityOptions {
  bool require_fresh_evidence_for_confirm = false;  // I1
  double min_total_evidence = 0.0;                  // I2a
  int max_evidence_age_frames = 0;                  // I2b (0 = disabled)
  bool gate_color_conflict = false;                 // I3a
  bool gate_motion_unreachable = false;             // I3b
  double max_rebind_speed_cm_s = 450.0;
  double rebind_margin_cm = 180.0;
  double max_motion_gate_age_s = 3.0;
  bool reset_filter_on_track_switch = false;        // I4
  double filter_reset_gap_s = 1.0;
  // Stage 5 S5.1 opt-in enhancements (all off/0/default -> preserves I0 bit-for-bit)
  bool filter_unconfirmable_before_assign = false;  // C1
  double evidence_strength_prior = 0.0;             // C2
  int min_label_evidence_frames = 0;                // C2 (0 = disabled)
  double unmatched_cost = 1.4;
  // M3 PnX-inspired opt-in finite-history smoothing (all 0/off -> preserves I0..C3 bit-for-bit)
  int history_window_frames = 0;
  double switch_margin = 0.0;
  double stale_label_timeout_s = 0.0;
};

struct IdentityAssignDebug {
  int track_id = -1;
  std::map<std::string, double> raw_scores;
  double total_evidence = 0.0;
  int last_evidence_frame = -1;
  std::string proposed_label;
  std::string confirmed_before;
  std::string confirmed_after;
  std::string candidate_label;
  int candidate_count = 0;
  double best_prob = 0.0;
  double margin = 0.0;
  std::string reject_reason;
};

struct IdentitySlot {
  std::string name;
  WorldKalman world_filter;
  std::optional<int> track_id;
  std::optional<double> last_measured_time;
  std::optional<Point2d> last_display_xy;
  double confidence = 0.0;
  std::optional<int> guess_index;
  std::optional<double> guess_started_at;
  double blind_last_progress = 0.0;
  BlindZoneTrackCache blind_cache;

  void clear() {
    world_filter.reset_keep_config();
    track_id.reset();
    last_measured_time.reset();
    last_display_xy.reset();
    confidence = 0.0;
    guess_index.reset();
    guess_started_at.reset();
    blind_last_progress = 0.0;
    blind_cache.clear();
  }
};

class IdentityManager {
 public:
  IdentityManager(const std::vector<std::string>& class_names,
                  double decay = 0.85,
                  double min_confidence = 0.60,
                  double min_margin = 0.15,
                  int confirm_hits = 3,
                  int switch_hits = 5,
                  const IdentityOptions& options = IdentityOptions{});

  void reset();
  void set_options(const IdentityOptions& options) { options_ = options; }
  const IdentityOptions& options() const { return options_; }
  void begin_frame(const std::vector<int>& track_ids, int frame_idx = -1);
  void add_evidence(const ArmorEvidence& evidence, int frame_idx = -1, double timestamp_s = -1.0);
  bool has_confirmed_identity(int track_id) const {
    auto it = track_states_.find(track_id);
    return it != track_states_.end() && !it->second.confirmed_label.empty();
  }
  std::string confirmed_label(int track_id) const {
    auto it = track_states_.find(track_id);
    return (it != track_states_.end()) ? it->second.confirmed_label : std::string{};
  }
  int last_evidence_frame(int track_id) const {
    auto it = track_states_.find(track_id);
    return (it != track_states_.end()) ? it->second.last_evidence_frame : -1;
  }
  std::map<std::string, VehicleTrack*> assign(
      const std::vector<VehicleTrack*>& tracks,
      const std::map<int, Point2d>& world_positions,
      std::map<int, IdentityAssignDebug>* out_debug = nullptr,
      const std::map<int, char>* committed_colors = nullptr,
      double timestamp = -1.0);

  std::map<std::string, IdentitySlot>& slots() { return slots_; }
  const std::vector<std::string>& class_names() const { return class_names_; }

 private:
  IdentityTrackState& state_for(int track_id);
  bool evidence_stale_or_insufficient(const IdentityTrackState& st,
                                      std::string* reason_out = nullptr,
                                      double timestamp_s = -1.0) const;
  void recompute_scores_from_window(IdentityTrackState& st) const;
  bool confirmable_for_label(const IdentityTrackState& st,
                             const std::string& class_name,
                             double* out_prob = nullptr,
                             double* out_margin = nullptr,
                             std::string* out_reason = nullptr) const;
  double assignment_cost(const VehicleTrack& track,
                         const std::string& class_name,
                         const std::optional<Point2d>& world_position,
                         char committed_color = '\0',
                         double timestamp = -1.0,
                         std::string* gate_reason = nullptr);

  std::vector<std::string> class_names_;
  double decay_;
  double min_confidence_;
  double min_margin_;
  int confirm_hits_;
  int switch_hits_;
  IdentityOptions options_;
  int current_frame_idx_ = 0;
  std::map<int, IdentityTrackState> track_states_;
  std::map<std::string, IdentitySlot> slots_;
};

}  // namespace radar
