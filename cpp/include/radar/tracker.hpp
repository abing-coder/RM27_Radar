#pragma once

#define RM27_HAS_T1_IDENTITY_OPTIONS 1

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
  double last_reliable_time = 0.0;
  double lost_since_time = -1.0;
  double last_reacq_gap_s = 0.0;
  bool last_match_low_conf = false;
  int consecutive_low_conf_matches = 0;
  bool reacq_unverified = false;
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

struct VehicleTrackerOptions {
  // T1 opt-in reacquisition guards (all default OFF -> preserves baseline bit-for-bit)
  bool restrict_lost_low_conf_reacq = false;
  double max_lost_low_reacq_seconds = 0.6;
  double lost_low_reacq_max_cost = 0.55;
  double suspicious_reacq_lost_seconds = 0.8;
  // U3 opt-in: allow already-LOST tracks past max_lost_low_reacq_seconds to keep
  // position tracking ONLY on very tight low-conf matches (cost <= threshold),
  // always marking reacq_unverified=true so identity stays withheld until fresh armor.
  double low_conf_position_keep_max_cost = 0.0;
};

class VehicleTracker {
 public:
  VehicleTracker(double high_confidence = 0.30,
                 double low_confidence = 0.10,
                 int confirm_hits = 2,
                 double remove_seconds = 3.0,
                 const VehicleTrackerOptions& options = VehicleTrackerOptions{});

  void set_options(const VehicleTrackerOptions& options) { options_ = options; }
  const VehicleTrackerOptions& options() const { return options_; }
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
                   double assoc_cost = -1.0,
                   bool is_high_conf = true,
                   bool was_lost = false);
  void create_track(const CarDetection& det, double timestamp);

  double high_confidence_;
  double low_confidence_;
  int confirm_hits_;
  double remove_seconds_;
  VehicleTrackerOptions options_;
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
  std::set<std::string> uncommitted_conflict_labels;
  int conflict_paused_frame = -1;
  std::map<std::string, int> label_evidence_frames;
  std::map<std::string, int> label_last_frame;
  std::map<std::string, double> label_last_time_s;
  // U1 per-(track, label) revocation boundary and distinct recent-frame tracking.
  std::map<std::string, int> revoked_at_frame;
  std::map<std::string, double> revoked_at_time_s;
  std::map<std::string, int> post_revoke_evidence_frames;
  std::map<std::string, int> post_revoke_last_frame;
  std::map<std::string, double> post_revoke_scores;
  int last_confirm_step_frame = -1;
  std::map<std::string, std::vector<std::pair<int, double>>> label_recent_frames;
  int reacq_empty_queries = 0;
  std::vector<IdentityVote> history_votes;
  // H3 out-of-roster contradiction frames (per raw out-of-roster label -> [(frame_idx, ts)]).
  std::map<std::string, std::vector<std::pair<int, double>>> oor_recent_frames;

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
  // T1 opt-in reacquisition & challenger slot-release guards (all default OFF -> preserves baseline)
  bool per_label_freshness = false;
  bool release_stale_on_challenger = false;
  double challenger_holder_stale_s = 1.5;
  double challenger_max_age_s = 0.6;
  int challenger_min_frames = 1;
  double challenger_min_score = 0.45;
  bool revoke_unverified_reacq = false;
  int max_unverified_low_conf_frames = 3;
  double reacq_stale_evidence_s = 1.0;
  bool filter_unconfirmable_confirmed_when_stale = false;
  // H3 opt-in multi-frame out-of-roster contradiction guard (default OFF; never publishes R2/etc.).
  bool revoke_on_out_of_roster_conflict = false;
  int out_of_roster_conflict_min_frames = 5;
  double out_of_roster_holder_stale_s = 1.5;
  // Opt-in conflict-gated reacquisition guard (default OFF -> preserves existing modes bit-for-bit).
  bool reacq_conflict_guard = false;
};

struct AddEvidenceResult {
  bool accepted = false;
  std::string reject_reason;
};

struct IdentityAssignDebug {
  int track_id = -1;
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
  double best_prob = 0.0;
  double margin = 0.0;
  std::string reject_reason;
  int prev_slot_track_id = -1;
  int prev_filter_track_id = -1;
  bool filter_reset_triggered = false;
  std::string handoff_reason;
};

struct IdentitySlot {
  std::string name;
  WorldKalman world_filter;
  std::optional<int> track_id;
  // Tracks which vehicle track currently owns world_filter / display / blind state.
  // Intentionally NOT cleared by revoke_label so a subsequent handoff still detects track switch.
  std::optional<int> filter_track_id;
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
    filter_track_id.reset();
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
  AddEvidenceResult add_evidence(const ArmorEvidence& evidence, int frame_idx = -1, double timestamp_s = -1.0);
  void add_out_of_roster_evidence(int track_id,
                                  const std::string& raw_label,
                                  char committed_color,
                                  int frame_idx = -1,
                                  double timestamp_s = -1.0);
  bool was_conflict_paused(int track_id) const {
    auto it = track_states_.find(track_id);
    return it != track_states_.end() &&
           it->second.conflict_paused_frame >= 0 &&
           it->second.conflict_paused_frame == current_frame_idx_;
  }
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
  void revoke_label(int tid,
                    IdentityTrackState& st,
                    const std::string& label,
                    int frame_idx,
                    double timestamp_s);
  int count_recent_distinct_frames(const IdentityTrackState& st,
                                   const std::string& label,
                                   double timestamp_s,
                                   double window_s) const;
  bool label_age_exceeds(const IdentityTrackState& st,
                         const std::string& label,
                         double timestamp_s,
                         double max_age_s,
                         bool* has_age_out = nullptr) const;
  bool evidence_stale_or_insufficient(const IdentityTrackState& st,
                                      std::string* reason_out = nullptr,
                                      double timestamp_s = -1.0,
                                      const std::string& label = std::string{}) const;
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
                         std::string* gate_reason = nullptr,
                         bool ignore_slot_world_distance = false,
                         bool suppress_holder_bonuses = false);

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
