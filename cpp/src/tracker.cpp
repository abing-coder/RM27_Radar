#include "radar/tracker.hpp"
#include "radar/hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace radar {

double box_iou(const Box& a, const Box& b) {
  double left = std::max(a.x1, b.x1);
  double top = std::max(a.y1, b.y1);
  double right = std::min(a.x2, b.x2);
  double bottom = std::min(a.y2, b.y2);
  double inter = std::max(0.0, right - left) * std::max(0.0, bottom - top);
  double a_area = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  double b_area = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  double uni = a_area + b_area - inter;
  return (uni > 0.0) ? (inter / uni) : 0.0;
}

VehicleTracker::VehicleTracker(double high_confidence,
                               double low_confidence,
                               int confirm_hits,
                               double remove_seconds,
                               const VehicleTrackerOptions& options)
    : high_confidence_(high_confidence),
      low_confidence_(low_confidence),
      confirm_hits_(std::max(1, confirm_hits)),
      remove_seconds_(std::max(remove_seconds, 0.1)),
      options_(options) {
  if (low_confidence_ > high_confidence_) {
    throw std::invalid_argument("low_confidence cannot exceed high_confidence");
  }
}

double VehicleTracker::pair_cost(const VehicleTrack& track, const CarDetection& det) {
  if (track.plate_team && det.plate_team && track.plate_team != det.plate_team) {
    return std::numeric_limits<double>::infinity();
  }
  Box pred = track.box();
  double iou = box_iou(pred, det.box);
  double pcx = pred.cx(), pcy = pred.cy();
  double pw = std::max(static_cast<double>(pred.width()), 2.0);
  double ph = std::max(static_cast<double>(pred.height()), 2.0);
  double dcx = det.box.cx(), dcy = det.box.cy();
  double dw = std::max(static_cast<double>(det.box.width()), 2.0);
  double dh = std::max(static_cast<double>(det.box.height()), 2.0);
  double diag = std::max(std::hypot(pw, ph), 10.0);
  double center_dist = std::hypot(dcx - pcx, dcy - pcy) / diag;
  double size_change = std::min(std::abs(std::log(dw / pw)) + std::abs(std::log(dh / ph)), 2.0) / 2.0;
  if (iou < 0.01 && center_dist > 1.5) {
    return std::numeric_limits<double>::infinity();
  }
  const double image_cost = 0.55 * (1.0 - iou) + 0.30 * std::min(center_dist, 1.0) + 0.15 * size_change;
  if (track.sim_position_cm && det.sim_position_cm) {
    // Overlapping image boxes can be several metres apart on the ground.
    // Allow projection noise plus travel since the last observed frame.
    const double dt = std::max(0., track.last_update_time - track.last_seen_time);
    const double travel = std::hypot(det.sim_position_cm->x - track.sim_position_cm->x,
                                     det.sim_position_cm->y - track.sim_position_cm->y);
    const double limit = 65. + 230. * dt;
    if (travel > limit) return std::numeric_limits<double>::infinity();
    return .55 * image_cost + .45 * travel / limit;
  }
  return image_cost;
}

void VehicleTracker::associate(const std::vector<VehicleTrack*>& tracks,
                               const std::vector<CarDetection>& detections,
                               double max_cost,
                               std::vector<std::pair<int, int>>& out_matches,
                               std::vector<int>& out_unmatched_tracks,
                               std::vector<int>& out_unmatched_dets) const {
  out_matches.clear();
  out_unmatched_tracks.clear();
  out_unmatched_dets.clear();

  const int n = static_cast<int>(tracks.size());
  const int m = static_cast<int>(detections.size());
  if (n == 0 || m == 0) {
    for (int i = 0; i < n; ++i) out_unmatched_tracks.push_back(i);
    for (int j = 0; j < m; ++j) out_unmatched_dets.push_back(j);
    return;
  }

  std::vector<std::vector<double>> costs(n, std::vector<double>(m, 1e6));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      double c = pair_cost(*tracks[i], detections[j]);
      if (std::isfinite(c)) costs[i][j] = c;
    }
  }

  auto assigned = solve_linear_sum_assignment(costs);
  std::set<int> matched_rows, matched_cols;
  for (const auto& [r, c] : assigned) {
    if (costs[r][c] <= max_cost) {
      out_matches.emplace_back(r, c);
      matched_rows.insert(r);
      matched_cols.insert(c);
      tracks[r]->last_assoc_cost = costs[r][c];
      tracks[r]->has_last_assoc_cost = true;
    }
  }
  for (int i = 0; i < n; ++i) {
    if (!matched_rows.count(i)) out_unmatched_tracks.push_back(i);
  }
  for (int j = 0; j < m; ++j) {
    if (!matched_cols.count(j)) out_unmatched_dets.push_back(j);
  }
}

void VehicleTracker::apply_match(VehicleTrack& track,
                                 const CarDetection& det,
                                 double timestamp,
                                 double assoc_cost,
                                 bool is_high_conf,
                                 bool was_lost) {
  const double gap = (was_lost && track.lost_since_time >= 0.0 && timestamp >= track.lost_since_time)
                         ? (timestamp - track.lost_since_time)
                         : ((timestamp >= track.last_seen_time) ? (timestamp - track.last_seen_time) : 0.0);
  track.sim_position_cm = det.sim_position_cm;
  track.plate_request = det.plate_request;
  if (det.plate_team) track.plate_team = det.plate_team;
  track.last_detection_box = det.box;
  track.filter.update(det.box);
  track.last_seen_time = timestamp;
  track.last_update_time = timestamp;
  track.confidence = det.confidence;
  track.observed = true;
  track.last_match_low_conf = !is_high_conf;
  if (is_high_conf) {
    track.last_reliable_time = timestamp;
    track.consecutive_low_conf_matches = 0;
    if (was_lost) {
      track.last_reacq_gap_s = gap;
      if (options_.suspicious_reacq_lost_seconds > 0.0 &&
          gap > options_.suspicious_reacq_lost_seconds) {
        track.reacq_unverified = true;
      } else {
        track.reacq_unverified = false;
      }
    }
  } else {
    track.consecutive_low_conf_matches += 1;
    if (was_lost) {
      track.last_reacq_gap_s = gap;
      track.reacq_unverified = true;
    }
  }
  track.lost_since_time = -1.0;
  if (assoc_cost >= 0.0) {
    track.last_assoc_cost = assoc_cost;
    track.has_last_assoc_cost = true;
  }
  track.misses = 0;
  track.hits += 1;
  if (track.state == TrackState::LOST || track.state == TrackState::CONFIRMED || track.hits >= confirm_hits_) {
    track.state = TrackState::CONFIRMED;
  }
}

void VehicleTracker::create_track(const CarDetection& det, double timestamp) {
  int tid = next_track_id_++;
  VehicleTrack t;
  t.track_id = tid;
  t.filter = BoxKalman(det.box, timestamp);
  t.state = (confirm_hits_ <= 1) ? TrackState::CONFIRMED : TrackState::TENTATIVE;
  t.hits = 1;
  t.last_seen_time = timestamp;
  t.last_update_time = timestamp;
  t.last_reliable_time = timestamp;
  t.lost_since_time = -1.0;
  t.last_reacq_gap_s = 0.0;
  t.last_match_low_conf = false;
  t.consecutive_low_conf_matches = 0;
  t.reacq_unverified = false;
  t.confidence = det.confidence;
  t.observed = true;
  t.sim_position_cm = det.sim_position_cm;
  t.plate_request = det.plate_request;
  t.plate_team = det.plate_team;
  t.last_detection_box = det.box;
  tracks_.emplace(tid, std::move(t));
}

std::vector<VehicleTrack*> VehicleTracker::update(const std::vector<CarDetection>& detections,
                                                  double timestamp) {
  std::vector<CarDetection> high, low;
  for (const auto& d : detections) {
    if (d.confidence < low_confidence_) continue;
    if (d.confidence >= high_confidence_) high.push_back(d);
    else low.push_back(d);
  }

  std::vector<VehicleTrack*> active;
  for (auto& [tid, tr] : tracks_) {
    if (tr.state == TrackState::REMOVED) continue;
    tr.filter.predict(timestamp);
    tr.last_update_time = timestamp;
    tr.observed = false;
    tr.plate_request = -1;
    tr.has_last_assoc_cost = false;
    tr.last_assoc_cost = -1.0;
    tr.world_measurement.reset();
    tr.display_measurement.reset();
    active.push_back(&tr);
  }

  std::vector<std::pair<int, int>> matches;
  std::vector<int> unmatched_tracks, unmatched_high;
  associate(active, high, 0.85, matches, unmatched_tracks, unmatched_high);
  for (const auto& [ti, di] : matches) {
    const bool was_lost = (active[ti]->state == TrackState::LOST);
    apply_match(*active[ti], high[di], timestamp, -1.0, /*is_high_conf=*/true, was_lost);
  }

  std::vector<VehicleTrack*> remaining, recoverable_confirmed, recoverable_lost;
  for (int idx : unmatched_tracks) {
    remaining.push_back(active[idx]);
    if (active[idx]->state == TrackState::CONFIRMED) {
      recoverable_confirmed.push_back(active[idx]);
    } else if (active[idx]->state == TrackState::LOST) {
      recoverable_lost.push_back(active[idx]);
    }
  }

  std::set<int> recovered_ids;
  if (!options_.restrict_lost_low_conf_reacq) {
    std::vector<VehicleTrack*> recoverable;
    for (int idx : unmatched_tracks) {
      if (active[idx]->state == TrackState::CONFIRMED || active[idx]->state == TrackState::LOST) {
        recoverable.push_back(active[idx]);
      }
    }
    std::vector<std::pair<int, int>> low_matches;
    std::vector<int> unused_r, unused_d;
    associate(recoverable, low, 0.70, low_matches, unused_r, unused_d);
    for (const auto& [ti, di] : low_matches) {
      const bool was_lost = (recoverable[ti]->state == TrackState::LOST);
      recovered_ids.insert(recoverable[ti]->track_id);
      apply_match(*recoverable[ti], low[di], timestamp, -1.0, /*is_high_conf=*/false, was_lost);
    }
  } else {
    // Stage 2a: newly unmatched CONFIRMED tracks keep standard low-conf threshold (0.70).
    std::vector<std::pair<int, int>> low_matches_c;
    std::vector<int> unused_c, unused_low_idx;
    associate(recoverable_confirmed, low, 0.70, low_matches_c, unused_c, unused_low_idx);
    for (const auto& [ti, di] : low_matches_c) {
      recovered_ids.insert(recoverable_confirmed[ti]->track_id);
      apply_match(*recoverable_confirmed[ti], low[di], timestamp, -1.0, /*is_high_conf=*/false, /*was_lost=*/false);
    }
    // Stage 2b: already-LOST tracks may only reacquire low-conf within max_lost_low_reacq_seconds
    // and under stricter association cost lost_low_reacq_max_cost.
    std::vector<VehicleTrack*> eligible_lost;
    for (VehicleTrack* tr : recoverable_lost) {
      if (tr->lost_since_time >= 0.0 && timestamp >= tr->lost_since_time &&
          (timestamp - tr->lost_since_time) <= options_.max_lost_low_reacq_seconds) {
        eligible_lost.push_back(tr);
      }
    }
    std::vector<CarDetection> remaining_low;
    remaining_low.reserve(unused_low_idx.size());
    for (int di : unused_low_idx) remaining_low.push_back(low[di]);
    std::vector<std::pair<int, int>> low_matches_l;
    std::vector<int> unused_l, unused_ld;
    associate(eligible_lost, remaining_low, options_.lost_low_reacq_max_cost,
              low_matches_l, unused_l, unused_ld);
    for (const auto& [ti, di] : low_matches_l) {
      recovered_ids.insert(eligible_lost[ti]->track_id);
      apply_match(*eligible_lost[ti], remaining_low[di], timestamp, -1.0, /*is_high_conf=*/false, /*was_lost=*/true);
    }
    // Stage 2c (U3 opt-in): allow LOST tracks past max_lost_low_reacq_seconds to continue
    // position tracking on tight low-conf matches while keeping reacq_unverified=true.
    if (options_.low_conf_position_keep_max_cost > 0.0) {
      std::vector<VehicleTrack*> expired_lost;
      for (VehicleTrack* tr : recoverable_lost) {
        if (recovered_ids.count(tr->track_id)) continue;
        if (tr->lost_since_time >= 0.0 && timestamp >= tr->lost_since_time &&
            (timestamp - tr->lost_since_time) > options_.max_lost_low_reacq_seconds) {
          expired_lost.push_back(tr);
        }
      }
      if (!expired_lost.empty() && !unused_ld.empty()) {
        std::vector<CarDetection> remaining_low_2;
        remaining_low_2.reserve(unused_ld.size());
        for (int di : unused_ld) remaining_low_2.push_back(remaining_low[di]);
        std::vector<std::pair<int, int>> low_matches_p;
        std::vector<int> unused_p, unused_pd;
        associate(expired_lost, remaining_low_2, options_.low_conf_position_keep_max_cost,
                  low_matches_p, unused_p, unused_pd);
        for (const auto& [ti, di] : low_matches_p) {
          recovered_ids.insert(expired_lost[ti]->track_id);
          apply_match(*expired_lost[ti], remaining_low_2[di], timestamp, -1.0,
                      /*is_high_conf=*/false, /*was_lost=*/true);
        }
      }
    }
  }

  for (VehicleTrack* tr : remaining) {
    if (recovered_ids.count(tr->track_id)) continue;
    tr->misses += 1;
    if (tr->state == TrackState::TENTATIVE || (timestamp - tr->last_seen_time > remove_seconds_)) {
      tr->state = TrackState::REMOVED;
    } else {
      if (tr->state != TrackState::LOST) {
        tr->lost_since_time = (tr->last_seen_time >= 0.0) ? tr->last_seen_time : timestamp;
      }
      tr->state = TrackState::LOST;
    }
  }

  for (int di : unmatched_high) {
    create_track(high[di], timestamp);
  }

  std::vector<VehicleTrack*> result;
  for (auto& [tid, tr] : tracks_) {
    if (tr.state != TrackState::REMOVED) result.push_back(&tr);
  }
  return result;
}

void VehicleTracker::reset() {
  tracks_.clear();
  next_track_id_ = 1;
}

std::map<std::string, double> IdentityTrackState::probabilities() const {
  return effective_probabilities(0.0);
}

std::map<std::string, double> IdentityTrackState::effective_probabilities(double prior) const {
  double total = total_evidence() + std::max(0.0, prior);
  std::map<std::string, double> probs;
  for (const auto& [k, v] : scores) {
    probs[k] = (total > 0.0) ? (std::max(v, 0.0) / total) : 0.0;
  }
  return probs;
}

double IdentityTrackState::effective_probability(const std::string& label, double prior) const {
  double total = total_evidence() + std::max(0.0, prior);
  auto it = scores.find(label);
  double val = (it != scores.end()) ? std::max(it->second, 0.0) : 0.0;
  return (total > 0.0) ? (val / total) : 0.0;
}

double IdentityTrackState::total_evidence() const {
  double total = 0.0;
  for (const auto& [k, v] : scores) {
    (void)k;
    total += std::max(v, 0.0);
  }
  return total;
}

IdentityManager::IdentityManager(const std::vector<std::string>& class_names,
                                 double decay,
                                 double min_confidence,
                                 double min_margin,
                                 int confirm_hits,
                                 int switch_hits,
                                 const IdentityOptions& options)
    : class_names_(class_names),
      decay_(std::clamp(decay, 0.0, 1.0)),
      min_confidence_(min_confidence),
      min_margin_(min_margin),
      confirm_hits_(std::max(1, confirm_hits)),
      switch_hits_(std::max(confirm_hits_, switch_hits)),
      options_(options) {
  for (const auto& name : class_names_) {
    IdentitySlot slot;
    slot.name = name;
    slots_[name] = std::move(slot);
  }
}

IdentityTrackState& IdentityManager::state_for(int track_id) {
  auto it = track_states_.find(track_id);
  if (it != track_states_.end()) return it->second;
  IdentityTrackState st;
  for (const auto& n : class_names_) st.scores[n] = 0.0;
  return track_states_.emplace(track_id, std::move(st)).first->second;
}

void IdentityManager::recompute_scores_from_window(IdentityTrackState& st) const {
  if (options_.history_window_frames <= 0) return;
  for (auto& [n, val] : st.scores) val = 0.0;
  const int cutoff = current_frame_idx_ - options_.history_window_frames;
  st.history_votes.erase(
      std::remove_if(st.history_votes.begin(), st.history_votes.end(),
                     [cutoff](const IdentityVote& v) { return v.frame_idx < cutoff; }),
      st.history_votes.end());
  for (const auto& v : st.history_votes) {
    auto it = st.scores.find(v.label);
    if (it == st.scores.end()) continue;
    const int age = std::max(0, current_frame_idx_ - v.frame_idx);
    it->second += v.confidence * std::pow(decay_, age);
  }
}

void IdentityManager::begin_frame(const std::vector<int>& track_ids, int frame_idx) {
  current_frame_idx_ = (frame_idx >= 0) ? frame_idx : (current_frame_idx_ + 1);
  for (auto& [tid, st] : track_states_) {
    (void)tid;
    st.fresh_labels.clear();
    st.uncommitted_conflict_labels.clear();
  }
  for (int tid : track_ids) {
    auto& st = state_for(tid);
    if (options_.history_window_frames > 0) {
      recompute_scores_from_window(st);
    } else {
      for (auto& [n, val] : st.scores) val *= decay_;
    }
    for (auto& [n, val] : st.post_revoke_scores) {
      (void)n;
      val *= decay_;
    }
  }
}

void IdentityManager::revoke_label(int tid,
                                   IdentityTrackState& st,
                                   const std::string& label,
                                   int frame_idx,
                                   double timestamp_s) {
  if (label.empty()) return;
  st.revoked_at_frame[label] = frame_idx;
  st.revoked_at_time_s[label] = timestamp_s;
  if (auto sit = st.scores.find(label); sit != st.scores.end()) {
    sit->second = 0.0;
  }
  st.post_revoke_scores[label] = 0.0;
  st.post_revoke_evidence_frames[label] = 0;
  st.post_revoke_last_frame[label] = -1;
  st.history_votes.erase(
      std::remove_if(st.history_votes.begin(), st.history_votes.end(),
                     [&label](const IdentityVote& v) { return v.label == label; }),
      st.history_votes.end());
  st.label_recent_frames.erase(label);
  st.fresh_labels.erase(label);
  st.oor_recent_frames.clear();
  if (st.confirmed_label == label) {
    st.confirmed_label.clear();
  }
  if (st.candidate_label == label) {
    st.candidate_label.clear();
    st.candidate_count = 0;
  }
  // Clear sticky slot ownership bonus while keeping world_filter/last_measured_time
  // intact so downstream occlusion_hold -> MISSING transition stays clean.
  if (auto slot_it = slots_.find(label); slot_it != slots_.end()) {
    if (slot_it->second.track_id.has_value() && *slot_it->second.track_id == tid) {
      slot_it->second.track_id.reset();
    }
  }
}

int IdentityManager::count_recent_distinct_frames(const IdentityTrackState& st,
                                                  const std::string& label,
                                                  double timestamp_s,
                                                  double window_s) const {
  auto it = st.label_recent_frames.find(label);
  if (it == st.label_recent_frames.end()) return 0;
  int rev_f = -1;
  if (auto rit = st.revoked_at_frame.find(label); rit != st.revoked_at_frame.end()) {
    rev_f = rit->second;
  }
  std::set<int> distinct_frames;
  for (const auto& [f, t] : it->second) {
    if (rev_f >= 0 && f <= rev_f) continue;
    if (window_s > 0.0 && timestamp_s >= 0.0 && t >= 0.0 && timestamp_s >= t) {
      if ((timestamp_s - t) > window_s) continue;
    }
    distinct_frames.insert(f);
  }
  return static_cast<int>(distinct_frames.size());
}

AddEvidenceResult IdentityManager::add_evidence(const ArmorEvidence& evidence, int frame_idx, double timestamp_s) {
  if (!std::isfinite(evidence.confidence)) {
    return AddEvidenceResult{false, "nonfinite_conf"};
  }
  if (std::find(class_names_.begin(), class_names_.end(), evidence.label) == class_names_.end()) {
    return AddEvidenceResult{false, "not_in_roster"};
  }
  auto& st = state_for(evidence.track_id);
  auto it = st.scores.find(evidence.label);
  if (it == st.scores.end()) {
    return AddEvidenceResult{false, "not_in_roster"};
  }
  const double clamped_conf = std::clamp(evidence.confidence, 0.0, 1.0);
  if (!evidence.color_committed) {
    if (clamped_conf >= min_confidence_) {
      st.uncommitted_conflict_labels.insert(evidence.label);
    }
    return AddEvidenceResult{false, "uncommitted_color"};
  }
  const int ef = (frame_idx >= 0) ? frame_idx : current_frame_idx_;
  if (frame_idx >= 0) {
    current_frame_idx_ = std::max(current_frame_idx_, frame_idx);
  }
  // U1: block duplicate/stale frame votes at or before a revocation boundary.
  if (auto rit = st.revoked_at_frame.find(evidence.label); rit != st.revoked_at_frame.end()) {
    if (ef <= rit->second) return AddEvidenceResult{false, "revoked_boundary"};
    st.post_revoke_scores[evidence.label] += clamped_conf;
    auto plit = st.post_revoke_last_frame.find(evidence.label);
    if (plit == st.post_revoke_last_frame.end() || plit->second != ef) {
      st.post_revoke_evidence_frames[evidence.label] += 1;
      st.post_revoke_last_frame[evidence.label] = ef;
    }
  }
  st.last_evidence_frame = ef;
  if (timestamp_s >= 0.0 && std::isfinite(timestamp_s)) {
    st.last_evidence_time_s = timestamp_s;
    st.has_last_evidence_time = true;
    st.label_last_time_s[evidence.label] = timestamp_s;
  }
  {
    auto& recent = st.label_recent_frames[evidence.label];
    bool updated = false;
    for (auto& [rf, rt] : recent) {
      if (rf == ef) {
        if (timestamp_s >= 0.0 && std::isfinite(timestamp_s)) rt = timestamp_s;
        updated = true;
        break;
      }
    }
    if (!updated) {
      recent.emplace_back(ef, (timestamp_s >= 0.0 && std::isfinite(timestamp_s)) ? timestamp_s : -1.0);
      if (recent.size() > 16) recent.erase(recent.begin());
    }
  }
  if (options_.history_window_frames > 0) {
    // At most one vote per (track, frame, label); retain highest confidence for that frame.
    bool replaced = false;
    for (auto& v : st.history_votes) {
      if (v.frame_idx == ef && v.label == evidence.label) {
        if (clamped_conf > v.confidence) v.confidence = clamped_conf;
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      st.history_votes.push_back(IdentityVote{ef, evidence.label, clamped_conf, timestamp_s});
    }
    recompute_scores_from_window(st);
  } else {
    it->second += clamped_conf;
  }
  st.fresh_labels.insert(evidence.label);
  auto lit = st.label_last_frame.find(evidence.label);
  if (lit == st.label_last_frame.end() || lit->second != ef) {
    st.label_evidence_frames[evidence.label] += 1;
    st.label_last_frame[evidence.label] = ef;
  }
  return AddEvidenceResult{true, ""};
}

void IdentityManager::add_out_of_roster_evidence(int track_id,
                                                 const std::string& raw_label,
                                                 char committed_color,
                                                 int frame_idx,
                                                 double timestamp_s) {
  if (!options_.revoke_on_out_of_roster_conflict) return;
  if (raw_label.empty()) return;
  if (committed_color != 'R' && committed_color != 'B') return;
  if (raw_label[0] != committed_color) return;
  if (std::find(class_names_.begin(), class_names_.end(), raw_label) != class_names_.end()) {
    return;
  }
  auto& st = state_for(track_id);
  const int ef = (frame_idx >= 0) ? frame_idx : current_frame_idx_;
  if (frame_idx >= 0) {
    current_frame_idx_ = std::max(current_frame_idx_, frame_idx);
  }
  const double ts_val = (timestamp_s >= 0.0 && std::isfinite(timestamp_s)) ? timestamp_s : -1.0;
  auto& recent = st.oor_recent_frames[raw_label];
  for (auto& [rf, rt] : recent) {
    if (rf == ef) {
      if (ts_val >= 0.0) rt = ts_val;
      return;
    }
  }
  recent.emplace_back(ef, ts_val);
  if (recent.size() > 32) recent.erase(recent.begin());
}

bool IdentityManager::confirmable_for_label(const IdentityTrackState& st,
                                            const std::string& class_name,
                                            double* out_prob,
                                            double* out_margin,
                                            std::string* out_reason) const {
  const double prior = std::max(0.0, options_.evidence_strength_prior);
  auto probs = (prior > 0.0) ? st.effective_probabilities(prior) : st.probabilities();
  double prob = 0.0;
  if (auto pit = probs.find(class_name); pit != probs.end()) {
    prob = pit->second;
  }
  double runner_up = 0.0;
  if (prior > 0.0) {
    // Runner-up is highest competing class posterior (excluding prior mass).
    for (const auto& [k, v] : probs) {
      if (k != class_name && v > runner_up) runner_up = v;
    }
  } else {
    std::vector<double> ordered;
    ordered.reserve(probs.size());
    for (const auto& [k, v] : probs) ordered.push_back(v);
    std::sort(ordered.begin(), ordered.end(), std::greater<double>());
    runner_up = (ordered.size() > 1) ? ordered[1] : 0.0;
  }
  double margin = prob - runner_up;
  if (out_prob) *out_prob = prob;
  if (out_margin) *out_margin = margin;
  if (prob < min_confidence_) {
    if (out_reason) *out_reason = "low_confidence";
    return false;
  }
  if (margin < min_margin_) {
    if (out_reason) *out_reason = "low_margin";
    return false;
  }
  if (options_.min_label_evidence_frames > 0) {
    int seen_frames = 0;
    if (auto fit = st.label_evidence_frames.find(class_name); fit != st.label_evidence_frames.end()) {
      seen_frames = fit->second;
    }
    if (seen_frames < options_.min_label_evidence_frames) {
      if (out_reason) *out_reason = "insufficient_label_frames";
      return false;
    }
  }
  return true;
}

bool IdentityManager::label_age_exceeds(const IdentityTrackState& st,
                                        const std::string& label,
                                        double timestamp_s,
                                        double max_age_s,
                                        bool* has_age_out) const {
  if (has_age_out) *has_age_out = false;
  if (timestamp_s < 0.0 || !std::isfinite(timestamp_s)) return false;
  if (options_.per_label_freshness && !label.empty()) {
    auto it = st.label_last_time_s.find(label);
    if (it == st.label_last_time_s.end()) return true;
    if (has_age_out) *has_age_out = true;
    if (timestamp_s < it->second) return false;  // clock rollback safety
    return (timestamp_s - it->second) > max_age_s;
  }
  if (!st.has_last_evidence_time) return true;
  if (has_age_out) *has_age_out = true;
  if (timestamp_s < st.last_evidence_time_s) return false;
  return (timestamp_s - st.last_evidence_time_s) > max_age_s;
}

bool IdentityManager::evidence_stale_or_insufficient(const IdentityTrackState& st,
                                                     std::string* reason_out,
                                                     double timestamp_s,
                                                     const std::string& label) const {
  if (options_.max_evidence_age_frames > 0) {
    int last_f = st.last_evidence_frame;
    if (options_.per_label_freshness && !label.empty()) {
      auto fit = st.label_last_frame.find(label);
      last_f = (fit != st.label_last_frame.end()) ? fit->second : -1;
    }
    if (last_f < 0 || (current_frame_idx_ - last_f) > options_.max_evidence_age_frames) {
      if (reason_out) *reason_out = "stale_evidence";
      return true;
    }
  }
  if (options_.stale_label_timeout_s > 0.0 && timestamp_s >= 0.0) {
    if (label_age_exceeds(st, label, timestamp_s, options_.stale_label_timeout_s)) {
      if (reason_out) *reason_out = "stale_evidence_timeout";
      return true;
    }
  }
  if (options_.min_total_evidence > 0.0 && st.total_evidence() < options_.min_total_evidence) {
    if (reason_out) *reason_out = "insufficient_evidence";
    return true;
  }
  return false;
}

double IdentityManager::assignment_cost(const VehicleTrack& track,
                                        const std::string& class_name,
                                        const std::optional<Point2d>& world_position,
                                        char committed_color,
                                        double timestamp,
                                        std::string* gate_reason,
                                        bool ignore_slot_world_distance,
                                        bool suppress_holder_bonuses) {
  auto& st = state_for(track.track_id);
  if ((options_.revoke_unverified_reacq || options_.per_label_freshness) &&
      st.revoked_at_frame.count(class_name)) {
    auto pit = st.post_revoke_evidence_frames.find(class_name);
    if (pit == st.post_revoke_evidence_frames.end() || pit->second <= 0) {
      if (gate_reason) *gate_reason = "revoked_needs_new_evidence";
      return 1e6;
    }
  }
  std::string stale_r;
  if (evidence_stale_or_insufficient(st, &stale_r, timestamp, class_name)) {
    if (gate_reason) *gate_reason = stale_r;
    return 1e6;
  }
  if (options_.gate_color_conflict &&
      (committed_color == 'R' || committed_color == 'B') &&
      !class_name.empty() && class_name[0] != committed_color) {
    if (gate_reason) *gate_reason = "color_conflict";
    return 1e6;
  }
  const auto& slot = slots_[class_name];
  if (options_.gate_motion_unreachable &&
      slot.track_id.has_value() && *slot.track_id != track.track_id &&
      slot.world_filter.initialized() && slot.last_measured_time.has_value() &&
      world_position.has_value() && timestamp >= 0.0 &&
      timestamp >= *slot.last_measured_time) {
    double dt = timestamp - *slot.last_measured_time;
    if (dt <= options_.max_motion_gate_age_s) {
      Point2d sp = slot.world_filter.position();
      double dist = std::hypot(world_position->x - sp.x, world_position->y - sp.y);
      double max_reach = options_.max_rebind_speed_cm_s * dt + options_.rebind_margin_cm;
      if (dist > max_reach) {
        if (gate_reason) *gate_reason = "motion_unreachable";
        return 1e6;
      }
    }
  }

  bool exempt_confirmed = (st.confirmed_label == class_name);
  if (exempt_confirmed && options_.filter_unconfirmable_confirmed_when_stale) {
    if (track.reacq_unverified ||
        label_age_exceeds(st, class_name, timestamp, options_.challenger_holder_stale_s)) {
      exempt_confirmed = false;
    }
  }
  if (options_.filter_unconfirmable_before_assign && !exempt_confirmed) {
    std::string creason;
    if (!confirmable_for_label(st, class_name, nullptr, nullptr, &creason)) {
      if (gate_reason) *gate_reason = creason;
      return 1e6;
    }
  }

  const double prior = std::max(0.0, options_.evidence_strength_prior);
  double prob = std::max(st.effective_probability(class_name, prior), 1e-6);
  double cost = -std::log(prob);
  if (!suppress_holder_bonuses) {
    if (st.confirmed_label == class_name) cost -= 0.8;
    if (slot.track_id.has_value() && *slot.track_id == track.track_id) cost -= 0.6;
  }
  if (!ignore_slot_world_distance && world_position.has_value() && slot.world_filter.initialized()) {
    Point2d sp = slot.world_filter.position();
    double dist = std::hypot(world_position->x - sp.x, world_position->y - sp.y);
    cost += std::min(dist / 500.0, 1.0) * 0.5;
  }
  return cost;
}

void IdentityManager::reset() {
  current_frame_idx_ = 0;
  track_states_.clear();
  for (auto& [k, slot] : slots_) {
    (void)k;
    slot.clear();
  }
}

std::map<std::string, VehicleTrack*> IdentityManager::assign(
    const std::vector<VehicleTrack*>& tracks,
    const std::map<int, Point2d>& world_positions,
    std::map<int, IdentityAssignDebug>* out_debug,
    const std::map<int, char>* committed_colors,
    double timestamp) {
  std::vector<VehicleTrack*> eligible;
  for (VehicleTrack* t : tracks) {
    if (t->state == TrackState::CONFIRMED) eligible.push_back(t);
  }
  if (eligible.empty()) return {};

  const int n = static_cast<int>(eligible.size());
  const int m = static_cast<int>(class_names_.size());
  std::vector<std::vector<double>> costs(n, std::vector<double>(m + n, options_.unmatched_cost));
  std::map<int, std::string> best_gate_reason;
  std::set<std::string> challenged_labels;
  std::map<std::string, std::set<int>> challenged_holders;
  std::map<std::string, std::set<int>> verified_challengers;
  std::set<int> conflict_paused_tids;
  std::map<int, std::string> conflict_revoked_ready;
  std::map<int, VehicleTrack*> elig_by_id;
  for (VehicleTrack* t : eligible) elig_by_id[t->track_id] = t;

  // Step 1: per-track stale / unverified-reacquisition checks.
  for (int i = 0; i < n; ++i) {
    VehicleTrack* tr = eligible[i];
    const int tid = tr->track_id;
    auto& st = state_for(tid);
    st.conflict_paused_frame = -1;
    const std::string check_lbl = st.confirmed_label;
    std::string stale_r;
    if (evidence_stale_or_insufficient(st, &stale_r, timestamp, check_lbl)) {
      if (options_.per_label_freshness && !check_lbl.empty() &&
          (stale_r == "stale_evidence_timeout" || stale_r == "stale_evidence")) {
        revoke_label(tid, st, check_lbl, current_frame_idx_, timestamp);
      } else {
        st.confirmed_label.clear();
        st.candidate_label.clear();
        st.candidate_count = 0;
      }
      if (!stale_r.empty()) best_gate_reason[tid] = stale_r;
    }
    if (options_.revoke_unverified_reacq && !st.confirmed_label.empty()) {
      const bool suspicious =
          tr->reacq_unverified ||
          (options_.max_unverified_low_conf_frames > 0 &&
           tr->consecutive_low_conf_matches >= options_.max_unverified_low_conf_frames);
      const bool has_fresh_cur = (st.fresh_labels.count(st.confirmed_label) > 0);
      if (has_fresh_cur) {
        tr->reacq_unverified = false;
        st.reacq_empty_queries = 0;
      } else if (suspicious) {
        const bool age_bad = label_age_exceeds(
            st, st.confirmed_label, timestamp, options_.reacq_stale_evidence_s);
        if (age_bad) {
          const std::string rev_lbl = st.confirmed_label;
          revoke_label(tid, st, rev_lbl, current_frame_idx_, timestamp);
          st.reacq_empty_queries = 0;
          best_gate_reason[tid] = "unverified_low_conf_reacq";
        }
      }
    }
    if (options_.revoke_on_out_of_roster_conflict && !st.confirmed_label.empty()) {
      const std::string& cur_lbl = st.confirmed_label;
      const bool has_fresh_cur = (st.fresh_labels.count(cur_lbl) > 0);
      if (!has_fresh_cur && timestamp >= 0.0 && std::isfinite(timestamp)) {
        bool has_age = false;
        double last_t = -1.0;
        if (options_.per_label_freshness) {
          if (auto lit = st.label_last_time_s.find(cur_lbl); lit != st.label_last_time_s.end()) {
            last_t = lit->second;
            has_age = true;
          }
        } else if (st.has_last_evidence_time) {
          last_t = st.last_evidence_time_s;
          has_age = true;
        }
        const bool stale_enough =
            has_age && (timestamp >= last_t) &&
            ((timestamp - last_t) + 1e-9 >= options_.out_of_roster_holder_stale_s);
        if (stale_enough) {
          int last_in_f = -1;
          if (auto fit = st.label_last_frame.find(cur_lbl); fit != st.label_last_frame.end()) {
            last_in_f = fit->second;
          }
          int rev_f = -1;
          if (auto rit = st.revoked_at_frame.find(cur_lbl); rit != st.revoked_at_frame.end()) {
            rev_f = rit->second;
          }
          const int min_f = std::max(last_in_f, rev_f);
          std::set<int> distinct_oor;
          for (const auto& [olbl, vec] : st.oor_recent_frames) {
            if (olbl.empty() || cur_lbl.empty() || olbl[0] != cur_lbl[0]) continue;
            for (const auto& [of, ot] : vec) {
              (void)ot;
              if (of > min_f) distinct_oor.insert(of);
            }
          }
          if (static_cast<int>(distinct_oor.size()) >=
              std::max(1, options_.out_of_roster_conflict_min_frames)) {
            revoke_label(tid, st, cur_lbl, current_frame_idx_, timestamp);
            best_gate_reason[tid] = "out_of_roster_conflict";
          }
        }
      }
    }
    if (options_.reacq_conflict_guard && !st.confirmed_label.empty()) {
      const std::string cur = st.confirmed_label;
      const bool cur_fresh = (st.fresh_labels.count(cur) > 0);
      if (!cur_fresh && label_age_exceeds(st, cur, timestamp, options_.reacq_stale_evidence_s)) {
        char ccol = '\0';
        if (committed_colors) {
          if (auto cit = committed_colors->find(tid); cit != committed_colors->end()) ccol = cit->second;
        }
        int last_cur_frame = -1;
        if (auto fit = st.label_last_frame.find(cur); fit != st.label_last_frame.end()) {
          last_cur_frame = fit->second;
        }
        const double conflict_window_s = std::max(2.0, options_.reacq_stale_evidence_s * 3.0);
        int best_c_frames = 0;
        double best_c_score = -1.0;
        std::string best_other;
        for (const auto& other : st.fresh_labels) {
          if (other == cur) continue;
          if (options_.gate_color_conflict && (ccol == 'R' || ccol == 'B') &&
              !other.empty() && other[0] != ccol) {
            continue;
          }
          double sc = 0.0;
          if (auto sit = st.scores.find(other); sit != st.scores.end()) sc = sit->second;
          if (sc < min_confidence_) continue;
          int rev_other_frame = -1;
          if (auto rit = st.revoked_at_frame.find(other); rit != st.revoked_at_frame.end()) {
            rev_other_frame = rit->second;
          }
          const int min_f = std::max(last_cur_frame, rev_other_frame);
          std::set<int> distinct_c;
          if (auto rcit = st.label_recent_frames.find(other); rcit != st.label_recent_frames.end()) {
            for (const auto& [rf, rt] : rcit->second) {
              if (rf <= min_f) continue;
              if (timestamp >= 0.0 && std::isfinite(timestamp) && rt >= 0.0 && timestamp >= rt) {
                if ((timestamp - rt) > conflict_window_s) continue;
              }
              distinct_c.insert(rf);
            }
          }
          const int c_frames = static_cast<int>(distinct_c.size());
          if (c_frames > best_c_frames || (c_frames == best_c_frames && sc > best_c_score)) {
            best_c_frames = c_frames;
            best_c_score = sc;
            best_other = other;
          }
        }
        if (best_c_frames >= std::max(2, confirm_hits_)) {
          revoke_label(tid, st, cur, current_frame_idx_, timestamp);
          best_gate_reason[tid] = "reacq_committed_conflict_revoke";
          conflict_revoked_ready[tid] = best_other;
        } else if (best_c_frames >= 1) {
          st.conflict_paused_frame = current_frame_idx_;
          conflict_paused_tids.insert(tid);
          best_gate_reason[tid] = "reacq_committed_conflict_pause";
        } else {
          bool has_uncomm_conflict = false;
          for (const auto& u : st.uncommitted_conflict_labels) {
            if (u == cur) continue;
            if (options_.gate_color_conflict && (ccol == 'R' || ccol == 'B') &&
                !u.empty() && u[0] != ccol) {
              continue;
            }
            has_uncomm_conflict = true;
            break;
          }
          if (has_uncomm_conflict) {
            st.conflict_paused_frame = current_frame_idx_;
            conflict_paused_tids.insert(tid);
            best_gate_reason[tid] = "reacq_uncommitted_conflict_pause";
          }
        }
      }
    }
  }

  // Step 2: U2 — release stale holder ONLY after a challenger passes all 5 checks:
  // (1) color consistency, (2) freshness on current frame + age bound,
  // (3) distinct recent multi-frame count >= max(challenger_min_frames, confirm_hits_),
  // (4) score >= challenger_min_score and confirmable_for_label,
  // (5) reachability & actual assignment eligibility (< 1e5).
  if (options_.release_stale_on_challenger) {
    const int req_challenger_frames = std::max(options_.challenger_min_frames, confirm_hits_);
    const double challenger_window_s =
        std::max({2.0, options_.challenger_holder_stale_s, 3.0 * options_.challenger_max_age_s});
    for (int j = 0; j < m; ++j) {
      const std::string& cname = class_names_[j];
      const auto& slot = slots_[cname];
      std::set<int> holder_tids;
      if (slot.track_id.has_value() && elig_by_id.count(*slot.track_id)) {
        holder_tids.insert(*slot.track_id);
      }
      for (VehicleTrack* tr : eligible) {
        const auto& st = state_for(tr->track_id);
        if (st.confirmed_label == cname) holder_tids.insert(tr->track_id);
      }
      if (holder_tids.empty()) continue;

      bool all_holders_stale = true;
      for (int htid : holder_tids) {
        const auto& hst = state_for(htid);
        VehicleTrack* htr = elig_by_id[htid];
        const bool h_fresh = (hst.fresh_labels.count(cname) > 0);
        const bool h_stale =
            htr->reacq_unverified ||
            (!h_fresh && label_age_exceeds(hst, cname, timestamp, options_.challenger_holder_stale_s));
        if (!h_stale) {
          all_holders_stale = false;
          break;
        }
      }
      if (!all_holders_stale) continue;

      std::set<int> verified_c;
      for (VehicleTrack* tr : eligible) {
        const int ctid = tr->track_id;
        if (holder_tids.count(ctid)) continue;
        const auto& cst = state_for(ctid);
        char ccol = '\0';
        if (committed_colors) {
          if (auto cit = committed_colors->find(ctid); cit != committed_colors->end()) ccol = cit->second;
        }
        if ((ccol == 'R' || ccol == 'B') && !cname.empty() && cname[0] != ccol) {
          if (!best_gate_reason.count(ctid)) best_gate_reason[ctid] = "challenger_color_conflict";
          continue;
        }
        if (cst.fresh_labels.count(cname) == 0) {
          continue;
        }
        if (timestamp >= 0.0 && options_.challenger_max_age_s > 0.0) {
          if (label_age_exceeds(cst, cname, timestamp, options_.challenger_max_age_s)) continue;
        }
        const int recent_distinct =
            count_recent_distinct_frames(cst, cname, timestamp, challenger_window_s);
        if (recent_distinct < req_challenger_frames) {
          if (!best_gate_reason.count(ctid)) best_gate_reason[ctid] = "challenger_insufficient_frames";
          continue;
        }
        double sc = 0.0;
        if (auto sit = cst.scores.find(cname); sit != cst.scores.end()) sc = sit->second;
        if (sc < options_.challenger_min_score) continue;
        if (!confirmable_for_label(cst, cname)) continue;
        std::optional<Point2d> cwp;
        if (auto wit = world_positions.find(ctid); wit != world_positions.end()) cwp = wit->second;
        if (!tr->observed || !cwp.has_value()) {
          if (!best_gate_reason.count(ctid)) best_gate_reason[ctid] = "challenger_no_projection";
          continue;
        }
        std::string greason;
        if (assignment_cost(*tr, cname, cwp, ccol, timestamp, &greason,
                            /*ignore_slot_world_distance=*/true) >= 1e5) {
          if (!greason.empty() && !best_gate_reason.count(ctid)) best_gate_reason[ctid] = greason;
          continue;
        }
        verified_c.insert(ctid);
      }
      if (!verified_c.empty()) {
        // H1: defer revoke_label until AFTER Hungarian assignment confirms a winner takes cname.
        challenged_labels.insert(cname);
        challenged_holders[cname] = holder_tids;
        verified_challengers[cname] = std::move(verified_c);
      }
    }
  }

  for (int i = 0; i < n; ++i) {
    const int tid = eligible[i]->track_id;
    auto& st = state_for(tid);

    std::optional<Point2d> wp;
    if (auto it = world_positions.find(tid); it != world_positions.end()) wp = it->second;
    char ccol = '\0';
    if (committed_colors) {
      if (auto cit = committed_colors->find(tid); cit != committed_colors->end()) ccol = cit->second;
    }

    double top_score = -1.0;
    std::string top_cname;
    for (const auto& [cn, sc] : st.scores) {
      if (sc > top_score) {
        top_score = sc;
        top_cname = cn;
      }
    }

    for (int j = 0; j < m; ++j) {
      if (conflict_paused_tids.count(tid) > 0) {
        costs[i][j] = 1e6;
        continue;
      }
      const std::string& cname = class_names_[j];
      const bool is_challenged_holder =
          (challenged_holders.count(cname) > 0 && challenged_holders.at(cname).count(tid) > 0);
      std::string greason;
      const bool ignore_dist = (challenged_labels.count(cname) > 0);
      costs[i][j] = assignment_cost(*eligible[i], cname, wp, ccol, timestamp, &greason,
                                    ignore_dist, /*suppress_holder_bonuses=*/is_challenged_holder);
      if (is_challenged_holder && costs[i][j] < 1e5) {
        // Modest penalty (< unmatched_cost=1.4) so verified challenger wins cname,
        // while stale holder stays eligible if challenger is pulled to another class.
        costs[i][j] += 0.65;
      }
      if (!greason.empty() && cname == top_cname) {
        best_gate_reason[tid] = greason;
      }
    }
  }

  auto assigned = solve_linear_sum_assignment(costs);
  std::map<int, std::string> proposed;
  std::map<int, VehicleTrack*> by_id;
  for (VehicleTrack* t : eligible) by_id[t->track_id] = t;
  for (const auto& [r, c] : assigned) {
    if (c < m && costs[r][c] < 1e5) {
      proposed[eligible[r]->track_id] = class_names_[c];
    }
  }

  if (out_debug) {
    out_debug->clear();
    for (VehicleTrack* t : eligible) {
      const auto& st = state_for(t->track_id);
      IdentityAssignDebug dbg;
      dbg.track_id = t->track_id;
      dbg.raw_scores = st.scores;
      dbg.total_evidence = st.total_evidence();
      dbg.last_evidence_frame = st.last_evidence_frame;
      if (!st.confirmed_label.empty()) {
        if (auto fit = st.label_last_frame.find(st.confirmed_label); fit != st.label_last_frame.end()) {
          dbg.last_confirmed_label_evidence_frame = fit->second;
        }
        if (timestamp >= 0.0 && std::isfinite(timestamp)) {
          if (auto tit = st.label_last_time_s.find(st.confirmed_label);
              tit != st.label_last_time_s.end() && timestamp >= tit->second) {
            dbg.last_confirmed_label_age_s = timestamp - tit->second;
          }
        }
      }
      dbg.last_reacq_gap_s = t->last_reacq_gap_s;
      dbg.reacq_unverified = t->reacq_unverified;
      dbg.conflict_paused = (st.conflict_paused_frame >= 0 && st.conflict_paused_frame == current_frame_idx_);
      dbg.confirmed_before = st.confirmed_label;
      dbg.confirmed_after = st.confirmed_label;
      dbg.candidate_label = st.candidate_label;
      dbg.candidate_count = st.candidate_count;
      if (auto pit = proposed.find(t->track_id); pit != proposed.end()) {
        dbg.proposed_label = pit->second;
      } else if (auto git = best_gate_reason.find(t->track_id); git != best_gate_reason.end()) {
        dbg.reject_reason = git->second;
      } else {
        dbg.reject_reason = (dbg.total_evidence <= 0.0) ? "no_evidence" : "unmatched_col";
      }
      out_debug->emplace(t->track_id, std::move(dbg));
    }
  }

  std::map<std::string, VehicleTrack*> result;
  for (const auto& [tid, cname] : proposed) {
    auto& st = state_for(tid);
    const std::string confirmed_before = st.confirmed_label;
    double prob = 0.0;
    double margin = 0.0;
    std::string invalid_reason;
    bool valid_ev = confirmable_for_label(st, cname, &prob, &margin, &invalid_reason);
    const bool has_fresh = st.fresh_labels.count(cname) > 0;
    const bool is_revoked =
        (options_.revoke_unverified_reacq || options_.per_label_freshness) &&
        (st.revoked_at_frame.count(cname) > 0);
    const bool is_verified_challenger =
        (verified_challengers.count(cname) > 0 && verified_challengers.at(cname).count(tid) > 0);
    const bool is_conflict_ready =
        (conflict_revoked_ready.count(tid) > 0 && conflict_revoked_ready.at(tid) == cname);
    const bool slot_owned_by_other =
        (slots_[cname].track_id.has_value() && *slots_[cname].track_id != tid);
    const bool has_valid_proj = (world_positions.count(tid) > 0);
    const bool owner_still_measurable =
        slot_owned_by_other &&
        elig_by_id.count(*slots_[cname].track_id) > 0 &&
        world_positions.count(*slots_[cname].track_id) > 0;

    std::string dbg_reject;
    std::string handoff_reason;
    bool filter_reset_triggered = false;
    const int prev_slot_tid = slots_[cname].track_id.has_value() ? *slots_[cname].track_id : -1;
    const int prev_filter_tid = slots_[cname].filter_track_id.has_value() ? *slots_[cname].filter_track_id : -1;

    if (st.confirmed_label == cname) {
      st.candidate_label.clear();
      st.candidate_count = 0;
    } else if (options_.release_stale_on_challenger && !has_valid_proj && owner_still_measurable) {
      dbg_reject = "challenger_no_projection";
    } else if (is_verified_challenger && valid_ev && has_valid_proj) {
      // U2/H1: challenger passed all checks + projection + final 1-to-1 Hungarian assignment.
      st.confirmed_label = cname;
      st.candidate_label.clear();
      st.candidate_count = 0;
      st.last_confirm_step_frame = current_frame_idx_;
      st.revoked_at_frame.erase(cname);
      st.revoked_at_time_s.erase(cname);
      st.post_revoke_evidence_frames.erase(cname);
      st.post_revoke_last_frame.erase(cname);
      st.post_revoke_scores.erase(cname);
      dbg_reject = "challenger_takeover";
      handoff_reason = "challenger_takeover";
    } else if (is_conflict_ready && valid_ev && has_valid_proj && has_fresh) {
      if (slot_owned_by_other && owner_still_measurable) {
        dbg_reject = "slot_owned_by_measurable_neighbor";
      } else {
        st.confirmed_label = cname;
        st.candidate_label.clear();
        st.candidate_count = 0;
        st.last_confirm_step_frame = current_frame_idx_;
        st.revoked_at_frame.erase(cname);
        st.revoked_at_time_s.erase(cname);
        st.post_revoke_evidence_frames.erase(cname);
        st.post_revoke_last_frame.erase(cname);
        st.post_revoke_scores.erase(cname);
        dbg_reject = "reacq_conflict_takeover";
        handoff_reason = "reacq_conflict_takeover";
      }
    } else if (is_revoked && valid_ev) {
      // U1: post-revocation reconfirmation requires confirm_hits_ DISTINCT capture frames
      // strictly after the revocation boundary; empty/duplicate frames cannot advance.
      int pr_frames = 0;
      if (auto pit = st.post_revoke_evidence_frames.find(cname);
          pit != st.post_revoke_evidence_frames.end()) {
        pr_frames = pit->second;
      }
      if (!has_fresh || current_frame_idx_ == st.last_confirm_step_frame) {
        dbg_reject = "revoked_pending_reconfirm";
      } else if (pr_frames >= confirm_hits_) {
        st.confirmed_label = cname;
        st.candidate_label.clear();
        st.candidate_count = 0;
        st.last_confirm_step_frame = current_frame_idx_;
        st.revoked_at_frame.erase(cname);
        st.revoked_at_time_s.erase(cname);
        st.post_revoke_evidence_frames.erase(cname);
        st.post_revoke_last_frame.erase(cname);
        st.post_revoke_scores.erase(cname);
      } else {
        st.candidate_label = cname;
        st.candidate_count = pr_frames;
        dbg_reject = "revoked_pending_reconfirm";
      }
    } else if (options_.release_stale_on_challenger && slot_owned_by_other && valid_ev &&
               (!has_fresh || current_frame_idx_ == st.last_confirm_step_frame)) {
      // U2: prevent non-verified single-vote track from stealing another track's slot on empty follow-ups.
      dbg_reject = "challenger_needs_fresh_frame";
    } else if (valid_ev && (!options_.require_fresh_evidence_for_confirm || has_fresh)) {
      bool switch_margin_ok = true;
      if (!st.confirmed_label.empty() && options_.switch_margin > 0.0) {
        const double prior = std::max(0.0, options_.evidence_strength_prior);
        const double cur_prob = st.effective_probability(st.confirmed_label, prior);
        if ((prob - cur_prob) < options_.switch_margin) {
          switch_margin_ok = false;
          dbg_reject = "insufficient_switch_margin";
        }
      }
      if (switch_margin_ok) {
        if (st.candidate_label == cname) {
          st.candidate_count += 1;
        } else {
          st.candidate_label = cname;
          st.candidate_count = 1;
        }
        int req = st.confirmed_label.empty() ? confirm_hits_ : switch_hits_;
        if (st.candidate_count >= req) {
          st.confirmed_label = cname;
          st.candidate_label.clear();
          st.candidate_count = 0;
          st.last_confirm_step_frame = current_frame_idx_;
        } else {
          dbg_reject = "pending_confirm";
        }
      }
    } else if (!valid_ev) {
      dbg_reject = invalid_reason;
    } else {
      dbg_reject = "no_fresh_evidence";
    }

    if (st.confirmed_label == cname) {
      // H1: revoke stale challenged holders ONLY NOW that tid actually won cname.
      if (is_verified_challenger && challenged_holders.count(cname) > 0) {
        for (int htid : challenged_holders.at(cname)) {
          if (htid == tid) continue;
          auto& hst = state_for(htid);
          revoke_label(htid, hst, cname, current_frame_idx_, timestamp);
          if (out_debug) {
            auto& hdbg = (*out_debug)[htid];
            hdbg.confirmed_after = hst.confirmed_label;
            hdbg.reject_reason = "stale_holder_challenged";
            hdbg.handoff_reason = "evicted_by_challenger";
          }
        }
      }
      st.confidence = prob;
      if (has_fresh && by_id.count(tid)) {
        by_id[tid]->reacq_unverified = false;
        st.reacq_empty_queries = 0;
      }
      result[cname] = by_id[tid];
      for (auto& [oname, oslot] : slots_) {
        if (oname != cname && oslot.track_id.has_value() && *oslot.track_id == tid) {
          oslot.clear();
        }
      }
      auto& slot = slots_[cname];
      if (options_.reset_filter_on_track_switch) {
        const bool switched_track =
            (slot.track_id.has_value() && (*slot.track_id != tid)) ||
            (slot.filter_track_id.has_value() && (*slot.filter_track_id != tid));
        const bool expired_gap =
            (timestamp >= 0.0 && slot.last_measured_time.has_value() &&
             (timestamp - *slot.last_measured_time) > options_.filter_reset_gap_s);
        if (switched_track || expired_gap) {
          slot.world_filter.reset_keep_config();
          slot.filter_track_id.reset();
          slot.last_measured_time.reset();
          slot.last_display_xy.reset();
          slot.guess_index.reset();
          slot.guess_started_at.reset();
          slot.blind_last_progress = 0.0;
          slot.blind_cache.clear();
          filter_reset_triggered = true;
          if (handoff_reason.empty()) {
            handoff_reason = switched_track ? "track_switch_reset" : "expired_gap_reset";
          }
        }
      }
      slot.track_id = tid;
      slot.confidence = prob;
      if (has_valid_proj) {
        slot.filter_track_id = tid;
      }
    } else if (dbg_reject.empty()) {
      dbg_reject = "mismatch_kept_old_label";
    }

    if (out_debug) {
      auto& dbg = (*out_debug)[tid];
      dbg.confirmed_before = confirmed_before;
      dbg.confirmed_after = st.confirmed_label;
      dbg.candidate_label = st.candidate_label;
      dbg.candidate_count = st.candidate_count;
      dbg.best_prob = prob;
      dbg.margin = margin;
      dbg.reject_reason = dbg_reject;
      dbg.prev_slot_track_id = prev_slot_tid;
      dbg.prev_filter_track_id = prev_filter_tid;
      dbg.filter_reset_triggered = filter_reset_triggered;
      dbg.handoff_reason = handoff_reason;
    }
  }
  return result;
}

}  // namespace radar
