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
                               double remove_seconds)
    : high_confidence_(high_confidence),
      low_confidence_(low_confidence),
      confirm_hits_(std::max(1, confirm_hits)),
      remove_seconds_(std::max(remove_seconds, 0.1)) {
  if (low_confidence_ > high_confidence_) {
    throw std::invalid_argument("low_confidence cannot exceed high_confidence");
  }
}

double VehicleTracker::pair_cost(const VehicleTrack& track, const CarDetection& det) {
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
  return 0.55 * (1.0 - iou) + 0.30 * std::min(center_dist, 1.0) + 0.15 * size_change;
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
                                 double assoc_cost) {
  track.last_detection_box = det.box;
  track.filter.update(det.box);
  track.last_seen_time = timestamp;
  track.last_update_time = timestamp;
  track.confidence = det.confidence;
  track.observed = true;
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
  t.confidence = det.confidence;
  t.observed = true;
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
    apply_match(*active[ti], high[di], timestamp);
  }

  std::vector<VehicleTrack*> remaining, recoverable;
  for (int idx : unmatched_tracks) {
    remaining.push_back(active[idx]);
    if (active[idx]->state == TrackState::CONFIRMED || active[idx]->state == TrackState::LOST) {
      recoverable.push_back(active[idx]);
    }
  }

  std::vector<std::pair<int, int>> low_matches;
  std::vector<int> unused_r, unused_d;
  associate(recoverable, low, 0.70, low_matches, unused_r, unused_d);
  std::set<int> recovered_ids;
  for (const auto& [ti, di] : low_matches) {
    recovered_ids.insert(recoverable[ti]->track_id);
    apply_match(*recoverable[ti], low[di], timestamp);
  }

  for (VehicleTrack* tr : remaining) {
    if (recovered_ids.count(tr->track_id)) continue;
    tr->misses += 1;
    if (tr->state == TrackState::TENTATIVE || (timestamp - tr->last_seen_time > remove_seconds_)) {
      tr->state = TrackState::REMOVED;
    } else {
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

std::map<std::string, double> IdentityTrackState::probabilities() const {
  double total = 0.0;
  for (const auto& [k, v] : scores) total += std::max(v, 0.0);
  std::map<std::string, double> probs;
  for (const auto& [k, v] : scores) {
    probs[k] = (total > 0.0) ? (std::max(v, 0.0) / total) : 0.0;
  }
  return probs;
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
                                 int switch_hits)
    : class_names_(class_names),
      decay_(std::clamp(decay, 0.0, 1.0)),
      min_confidence_(min_confidence),
      min_margin_(min_margin),
      confirm_hits_(std::max(1, confirm_hits)),
      switch_hits_(std::max(confirm_hits_, switch_hits)) {
  for (const auto& name : class_names_) {
    slots_[name] = IdentitySlot{name};
  }
}

IdentityTrackState& IdentityManager::state_for(int track_id) {
  auto it = track_states_.find(track_id);
  if (it != track_states_.end()) return it->second;
  IdentityTrackState st;
  for (const auto& n : class_names_) st.scores[n] = 0.0;
  return track_states_.emplace(track_id, std::move(st)).first->second;
}

void IdentityManager::begin_frame(const std::vector<int>& track_ids) {
  for (int tid : track_ids) {
    auto& st = state_for(tid);
    for (auto& [n, val] : st.scores) val *= decay_;
  }
}

void IdentityManager::add_evidence(const ArmorEvidence& evidence, int frame_idx) {
  if (!evidence.color_committed) return;
  auto& st = state_for(evidence.track_id);
  auto it = st.scores.find(evidence.label);
  if (it == st.scores.end()) return;
  it->second += std::clamp(evidence.confidence, 0.0, 1.0);
  if (frame_idx >= 0) st.last_evidence_frame = frame_idx;
}

double IdentityManager::assignment_cost(const VehicleTrack& track,
                                        const std::string& class_name,
                                        const std::optional<Point2d>& world_position) {
  auto& st = state_for(track.track_id);
  auto probs = st.probabilities();
  double prob = std::max(probs[class_name], 1e-6);
  double cost = -std::log(prob);
  const auto& slot = slots_[class_name];
  if (st.confirmed_label == class_name) cost -= 0.8;
  if (slot.track_id.has_value() && *slot.track_id == track.track_id) cost -= 0.6;
  if (world_position.has_value() && slot.world_filter.initialized()) {
    Point2d sp = slot.world_filter.position();
    double dist = std::hypot(world_position->x - sp.x, world_position->y - sp.y);
    cost += std::min(dist / 500.0, 1.0) * 0.5;
  }
  return cost;
}

void IdentityManager::reset() {
  track_states_.clear();
  for (auto& [k, slot] : slots_) {
    (void)k;
    slot.clear();
  }
}

std::map<std::string, VehicleTrack*> IdentityManager::assign(
    const std::vector<VehicleTrack*>& tracks,
    const std::map<int, Point2d>& world_positions,
    std::map<int, IdentityAssignDebug>* out_debug) {
  std::vector<VehicleTrack*> eligible;
  for (VehicleTrack* t : tracks) {
    if (t->state == TrackState::CONFIRMED) eligible.push_back(t);
  }
  if (eligible.empty()) return {};

  const int n = static_cast<int>(eligible.size());
  const int m = static_cast<int>(class_names_.size());
  std::vector<std::vector<double>> costs(n, std::vector<double>(m + n, 1.4));
  for (int i = 0; i < n; ++i) {
    std::optional<Point2d> wp;
    auto it = world_positions.find(eligible[i]->track_id);
    if (it != world_positions.end()) wp = it->second;
    for (int j = 0; j < m; ++j) {
      costs[i][j] = assignment_cost(*eligible[i], class_names_[j], wp);
    }
  }

  auto assigned = solve_linear_sum_assignment(costs);
  std::map<int, std::string> proposed;
  std::map<int, VehicleTrack*> by_id;
  for (VehicleTrack* t : eligible) by_id[t->track_id] = t;
  for (const auto& [r, c] : assigned) {
    if (c < m) {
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
      dbg.confirmed_before = st.confirmed_label;
      dbg.confirmed_after = st.confirmed_label;
      dbg.candidate_label = st.candidate_label;
      dbg.candidate_count = st.candidate_count;
      if (auto pit = proposed.find(t->track_id); pit != proposed.end()) {
        dbg.proposed_label = pit->second;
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
    auto probs = st.probabilities();
    std::vector<double> ordered;
    ordered.reserve(probs.size());
    for (const auto& [k, v] : probs) ordered.push_back(v);
    std::sort(ordered.begin(), ordered.end(), std::greater<double>());
    double prob = probs[cname];
    double runner_up = (ordered.size() > 1) ? ordered[1] : 0.0;
    bool valid_ev = (prob >= min_confidence_) && ((prob - runner_up) >= min_margin_);

    std::string dbg_reject;
    if (st.confirmed_label == cname) {
      st.candidate_label.clear();
      st.candidate_count = 0;
    } else if (valid_ev) {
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
      } else {
        dbg_reject = "pending_confirm";
      }
    } else {
      dbg_reject = (prob < min_confidence_) ? "low_confidence" : "low_margin";
    }

    if (st.confirmed_label == cname) {
      st.confidence = prob;
      result[cname] = by_id[tid];
      for (auto& [oname, oslot] : slots_) {
        if (oname != cname && oslot.track_id.has_value() && *oslot.track_id == tid) {
          oslot.clear();
        }
      }
      auto& slot = slots_[cname];
      slot.track_id = tid;
      slot.confidence = prob;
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
      dbg.margin = prob - runner_up;
      dbg.reject_reason = dbg_reject;
    }
  }
  return result;
}

}  // namespace radar
