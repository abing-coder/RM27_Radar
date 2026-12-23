#include "radar/roi_scheduler.hpp"

#include <algorithm>

namespace radar {

const char* roi_exec_status_str(RoiExecStatus st) {
  switch (st) {
    case RoiExecStatus::NOT_QUERIED_REFRESH: return "not_queried_refresh";
    case RoiExecStatus::NOT_QUERIED_BUDGET: return "not_queried_budget";
    case RoiExecStatus::QUERIED_EMPTY: return "queried_empty";
    case RoiExecStatus::QUERIED_RECOGNIZED: return "queried_recognized";
    case RoiExecStatus::EXEC_FAILED: return "exec_failed";
  }
  return "unknown";
}

RoiSchedulePlan RoiScheduler::plan(const std::vector<RoiTask>& tasks,
                                   size_t pool_size,
                                   bool drain_all,
                                   size_t max_rois) {
  RoiSchedulePlan out;
  out.effective_pool_size = std::max<size_t>(1, pool_size);
  if (tasks.empty()) return out;

  std::vector<RoiTask> ordered = tasks;
  // Priority order:
  //   0: unconfirmed tracks
  //   1: reacq_unverified tracks
  //   2: confirmed tracks (never-served / oldest-served first, then oldest evidence frame)
  auto prio_bucket = [](const RoiTask& t) -> int {
    if (!t.confirmed) return 0;
    if (t.reacq_unverified) return 1;
    return 2;
  };
  std::stable_sort(ordered.begin(), ordered.end(), [&](const RoiTask& a, const RoiTask& b) {
    const int ba = prio_bucket(a);
    const int bb = prio_bucket(b);
    if (ba != bb) return ba < bb;
    const uint64_t sa = last_served_seq_.count(a.track_id) ? last_served_seq_[a.track_id] : 0;
    const uint64_t sb = last_served_seq_.count(b.track_id) ? last_served_seq_[b.track_id] : 0;
    if (sa != sb) return sa < sb;
    if (a.last_evidence_frame != b.last_evidence_frame) {
      return a.last_evidence_frame < b.last_evidence_frame;
    }
    return a.track_id < b.track_id;
  });

  size_t limit = ordered.size();
  if (!drain_all) {
    if (max_rois > 0) {
      limit = std::min(ordered.size(), max_rois);
    } else {
      limit = std::min(ordered.size(), out.effective_pool_size);
    }
  }

  out.selected.assign(ordered.begin(), ordered.begin() + static_cast<std::ptrdiff_t>(limit));
  for (size_t i = limit; i < ordered.size(); ++i) {
    out.truncated_ids.push_back(ordered[i].track_id);
  }
  ++rr_cursor_;
  for (const auto& t : out.selected) {
    last_served_seq_[t.track_id] = rr_cursor_;
  }
  for (size_t i = 0; i < out.selected.size(); i += out.effective_pool_size) {
    const size_t end = std::min(out.selected.size(), i + out.effective_pool_size);
    out.waves.emplace_back(out.selected.begin() + static_cast<std::ptrdiff_t>(i),
                           out.selected.begin() + static_cast<std::ptrdiff_t>(end));
  }
  return out;
}

}  // namespace radar
