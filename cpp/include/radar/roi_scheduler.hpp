#pragma once

#include "radar/types.hpp"

#include <cstddef>
#include <map>
#include <vector>

namespace radar {

enum class RoiExecStatus {
  NOT_QUERIED_REFRESH = 0,
  NOT_QUERIED_BUDGET = 1,
  QUERIED_EMPTY = 2,
  QUERIED_RECOGNIZED = 3,
  EXEC_FAILED = 4,
};

const char* roi_exec_status_str(RoiExecStatus st);

struct RoiTask {
  int track_id = -1;
  Box box;
  bool confirmed = false;
  bool reacq_unverified = false;
  int last_evidence_frame = -1;
};

struct RoiSchedulePlan {
  std::vector<RoiTask> selected;
  std::vector<std::vector<RoiTask>> waves;
  std::vector<int> truncated_ids;
  size_t effective_pool_size = 1;
};

class RoiScheduler {
 public:
  RoiSchedulePlan plan(const std::vector<RoiTask>& tasks,
                       size_t pool_size,
                       bool drain_all,
                       size_t max_rois = 0);
  void reset() { rr_cursor_ = 0; last_served_seq_.clear(); }

 private:
  uint64_t rr_cursor_ = 0;
  std::map<int, uint64_t> last_served_seq_;
};

}  // namespace radar
