// Synthetic tracking regression. No image, model, Gazebo input or truth in the tracker.
#include "radar/tracker.hpp"

#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace radar;

struct Test {
  const char* name;
  int gap;
  float confidence;
  const char* new_label;
  int uncommitted;
  bool expect_old;
  int second_gap = 0;  // Missed frames after the first two new observations.
};

bool run(const Test& input, const std::string& mode) {
  VehicleTrackerOptions tracker_opts;
  IdentityOptions id_opts;
  if (mode != "default") {
    // Mirror configs/sim_identity_ca_h1.yaml with the optional positive gap control.
    tracker_opts.suspicious_reacq_lost_seconds = mode == "positive_gap" ? 0.8 : 0.0;
    id_opts.per_label_freshness = true;
    id_opts.release_stale_on_challenger = true;
    id_opts.revoke_unverified_reacq = true;
    id_opts.reset_filter_on_track_switch = true;
  }
  VehicleTracker tracker(0.18, 0.08, 2, 3.0, tracker_opts);
  IdentityManager ids({"R1", "R4"}, .85, .55, .12, 2, 5, id_opts);
  const int first = 12 + input.gap + 1;
  int old = 0, other = 0, observed = 0;
  bool was_confirmed = false;
  for (int i = 1; i < first + 12 + input.second_gap; ++i) {
    const double ts = i * .1;
    const bool warm = i <= 12;
    const bool paused = i >= first + 2 && i < first + 2 + input.second_gap;
    const bool seen = warm || (i >= first && !paused);
    CarDetection det{};
    det.box = {100, 100, 210, 200};
    det.confidence = warm ? .85f : input.confidence;
    std::vector<CarDetection> dets;
    if (seen) dets.push_back(det);
    auto tracks = tracker.update(dets, ts);
    std::vector<int> decay;
    std::map<int, Point2d> positions;
    for (auto* tr : tracks) {
      if (tr->state != TrackState::CONFIRMED) continue;
      decay.push_back(tr->track_id);
      if (tr->observed) positions[tr->track_id] = {600., 500.};
    }
    ids.begin_frame(decay, i);
    for (const auto& position : positions) {
      if (!warm && !*input.new_label) continue;
      ArmorEvidence ev{};
      ev.track_id = position.first;
      ev.label = warm ? "R1" : input.new_label;
      ev.confidence = .82;
      ev.color_committed = warm || observed >= input.uncommitted;
      ids.add_evidence(ev, i, ts);
    }
    const auto assigned = ids.assign(tracks, positions, nullptr, nullptr, ts);
    auto measured = [&](const std::string& name) {
      const auto it = assigned.find(name);
      return it != assigned.end() && positions.count(it->second->track_id) != 0;
    };
    if (i == 12) was_confirmed = measured("R1");
    if (i < first) continue;
    observed += !positions.empty();
    old += measured("R1");
    other += measured("R4");
  }
  const bool require_new = std::string(input.new_label) == "R4";
  const bool pass = was_confirmed && observed == 12 && (input.expect_old ? old == 12 : old == 0)
                    && (require_new ? other > 0 : other == 0);
  std::cout << mode << ' ' << input.name << " observed=" << observed << " R1=" << old
            << " R4=" << other << (pass ? " PASS" : " FAIL") << '\n';
  return pass;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "default";
  if (mode != "default" && mode != "ca_h1" && mode != "positive_gap") return 2;
  bool ok = true;
  for (const auto& test : std::vector<Test>{
           {"weak_without_plate", 20, .095f, "", 0, false},
           {"strong_changed_plate", 24, .81f, "R4", 2, false},
           {"strong_changed_twice_lost", 24, .81f, "R4", 2, false, 3},
           // Positive continuity control: the same car returns before its plate is readable.
           {"strong_delayed_same_plate", 24, .81f, "R1", 2, true},
           {"strong_same_plate", 24, .81f, "R1", 0, true},
           {"brief_gap", 2, .81f, "", 0, true}}) {
    ok &= run(test, mode);
  }
  return ok ? 0 : 1;
}
