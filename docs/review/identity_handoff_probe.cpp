// Behavioral probes for U4 candidate A. No detector, ROS, assets or GT required.
#include "radar/tracker.hpp"

#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace radar;

bool probe(double dx, bool projected, bool reset) {
  IdentityOptions opts;
  opts.per_label_freshness = opts.release_stale_on_challenger = true;
  opts.revoke_unverified_reacq = true;
  opts.reset_filter_on_track_switch = reset;
  IdentityManager ids({"R1"}, .85, .60, .15, 2, 5, opts);
  VehicleTrack owner{}, challenger{};
  owner.track_id = 1;
  challenger.track_id = 2;
  owner.state = challenger.state = TrackState::CONFIRMED;
  owner.observed = challenger.observed = true;
  int previous = -1;
  for (int i = 1; i <= 20; ++i) {
    const double ts = i * .1;
    std::vector<VehicleTrack*> tracks{&owner};
    std::map<int, Point2d> xy{{1, {500., 600.}}};
    if (i >= 19) {
      tracks.push_back(&challenger);
      if (projected) xy[2] = {500. + dx, 600.};
    }
    ids.begin_frame({1, 2}, i);
    if (i <= 2 || i >= 19) {
      ArmorEvidence ev{};
      ev.label = "R1";
      ev.confidence = .95;
      ev.track_id = i <= 2 ? 1 : 2;
      ev.color_committed = true;
      ids.add_evidence(ev, i, ts);
    }
    auto assigned = ids.assign(tracks, xy, nullptr, nullptr, ts);
    auto& slot = ids.slots().at("R1");
    const auto it = assigned.find("R1");
    const int tid = it == assigned.end() ? -1 : it->second->track_id;
    const bool warm = slot.world_filter.initialized();
    const bool measured = xy.count(tid) > 0;
    double shift = 0.;
    if (measured) {
      auto pos = slot.world_filter.update(xy.at(tid), ts);
      shift = std::hypot(pos.x - xy.at(tid).x, pos.y - xy.at(tid).y);
      slot.last_measured_time = ts;
      slot.last_display_xy = pos;
    }
    if (i == 20) {
      const bool ok = previous == 1 && measured &&
          (projected ? tid == 2 && (!reset || (!warm && shift < 1e-6)) : tid == 1);
      std::cout << "dx_cm=" << dx << " projected=" << projected << " reset=" << reset
                << " previous=" << previous << " assigned=" << tid << " measured=" << measured
                << " warm_before_update=" << warm << " filtered_raw_delta_cm=" << shift
                << (ok ? " PASS" : " FAIL") << '\n';
      return ok;
    }
    previous = tid;
  }
  return false;
}
}  // namespace

int main() {
  bool ok = true;
  for (double dx : {80., 300., 800.}) ok &= probe(dx, true, true);
  ok &= probe(80., false, true);
  ok &= probe(80., true, false);
  return ok ? 0 : 1;
}
