// Offline, fixed vehicle tracks and per-frame plate evidence. No ground truth input.
// R4 shared-network identity parameters only. See GEMINI_IDENTITY_RECHECK.md.
#include "radar/tracker.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using json = nlohmann::json;
using namespace radar;

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: replay_identity_age diag_frames.jsonl timeout_s");
  std::ifstream input(argv[1]);
  if (!input) throw std::runtime_error("missing input file");
  IdentityOptions opts;
  size_t used = 0;
  opts.stale_label_timeout_s = std::stod(argv[2], &used);
  if (used != std::string(argv[2]).size() || !std::isfinite(opts.stale_label_timeout_s) ||
      opts.stale_label_timeout_s < 0.) throw std::runtime_error("invalid timeout");
  IdentityManager ids({"B1","B3","B4","B7","R1","R3","R4","R7"}, .85, .55, .12, 2, 5, opts);
  std::string line, run;
  int seq = 0;
  int epoch = -1;
  double prev = -1.;
  while (std::getline(input, line)) {
    const auto row = json::parse(line);
    const double ts = row.at("image_stamp_ns").get<int64_t>() * 1e-9;
    if (seq == 0) {
      run = row.at("run_id").get<std::string>();
      epoch = row.at("sim_epoch").get<int>();
    }
    if (row.at("run_id") != run || row.at("sim_epoch") != epoch ||
        row.at("proc_seq") != ++seq || ts <= prev) throw std::runtime_error("need a single contiguous run");
    prev = ts;
    std::map<int, VehicleTrack> storage;
    std::map<int, Point2d> positions;
    std::vector<VehicleTrack*> tracks;
    std::vector<int> decay;
    for (const auto& t : row.at("tracks")) {
      int tid = t.at("track_id");
      if (storage.count(tid)) throw std::runtime_error("duplicate track");
      auto& tr = storage[tid];
      tr.track_id = tid;
      tr.observed = t.at("observed");
      tr.state = t.at("state") == "confirmed" ? TrackState::CONFIRMED :
                 (t.at("state") == "lost" ? TrackState::LOST : TrackState::TENTATIVE);
      if (tr.state == TrackState::CONFIRMED && (!tr.observed || t.at("armor_queried").get<bool>()))
        decay.push_back(tid);
      if (tr.observed && t.at("has_projection").get<bool>() && !t.at("proj_clamped").get<bool>()) {
        const auto& p = t.at("raw_proj_referee_xy");
        positions[tid] = {p.at(0).get<double>(), p.at(1).get<double>()};
      }
      tracks.push_back(&tr);
    }
    ids.begin_frame(decay, seq);
    for (const auto& t : row.at("tracks")) {
      for (const auto& a : t.at("armors")) {
        if (!a.at("in_roster").get<bool>() || !a.at("color_committed").get<bool>()) continue;
        ArmorEvidence ev{};
        ev.track_id = t.at("track_id");
        ev.label = a.at("resolved_label").get<std::string>();
        ev.confidence = a.at("confidence");
        ev.color_committed = true;
        ids.add_evidence(ev, seq, ts);
      }
    }
    auto assigned = ids.assign(tracks, positions, nullptr, nullptr, ts);
    json measured = json::object();
    for (auto& [name, slot] : ids.slots()) {
      auto it = assigned.find(name);
      if (it != assigned.end() && positions.count(it->second->track_id)) {
        int tid = it->second->track_id;
        slot.world_filter.update(positions.at(tid), ts);
        slot.last_measured_time = ts;
        measured[name] = tid;
      } else if (slot.world_filter.initialized()) {
        slot.world_filter.predict(ts);
      }
    }
    std::cout << json{{"run_id",run},{"sim_epoch",epoch},{"proc_seq",seq},
                      {"image_stamp_ns",row.at("image_stamp_ns")},{"measured",measured}}.dump() << '\n';
  }
  if (seq == 0 || input.bad()) throw std::runtime_error("empty or incomplete input");
  return 0;
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 2;
}
