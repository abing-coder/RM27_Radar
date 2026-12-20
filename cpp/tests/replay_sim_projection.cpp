// Offline paired ablation. Keep the original frame, boxes and identity assignment
// fixed. Truth is read only for scoring, never supplied to the projector.
#include "radar/projector.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

using Json = nlohmann::json;
namespace fs = std::filesystem;

struct Errors {
  std::vector<double> values;

  void add(radar::Point2d p, const Json& gt) {
    values.push_back(std::hypot(p.x - gt.at(0).get<double>(), p.y - gt.at(1).get<double>()));
  }
  Json summary() {
    std::sort(values.begin(), values.end());
    const double idx = .95 * (values.size() - 1);
    const double lo = values.at(size_t(idx));
    return {{"pairs", values.size()},
            {"mean_cm", std::accumulate(values.begin(), values.end(), 0.) / values.size()},
            {"p95_cm", lo + (idx - std::floor(idx)) * (values.at(size_t(std::ceil(idx))) - lo)},
            {"ge160", values.end() - std::lower_bound(values.begin(), values.end(), 160.)}};
  }
};

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("usage: replay_sim_projection RUN_DIR");
  const fs::path root(argv[1]);
  auto cfg = radar::load_radar_config((root / "run/sim.yaml").string());
  cfg.calib_blue = (root / "run/worlds/arrays_sim_blue.npy").string();
  cfg.calib_red = (root / "run/worlds/arrays_sim_red.npy").string();
  cfg.point_source = "car_bottom";
  radar::FieldProjector flat(cfg);
  cfg.point_source = "shared_crown";
  radar::FieldProjector crown(cfg);
  std::ifstream diag(root / "diag/diag_frames.jsonl"), eval(root / "eval.jsonl");
  if (!diag || !eval) throw std::runtime_error("missing diagnostics or evaluation log");
  using Key = std::pair<int, int>;
  std::map<Key, Json> frames;
  std::string line;
  while (std::getline(diag, line)) {
    auto d = Json::parse(line);
    Key key{d.at("sim_epoch"), d.at("proc_seq")};
    if (!frames.emplace(key, std::move(d)).second) throw std::runtime_error("duplicate diagnostic frame");
  }
  std::map<std::string, std::map<std::string, Errors>> scores;
  while (std::getline(eval, line)) {
    const auto row = Json::parse(line);
    if (row.at("schema") != "uprising.radar.sim_eval_record.v2") continue;
    Key key{row.at("sim_epoch"), row.at("proc_seq")};
    const auto& frame = frames.at(key);
    if (frame.at("run_id") != row.at("run_id") || frame.at("image_stamp_ns") != row.at("image_stamp_ns") ||
        row.at("side") != (cfg.side == 'B' ? "blue" : "red")) throw std::runtime_error("frame mismatch");
    for (const auto& [id, r] : row.at("robots").items()) {
      if (r.at("state") != "measured" || r.at("gt_status") != "ok") continue;
      const auto& t = frame.at("targets").at(id);
      if (t.at("state") != "measured") throw std::runtime_error("non-measured track");
      const auto& input = t.at("proj_input_px");
      const double x = input.at(0), y = input.at(1);
      const auto box = t.value("armor_box", Json(nullptr));
      std::optional<radar::Point2d> plate;
      if (box.is_array()) {
        plate = radar::Point2d{(box[0].get<double>() + box[2].get<double>()) / 2,
                               (box[1].get<double>() + box[3].get<double>()) / 2};
      }
      const auto& gt = r.at("gt_xy");
      const auto& obs = r.at("vis_xy");
      const auto p0 = flat.project_image_point_detailed(x, y, 3200, 2000);
      const auto p1 = crown.project_image_point_detailed(x, y, 3200, 2000);
      const auto p2 = crown.project_image_point_detailed(x, y, 3200, 2000, plate);
      for (auto group : {"all", id.at(0) == cfg.side ? "ally" : "enemy"}) {
        auto& s = scores[group];
        s["published"].add({obs[0], obs[1]}, gt);
        s["flat"].add(p0.referee_xy, gt);
        s["crown"].add(p1.referee_xy, gt);
        s["fused"].add(p2.referee_xy, gt);
      }
    }
    frames.erase(key);
  }
  if (scores.empty()) throw std::runtime_error("no valid pairs");
  Json result;
  for (auto& [group, methods] : scores)
    for (auto& [method, errors] : methods) result[group][method] = errors.summary();
  std::cout << result.dump(2) << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
