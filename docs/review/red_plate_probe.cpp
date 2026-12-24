// Replay frozen image measurements through the real simulation projector.
// The executable receives no identities, robot poses or expected outputs.
#include "radar/projector.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  radar::RadarConfig cfg;
  cfg.side = 'R';
  cfg.calib_red = argv[1];
  cfg.map_mask = "assets/maps/2027/map_mask27.png";
  cfg.map_backup = "assets/maps/2027/image_2027.jpg";
  cfg.point_source = "shared_fused";
  const radar::FieldProjector projector(cfg);
  double x, y, u, v;
  while (std::cin >> x >> y >> u >> v) {
    const auto hit = projector.project_image_point_detailed(x, y, 3200, 2000, radar::Point2d{u, v});
    if (!hit.valid) {
      std::cout << "rejected " << hit.reject_reason << '\n';
      continue;
    }
    std::cout << std::setprecision(15) << hit.layer << ' ' << hit.referee_xy.x
              << ' ' << hit.referee_xy.y << '\n';
  }
}
