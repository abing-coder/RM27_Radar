// Pure-shared C++ monocular occlusion & elevated-deck localization test.
// Supports --mode legacy (always passes; verifies baseline reproduction & diag fields)
// and --mode candidate (fail-first in Step 1; verifies Step 2 fixes).
#include "radar/config.hpp"
#include "radar/projector.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

bool write_npy_2x3x3_f64(const fs::path& out, const std::vector<double>& vals) {
  if (vals.size() != 18) return false;
  std::string dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3, 3), }";
  // Pad header so total prefix (10 + len) is divisible by 64.
  size_t pad = 64 - ((10 + dict.size() + 1) % 64);
  if (pad == 64) pad = 0;
  dict.append(pad, ' ');
  dict.push_back('\n');
  uint16_t hlen = static_cast<uint16_t>(dict.size());
  std::ofstream ofs(out, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return false;
  const char magic[] = "\x93NUMPY\x01\x00";
  ofs.write(magic, 8);
  ofs.write(reinterpret_cast<const char*>(&hlen), 2);
  ofs.write(dict.data(), static_cast<std::streamsize>(dict.size()));
  ofs.write(reinterpret_cast<const char*>(vals.data()),
            static_cast<std::streamsize>(vals.size() * sizeof(double)));
  return ofs.good();
}

std::string repo_root() {
#ifdef RADAR_REPO_ROOT
  return std::string(RADAR_REPO_ROOT);
#else
  return ".";
#endif
}

double dist_cm(const radar::Point2d& a, const radar::Point2d& b) {
  return std::hypot(a.x - b.x, a.y - b.y);
}

void test_standard_homography_diagnostics() {
  const fs::path root = repo_root();
  radar::RadarConfig cfg;
  cfg.side = 'B';
  cfg.calib_blue = (root / "assets/calibration/arrays_test_blue.npy").string();
  cfg.map_mask = (root / "assets/maps/2027/map_mask27.png").string();
  cfg.map_backup = (root / "assets/maps/2027/image_2027.jpg").string();
  cfg.point_source = "car_bottom";
  if (!fs::is_regular_file(cfg.calib_blue) || !fs::is_regular_file(cfg.map_mask)) {
    std::cout << "[SKIP] standard assets missing\n";
    return;
  }
  const radar::FieldProjector proj(cfg);
  auto det = proj.project_image_point_detailed(960.0, 540.0, 1920, 1080);
  check(det.has_diag, "standard projection must populate has_diag");
  check(!det.projection_source.empty(), "standard projection must populate projection_source");
  check(det.has_ground_car, "standard projection must record ground hypothesis");
}

#ifdef RADAR_SIM_OCCLUSION_TESTS
void test_red_plate_cases(bool occlusion_aware, const std::string& mode_name) {
  const fs::path root = repo_root();
  const fs::path cases_path = root / "docs/review/red_plate_cases.json";
  std::ifstream ifs(cases_path);
  check(ifs.is_open(), "cannot open docs/review/red_plate_cases.json");
  if (!ifs.is_open()) return;
  json data;
  ifs >> data;

  std::vector<double> hvals;
  for (const auto& mat : data.at("homographies")) {
    for (const auto& row : mat) {
      for (const auto& v : row) hvals.push_back(v.get<double>());
    }
  }
  const fs::path tmp_npy = fs::temp_directory_path() / "rm27_red_plate_test.npy";
  check(write_npy_2x3x3_f64(tmp_npy, hvals), "write temp homography npy");

  radar::RadarConfig cfg;
  cfg.side = 'R';
  cfg.calib_red = tmp_npy.string();
  cfg.map_mask = (root / "assets/maps/2027/map_mask27.png").string();
  cfg.map_backup = (root / "assets/maps/2027/image_2027.jpg").string();
  cfg.point_source = "shared_fused";
  cfg.projection_occlusion_aware = occlusion_aware;
  cfg.projection_occlusion_mode = mode_name;

  const radar::FieldProjector proj(cfg);
  const auto& cases = data.at("cases");
  check(cases.size() == 3, "expected 3 cases in red_plate_cases.json");

  for (const auto& c : cases) {
    const int seq = c.at("seq").get<int>();
    const std::string label = c.at("label").get<std::string>();
    const double ax = c.at("anchor").at(0).get<double>();
    const double ay = c.at("anchor").at(1).get<double>();
    const auto& ab = c.at("armor_box");
    const double bx1 = c.at("box").at(0).get<double>();
    const double by1 = c.at("box").at(1).get<double>();
    const double bx2 = c.at("box").at(2).get<double>();
    const double by2 = c.at("box").at(3).get<double>();
    const radar::Point2d plate_c{
        0.5 * (ab.at(0).get<double>() + ab.at(2).get<double>()),
        0.5 * (ab.at(1).get<double>() + ab.at(3).get<double>()),
    };
    const radar::Point2d gt{c.at("gt_xy").at(0).get<double>(), c.at("gt_xy").at(1).get<double>()};
    const bool compat = !(plate_c.y > by2 || plate_c.y < by1 + 0.55 * (by2 - by1) ||
                          std::abs(plate_c.x - 0.5 * (bx1 + bx2)) > 0.36 * (bx2 - bx1));

    const auto hit = proj.project_image_point_detailed(
        ax, ay, 3200, 2000, plate_c, compat);
    check(hit.has_diag && hit.has_ground_car && hit.has_elevated_car &&
              hit.has_ground_plate && hit.has_elevated_plate && hit.has_depth_metrics,
          "shared_fused must populate full two-hypothesis and depth diagnostics");
    if (!hit.valid) {
      check(false, "seq=" + std::to_string(seq) + " " + label + " rejected: " + hit.reject_reason);
      continue;
    }
    const double err = dist_cm(hit.referee_xy, gt);
    std::cout << "[mode=" << (occlusion_aware ? mode_name : "legacy")
              << "] seq=" << seq << " " << label
              << " layer=" << hit.layer << " src=" << hit.projection_source
              << " err=" << err << " cm"
              << " lat=" << hit.lateral_residual_cm
              << " along=" << hit.along_ray_delta_cm
              << " corr=" << hit.depth_correction_cm
              << " rej=" << hit.depth_reject_reason << "\n";
    if (!occlusion_aware) {
      if (seq == 4 && label == "B4") {
        check(std::abs(err - 251.397) < 0.2, "legacy frame 4 B4 must reproduce ~251.397 cm");
      } else if (seq == 40 && label == "B4") {
        check(err < 10.0, "legacy frame 40 B4 must stay < 10 cm");
      } else if (seq == 40 && label == "B7") {
        check(err < 10.0, "legacy frame 40 B7 must stay < 10 cm");
      }
    } else {
      if (seq == 4 && label == "B4") {
        check(err < 80.0, "candidate frame 4 B4 must be valid measured < 80 cm (got " +
                              std::to_string(err) + " cm)");
      } else if (seq == 40 && label == "B4") {
        check(err < 10.0, "candidate frame 40 B4 must stay < 10 cm (got " +
                              std::to_string(err) + " cm)");
      } else if (seq == 40 && label == "B7") {
        check(err < 10.0, "candidate frame 40 B7 must stay < 10 cm (got " +
                              std::to_string(err) + " cm)");
      }
    }
  }
  std::error_code ec;
  fs::remove(tmp_npy, ec);
}
#endif

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "legacy";
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--mode" && i + 1 < argc) mode = argv[++i];
  }
  test_standard_homography_diagnostics();
#ifdef RADAR_SIM_OCCLUSION_TESTS
  if (mode == "legacy") {
    test_red_plate_cases(/*occlusion_aware=*/false, "full");
  } else if (mode == "candidate") {
    test_red_plate_cases(/*occlusion_aware=*/true, "full");
  } else {
    std::cerr << "Unknown --mode: " << mode << "\n";
    return 2;
  }
#else
  (void)mode;
#endif
  if (g_failures > 0) {
    std::cerr << "test_monocular_occlusion_cpp (" << mode << ") FAILED (" << g_failures << ")\n";
    return 1;
  }
  std::cout << "test_monocular_occlusion_cpp (" << mode << ") PASSED\n";
  return 0;
}
