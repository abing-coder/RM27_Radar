// Pure-shared C++ monocular occlusion & elevated-deck localization test.
// Supports --mode legacy (always passes; verifies baseline reproduction & diag fields)
// and --mode candidate (fail-first in Step 1; verifies Step 2 fixes).
#include "radar/config.hpp"
#include "radar/plate_association.hpp"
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

std::string repo_root() {
#ifdef RADAR_REPO_ROOT
  return std::string(RADAR_REPO_ROOT);
#else
  return ".";
#endif
}

radar::ArmorDetection make_armor(const std::string& cls, float conf, float x1, float y1, float x2, float y2) {
  radar::ArmorDetection a;
  a.class_name = cls;
  a.confidence = conf;
  a.box = {x1, y1, x2, y2};
  return a;
}

void test_plate_association_generic_cases() {
  using radar::ArmorDetection;
  using radar::Box;
  using radar::PlatePriorHint;
  using radar::associate_car_plates;

  // 1. Overlapping same-color ROI dedup: one physical plate seen in both ROIs binds to at most one car.
  {
    std::vector<Box> cars = {{100, 100, 200, 200}, {140, 110, 240, 210}};
    ArmorDetection p_shared = make_armor("B4", 0.90f, 165, 165, 195, 185);
    auto res = associate_car_plates(cars, {{p_shared}, {p_shared}});
    int claimed = (res[0].selected_plate.has_value() ? 1 : 0) +
                  (res[1].selected_plate.has_value() ? 1 : 0);
    check(claimed == 1, "overlapping same-color ROI must deduplicate one physical plate to one car");
    check(res[0].selected_plate.has_value() || res[1].selected_plate.has_value(),
          "one car must claim the shared plate");
    int unclaimed_idx = res[0].selected_plate.has_value() ? 1 : 0;
    check(res[unclaimed_idx].compat_reason == "no_plate", "unclaimed car must report no_plate");
  }

  // 2. Same-direction approach: two cars each with its own plate map 1-to-1 even with overlapping ROIs.
  {
    std::vector<Box> cars = {{100, 100, 200, 200}, {145, 120, 245, 220}};
    ArmorDetection p1 = make_armor("B1", 0.88f, 130, 165, 155, 185);
    ArmorDetection p4 = make_armor("B4", 0.91f, 185, 190, 210, 210);
    auto res = associate_car_plates(cars, {{p1, p4}, {p1, p4}});
    check(res[0].selected_plate && res[0].selected_plate->class_name == "B1" && res[0].compatible,
          "same-direction approach car 0 must bind B1 compatibly");
    check(res[1].selected_plate && res[1].selected_plate->class_name == "B4" && res[1].compatible,
          "same-direction approach car 1 must bind B4 compatibly");
  }

  // 3. Overhang (plate below car bottom edge): kept for fallback, marked incompatible.
  {
    std::vector<Box> cars = {{1289.6f, 563.0f, 1415.2f, 676.1f}};
    ArmorDetection p_over = make_armor("B4", 0.903f, 1306.6f, 667.4f, 1324.6f, 689.5f);
    auto res = associate_car_plates(cars, {{p_over}});
    check(res[0].selected_plate.has_value(), "overhang plate within 1.05*h must remain available for fallback");
    check(!res[0].compatible && res[0].compat_reason == "plate_below_car_bottom",
          "overhang plate must be flagged plate_below_car_bottom");
  }

  // 4. No plate: clean compatible=true, no_plate.
  {
    std::vector<Box> cars = {{100, 100, 200, 200}};
    auto res = associate_car_plates(cars, {{}});
    check(!res[0].selected_plate.has_value() && res[0].compatible && res[0].compat_reason == "no_plate",
          "no_plate car must stay compatible with empty selection");
  }

  // 5. Multi-plate conflict inside single car ROI (no second car box to claim runner-up).
  {
    std::vector<Box> cars = {{100, 100, 200, 200}};
    ArmorDetection p_a = make_armor("B1", 0.85f, 135, 165, 155, 185);
    ArmorDetection p_b = make_armor("B4", 0.80f, 158, 168, 178, 188);
    auto res = associate_car_plates(cars, {{p_a, p_b}});
    check(res[0].selected_plate.has_value(), "multi-plate conflict should still emit winning candidate");
    check(!res[0].compatible && res[0].compat_reason == "multi_plate_conflict",
          "multi-plate conflict with unclaimed rival must flag multi_plate_conflict");
  }

  // 6. Frame-1 no-history conflict refusal: without prior hint, conflict is still flagged.
  {
    std::vector<Box> cars = {{100, 100, 200, 200}};
    ArmorDetection p_a = make_armor("R1", 0.82f, 130, 165, 150, 185);
    ArmorDetection p_b = make_armor("R4", 0.79f, 155, 165, 175, 185);
    auto res = associate_car_plates(cars, {{p_a, p_b}}, radar::PlateAssocConfig{}, {});
    check(!res[0].compatible && res[0].compat_reason == "multi_plate_conflict",
          "frame-1 no-history conflict must refuse compatible binding");
  }

  // 7. Post-occlusion recovery: causal prior hint breaks tie, then clean single plate recovers ok.
  {
    std::vector<Box> cars = {{100, 100, 200, 200}};
    PlatePriorHint hint;
    hint.valid = true;
    hint.last_label = "B4";
    hint.last_team = 'B';
    hint.last_plate_box = Box{142, 166, 162, 186};
    ArmorDetection p_a = make_armor("B1", 0.84f, 135, 165, 155, 185);
    ArmorDetection p_b = make_armor("B4", 0.83f, 142, 166, 162, 186);
    auto res_occ = associate_car_plates(cars, {{p_a, p_b}}, radar::PlateAssocConfig{}, {hint});
    check(res_occ[0].selected_plate && res_occ[0].selected_plate->class_name == "B4",
          "causal prior hint should prefer matching B4 plate when tied");
    ArmorDetection p_clean = make_armor("B4", 0.92f, 142, 166, 162, 186);
    auto res_rec = associate_car_plates(cars, {{p_clean}}, radar::PlateAssocConfig{}, {hint});
    check(res_rec[0].selected_plate && res_rec[0].selected_plate->class_name == "B4" &&
              res_rec[0].compatible && res_rec[0].compat_reason == "ok",
          "post-occlusion clean single plate must recover compatible=ok");
  }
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

double dist_cm(const radar::Point2d& a, const radar::Point2d& b) {
  return std::hypot(a.x - b.x, a.y - b.y);
}

void test_red_plate_cases(bool occlusion_aware, const std::string& mode_name) {
  const fs::path root = repo_root();
  const fs::path cases_path = root / "cpp/tests/fixtures/red_plate_cases.json";
  std::ifstream ifs(cases_path);
  check(ifs.is_open(), "cannot open cpp/tests/fixtures/red_plate_cases.json");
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
  cfg.projection_occlusion_aware_explicit = true;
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

void test_ground_edge_no_elevated_teleport() {
  // Regression for ground robot near deck edge (e.g. ground margin ~ -140 cm,
  // deck margin slightly positive ~ +13 cm): if ground refine_depth mildly misses
  // |corr| > 35 while closer elevated plane barely passes, full mode must NOT jump to elevated.
  const fs::path root = repo_root();
  const fs::path cases_path = root / "cpp/tests/fixtures/red_plate_cases.json";
  std::ifstream ifs(cases_path);
  check(ifs.is_open(), "cannot open cpp/tests/fixtures/red_plate_cases.json");
  if (!ifs.is_open()) return;
  json data;
  ifs >> data;

  std::vector<double> hvals;
  for (const auto& mat : data.at("homographies")) {
    for (const auto& row : mat) {
      for (const auto& v : row) hvals.push_back(v.get<double>());
    }
  }
  const fs::path tmp_npy = fs::temp_directory_path() / "rm27_edge_guard_test.npy";
  check(write_npy_2x3x3_f64(tmp_npy, hvals), "write temp homography npy");

  radar::RadarConfig cfg;
  cfg.side = 'R';
  cfg.calib_red = tmp_npy.string();
  cfg.map_mask = (root / "assets/maps/2027/map_mask27.png").string();
  cfg.map_backup = (root / "assets/maps/2027/image_2027.jpg").string();
  cfg.point_source = "shared_fused";
  cfg.projection_occlusion_aware = true;
  cfg.projection_occlusion_mode = "full";
  const radar::FieldProjector proj(cfg);

  // Invert homographies to pick a ground car point near the deck edge (~1972, 1053 in red referee coords).
  // Red referee (rx, ry) -> map (x = 1500 - ry, y = rx).
  auto make_H = [&](int idx) {
    cv::Mat H(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) H.at<double>(r, c) = hvals[idx * 9 + r * 3 + c];
    return H;
  };
  const cv::Mat Hg = make_H(0);
  const cv::Mat Hg_inv = Hg.inv();
  auto map_to_px = [&](double mx, double my) {
    cv::Mat v = (cv::Mat_<double>(3, 1) << mx, my, 1.0);
    cv::Mat p = Hg_inv * v;
    return radar::Point2d{p.at<double>(0) / p.at<double>(2), p.at<double>(1) / p.at<double>(2)};
  };
  // Car anchor on ground near deck edge; plate shifted 4 cm past ground 35 cm threshold along ray.
  // Verify legacy selects ground, then test slight along-ray shift through full mode.
  const radar::Point2d car_px = map_to_px(1500.0 - 1053.0, 1972.0);
  const radar::Point2d plate_px = map_to_px(1500.0 - 1053.0, 1972.0 - 2.0);
  const auto hit_leg = proj.project_image_point_detailed(
      car_px.x, car_px.y, 3200, 2000, plate_px, true, std::nullopt, false, std::string("full"));
  const auto hit_cand = proj.project_image_point_detailed(
      car_px.x, car_px.y, 3200, 2000, plate_px, true, std::nullopt, true, std::string("full"));
  check(hit_leg.valid && hit_leg.layer == "ground",
        "deck-edge ground anchor must be ground under legacy");
  check(hit_cand.valid && hit_cand.layer == "ground",
        "deck-edge ground anchor must stay ground under candidate (got layer=" + hit_cand.layer +
            " src=" + hit_cand.projection_source + ")");
  if (hit_leg.valid && hit_cand.valid) {
    check(dist_cm(hit_cand.referee_xy, hit_leg.referee_xy) < 20.0,
          "deck-edge ground anchor must not jump toward elevated deck");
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
  test_plate_association_generic_cases();
#ifdef RADAR_SIM_OCCLUSION_TESTS
  if (mode == "legacy") {
    test_red_plate_cases(/*occlusion_aware=*/false, "full");
  } else if (mode == "candidate") {
    test_red_plate_cases(/*occlusion_aware=*/true, "full");
    test_ground_edge_no_elevated_teleport();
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
