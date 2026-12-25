#include "radar/config.hpp"
#include "radar/npy_loader.hpp"
#include "radar/projector.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kCamW = 1600;
constexpr int kCamH = 1000;
constexpr double kCamHfov = 1.24;
constexpr double kPi = 3.14159265358979323846;

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

struct PinholeCam {
  double pos[3];
  double r_ow[3][3];
  double t_ow[3];
  double fx, fy, px, py;

  static PinholeCam make(char side, double cx_opt, double cy_opt) {
    PinholeCam cam{};
    const double yaw = (side == 'B') ? kPi : 0.0;
    cam.pos[0] = (side == 'B') ? 14.8 : -14.8;
    cam.pos[1] = 0.0;
    cam.pos[2] = 4.3;
    const double pitch = 0.38;

    // R_wc = Rz(yaw) * Ry(pitch)
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double r_wc[3][3] = {
        {cy * cp, -sy, cy * sp},
        {sy * cp, cy, sy * sp},
        {-sp, 0.0, cp},
    };
    const double r_opt_cam[3][3] = {
        {0.0, -1.0, 0.0},
        {0.0, 0.0, -1.0},
        {1.0, 0.0, 0.0},
    };
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) {
          s += r_opt_cam[i][k] * r_wc[j][k];  // r_wc^T[k][j] == r_wc[j][k]
        }
        cam.r_ow[i][j] = s;
      }
    }
    for (int i = 0; i < 3; ++i) {
      cam.t_ow[i] = -(cam.r_ow[i][0] * cam.pos[0] +
                      cam.r_ow[i][1] * cam.pos[1] +
                      cam.r_ow[i][2] * cam.pos[2]);
    }
    cam.fx = (kCamW / 2.0) / std::tan(kCamHfov / 2.0);
    cam.fy = cam.fx;
    cam.px = cx_opt;
    cam.py = cy_opt;
    return cam;
  }

  bool project_world(double wx, double wy, double wz, double& out_u, double& out_v) const {
    const double xo = r_ow[0][0] * wx + r_ow[0][1] * wy + r_ow[0][2] * wz + t_ow[0];
    const double yo = r_ow[1][0] * wx + r_ow[1][1] * wy + r_ow[1][2] * wz + t_ow[1];
    const double zo = r_ow[2][0] * wx + r_ow[2][1] * wy + r_ow[2][2] * wz + t_ow[2];
    if (zo <= 0.1) return false;
    out_u = fx * (xo / zo) + px;
    out_v = fy * (yo / zo) + py;
    return true;
  }
};

void world_to_vertical_map_cm(double wx, double wy, char side, double& mx, double& my) {
  const double ref_x = (wx + 14.0) * 100.0;
  const double ref_y = (wy + 7.5) * 100.0;
  if (side == 'B') {
    mx = ref_y;
    my = ref_x;
  } else {
    mx = 1500.0 - ref_y;
    my = 2800.0 - ref_x;
  }
}

void world_to_referee_cm(double wx, double wy, double& rx, double& ry) {
  rx = (wx + 14.0) * 100.0;
  ry = (wy + 7.5) * 100.0;
}

cv::Mat fit_homography(const PinholeCam& cam, char side, double z_plane) {
  const double pts[5][2] = {
      {-8.0, -4.5}, {-8.0, 4.5}, {8.0, -4.5}, {8.0, 4.5}, {0.0, 0.0}};
  std::vector<cv::Point2f> src, dst;
  for (const auto& p : pts) {
    double u = 0.0, v = 0.0, mx = 0.0, my = 0.0;
    cam.project_world(p[0], p[1], z_plane, u, v);
    world_to_vertical_map_cm(p[0], p[1], side, mx, my);
    src.emplace_back(static_cast<float>(u), static_cast<float>(v));
    dst.emplace_back(static_cast<float>(mx), static_cast<float>(my));
  }
  return cv::findHomography(src, dst, 0);
}

void write_pair_npy(const fs::path& path, const cv::Mat& h0, const cv::Mat& h1) {
  cv::Mat a = h0.clone();
  cv::Mat b = h1.clone();
  a.convertTo(a, CV_64F);
  b.convertTo(b, CV_64F);
  std::string dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3, 3), }";
  const size_t raw_len = 10 + dict.size() + 1;
  const size_t pad = (16 - (raw_len % 16)) % 16;
  dict.append(pad, ' ');
  dict.push_back('\n');
  const uint16_t hlen = static_cast<uint16_t>(dict.size());

  std::ofstream ofs(path, std::ios::binary);
  const unsigned char prefix[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
  ofs.write(reinterpret_cast<const char*>(prefix), 8);
  ofs.write(reinterpret_cast<const char*>(&hlen), 2);
  ofs.write(dict.data(), static_cast<std::streamsize>(dict.size()));
  ofs.write(reinterpret_cast<const char*>(a.ptr<double>()), 9 * sizeof(double));
  ofs.write(reinterpret_cast<const char*>(b.ptr<double>()), 9 * sizeof(double));
}

fs::path make_temp_dir(const std::string& tag) {
  fs::path p = fs::temp_directory_path() /
               ("rm27_geom_" + tag + "_" + std::to_string(static_cast<long>(getpid())));
  fs::remove_all(p);
  fs::create_directories(p);
  return p;
}

bool test_principal_point_convention() {
  const auto cam_gen = PinholeCam::make('B', 800.0, 500.0);
  const auto cam_ci = PinholeCam::make('B', 800.5, 500.5);
  double ug = 0.0, vg = 0.0, uci = 0.0, vci = 0.0;
  cam_gen.project_world(0.0, 0.0, 0.0, ug, vg);
  cam_ci.project_world(0.0, 0.0, 0.0, uci, vci);
  if (!check(std::abs((uci - ug) - 0.5) < 1e-9 && std::abs((vci - vg) - 0.5) < 1e-9,
             "0.5 px principal point shift verified")) {
    return false;
  }

  // Evaluate ground shift on homography fitted with generator (800, 500) when image uses (800.5, 500.5).
  cv::Mat hg = fit_homography(cam_gen, 'B', 0.0);
  std::vector<cv::Point2f> s = {cv::Point2f(static_cast<float>(uci), static_cast<float>(vci))};
  std::vector<cv::Point2f> d;
  cv::perspectiveTransform(s, d, hg);
  const double err_cm = std::hypot(d[0].y - 1400.0, d[0].x - 750.0);
  std::cout << "[PrincipalPoint] (800.5,500.5) vs (800,500) at origin shift = " << err_cm << " cm\n";
  // At 15.4m slant range (fx~1121px, oblique ground ~16 deg), 0.5px maps to ~2.53 cm on z=0
  return check(err_cm > 1.0 && err_cm < 4.0, "0.5 px convention offset produces measurable sub-4 cm shift at origin");
}

bool test_sim_crown() {
  const fs::path tmp = make_temp_dir("crown");
  for (char side : {'B', 'R'}) {
    const auto cam = PinholeCam::make(side, 800, 500);
    auto npy = tmp / "pair.npy";
    write_pair_npy(npy, fit_homography(cam, side, 0.), fit_homography(cam, side, .30));
    radar::RadarConfig cfg;
    cfg.side = side;
    cfg.calib_red = cfg.calib_blue = npy.string();
    cfg.map_mask = std::string(RADAR_REPO_ROOT) + "/assets/maps/2027/map_mask27.png";
    cfg.map_backup = cfg.map_mask;
    cfg.point_source = "shared_crown";
    radar::FieldProjector projector(cfg);
    const double sign = side == 'B' ? 1. : -1.;
    for (bool elevated : {false, true}) {
      double x = sign * (elevated ? -2.45 : -8.2);
      double y = sign * (elevated ? 2.76 : -2.3);
      double z = (elevated ? .299 : -.001) - std::abs(y) * std::tan(kPi / 120.);
      double u = 0, v = 0;
      if (!cam.project_world(x, y, z, u, v)) return false;
      auto p = projector.project_image_point_detailed(u, v, kCamW, kCamH);
      double err = std::hypot(p.referee_xy.x - (1400 + 100*x), p.referee_xy.y - (750 + 100*y));
      std::cout << side << " layer=" << p.layer << " err_cm=" << err << "\n";
      if (!check(err < .1, "crowned surface must reconstruct chassis origin")) return false;

      // A 15 cm depth bias in the box can be resolved by a current plate.
      const double range = std::hypot(x - cam.pos[0], y);
      const double ux = (x - cam.pos[0]) / range, uy = y / range;
      auto project = [&](double offset, double height) {
        const double py = y + offset * uy;
        const double pz = (elevated ? .299 : -.001) - std::abs(py) * std::tan(kPi / 120.) + height;
        radar::Point2d px;
        if (!cam.project_world(x + offset * ux, py, pz, px.x, px.y)) throw std::runtime_error("behind");
        return px;
      };
      auto foot = project(.15, 0);
      auto refined = projector.project_image_point_detailed(foot.x, foot.y, kCamW, kCamH, project(-.40, .175));
      auto rejected = projector.project_image_point_detailed(foot.x, foot.y, kCamW, kCamH, project(1., .175));
      auto distance = [&](const radar::ProjectionDetail& d) {
        return std::hypot(d.referee_xy.x - (1400 + 100*x), d.referee_xy.y - (750 + 100*y));
      };
      if (!check(distance(refined) < .1, "facing plate must restore depth")) return false;
      if (!check(std::abs(distance(rejected) - 15.) < .1, "foreign plate must be rejected")) return false;
    }
  }
  fs::remove_all(tmp);
  return true;
}

bool test_ideal_flat_and_elevated_control() {
  const fs::path tmp = make_temp_dir("control");
  const fs::path mask_path = tmp / "mask.png";
  const fs::path map_path = tmp / "map.png";
  // Black (0,0,0) background -> ground layer; region x in [600,1400], y in [1600,2600] -> green elevated layer
  cv::Mat mask = cv::Mat::zeros(2800, 1500, CV_8UC3);
  cv::rectangle(mask, cv::Rect(200, 1600, 1100, 900), cv::Scalar(0, 255, 0), cv::FILLED);
  cv::imwrite(mask_path.string(), mask);
  cv::imwrite(map_path.string(), cv::Mat::zeros(2800, 1500, CV_8UC3));

  for (char side : {'B', 'R'}) {
    const auto cam = PinholeCam::make(side, 800.0, 500.0);
    cv::Mat h0 = fit_homography(cam, side, 0.0);
    cv::Mat h1 = fit_homography(cam, side, 0.30);
    const fs::path npy_path = tmp / (std::string("arr_") + side + ".npy");
    write_pair_npy(npy_path, h0, h1);

    radar::RadarConfig cfg;
    cfg.side = side;
    if (side == 'R') {
      cfg.calib_red = npy_path.string();
    } else {
      cfg.calib_blue = npy_path.string();
    }
    cfg.map_mask = mask_path.string();
    cfg.map_backup = map_path.string();
    radar::FieldProjector proj(cfg);

    // Held-out ground points (strictly inside ground mask for both sides)
    const double ground_pts[2][2] = {{-5.0, 0.5}, {-1.5, -2.0}};
    for (const auto& pt : ground_pts) {
      double mx = 0.0, my = 0.0;
      world_to_vertical_map_cm(pt[0], pt[1], side, mx, my);
      // Skip only if a test point accidentally falls inside the synthetic green box on one side
      if (mask.at<cv::Vec3b>(static_cast<int>(my), static_cast<int>(mx)) != cv::Vec3b(0, 0, 0)) continue;
      double u = 0.0, v = 0.0;
      if (!check(cam.project_world(pt[0], pt[1], 0.0, u, v), "ground point visible")) return false;
      radar::Point2d map_pt = proj.project_image_point(u, v, kCamW, kCamH);
      auto [disp_pt, ref_pt] = proj.convert_map_point(map_pt);
      (void)disp_pt;
      double rx = 0.0, ry = 0.0;
      world_to_referee_cm(pt[0], pt[1], rx, ry);
      const double err = std::hypot(ref_pt.x - rx, ref_pt.y - ry);
      if (!check(err <= 2.0, "held-out flat ground round-trip error <= 2.0 cm")) return false;
    }

    // Held-out elevated z=0.30m point inside elevated green box: (6.0, 0.0) on B -> map=(750,2000), (-6.0,0.0) on R -> map=(750,2000)
    const double wx_elev = (side == 'B') ? 6.0 : -6.0;
    const double wy_elev = 0.0;
    double ue = 0.0, ve = 0.0;
    if (!check(cam.project_world(wx_elev, wy_elev, 0.30, ue, ve), "elevated point visible")) return false;
    radar::Point2d map_e = proj.project_image_point(ue, ve, kCamW, kCamH);
    auto [de, re] = proj.convert_map_point(map_e);
    (void)de;
    double rxe = 0.0, rye = 0.0;
    world_to_referee_cm(wx_elev, wy_elev, rxe, rye);
    const double err_e = std::hypot(re.x - rxe, re.y - rye);
    if (!check(err_e <= 2.0, "held-out elevated plane round-trip error <= 2.0 cm")) return false;
  }

  fs::remove_all(tmp);
  return true;
}

bool test_edge_mask_invalid_oob_slope_invisible() {
  const fs::path tmp = make_temp_dir("edges");
  const fs::path mask_path = tmp / "mask.png";
  const fs::path map_path = tmp / "map.png";
  // Split mask cleanly at row 1400: top [0,1400) black ground, bottom [1400,2800) green elevated
  cv::Mat mask = cv::Mat::zeros(2800, 1500, CV_8UC3);
  cv::rectangle(mask, cv::Rect(0, 1400, 1500, 1400), cv::Scalar(0, 255, 0), cv::FILLED);
  cv::imwrite(mask_path.string(), mask);
  cv::imwrite(map_path.string(), cv::Mat::zeros(2800, 1500, CV_8UC3));

  const auto cam = PinholeCam::make('B', 800.0, 500.0);
  cv::Mat h0 = fit_homography(cam, 'B', 0.0);
  cv::Mat h1 = fit_homography(cam, 'B', 0.30);
  const fs::path npy_path = tmp / "arr.npy";
  write_pair_npy(npy_path, h0, h1);

  // 1. Corrupt/missing .npy must throw
  bool threw = false;
  try {
    cv::Mat a, b;
    radar::load_homography_pair_npy((tmp / "missing.npy").string(), a, b);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!check(threw, "missing .npy must throw")) return false;

  const fs::path bad_npy = tmp / "bad.npy";
  {
    std::ofstream ofs(bad_npy, std::ios::binary);
    ofs << "NOT_NUMPY";
  }
  threw = false;
  try {
    cv::Mat a, b;
    radar::load_homography_pair_npy(bad_npy.string(), a, b);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!check(threw, "invalid magic .npy must throw")) return false;

  radar::RadarConfig cfg;
  cfg.side = 'B';
  cfg.calib_blue = npy_path.string();
  cfg.map_mask = mask_path.string();
  cfg.map_backup = map_path.string();
  radar::FieldProjector proj(cfg);

  // 2. Intermediate slope z=0.15m inside elevated mask has physical layer residual >> 2 cm (do not misclassify!)
  double u_slope = 0.0, v_slope = 0.0;
  cam.project_world(6.0, 0.0, 0.15, u_slope, v_slope);
  radar::Point2d m_slope = proj.project_image_point(u_slope, v_slope, kCamW, kCamH);
  auto [ds, rs] = proj.convert_map_point(m_slope);
  (void)ds;
  const double slope_res = std::hypot(rs.x - 2000.0, rs.y - 750.0);
  if (!check(slope_res > 20.0, "slope z=0.15 projected through z=0.30 exhibits >20cm residual")) return false;

  // 3. Out-of-bounds world point (-15.0, 9.0) must be explicitly rejected without clamping onto field borders.
  double u_oob = 0.0, v_oob = 0.0;
  cam.project_world(-15.0, 9.0, 0.0, u_oob, v_oob);
  radar::ProjectionDetail d_oob = proj.project_image_point_detailed(u_oob, v_oob, kCamW, kCamH);
  double rx_oob = 0.0, ry_oob = 0.0;
  world_to_referee_cm(-15.0, 9.0, rx_oob, ry_oob);
  if (!check(!d_oob.valid && d_oob.reject_reason == "out_of_bounds" && d_oob.clamped,
             "OOB projection must be explicitly rejected without clamping to publishable border")) return false;
  (void)rx_oob;
  (void)ry_oob;

  // 4. Point behind camera is rejected by pinhole visibility check (x=+20m is strictly behind x=14.8m tilted Blue cam)
  double u_back = 0.0, v_back = 0.0;
  if (!check(!cam.project_world(20.0, 0.0, 0.0, u_back, v_back),
             "point behind Blue camera must fail visibility")) return false;

  fs::remove_all(tmp);
  return true;
}

bool test_r3_diagnostic_point() {
#ifndef RADAR_REPO_ROOT
  return false;
#else
  const fs::path root(RADAR_REPO_ROOT);
  const fs::path tmp = fs::temp_directory_path() / ("rm27_r3_diag_" + std::to_string(getpid()));
  fs::create_directories(tmp);
  const fs::path calib_b = tmp / "arrays_sim_blue.npy";
  const fs::path calib_r = tmp / "arrays_sim_red.npy";
  const PinholeCam cam_b = PinholeCam::make('B', kCamW / 2.0, kCamH / 2.0);
  const PinholeCam cam_r = PinholeCam::make('R', kCamW / 2.0, kCamH / 2.0);
  write_pair_npy(calib_b, fit_homography(cam_b, 'B', 0.0), fit_homography(cam_b, 'B', 0.30));
  write_pair_npy(calib_r, fit_homography(cam_r, 'R', 0.0), fit_homography(cam_r, 'R', 0.30));
  const fs::path mask_p = root / "assets" / "maps" / "2027" / "map_mask27.png";
  const fs::path map_p = root / "assets" / "maps" / "2027" / "image_2027.jpg";

  const double blue_u = 959.114689, blue_v = 335.786878;
  const double red_u = 564.419312, red_v = 471.964130;
  // R3 world (-3.2, 2.6, 0.0) -> referee (1080, 1010)
  const double r3_ref_x = 1080.0, r3_ref_y = 1010.0;

  radar::RadarConfig cfg_b;
  cfg_b.side = 'B';
  cfg_b.calib_blue = calib_b.string();
  cfg_b.map_mask = mask_p.string();
  cfg_b.map_backup = map_p.string();
  radar::FieldProjector proj_b(cfg_b);
  radar::Point2d map_b = proj_b.project_image_point(blue_u, blue_v, kCamW, kCamH);
  auto [db, rb] = proj_b.convert_map_point(map_b);
  (void)db;
  const double err_b = std::hypot(rb.x - r3_ref_x, rb.y - r3_ref_y);

  radar::RadarConfig cfg_r;
  cfg_r.side = 'R';
  cfg_r.calib_red = calib_r.string();
  cfg_r.map_mask = mask_p.string();
  cfg_r.map_backup = map_p.string();
  radar::FieldProjector proj_r(cfg_r);
  radar::Point2d map_r = proj_r.project_image_point(red_u, red_v, kCamW, kCamH);
  auto [dr, rr] = proj_r.convert_map_point(map_r);
  (void)dr;
  const double err_r = std::hypot(rr.x - r3_ref_x, rr.y - r3_ref_y);
  fs::remove_all(tmp);

  std::cout << "[R3Diagnostic] Blue ref=(" << rb.x << "," << rb.y << ") err=" << err_b
            << " cm | Red ref=(" << rr.x << "," << rr.y << ") err=" << err_r << " cm\n";
  // Documented layer-switch shift ~126.4 cm (Blue) and ~82.0 cm (Red)
  return check(std::abs(err_b - 126.4) < 2.0 && std::abs(err_r - 82.0) < 2.0,
               "reproduced documented R3 mask layer shift (~126.4 cm Blue, ~82.0 cm Red)");
#endif
}

}  // namespace

int main(int argc, char** argv) {
  const std::string name = (argc > 1) ? argv[1] : "";
  if (name == "projector_sim_crown") return test_sim_crown() ? 0 : 1;
  if (name == "projector_principal_point_convention") return test_principal_point_convention() ? 0 : 1;
  if (name == "projector_ideal_flat_and_elevated_control") return test_ideal_flat_and_elevated_control() ? 0 : 1;
  if (name == "projector_edge_mask_invalid_oob_slope_invisible") return test_edge_mask_invalid_oob_slope_invisible() ? 0 : 1;
  if (name == "projector_r3_diagnostic_point") return test_r3_diagnostic_point() ? 0 : 1;
  std::cerr << "Unknown test case: " << name << "\n";
  return 2;
}
