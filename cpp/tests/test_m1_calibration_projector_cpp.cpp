#include "radar/npy_loader.hpp"
#include "radar/projector.hpp"
#include "radar/sha256.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

bool near(double a, double b, double tol = 1e-4) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

bool check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

void write_npy_pair(const fs::path& path, const double g[9], const double e[9]) {
  std::string header = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3, 3), }";
  const size_t prefix = 10;
  size_t total = prefix + header.size() + 1;
  size_t pad = (64 - (total % 64)) % 64;
  header.append(pad, ' ');
  header.push_back('\n');

  std::ofstream ofs(path, std::ios::binary);
  ofs.write("\x93NUMPY\x01\x00", 8);
  uint16_t hlen = static_cast<uint16_t>(header.size());
  ofs.write(reinterpret_cast<const char*>(&hlen), 2);
  ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
  ofs.write(reinterpret_cast<const char*>(g), 9 * sizeof(double));
  ofs.write(reinterpret_cast<const char*>(e), 9 * sizeof(double));
}

void write_meta(const fs::path& npy_path, const json& doc) {
  fs::path meta = radar::calibration_meta_path_for(npy_path.string());
  std::ofstream ofs(meta);
  ofs << doc.dump(2) << "\n";
}

void write_mask(const fs::path& path, int w, int h, bool all_elevated = false) {
  cv::Mat m(h, w, CV_8UC3, all_elevated ? cv::Scalar(255, 255, 255) : cv::Scalar(0, 0, 0));
  cv::imwrite(path.string(), m);
}

radar::RadarConfig make_cfg(char side, const fs::path& npy, const fs::path& mask) {
  radar::RadarConfig cfg{};
  cfg.side = side;
  cfg.calib_red = npy.string();
  cfg.calib_blue = npy.string();
  cfg.map_mask = mask.string();
  cfg.map_backup = mask.string();
  return cfg;
}

}  // namespace

int main() {
  fs::path tmp = fs::temp_directory_path() / ("rm27_m1_proj_" + std::to_string(static_cast<long long>(::getpid())));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  bool ok = true;

  const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const fs::path mask_std = tmp / "mask_std.png";
  const fs::path mask_half = tmp / "mask_half.png";
  const fs::path mask_roi = tmp / "mask_roi.png";
  write_mask(mask_std, 1500, 2800);
  write_mask(mask_half, 750, 1400);
  write_mask(mask_roi, 1600, 2900);

  // 1. Corners, center, and asymmetric point on canonical 1500x2800 (B and R)
  const fs::path npy_id = tmp / "id.npy";
  write_npy_pair(npy_id, eye, eye);
  {
    radar::FieldProjector pb(make_cfg('B', npy_id, mask_std));
    radar::FieldProjector pr(make_cfg('R', npy_id, mask_std));
    ok &= check(!pb.metadata_known(), "legacy .npy reports metadata_known=false");

    // Center
    auto cb = pb.project_image_point_detailed(750.0, 1400.0, 1500, 2800);
    auto cr = pr.project_image_point_detailed(750.0, 1400.0, 1500, 2800);
    ok &= check(cb.valid && near(cb.referee_xy.x, 1400.0) && near(cb.referee_xy.y, 750.0), "B center");
    ok &= check(cr.valid && near(cr.referee_xy.x, 1400.0) && near(cr.referee_xy.y, 750.0), "R center");
    ok &= check(near(cb.display_xy.x, 1400.0) && near(cb.display_xy.y, 750.0), "B display center");

    // Four corners
    struct Case { double mx, my, bx, by, rx, ry; };
    const std::vector<Case> corners = {
        {0.0, 0.0, 0.0, 0.0, 2800.0, 1500.0},
        {1500.0, 0.0, 0.0, 1500.0, 2800.0, 0.0},
        {0.0, 2800.0, 2800.0, 0.0, 0.0, 1500.0},
        {1500.0, 2800.0, 2800.0, 1500.0, 0.0, 0.0},
        {300.25, 700.75, 700.75, 300.25, 2099.25, 1199.75},
    };
    for (const auto& c : corners) {
      auto db = pb.project_image_point_detailed(c.mx, c.my, 1500, 2800);
      auto dr = pr.project_image_point_detailed(c.mx, c.my, 1500, 2800);
      ok &= check(db.valid && near(db.referee_xy.x, c.bx, 1e-3) && near(db.referee_xy.y, c.by, 1e-3),
                  "B float corner/asym");
      ok &= check(dr.valid && near(dr.referee_xy.x, c.rx, 1e-3) && near(dr.referee_xy.y, c.ry, 1e-3),
                  "R float corner/asym");
      // R/B round-trip for the same physical point (c.bx, c.by):
      // In R's vertical map, mx_r = 1500 - mx_b, my_r = 2800 - my_b.
      auto rr = pr.convert_map_point({1500.0 - c.mx, 2800.0 - c.my}).second;
      ok &= check(near(rr.x, db.referee_xy.x, 1e-3) && near(rr.y, db.referee_xy.y, 1e-3),
                  "R/B round-trip identity");
    }

    // Velocity linear transform & sign flips
    auto [vdb, vrb] = pb.convert_map_velocity(10.0, 20.0);
    auto [vdr, vrr] = pr.convert_map_velocity(10.0, 20.0);
    ok &= check(near(vrb.x, 20.0) && near(vrb.y, 10.0) && near(vdb.y, -10.0), "B velocity transform");
    ok &= check(near(vrr.x, -20.0) && near(vrr.y, -10.0) && near(vdr.y, 10.0), "R velocity transform");
  }

  // 2. Non-uniform scale + border ROI offset
  const fs::path npy_roi = tmp / "roi.npy";
  write_npy_pair(npy_roi, eye, eye);
  write_meta(npy_roi, {
      {"schema_version", 1},
      {"side", "B"},
      {"portrait_roi", {{"origin_x", 50.0}, {"origin_y", 100.0}, {"span_x", 750.0}, {"span_y", 2000.0}}},
      {"unit", "custom"},
  });
  {
    radar::FieldProjector pr(make_cfg('B', npy_roi, mask_roi));
    ok &= check(pr.metadata_known(), "metadata_known=true for sidecar");
    auto d = pr.project_image_point_detailed(50.0 + 187.5, 100.0 + 500.0, 1600, 2900);
    ok &= check(d.valid && near(d.referee_xy.x, 700.0, 1e-3) && near(d.referee_xy.y, 375.0, 1e-3),
                "non-uniform scale + ROI border offset");
    auto [vd, vr] = pr.convert_map_velocity(75.0, 200.0);
    (void)vd;
    ok &= check(near(vr.x, 280.0, 1e-3) && near(vr.y, 150.0, 1e-3), "non-uniform velocity scale");
    // Out-of-bounds (inside image but outside portrait ROI) must be rejected, not clamped
    auto oob = pr.project_image_point_detailed(10.0, 50.0, 1600, 2900);
    ok &= check(!oob.valid && oob.reject_reason == "out_of_bounds", "ROI OOB rejected without clamping");
  }

  // 3. Missing metadata on half-scale must throw calibration_scale_mismatch
  {
    bool threw_mismatch = false;
    try {
      radar::FieldProjector bad(make_cfg('B', npy_id, mask_half));
      (void)bad;
    } catch (const std::exception& e) {
      threw_mismatch = std::string(e.what()).find("calibration_scale_mismatch") != std::string::npos;
    }
    ok &= check(threw_mismatch, "missing meta on half-scale throws calibration_scale_mismatch");
  }

  // 4. Side mismatch throws calibration_side_mismatch
  {
    bool threw_side = false;
    try {
      radar::FieldProjector bad(make_cfg('R', npy_roi, mask_roi));
      (void)bad;
    } catch (const std::exception& e) {
      threw_side = std::string(e.what()).find("calibration_side_mismatch") != std::string::npos;
    }
    ok &= check(threw_side, "side mismatch throws calibration_side_mismatch");
  }

  // 5. Degenerate homography w ~ 0 and non-finite input rejected
  const fs::path npy_deg = tmp / "deg.npy";
  const double deg[9] = {1, 0, 0, 0, 1, 0, 1, 0, -100.0};  // w=0 at x=100
  write_npy_pair(npy_deg, deg, deg);
  {
    radar::FieldProjector pd(make_cfg('B', npy_deg, mask_std));
    auto d = pd.project_image_point_detailed(100.0, 100.0, 1500, 2800);
    ok &= check(!d.valid && d.reject_reason == "degenerate_homography_w", "degenerate w rejected");
    auto nf = pd.project_image_point_detailed(std::numeric_limits<double>::quiet_NaN(), 100.0, 1500, 2800);
    ok &= check(!nf.valid && nf.reject_reason == "non_finite_input", "NaN input rejected");
  }

  // 6. Elevated layer projection out-of-bounds rejected, not clamped to border
  const fs::path npy_oob = tmp / "oob.npy";
  const double shift[9] = {1, 0, 5000.0, 0, 1, 0, 0, 0, 1};
  write_npy_pair(npy_oob, shift, shift);
  {
    radar::FieldProjector po(make_cfg('B', npy_oob, mask_std));
    auto d = po.project_image_point_detailed(100.0, 100.0, 1500, 2800);
    ok &= check(!d.valid && d.reject_reason == "out_of_bounds" && near(d.raw_map_xy.x, 5100.0),
                "OOB preserves raw coord and rejects without clamping");
  }

  // 7. R2: metadata hash/season/scale/undistortion/competition enforcement + image OOB + ground OOB near elevated border
  {
    const fs::path npy_r2 = tmp / "r2.npy";
    const double shift_g[9] = {1, 0, 500.0, 0, 1, 0, 0, 0, 1};  // x+500 -> ground OOB when x=1200
    const double shift_e[9] = {1, 0, -500.0, 0, 1, 0, 0, 0, 1};
    write_npy_pair(npy_r2, shift_g, shift_e);
    const fs::path mask_elev = tmp / "mask_elev.png";
    write_mask(mask_elev, 1500, 2800, /*all_elevated=*/true);
    const std::string npy_sha = radar::sha256_file(npy_r2.string());
    const std::string mask_sha = radar::sha256_file(mask_elev.string());

    auto expect_throw = [&](const radar::RadarConfig& cfg, const std::string& token, const std::string& label) {
      bool hit = false;
      try {
        radar::FieldProjector p(cfg);
        (void)p;
      } catch (const std::exception& e) {
        hit = std::string(e.what()).find(token) != std::string::npos;
      }
      ok &= check(hit, label + " throws " + token);
    };

    // Valid R2 bundle
    write_meta(npy_r2, {
        {"schema_version", 1}, {"side", "B"}, {"generation_id", "g1"},
        {"npy_sha256", npy_sha}, {"map_mask_sha256", mask_sha},
        {"map_season", "2027"}, {"image_width", 1500}, {"image_height", 2800},
        {"scale_x", 1.0}, {"scale_y", 1.0}, {"crop_x", 0.0}, {"crop_y", 0.0},
        {"undistorted", true},
        {"portrait_roi", {{"origin_x", 0.0}, {"origin_y", 0.0}, {"span_x", 1500.0}, {"span_y", 2800.0}}},
    });
    auto cfg_ok = make_cfg('B', npy_r2, mask_elev);
    cfg_ok.map_season = "2027";
    {
      radar::FieldProjector pr2(cfg_ok);
      // Out-of-image pixel must NOT clamp to valid measurement.
      auto ioob = pr2.project_image_point_detailed(-5.0, 100.0, 1500, 2800);
      ok &= check(!ioob.valid && ioob.reject_reason == "image_out_of_bounds", "negative px rejected");
      // Resolution mismatch rejected.
      auto rm = pr2.project_image_point_detailed(100.0, 100.0, 1600, 1000);
      ok &= check(!rm.valid && rm.reject_reason == "calibration_resolution_mismatch", "resolution mismatch rejected");
      // Ground OOB near all-elevated mask MUST reject as layer=ground, out_of_bounds (never switch to M_height_r_!).
      auto goob = pr2.project_image_point_detailed(1200.0, 100.0, 1500, 2800);
      ok &= check(!goob.valid && goob.layer == "ground" && goob.reject_reason == "out_of_bounds",
                  "ground OOB does not clamp onto elevated mask");
    }

    // Wrong season
    auto cfg_season = cfg_ok;
    cfg_season.map_season = "2026";
    expect_throw(cfg_season, "calibration_season_mismatch", "wrong season");

    // Double undistortion
    auto cfg_ud = cfg_ok;
    cfg_ud.runtime_undistort = true;
    expect_throw(cfg_ud, "double_undistortion", "double undistortion");

    // Wrong mask hash
    auto cfg_mask = cfg_ok;
    cfg_mask.map_mask = mask_std.string();
    expect_throw(cfg_mask, "calibration_mask_hash_mismatch", "wrong mask hash");

    // Torn npy_sha256
    write_meta(npy_r2, {
        {"schema_version", 1}, {"side", "B"}, {"generation_id", "g1"},
        {"npy_sha256", "0000deadbeef"}, {"map_mask_sha256", mask_sha},
        {"portrait_roi", {{"origin_x", 0.0}, {"origin_y", 0.0}, {"span_x", 1500.0}, {"span_y", 2800.0}}},
    });
    expect_throw(cfg_ok, "calibration_generation_mismatch", "torn npy hash");

    // Missing sidecar in competition profile rejected
    auto cfg_comp = make_cfg('B', npy_id, mask_std);
    cfg_comp.runtime_profile = "competition";
    expect_throw(cfg_comp, "calibration_metadata_missing_in_competition", "competition missing sidecar");
  }

  fs::remove_all(tmp);
  if (!ok) return 1;
  std::cout << "test_m1_calibration_projector_cpp PASSED\n";
  return 0;
}
