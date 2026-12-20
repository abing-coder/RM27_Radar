#include "radar/projection_anchor.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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

}  // namespace

int main() {
  bool ok = true;
  const radar::Box car{100.0f, 100.0f, 300.0f, 350.0f};
  const radar::Box armor{150.0f, 250.0f, 190.0f, 270.0f};

  // A0: car_bottom (0.5, 0.92) -> (200, 330)
  {
    radar::AnchorConfig cfg;
    auto sel = radar::select_projection_anchor(car, armor, cfg, 1600, 1000);
    ok &= check(sel.source_used == "car_bottom" && !sel.used_fallback &&
                near(sel.px.x, 200.0) && near(sel.px.y, 330.0),
                "A0 car_bottom (0.5, 0.92) -> (200, 330)");
  }

  // car_x_ratio = 0.25 -> x = 150
  {
    radar::AnchorConfig cfg;
    cfg.point_source = "car";  // legacy alias
    cfg.car_x_ratio = 0.25;
    auto sel = radar::select_projection_anchor(car, armor, cfg, 1600, 1000);
    ok &= check(sel.source_used == "car_bottom" && near(sel.px.x, 150.0) && near(sel.px.y, 330.0),
                "legacy alias 'car' with car_x_ratio=0.25 -> (150, 330)");
  }

  // A1: car_bottom (0.5, 1.0) -> (200, 350)
  {
    radar::AnchorConfig cfg;
    cfg.car_y_ratio = 1.0;
    auto sel = radar::select_projection_anchor(car, armor, cfg, 1600, 1000);
    ok &= check(near(sel.px.x, 200.0) && near(sel.px.y, 350.0), "A1 -> (200, 350)");
  }

  // A2: armor_bottom (0.5, 1.5) -> (170, 280)
  {
    radar::AnchorConfig cfg;
    cfg.point_source = "armor";  // legacy alias
    auto sel = radar::select_projection_anchor(car, armor, cfg, 1600, 1000);
    ok &= check(sel.source_used == "armor_bottom" && !sel.used_fallback &&
                near(sel.px.x, 170.0) && near(sel.px.y, 280.0),
                "A2 armor_bottom (0.5, 1.5) -> (170, 280)");
  }

  // A3: joint_armor_car blends valid armor & car anchors -> (185, 305)
  {
    radar::AnchorConfig cfg;
    cfg.point_source = "joint_armor_car";
    auto sel = radar::select_projection_anchor(car, armor, cfg, 1600, 1000);
    ok &= check(sel.source_used == "joint_armor_car" && !sel.used_fallback &&
                near(sel.px.x, 185.0) && near(sel.px.y, 305.0),
                "A3 joint_armor_car -> (185, 305)");
  }

  // Non-zero ROI offset + scale unmapping
  {
    radar::Box tile{40.0f, 60.0f, 120.0f, 100.0f};
    radar::Box mapped = radar::unmap_roi_box_to_image(tile, 100.0, 120.0, 2.0, 10.0, 20.0, 1600, 1000);
    // x1=(40-10)/2+100=115, y1=(60-20)/2+120=140, x2=(120-10)/2+100=155, y2=(100-20)/2+120=160
    ok &= check(near(mapped.x1, 115.0) && near(mapped.y1, 140.0) &&
                near(mapped.x2, 155.0) && near(mapped.y2, 160.0),
                "ROI offset + scale unmap");
  }

  // Edge clip when armor_y_ratio projects below image border
  {
    radar::Box edge_car{100.0f, 880.0f, 300.0f, 1000.0f};
    radar::Box edge_armor{180.0f, 970.0f, 220.0f, 998.0f};
    radar::AnchorConfig cfg;
    cfg.point_source = "armor_bottom";
    auto sel = radar::select_projection_anchor(edge_car, edge_armor, cfg, 1600, 1000);
    ok &= check(sel.edge_clipped && near(sel.px.y, 1000.0), "edge clip clamps to img_h and sets flag");
  }

  // Missing same-frame armor (simulating stale armor prevented from being passed) -> fallback
  {
    radar::AnchorConfig cfg;
    cfg.point_source = "armor_bottom";
    auto sel = radar::select_projection_anchor(car, std::nullopt, cfg, 1600, 1000);
    ok &= check(sel.used_fallback && sel.source_used == "car_bottom" &&
                sel.fallback_reason == "no_same_frame_armor" &&
                near(sel.px.x, 200.0) && near(sel.px.y, 330.0),
                "missing same-frame armor falls back to car_bottom");
  }

  // Too-small armor and outside-car armor fallback
  {
    radar::AnchorConfig cfg;
    cfg.point_source = "joint_armor_car";
    auto s1 = radar::select_projection_anchor(car, radar::Box{150.0f, 250.0f, 153.0f, 253.0f}, cfg);
    ok &= check(s1.used_fallback && s1.fallback_reason == "armor_too_small", "armor_too_small fallback");
    auto s2 = radar::select_projection_anchor(car, radar::Box{500.0f, 500.0f, 540.0f, 520.0f}, cfg);
    ok &= check(s2.used_fallback && s2.fallback_reason == "armor_outside_car", "armor_outside_car fallback");
  }

  // Deterministic best same-frame armor selection
  {
    radar::ArmorDetection a;
    a.class_id = 0;
    a.class_name = "R1";
    a.box = {150, 250, 190, 270};
    a.confidence = 0.80f;
    radar::ArmorDetection b;
    b.class_id = 0;
    b.class_name = "R1";
    b.box = {160, 250, 210, 275};  // larger area wins tie
    b.confidence = 0.80f;
    auto best = radar::select_best_same_frame_armor({a, b});
    ok &= check(best.has_value() && near(best->box.x1, 160.0), "deterministic armor tie-break by area");
  }

  // Unknown point_source throws
  {
    bool threw = false;
    try {
      radar::normalize_point_source("magic_unknown", false);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    ok &= check(threw, "unknown point_source throws");
    bool threw_sim = false;
    try {
      radar::normalize_point_source("shared_fused", false);
    } catch (const std::invalid_argument&) {
      threw_sim = true;
    }
    ok &= check(threw_sim, "shared_fused rejected when allow_sim_modes=false");
    ok &= check(radar::normalize_point_source("shared_fused", true) == "shared_fused",
                "shared_fused accepted when allow_sim_modes=true");
  }

  if (!ok) return 1;
  std::cout << "test_m2_anchor_selection_cpp PASSED\n";
  return 0;
}
