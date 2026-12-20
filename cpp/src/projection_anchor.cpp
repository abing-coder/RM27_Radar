#include "radar/projection_anchor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace radar {

namespace {

std::string to_lower_trim(const std::string& s) {
  size_t a = 0;
  size_t b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  std::string out;
  out.reserve(b - a);
  for (size_t i = a; i < b; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
  }
  return out;
}

bool valid_box(const Box& b) {
  return std::isfinite(b.x1) && std::isfinite(b.y1) &&
         std::isfinite(b.x2) && std::isfinite(b.y2) &&
         b.x2 > b.x1 && b.y2 > b.y1;
}

Point2d car_anchor(const Box& car_box, const AnchorConfig& cfg) {
  return Point2d{
      static_cast<double>(car_box.x1) + static_cast<double>(car_box.width()) * cfg.car_x_ratio,
      static_cast<double>(car_box.y1) + static_cast<double>(car_box.height()) * cfg.car_y_ratio,
  };
}

void apply_clip(AnchorSelection& sel, int img_w, int img_h) {
  if (img_w > 0) {
    double cx = std::clamp(sel.px.x, 0.0, static_cast<double>(img_w));
    if (cx != sel.px.x) sel.edge_clipped = true;
    sel.px.x = cx;
  }
  if (img_h > 0) {
    double cy = std::clamp(sel.px.y, 0.0, static_cast<double>(img_h));
    if (cy != sel.px.y) sel.edge_clipped = true;
    sel.px.y = cy;
  }
}

std::string check_armor_quality(const Box& car_box, const Box& armor_box, const AnchorConfig& cfg) {
  if (!valid_box(armor_box)) return "invalid_armor_box";
  const double aw = static_cast<double>(armor_box.width());
  const double ah = static_cast<double>(armor_box.height());
  if (aw < cfg.min_armor_width_px || ah < cfg.min_armor_height_px) {
    return "armor_too_small";
  }
  const double aspect = aw / ah;
  if (aspect < cfg.min_armor_aspect || aspect > cfg.max_armor_aspect) {
    return "armor_aspect_invalid";
  }
  const double margin_x = static_cast<double>(car_box.width()) * 0.15;
  const double margin_y = static_cast<double>(car_box.height()) * 0.15;
  const double acx = static_cast<double>(armor_box.cx());
  const double acy = static_cast<double>(armor_box.cy());
  if (acx < static_cast<double>(car_box.x1) - margin_x ||
      acx > static_cast<double>(car_box.x2) + margin_x ||
      acy < static_cast<double>(car_box.y1) - margin_y ||
      acy > static_cast<double>(car_box.y2) + margin_y) {
    return "armor_outside_car";
  }
  return "";
}

}  // namespace

std::string normalize_point_source(const std::string& raw, bool allow_sim_modes) {
  const std::string norm = to_lower_trim(raw);
  if (norm.empty() || norm == "car_bottom" || norm == "car") {
    return "car_bottom";
  }
  if (norm == "armor_bottom" || norm == "armor") {
    return "armor_bottom";
  }
  if (norm == "joint_armor_car" || norm == "joint") {
    return "joint_armor_car";
  }
  if (allow_sim_modes && (norm == "shared_crown" || norm == "shared_fused")) {
    return norm;
  }
  throw std::invalid_argument("unknown projection.point_source: " + raw);
}

Box unmap_roi_box_to_image(const Box& tile_box,
                           double crop_x,
                           double crop_y,
                           double scale,
                           double pad_x,
                           double pad_y,
                           int img_w,
                           int img_h) {
  const double s = (std::isfinite(scale) && scale > 1e-9) ? scale : 1.0;
  Box out{
      static_cast<float>((static_cast<double>(tile_box.x1) - pad_x) / s + crop_x),
      static_cast<float>((static_cast<double>(tile_box.y1) - pad_y) / s + crop_y),
      static_cast<float>((static_cast<double>(tile_box.x2) - pad_x) / s + crop_x),
      static_cast<float>((static_cast<double>(tile_box.y2) - pad_y) / s + crop_y),
  };
  if (img_w > 0) {
    out.x1 = std::clamp(out.x1, 0.0f, static_cast<float>(img_w));
    out.x2 = std::clamp(out.x2, 0.0f, static_cast<float>(img_w));
  }
  if (img_h > 0) {
    out.y1 = std::clamp(out.y1, 0.0f, static_cast<float>(img_h));
    out.y2 = std::clamp(out.y2, 0.0f, static_cast<float>(img_h));
  }
  return out;
}

std::optional<ArmorDetection> select_best_same_frame_armor(
    const std::vector<ArmorDetection>& same_frame_armors) {
  const ArmorDetection* best = nullptr;
  for (const auto& ad : same_frame_armors) {
    if (!valid_box(ad.box)) continue;
    if (!best) {
      best = &ad;
      continue;
    }
    if (ad.confidence > best->confidence + 1e-6f) {
      best = &ad;
    } else if (std::abs(ad.confidence - best->confidence) <= 1e-6f) {
      const double a_area = static_cast<double>(ad.box.width()) * ad.box.height();
      const double b_area = static_cast<double>(best->box.width()) * best->box.height();
      if (a_area > b_area + 1e-6) {
        best = &ad;
      } else if (std::abs(a_area - b_area) <= 1e-6 &&
                 (ad.box.x1 < best->box.x1 ||
                  (ad.box.x1 == best->box.x1 && ad.box.y1 < best->box.y1))) {
        best = &ad;
      }
    }
  }
  if (!best) return std::nullopt;
  return *best;
}

AnchorSelection select_projection_anchor(const Box& car_box,
                                         const std::optional<Box>& same_frame_armor_box,
                                         const AnchorConfig& cfg,
                                         int img_w,
                                         int img_h) {
  // Accept sim modes here as car_bottom anchor base (crown/fused still use car anchor as primary ray).
  const std::string mode = normalize_point_source(cfg.point_source, /*allow_sim_modes=*/true);
  AnchorSelection sel;
  const Point2d car_pt = car_anchor(car_box, cfg);

  if (mode == "car_bottom" || mode == "shared_crown" || mode == "shared_fused") {
    sel.px = car_pt;
    sel.source_used = "car_bottom";
    apply_clip(sel, img_w, img_h);
    return sel;
  }

  if (!same_frame_armor_box.has_value()) {
    sel.px = car_pt;
    sel.source_used = "car_bottom";
    sel.fallback_reason = "no_same_frame_armor";
    sel.used_fallback = true;
    apply_clip(sel, img_w, img_h);
    return sel;
  }

  const std::string quality_err = check_armor_quality(car_box, *same_frame_armor_box, cfg);
  if (!quality_err.empty()) {
    sel.px = car_pt;
    sel.source_used = "car_bottom";
    sel.fallback_reason = quality_err;
    sel.used_fallback = true;
    apply_clip(sel, img_w, img_h);
    return sel;
  }

  const Box& ab = *same_frame_armor_box;
  const Point2d armor_pt{
      static_cast<double>(ab.x1) + static_cast<double>(ab.width()) * cfg.armor_x_ratio,
      static_cast<double>(ab.y1) + static_cast<double>(ab.height()) * cfg.armor_y_ratio,
  };

  if (mode == "armor_bottom") {
    sel.px = armor_pt;
    sel.source_used = "armor_bottom";
    apply_clip(sel, img_w, img_h);
    return sel;
  }

  // joint_armor_car (A3): blend only when same-frame armor geometry passed quality checks.
  const double w = std::clamp(cfg.joint_armor_weight, 0.0, 1.0);
  sel.px = Point2d{
      w * armor_pt.x + (1.0 - w) * car_pt.x,
      w * armor_pt.y + (1.0 - w) * car_pt.y,
  };
  sel.source_used = "joint_armor_car";
  apply_clip(sel, img_w, img_h);
  return sel;
}

}  // namespace radar
