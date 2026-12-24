#include "radar/plate_association.hpp"
#include "radar/hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace radar {

namespace {

float rect_iou(const Box& a, const Box& b) {
  const float x1 = std::max(a.x1, b.x1);
  const float y1 = std::max(a.y1, b.y1);
  const float x2 = std::min(a.x2, b.x2);
  const float y2 = std::min(a.y2, b.y2);
  const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
  const float ua = a.width() * a.height() + b.width() * b.height() - inter;
  return (ua > 0.0f) ? (inter / ua) : 0.0f;
}

bool same_physical_plate(const ArmorDetection& a, const ArmorDetection& b,
                         const PlateAssocConfig& cfg) {
  if (rect_iou(a.box, b.box) >= cfg.cluster_iou_thres) return true;
  const float min_dim = std::max(
      4.0f,
      std::min({a.box.width(), a.box.height(), b.box.width(), b.box.height()}));
  const float dist = std::hypot(a.box.cx() - b.box.cx(), a.box.cy() - b.box.cy());
  return dist <= cfg.cluster_center_ratio * min_dim;
}

struct RoiCand {
  int car_idx = -1;
  int cluster_id = -1;
  ArmorDetection det;
  float rel_x = 0.0f;
  float rel_y = 0.0f;
  bool overhang = false;
  bool lateral_overhang = false;
};

struct PlateCluster {
  ArmorDetection rep;
  std::vector<int> cand_indices;
};

}  // namespace

std::vector<PlateAssocResult> associate_car_plates(
    const std::vector<Box>& car_boxes,
    const std::vector<std::vector<ArmorDetection>>& raw_roi_armors,
    const PlateAssocConfig& cfg,
    const std::vector<PlatePriorHint>& prev_hints) {
  const size_t n_cars = car_boxes.size();
  std::vector<PlateAssocResult> results(n_cars);
  if (n_cars == 0 || raw_roi_armors.size() != n_cars) {
    return results;
  }

  // Step 1: Per-ROI geometric filtering and diagnostic logging.
  std::vector<RoiCand> cands;
  for (size_t i = 0; i < n_cars; ++i) {
    const Box& b = car_boxes[i];
    const float bw = std::max(1.0f, b.width());
    const float bh = std::max(1.0f, b.height());
    for (const auto& ad : raw_roi_armors[i]) {
      PlateCandidateDiag dg;
      dg.class_name = ad.class_name;
      dg.confidence = ad.confidence;
      dg.box = ad.box;
      const float rel_x = (ad.box.cx() - b.x1) / bw;
      const float rel_y = (ad.box.cy() - b.y1) / bh;
      dg.rel_x = rel_x;
      dg.rel_y = rel_y;

      if (!(ad.box.x2 > ad.box.x1 && ad.box.y2 > ad.box.y1) ||
          !std::isfinite(ad.box.x1) || !std::isfinite(ad.box.y1) ||
          !std::isfinite(ad.box.x2) || !std::isfinite(ad.box.y2)) {
        dg.kept = false;
        dg.reject_reason = "invalid_box";
      } else if (std::abs(ad.box.cx() - b.cx()) > cfg.max_dx_ratio * bw) {
        dg.kept = false;
        dg.reject_reason = "outside_x_band";
      } else if (rel_y < cfg.min_rel_y) {
        dg.kept = false;
        dg.reject_reason = "above_chassis_band";
      } else if (rel_y > cfg.max_rel_y_overhang) {
        dg.kept = false;
        dg.reject_reason = "below_overhang_limit";
      } else {
        dg.kept = true;
        RoiCand rc;
        rc.car_idx = static_cast<int>(i);
        rc.det = ad;
        rc.rel_x = rel_x;
        rc.rel_y = rel_y;
        rc.overhang = (ad.box.cy() > b.y2);
        rc.lateral_overhang = (std::abs(rel_x - 0.5f) > cfg.lateral_edge_margin &&
                               rel_y > cfg.lateral_edge_min_rel_y);
        cands.push_back(std::move(rc));
      }
      results[i].candidates.push_back(std::move(dg));
    }
  }

  if (cands.empty()) {
    return results;
  }

  // Step 2: Cross-ROI physical plate deduplication (each physical plate cluster can bind at most once).
  std::vector<PlateCluster> clusters;
  for (size_t ci = 0; ci < cands.size(); ++ci) {
    int best_cl = -1;
    for (size_t k = 0; k < clusters.size(); ++k) {
      if (same_physical_plate(cands[ci].det, clusters[k].rep, cfg)) {
        best_cl = static_cast<int>(k);
        break;
      }
    }
    if (best_cl < 0) {
      best_cl = static_cast<int>(clusters.size());
      PlateCluster pc;
      pc.rep = cands[ci].det;
      pc.cand_indices.push_back(static_cast<int>(ci));
      clusters.push_back(std::move(pc));
    } else {
      clusters[best_cl].cand_indices.push_back(static_cast<int>(ci));
      if (cands[ci].det.confidence > clusters[best_cl].rep.confidence) {
        clusters[best_cl].rep = cands[ci].det;
      }
    }
    cands[ci].cluster_id = best_cl;
  }

  // Step 3: Global 1-to-1 Hungarian assignment over (car_i, cluster_k).
  // Pad unmatched columns so cars without valid plates stay unassigned cleanly.
  const size_t n_clusters = clusters.size();
  const size_t cols = n_clusters + n_cars;
  const double kUnmatchedCost = 2.0;
  const double kInfCost = 1e6;
  std::vector<std::vector<double>> cost(n_cars, std::vector<double>(cols, kInfCost));
  std::vector<std::vector<int>> best_cand_idx(n_cars, std::vector<int>(n_clusters, -1));

  for (size_t i = 0; i < n_cars; ++i) {
    cost[i][n_clusters + i] = kUnmatchedCost;
  }

  for (size_t ci = 0; ci < cands.size(); ++ci) {
    const auto& rc = cands[ci];
    const int i = rc.car_idx;
    const int k = rc.cluster_id;
    const double dx_norm = std::abs(rc.rel_x - 0.5) / std::max(0.05, static_cast<double>(cfg.max_dx_ratio));
    const double dy_norm = std::abs(rc.rel_y - 0.80) / 0.30;
    const double conf_pen = 0.25 * (1.0 - std::clamp(static_cast<double>(rc.det.confidence), 0.0, 1.0));
    double c = 0.45 * dx_norm + 0.30 * dy_norm + conf_pen;
    if (rc.overhang) c += cfg.overhang_penalty;
    if (rc.lateral_overhang) c += 0.20;
    if (i < static_cast<int>(prev_hints.size()) && prev_hints[i].valid) {
      const auto& h = prev_hints[i];
      if (!h.last_label.empty() && h.last_label == rc.det.class_name) {
        c -= 0.12;
      } else if (h.last_team && !rc.det.class_name.empty() && h.last_team != rc.det.class_name[0]) {
        c += 0.25;
      }
      if (h.last_plate_box.has_value() && rect_iou(*h.last_plate_box, rc.det.box) >= 0.30f) {
        c -= 0.10;
      }
    }
    if (c < cost[i][k]) {
      cost[i][k] = c;
      best_cand_idx[i][k] = static_cast<int>(ci);
    }
  }

  const auto assigned = solve_linear_sum_assignment(cost);
  std::vector<int> claimed_by_car(n_clusters, -1);
  for (const auto& [r, col] : assigned) {
    if (r < 0 || r >= static_cast<int>(n_cars)) continue;
    if (col < 0 || col >= static_cast<int>(n_clusters)) continue;
    if (cost[r][col] >= kUnmatchedCost) continue;
    const int ci = best_cand_idx[r][col];
    if (ci < 0) continue;
    claimed_by_car[col] = r;
    results[r].selected_plate = cands[ci].det;
    results[r].selected_cluster_id = col;
    if (cands[ci].overhang) {
      results[r].compatible = false;
      results[r].compat_reason = "plate_below_car_bottom";
    } else if (cands[ci].lateral_overhang) {
      results[r].compatible = false;
      results[r].compat_reason = "plate_lateral_overhang";
    } else {
      results[r].compatible = true;
      results[r].compat_reason = "ok";
    }
  }

  // Step 4: Detect conflicting unclaimed roster plates within the same car ROI.
  for (size_t i = 0; i < n_cars; ++i) {
    if (!results[i].selected_plate.has_value()) continue;
    const auto& win = *results[i].selected_plate;
    const int win_cl = results[i].selected_cluster_id;
    bool has_conflict = false;
    for (const auto& rc : cands) {
      if (rc.car_idx != static_cast<int>(i)) continue;
      if (rc.cluster_id == win_cl) continue;
      // Ignore a runner-up plate that is cleanly claimed by another car box.
      if (claimed_by_car[rc.cluster_id] >= 0 && claimed_by_car[rc.cluster_id] != static_cast<int>(i)) {
        continue;
      }
      if (cfg.require_roster_for_conflict &&
          (!is_official_roster_role(rc.det.class_name) || !is_official_roster_role(win.class_name))) {
        continue;
      }
      if (rc.det.class_name != win.class_name &&
          rc.det.confidence >= cfg.conflict_conf_ratio * win.confidence) {
        has_conflict = true;
        break;
      }
    }
    if (has_conflict && results[i].compatible) {
      results[i].compatible = false;
      results[i].compat_reason = "multi_plate_conflict";
    }
  }

  return results;
}

}  // namespace radar
