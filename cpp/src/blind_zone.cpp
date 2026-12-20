#include "radar/blind_zone.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace radar {

namespace {

std::string lower_trim(const std::string& raw) {
  size_t a = 0, b = raw.size();
  while (a < b && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
  std::string out;
  out.reserve(b - a);
  for (size_t i = a; i < b; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
  }
  return out;
}

bool role_allowed(const std::string& role_name, char own_side, const std::vector<int>& allowed_roles) {
  if (role_name.size() != 2) return false;
  if (role_name[0] != 'R' && role_name[0] != 'B') return false;
  if (role_name[0] == own_side) return false;
  if (!std::isdigit(static_cast<unsigned char>(role_name[1]))) return false;
  int digit = role_name[1] - '0';
  return std::find(allowed_roles.begin(), allowed_roles.end(), digit) != allowed_roles.end();
}

bool finite_pt(const Point2d& p) {
  return std::isfinite(p.x) && std::isfinite(p.y);
}

double route_total_length(const std::vector<Point2d>& path) {
  double total = 0.0;
  for (size_t i = 1; i < path.size(); ++i) {
    total += std::hypot(path[i].x - path[i - 1].x, path[i].y - path[i - 1].y);
  }
  return total;
}

std::optional<Point2d> sample_polyline(const std::vector<Point2d>& path, double dist_cm) {
  if (path.size() < 2 || !std::isfinite(dist_cm) || dist_cm < 0.0) return std::nullopt;
  double rem = dist_cm;
  for (size_t i = 1; i < path.size(); ++i) {
    const double seg = std::hypot(path[i].x - path[i - 1].x, path[i].y - path[i - 1].y);
    if (seg < 1e-6) continue;
    if (rem <= seg) {
      const double t = rem / seg;
      return Point2d{
          path[i - 1].x + t * (path[i].x - path[i - 1].x),
          path[i - 1].y + t * (path[i].y - path[i - 1].y),
      };
    }
    rem -= seg;
  }
  return std::nullopt;  // past end of corridor
}

}  // namespace

BlindZoneMode parse_blind_zone_mode(const std::string& raw) {
  const std::string s = lower_trim(raw);
  if (s.empty() || s == "legacy" || s == "b0") return BlindZoneMode::LEGACY;
  if (s == "pnx_fixed" || s == "fixed" || s == "b1") return BlindZoneMode::PNX_FIXED;
  if (s == "route_2027" || s == "route" || s == "b2") return BlindZoneMode::ROUTE_2027;
  throw std::invalid_argument("unknown blind_zone.mode: " + raw);
}

const char* blind_zone_mode_str(BlindZoneMode mode) {
  switch (mode) {
    case BlindZoneMode::LEGACY: return "legacy";
    case BlindZoneMode::PNX_FIXED: return "pnx_fixed";
    case BlindZoneMode::ROUTE_2027: return "route_2027";
  }
  return "legacy";
}

BlindZonePrediction predict_blind_zone(const std::string& role_name,
                                       char own_side,
                                       const BlindZoneConfig& cfg,
                                       const Point2d& last_pos_cm,
                                       const Point2d& last_vel_cm_s,
                                       double last_measured_time_s,
                                       double current_time_s,
                                       double marker_progress,
                                       BlindZoneTrackCache& cache) {
  const BlindZoneMode mode = parse_blind_zone_mode(cfg.mode);
  BlindZonePrediction out;
  out.mode_used = blind_zone_mode_str(mode);

  if (!cfg.enabled) {
    out.stop_reason = "disabled";
    return out;
  }
  if (!role_allowed(role_name, own_side, cfg.roles)) {
    out.stop_reason = "role_not_allowed";
    return out;
  }
  if (!finite_pt(last_pos_cm) || !finite_pt(last_vel_cm_s) ||
      !std::isfinite(last_measured_time_s) || !std::isfinite(current_time_s)) {
    out.stop_reason = "non_finite_input";
    return out;
  }

  const double blind_age = current_time_s - last_measured_time_s;
  if (blind_age < 0.0) {
    cache.clear();
    out.stop_reason = "clock_backwards";
    return out;
  }

  if (mode == BlindZoneMode::LEGACY) {
    auto it = cfg.points.find(role_name);
    if (it == cfg.points.end() || it->second.empty()) {
      out.stop_reason = "missing_map";
      return out;
    }
    const auto& pts = it->second;
    if (marker_progress < cache.last_progress) {
      cache.guess_index.reset();
      cache.guess_started_at.reset();
      cache.last_progress = marker_progress;
    } else if (marker_progress > cache.last_progress) {
      cache.guess_started_at = current_time_s;
      cache.last_progress = marker_progress;
    }
    const double base_time = std::max(0.1, cfg.base_time + cfg.offset_time);
    if (cache.guess_index.has_value() && cache.guess_started_at.has_value() &&
        (current_time_s - *cache.guess_started_at) < base_time) {
      out.point_cm = pts[*cache.guess_index];
      return out;
    }
    const double speed = std::hypot(last_vel_cm_s.x, last_vel_cm_s.y);
    int best_idx = 0;
    double best_score = -1e18;
    for (size_t i = 0; i < pts.size(); ++i) {
      const double dx = pts[i].x - last_pos_cm.x;
      const double dy = pts[i].y - last_pos_cm.y;
      const double dist = std::hypot(dx, dy);
      double dir = 0.0;
      if (speed > 1.0 && dist > 1.0) {
        dir = (last_vel_cm_s.x * dx + last_vel_cm_s.y * dy) / (speed * dist);
      }
      double score = 0.6 * std::exp(-dist / 400.0) + 0.4 * (dir + 1.0) * 0.5;
      if (cache.guess_index.has_value() && static_cast<int>(i) == *cache.guess_index && pts.size() > 1) {
        score -= 0.25;
      }
      if (score > best_score) {
        best_score = score;
        best_idx = static_cast<int>(i);
      }
    }
    cache.guess_index = best_idx;
    cache.guess_started_at = current_time_s;
    cache.last_progress = marker_progress;
    out.point_cm = pts[best_idx];
    return out;
  }

  if (cfg.max_blind_seconds > 0.0 && blind_age > cfg.max_blind_seconds) {
    cache.clear();
    out.stop_reason = "timeout";
    return out;
  }

  const double speed = std::hypot(last_vel_cm_s.x, last_vel_cm_s.y);

  if (mode == BlindZoneMode::PNX_FIXED) {
    auto it = cfg.points.find(role_name);
    if (it == cfg.points.end() || it->second.empty()) {
      out.stop_reason = "missing_map";
      return out;
    }
    if (speed < cfg.min_speed_cm_s) {
      out.stop_reason = "low_speed";
      return out;
    }
    const auto& pts = it->second;
    if (cache.guess_index.has_value() && *cache.guess_index >= 0 &&
        static_cast<size_t>(*cache.guess_index) < pts.size()) {
      out.point_cm = pts[*cache.guess_index];
      return out;
    }
    int best_idx = -1;
    double best_score = -1e18;
    for (size_t i = 0; i < pts.size(); ++i) {
      const double dx = pts[i].x - last_pos_cm.x;
      const double dy = pts[i].y - last_pos_cm.y;
      const double dist = std::hypot(dx, dy);
      if (dist < 1e-6) continue;
      const double heading_cos = (last_vel_cm_s.x * dx + last_vel_cm_s.y * dy) / (speed * dist);
      if (heading_cos < cfg.min_heading_cos) continue;
      const double score = 0.6 * std::exp(-dist / 450.0) + 0.4 * heading_cos;
      if (score > best_score) {
        best_score = score;
        best_idx = static_cast<int>(i);
      }
    }
    if (best_idx < 0) {
      out.stop_reason = "reverse_direction";
      return out;
    }
    cache.guess_index = best_idx;
    cache.guess_started_at = current_time_s;
    out.point_cm = pts[best_idx];
    return out;
  }

  // ROUTE_2027 (B2): unique directed entry matching.
  auto rit = cfg.interior_routes.find(role_name);
  if (rit == cfg.interior_routes.end() || rit->second.empty()) {
    out.stop_reason = "missing_map";
    return out;
  }
  const auto& routes = rit->second;

  if (!cache.active_route_name.empty()) {
    for (const auto& r : routes) {
      if (r.name != cache.active_route_name) continue;
      const double elapsed = current_time_s - cache.active_route_start_s;
      if (r.max_duration_s > 0.0 && elapsed > r.max_duration_s) {
        cache.clear();
        out.stop_reason = "timeout";
        return out;
      }
      const double along = cache.active_route_start_along_cm + cache.active_route_speed_cm_s * elapsed;
      const double total = route_total_length(r.path_cm);
      if (along > total) {
        cache.clear();
        out.stop_reason = "route_finished";
        return out;
      }
      auto pt = sample_polyline(r.path_cm, std::max(0.0, along));
      if (!pt.has_value()) {
        cache.clear();
        out.stop_reason = "route_finished";
        return out;
      }
      out.point_cm = pt;
      out.route_name = r.name;
      return out;
    }
    cache.clear();
    out.stop_reason = "missing_map";
    return out;
  }

  if (speed < cfg.min_speed_cm_s) {
    out.stop_reason = "low_speed";
    return out;
  }

  struct Match {
    const BlindZoneRoute* route;
    double along_pos;
    double along_speed;
  };
  std::vector<Match> matches;
  bool near_entry_wrong_dir = false;
  for (const auto& r : routes) {
    if (r.path_cm.size() < 2) continue;
    if (speed < r.min_speed_cm_s) continue;
    const Point2d& entry = r.path_cm[0];
    const Point2d& second = r.path_cm[1];
    const double d_entry = std::hypot(last_pos_cm.x - entry.x, last_pos_cm.y - entry.y);
    if (d_entry > r.entry_radius_cm) continue;
    const double seg = std::hypot(second.x - entry.x, second.y - entry.y);
    if (seg < 1e-6) continue;
    const double ux = (second.x - entry.x) / seg;
    const double uy = (second.y - entry.y) / seg;
    const double along_speed = last_vel_cm_s.x * ux + last_vel_cm_s.y * uy;
    if (along_speed < r.min_heading_cos * speed) {
      near_entry_wrong_dir = true;
      continue;
    }
    const double along_pos = (last_pos_cm.x - entry.x) * ux + (last_pos_cm.y - entry.y) * uy;
    matches.push_back(Match{&r, std::max(0.0, along_pos), along_speed});
  }

  if (matches.size() > 1) {
    out.stop_reason = "ambiguous_entry";
    return out;
  }
  if (matches.empty()) {
    out.stop_reason = near_entry_wrong_dir ? "reverse_direction" : "no_matching_entry";
    return out;
  }

  const auto& m = matches.front();
  cache.active_route_name = m.route->name;
  cache.active_route_start_s = current_time_s;
  cache.active_route_start_along_cm = m.along_pos;
  cache.active_route_speed_cm_s = m.along_speed;
  auto pt = sample_polyline(m.route->path_cm, m.along_pos);
  if (!pt.has_value()) {
    cache.clear();
    out.stop_reason = "route_finished";
    return out;
  }
  out.point_cm = pt;
  out.route_name = m.route->name;
  return out;
}

}  // namespace radar
