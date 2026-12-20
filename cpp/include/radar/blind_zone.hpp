#pragma once

#include "radar/types.hpp"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace radar {

enum class BlindZoneMode {
  LEGACY,      // B0: existing candidate-point scoring
  PNX_FIXED,   // B1: fixed candidate points with distance/heading/timeout guards
  ROUTE_2027,  // B2: directed unique-entry 2027 corridor extrapolation
};

BlindZoneMode parse_blind_zone_mode(const std::string& raw);
const char* blind_zone_mode_str(BlindZoneMode mode);

struct BlindZoneRoute {
  std::string name;
  std::vector<Point2d> path_cm;
  double entry_radius_cm = 120.0;
  double min_speed_cm_s = 20.0;
  double min_heading_cos = 0.8;
  double max_duration_s = 6.0;
};

struct BlindZoneConfig {
  bool enabled = false;
  std::string mode = "legacy";  // "legacy", "pnx_fixed", "route_2027"
  std::vector<int> roles = {1, 7};
  double base_time = 3.0;
  double offset_time = 1.7;
  double max_blind_seconds = 6.0;
  double min_speed_cm_s = 20.0;
  double min_heading_cos = 0.5;
  std::map<std::string, std::vector<Point2d>> points;
  std::map<std::string, std::vector<BlindZoneRoute>> interior_routes;
};

struct BlindZoneTrackCache {
  std::optional<int> guess_index;
  std::optional<double> guess_started_at;
  std::string active_route_name;
  double active_route_start_s = 0.0;
  double active_route_start_along_cm = 0.0;
  double active_route_speed_cm_s = 0.0;
  double last_progress = 0.0;

  void clear() {
    guess_index.reset();
    guess_started_at.reset();
    active_route_name.clear();
    active_route_start_s = 0.0;
    active_route_start_along_cm = 0.0;
    active_route_speed_cm_s = 0.0;
    last_progress = 0.0;
  }
};

struct BlindZonePrediction {
  std::optional<Point2d> point_cm;
  std::string mode_used;
  std::string stop_reason;
  std::string route_name;
};

/// Predict an occluded target position WITHOUT refreshing last_measured_time or identity votes.
BlindZonePrediction predict_blind_zone(const std::string& role_name,
                                       char own_side,
                                       const BlindZoneConfig& cfg,
                                       const Point2d& last_pos_cm,
                                       const Point2d& last_vel_cm_s,
                                       double last_measured_time_s,
                                       double current_time_s,
                                       double marker_progress,
                                       BlindZoneTrackCache& cache);

}  // namespace radar
