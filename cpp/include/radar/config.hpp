#pragma once

#include "radar/blind_zone.hpp"
#include "radar/types.hpp"

#include <map>
#include <string>
#include <vector>

namespace radar {

struct RadarConfig {
  // global
  char side = 'R';
  std::string map_season;
  std::string camera_mode = "test";
  std::string runtime_profile = "offline";  // competition / demo / offline
  std::string ros2_image_topic = "/radar/camera/image_raw";
  std::vector<int> map_size = {2800, 1500};
  std::string test_video_path;
  bool test_loop = true;
  int test_start_frame = 0;
  double test_playback_speed = 1.0;

  // algorithm
  struct {
    double high_confidence = 0.30;
    double low_confidence = 0.10;
    int confirm_hits = 2;
    double remove_seconds = 3.0;
    bool associate_plate_team = false;
    bool draw_tentative = false;
    bool draw_lost = false;
    // T1 opt-in reacquisition guards (all default OFF -> preserves baseline bit-for-bit)
    bool restrict_lost_low_conf_reacq = false;
    double max_lost_low_reacq_seconds = 0.6;
    double lost_low_reacq_max_cost = 0.55;
    double suspicious_reacq_lost_seconds = 0.8;
    double low_conf_position_keep_max_cost = 0.0;
  } vehicle_tracker;

  struct {
    int size = 320;
    double margin_ratio = 0.08;
    int top_k = 2;
    int refresh_interval = 1;
    int priority_reacq_budget = 0;  // T1 opt-in: extra armor checks for unverified reacq (0 = off)
  } armor_roi;

  struct {
    double decay = 0.85;
    double min_confidence = 0.60;
    double min_margin = 0.15;
    int confirm_hits = 3;
    int switch_hits = 5;
    // Stage 3 E1b opt-in enhancements (all off/0 by default -> preserves I0 behavior)
    bool require_fresh_evidence_for_confirm = false;  // I1
    double min_total_evidence = 0.0;                  // I2a
    int max_evidence_age_frames = 0;                  // I2b (0 = disabled)
    bool gate_color_conflict = false;                 // I3a
    bool gate_motion_unreachable = false;             // I3b
    double max_rebind_speed_cm_s = 450.0;
    double rebind_margin_cm = 180.0;
    double max_motion_gate_age_s = 3.0;
    bool reset_filter_on_track_switch = false;        // I4
    double filter_reset_gap_s = 1.0;
    // Stage 5 S5.1 opt-in enhancements (all off/0/default -> preserves I0 behavior)
    bool filter_unconfirmable_before_assign = false;  // C1
    double evidence_strength_prior = 0.0;             // C2
    int min_label_evidence_frames = 0;                // C2 (0 = disabled)
    double unmatched_cost = 1.4;
    // M3 PnX-inspired finite-history smoothing (all 0 -> preserves I0..C3 bit-for-bit)
    int history_window_frames = 0;
    double switch_margin = 0.0;
    double stale_label_timeout_s = 0.0;
    // T1 opt-in reacquisition & challenger slot-release guards (all default OFF)
    bool per_label_freshness = false;
    bool release_stale_on_challenger = false;
    double challenger_holder_stale_s = 1.5;
    double challenger_max_age_s = 0.6;
    int challenger_min_frames = 1;
    double challenger_min_score = 0.45;
    bool revoke_unverified_reacq = false;
    int max_unverified_low_conf_frames = 3;
    double reacq_stale_evidence_s = 1.0;
    bool filter_unconfirmable_confirmed_when_stale = false;
    // H3 opt-in multi-frame out-of-roster contradiction guard (default OFF)
    bool revoke_on_out_of_roster_conflict = false;
    int out_of_roster_conflict_min_frames = 5;
    double out_of_roster_holder_stale_s = 1.5;
    // Opt-in conflict-gated reacquisition guard (default OFF)
    bool reacq_conflict_guard = false;
  } identity;

  struct {
    std::string type = "kalman";  // "kalman", "none", "sliding_window"
    int window_size = 5;
  } position_filter;

  double lost_predict_seconds = 0.8;

  struct {
    std::string mode = "off";  // "off" (D0), "conditional" (D1), "all" (D2)
    bool bypass = false;       // log verifier predictions without overriding labels
    std::string model_path;
    std::string device = "CPU";
    int input_size = 64;
    double min_confidence = 0.65;
    double top2_margin_trigger = 0.20;
    int recover_gap_frames = 10;
    std::vector<std::string> class_names = {"1", "2", "3", "4", "7", "reject"};
  } digit_verifier;

  // projection
  std::string point_source = "car_bottom";
  double car_x_ratio = 0.5;
  double car_y_ratio = 0.92;
  double armor_x_ratio = 0.5;
  double armor_y_ratio = 1.5;
  bool allow_out_of_roster_armor_geometry = false;
  bool runtime_undistort = false;
  bool projection_occlusion_aware = false;
  bool projection_occlusion_aware_explicit = false;
  std::string projection_occlusion_mode = "full";  // full|assoc_only|layer_only|plate_depth_only
  bool projection_diag_details = false;

  // inference
  int car_img_h = 640;
  int car_img_w = 640;
  double armor_conf_threshold = 0.40;
  std::string openvino_device = "CPU";
  std::string car_openvino_device;
  std::string armor_openvino_device;
  std::string openvino_cache_dir = ".runtime/ov_cache";
  std::string schedule_mode = "serial";  // "serial" (default) or "pipeline"
  bool strict_device = false;
  int armor_pool_size = 0;  // 0 = auto from device optimal_requests clamped to [1,16]
  int max_inflight_frames = 2;
  int prefetch_car_frames = 1;
  int realtime_latest_queue = 1;
  bool offline_drain_all_rois = true;
  int realtime_max_rois = 0;

  // vehicle_color_hold
  struct {
    bool enabled = true;
    int confirmation_count = 3;
    int switch_confirmation_count = 5;
    int single_bar_confirmation_count = 5;
    int compact_pair_confirmation_count = 5;
    bool compact_pair_window_enabled = false;
    int compact_pair_window_frames = 8;
    int compact_pair_window_min_hits = 3;
    bool compact_pair_window_require_model_agreement = true;
    int model_only_confirmation_count = 5;
    double model_only_min_confidence = 0.75;
    double model_only_max_conflicting_light_confidence = 0.4;
    bool require_model_agreement = true;
    int min_saturation = 70;
    int min_value = 55;
    int min_pixels = 4;
    double dominance_ratio = 1.5;
    double side_strip_ratio = 0.4;
    bool yellow_as_red = true;
    int yellow_hue_min = 16;
    int yellow_hue_max = 40;
    bool require_light_bar_pair = true;
    bool allow_single_light_bar = true;
    double single_bar_confidence_scale = 0.55;
    bool allow_compact_light_pair = true;
    int compact_pair_max_armor_height = 16;
    double compact_pair_min_aspect_ratio = 1.0;
    double compact_pair_confidence_scale = 0.7;
    double bar_min_aspect_ratio = 1.3;
    double bar_min_height_ratio = 0.12;
    double bar_min_height_similarity = 0.4;
    double bar_max_y_offset_ratio = 0.8;
    double bar_max_angle_difference = 35.0;
    double max_center_distance = 120.0;
    double max_size_change_ratio = 0.5;
    double min_box_iou = 0.3;
    int max_missed_frames = 2;
  } vehicle_color;

  // paths
  std::string test_img = "assets/test_images/test_image.jpg";
  std::string calib_red = "assets/calibration/arrays_test_red.npy";
  std::string calib_blue = "assets/calibration/arrays_test_blue.npy";
  std::string map_red = "assets/maps/2027/red.jpg";
  std::string map_blue = "assets/maps/2027/blue.jpg";
  std::string map_mask = "assets/maps/2027/map_mask27.png";
  std::string map_backup = "assets/maps/2027/image_2027.jpg";
  std::string car_model = "models/car_openvino_model";
  std::string armor_batch_model = "models/armor_batch_openvino_model";

  // blind_zone
  struct {
    bool enabled = true;
    std::string mode = "legacy";  // "legacy" (B0), "pnx_fixed" (B1), "route_2027" (B2)
    std::vector<int> roles = {1, 2, 7};
    double base_time = 3.0;
    double offset_time = 1.7;
    double max_blind_seconds = 6.0;
    double min_speed_cm_s = 20.0;
    double min_heading_cos = 0.5;
    std::map<std::string, std::vector<Point2d>> points;
    std::map<std::string, std::vector<BlindZoneRoute>> interior_routes;
  } blind_zone;

  // referee & sim eval & camera_params & ui
  std::string referee_transport = "radio_ros";
  double telemetry_rate_hz = 20.0;
  double referee_publish_rate_hz = 4.8;
  std::string sim_eval_topic;
  std::string sim_run_id;
  double camera_exposure_us = 11000.0;
  double camera_gain = 17.9;
  std::string camera_serial;
  std::vector<int> map_display_size = {900, 480};
  std::vector<int> img_display_size = {980, 700};
  std::vector<int> info_panel_size = {420, 500};
};

RadarConfig load_radar_config(const std::string& path);

}  // namespace radar
