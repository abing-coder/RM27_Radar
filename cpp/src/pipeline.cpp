#include "radar/pipeline.hpp"
#include "radar/plate_association.hpp"
#include "radar/projection_anchor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>

namespace fs = std::filesystem;

namespace radar {

namespace {

ov::Core make_ov_core(const RadarConfig& cfg) {
  ov::Core core;
  if (!cfg.openvino_cache_dir.empty()) {
    try {
      fs::create_directories(cfg.openvino_cache_dir);
      core.set_property(ov::cache_dir(cfg.openvino_cache_dir));
    } catch (const std::exception& e) {
      std::cerr << "[OpenVINO] Cache dir disabled (" << e.what() << ")\n";
    }
  }
  return core;
}

}  // namespace

RadarVisionPipeline::RadarVisionPipeline(const RadarConfig& cfg)
    : cfg_(cfg),
      ov_core_(make_ov_core(cfg)),
      car_detector_(ov_core_, cfg.car_model, cfg.car_img_w, cfg.car_img_h,
                    cfg.car_openvino_device, "configs/car.yaml",
                    cfg.strict_device, cfg.openvino_cache_dir),
      armor_detector_(ov_core_, cfg.armor_batch_model, cfg.armor_roi.size,
                      cfg.armor_openvino_device,
                      static_cast<size_t>(std::max(0, cfg.armor_pool_size)),
                      "configs/armor.yaml",
                      cfg.strict_device, cfg.openvino_cache_dir),
      projector_(cfg),
      tracker_(cfg.vehicle_tracker.high_confidence,
               cfg.vehicle_tracker.low_confidence,
               cfg.vehicle_tracker.confirm_hits,
               cfg.vehicle_tracker.remove_seconds,
               VehicleTrackerOptions{
                   cfg.vehicle_tracker.restrict_lost_low_conf_reacq,
                   cfg.vehicle_tracker.max_lost_low_reacq_seconds,
                   cfg.vehicle_tracker.lost_low_reacq_max_cost,
                   cfg.vehicle_tracker.suspicious_reacq_lost_seconds,
                   cfg.vehicle_tracker.low_conf_position_keep_max_cost}) {
  const bool contention = (car_detector_.resolved_device() == armor_detector_.resolved_device());
  car_detector_.set_same_device_contention(contention);
  armor_detector_.set_same_device_contention(contention);
  // Official 2027 radar roster (R/B x 1, 3, 4, 7) strictly enforced at IdentityManager layer
  if (!cfg.sim_dotmatrix_dir.empty()) {
    sim_reader_ = std::make_unique<SimDotMatrix>(cfg.sim_dotmatrix_dir);
  }
  auto names = filter_official_roster_names(armor_detector_.class_names());
  IdentityOptions id_opts;
  id_opts.require_fresh_evidence_for_confirm = cfg.identity.require_fresh_evidence_for_confirm;
  id_opts.min_total_evidence = cfg.identity.min_total_evidence;
  id_opts.max_evidence_age_frames = cfg.identity.max_evidence_age_frames;
  id_opts.gate_color_conflict = cfg.identity.gate_color_conflict;
  id_opts.gate_motion_unreachable = cfg.identity.gate_motion_unreachable;
  id_opts.max_rebind_speed_cm_s = cfg.identity.max_rebind_speed_cm_s;
  id_opts.rebind_margin_cm = cfg.identity.rebind_margin_cm;
  id_opts.max_motion_gate_age_s = cfg.identity.max_motion_gate_age_s;
  id_opts.reset_filter_on_track_switch = cfg.identity.reset_filter_on_track_switch;
  id_opts.filter_reset_gap_s = cfg.identity.filter_reset_gap_s;
  id_opts.filter_unconfirmable_before_assign = cfg.identity.filter_unconfirmable_before_assign;
  id_opts.evidence_strength_prior = cfg.identity.evidence_strength_prior;
  id_opts.min_label_evidence_frames = cfg.identity.min_label_evidence_frames;
  id_opts.unmatched_cost = cfg.identity.unmatched_cost;
  id_opts.history_window_frames = cfg.identity.history_window_frames;
  id_opts.switch_margin = cfg.identity.switch_margin;
  id_opts.stale_label_timeout_s = cfg.identity.stale_label_timeout_s;
  id_opts.per_label_freshness = cfg.identity.per_label_freshness;
  id_opts.release_stale_on_challenger = cfg.identity.release_stale_on_challenger;
  id_opts.challenger_holder_stale_s = cfg.identity.challenger_holder_stale_s;
  id_opts.challenger_max_age_s = cfg.identity.challenger_max_age_s;
  id_opts.challenger_min_frames = cfg.identity.challenger_min_frames;
  id_opts.challenger_min_score = cfg.identity.challenger_min_score;
  id_opts.revoke_unverified_reacq = cfg.identity.revoke_unverified_reacq;
  id_opts.max_unverified_low_conf_frames = cfg.identity.max_unverified_low_conf_frames;
  id_opts.reacq_stale_evidence_s = cfg.identity.reacq_stale_evidence_s;
  id_opts.filter_unconfirmable_confirmed_when_stale =
      cfg.identity.filter_unconfirmable_confirmed_when_stale;
  id_opts.revoke_on_out_of_roster_conflict =
      cfg.identity.revoke_on_out_of_roster_conflict;
  id_opts.out_of_roster_conflict_min_frames =
      cfg.identity.out_of_roster_conflict_min_frames;
  id_opts.out_of_roster_holder_stale_s =
      cfg.identity.out_of_roster_holder_stale_s;
  if (cfg.vehicle_tracker.restrict_lost_low_conf_reacq ||
      cfg.identity.per_label_freshness ||
      cfg.identity.release_stale_on_challenger ||
      cfg.identity.revoke_unverified_reacq ||
      cfg.identity.filter_unconfirmable_confirmed_when_stale ||
      cfg.identity.revoke_on_out_of_roster_conflict ||
      cfg.armor_roi.priority_reacq_budget > 0 ||
      cfg.vehicle_tracker.low_conf_position_keep_max_cost > 0.0 ||
      cfg.vehicle_color.compact_pair_window_enabled) {
    std::cerr << "[IdentityT1] restrict_lost_low=" << cfg.vehicle_tracker.restrict_lost_low_conf_reacq
              << " pos_keep_cost=" << cfg.vehicle_tracker.low_conf_position_keep_max_cost
              << " per_label=" << cfg.identity.per_label_freshness
              << " challenger=" << cfg.identity.release_stale_on_challenger
              << " revoke_reacq=" << cfg.identity.revoke_unverified_reacq
              << " filter_stale=" << cfg.identity.filter_unconfirmable_confirmed_when_stale
              << " reset_sw=" << cfg.identity.reset_filter_on_track_switch
              << " prio_budget=" << cfg.armor_roi.priority_reacq_budget
              << " cp_win=" << cfg.vehicle_color.compact_pair_window_enabled << "\n";
  }
  identity_ = std::make_unique<IdentityManager>(
      names,
      cfg.identity.decay,
      cfg.identity.min_confidence,
      cfg.identity.min_margin,
      cfg.identity.confirm_hits,
      cfg.identity.switch_hits,
      id_opts);
  const PositionFilterType pft = parse_position_filter_type(cfg.position_filter.type);
  for (auto& [sname, slot] : identity_->slots()) {
    (void)sname;
    slot.world_filter.configure(pft, cfg.position_filter.window_size);
  }
  if (!sim_reader_ && parse_digit_verify_mode(cfg.digit_verifier.mode) != DigitVerifyMode::OFF &&
      !cfg.digit_verifier.model_path.empty()) {
    try {
      digit_verifier_ = std::make_shared<OpenVinoDigitVerifier>(
          ov_core_,
          cfg.digit_verifier.model_path,
          cfg.digit_verifier.device,
          cfg.digit_verifier.input_size,
          cfg.digit_verifier.class_names);
    } catch (const std::exception& e) {
      std::cerr << "[OpenVINO DigitVerifier] Load failed (" << e.what()
                << "); keeping verifier disabled with zero extra votes\n";
      digit_verifier_.reset();
    }
  }
}

void RadarVisionPipeline::reset_tracking_state() {
  tracker_ = VehicleTracker(
      cfg_.vehicle_tracker.high_confidence,
      cfg_.vehicle_tracker.low_confidence,
      cfg_.vehicle_tracker.confirm_hits,
      cfg_.vehicle_tracker.remove_seconds,
      VehicleTrackerOptions{
          cfg_.vehicle_tracker.restrict_lost_low_conf_reacq,
          cfg_.vehicle_tracker.max_lost_low_reacq_seconds,
          cfg_.vehicle_tracker.lost_low_reacq_max_cost,
          cfg_.vehicle_tracker.suspicious_reacq_lost_seconds,
          cfg_.vehicle_tracker.low_conf_position_keep_max_cost});
  if (identity_) {
    identity_->reset();
  }
  color_memories_.clear();
  sim_plate_tracks_.clear();
  next_plate_track_id_ = 1;
  blind_progress_.clear();
  map_trails_.clear();
  roi_scheduler_.reset();
  frame_index_ = 0;
}

Point2d RadarVisionPipeline::display_from_referee(const Point2d& pt) {
  return Point2d{pt.x, 1500.0 - pt.y};
}

std::optional<Point2d> RadarVisionPipeline::blind_point(const std::string& name, double timestamp) {
  if (!cfg_.blind_zone.enabled) return std::nullopt;
  if (name.size() < 2) return std::nullopt;
  char color = static_cast<char>(std::toupper(static_cast<unsigned char>(name[0])));
  if (color == cfg_.side) return std::nullopt;
  int role = 0;
  try {
    role = std::stoi(name.substr(1));
  } catch (...) {
    return std::nullopt;
  }
  if (std::find(cfg_.blind_zone.roles.begin(), cfg_.blind_zone.roles.end(), role) ==
      cfg_.blind_zone.roles.end()) {
    return std::nullopt;
  }
  auto pit = cfg_.blind_zone.points.find(name);
  if (pit == cfg_.blind_zone.points.end() || pit->second.empty()) return std::nullopt;
  const auto& points = pit->second;

  auto& slot = identity_->slots().at(name);
  double progress = 0.0;
  if (auto git = blind_progress_.find(name); git != blind_progress_.end()) progress = git->second;
  if (progress < slot.blind_last_progress) {
    slot.guess_index.reset();
    slot.guess_started_at.reset();
    slot.blind_last_progress = progress;
  } else if (progress > slot.blind_last_progress) {
    slot.guess_started_at = timestamp;
    slot.blind_last_progress = progress;
  }

  double base_time = std::max(0.1, cfg_.blind_zone.base_time + cfg_.blind_zone.offset_time);
  if (slot.guess_index.has_value() && slot.guess_started_at.has_value()) {
    if (timestamp - *slot.guess_started_at < base_time) {
      return points[*slot.guess_index];
    }
  }

  Point2d pos = slot.world_filter.position();
  Point2d vel = slot.world_filter.velocity();
  double speed = std::hypot(vel.x, vel.y);

  int best_idx = 0;
  double best_score = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < static_cast<int>(points.size()); ++i) {
    double dx = points[i].x - pos.x;
    double dy = points[i].y - pos.y;
    double dist = std::hypot(dx, dy);
    double dir = 0.0;
    if (speed > 1.0 && dist > 1.0) {
      dir = (vel.x * dx + vel.y * dy) / (speed * dist);
    }
    double score = 0.6 * std::exp(-dist / 400.0) + 0.4 * (dir + 1.0) * 0.5;
    if (slot.guess_index.has_value() && *slot.guess_index == i && points.size() > 1) {
      score -= 0.25;
    }
    if (score > best_score) {
      best_score = score;
      best_idx = i;
    }
  }
  slot.guess_index = best_idx;
  slot.guess_started_at = timestamp;
  slot.blind_last_progress = progress;
  return points[best_idx];
}

std::vector<CarDetection> RadarVisionPipeline::detect_cars(const cv::Mat& frame, double* out_car_ms) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  std::vector<CarDetection> dets;
  if (!sim_reader_) {
    dets = car_detector_.detect(frame, static_cast<float>(cfg_.vehicle_tracker.low_confidence),
                                0.50f, 14);
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (out_car_ms) *out_car_ms = ms;
  return dets;
}

AlgorithmFrameResult RadarVisionPipeline::process(const cv::Mat& frame,
                                                  double timestamp,
                                                  bool render_visuals,
                                                  bool collect_trace) {
  double car_ms = 0.0;
  std::vector<CarDetection> car_dets = detect_cars(frame, &car_ms);
  return process_with_cars(frame, car_dets, car_ms, timestamp, render_visuals, collect_trace);
}

AlgorithmFrameResult RadarVisionPipeline::process_with_cars(
    const cv::Mat& frame,
    const std::vector<CarDetection>& input_car_dets,
    double car_ms,
    double timestamp,
    bool render_visuals,
    bool collect_trace) {
  using Clock = std::chrono::steady_clock;
  auto t_car = Clock::now();
  frame_index_ += 1;

  std::vector<CarDetection> car_dets = input_car_dets;
  std::vector<VehicleTrack*> tracks;
  std::map<int, ArmorDetection> plates;
  if (sim_reader_) {
    // A plate can move several plate widths between HD frames. Associate by
    // decoded color + digit, not by the car detector's box overlap gate.
    std::map<std::string, ArmorDetection> best;
    for (const auto& p : sim_reader_->read(frame)) {
      if (p.confidence > best[p.class_name].confidence) best[p.class_name] = p;
    }
    for (const auto& [name, plate] : best) {
      auto& tr = sim_plate_tracks_[name];
      if (tr.track_id < 0 || timestamp - tr.last_seen_time > cfg_.vehicle_tracker.remove_seconds) {
        tr = VehicleTrack{};
        tr.track_id = next_plate_track_id_++;
      } else {
        ++tr.hits;
      }
      tr.state = tr.hits >= cfg_.vehicle_tracker.confirm_hits ? TrackState::CONFIRMED : TrackState::TENTATIVE;
      tr.last_seen_time = tr.last_update_time = timestamp;
      tr.last_detection_box = plate.box;
      tr.confidence = plate.confidence;
      tracks.push_back(&tr);
      plates.emplace(tr.track_id, plate);
    }
  }
  // The shared CAD detector is trained on one outward-facing plate per car.
  // Check team before geometric assignment and reuse the batch for identity.
  const bool use_plate_team = !sim_reader_ && cfg_.vehicle_tracker.associate_plate_team;
  const bool fused = use_plate_team && cfg_.point_source == "shared_fused";
  const bool current_measurement = fused || cfg_.point_source == "shared_crown";
  std::vector<ProjectionDetail> projected_batch;
  std::vector<RoiTransform> batch_transforms;
  std::vector<std::vector<ArmorDetection>> batch;
  const bool effective_occlusion_aware =
      cfg_.projection_occlusion_aware_explicit
          ? cfg_.projection_occlusion_aware
          : (fused ? true : cfg_.projection_occlusion_aware);
  const bool use_assoc = effective_occlusion_aware &&
                         (cfg_.projection_occlusion_mode == "full" || cfg_.projection_occlusion_mode == "assoc_only");
  if (use_plate_team) {
    std::vector<std::pair<int, Box>> requests;
    for (size_t i = 0; i < car_dets.size(); ++i) {
      requests.emplace_back(static_cast<int>(i), car_dets[i].box);
    }
    batch = armor_detector_.detect_rois_async(
        frame, requests, static_cast<float>(cfg_.armor_roi.margin_ratio),
        static_cast<float>(cfg_.armor_conf_threshold), 0.20f, 8, batch_transforms,
        /*drain_all=*/cfg_.offline_drain_all_rois);
    if (use_assoc) {
      std::vector<Box> cboxes;
      cboxes.reserve(car_dets.size());
      for (const auto& c : car_dets) cboxes.push_back(c.box);
      const auto assoc = associate_car_plates(cboxes, batch);
      for (size_t i = 0; i < batch.size(); ++i) {
        auto& car = car_dets[i];
        car.plate_request = static_cast<int>(i);
        car.plate_assoc_compatible = assoc[i].compatible;
        car.plate_assoc_reason = assoc[i].compat_reason;
        if (collect_trace) {
          for (const auto& dg : assoc[i].candidates) {
            car.plate_candidates_summary.push_back(
                dg.class_name + ":" + std::to_string(dg.confidence) +
                (dg.kept ? ":kept" : (":" + dg.reject_reason)));
          }
        }
        batch[i].clear();
        if (assoc[i].selected_plate.has_value()) {
          batch[i].push_back(*assoc[i].selected_plate);
          const auto& plate = batch[i].front();
          if (plate.confidence >= cfg_.identity.min_confidence && is_official_roster_role(plate.class_name)) {
            car.plate_team = plate.class_name.front();
          }
        }
      }
    } else {
      for (size_t i = 0; i < batch.size(); ++i) {
        auto& car = car_dets[i];
        car.plate_request = static_cast<int>(i);
        auto& candidates = batch[i];
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](const auto& a) {
          const Box& b = car.box;
          return std::abs(a.box.cx() - b.cx()) > 0.36f * b.width() ||
                 a.box.cy() < b.y1 + 0.55f * b.height() || a.box.cy() > b.y2 + 0.05f * b.height();
        }), candidates.end());
        if (candidates.empty()) continue;
        candidates.resize(1);
        const auto& plate = candidates.front();
        if (plate.confidence >= cfg_.identity.min_confidence && is_official_roster_role(plate.class_name)) {
          car.plate_team = plate.class_name.front();
        }
      }
    }
  }
  if (fused) {
    projected_batch.reserve(batch.size());
    AnchorConfig acfg;
    acfg.point_source = cfg_.point_source;
    acfg.car_x_ratio = cfg_.car_x_ratio;
    acfg.car_y_ratio = cfg_.car_y_ratio;
    acfg.armor_x_ratio = cfg_.armor_x_ratio;
    acfg.armor_y_ratio = cfg_.armor_y_ratio;
    for (size_t i = 0; i < batch.size(); ++i) {
      const Box& box = car_dets[i].box;
      std::optional<Point2d> center;
      if (!batch[i].empty()) {
        const auto& plate = batch[i].front().box;
        center = Point2d{plate.cx(), plate.cy()};
      }
      const auto anchor = select_projection_anchor(box, std::nullopt, acfg, frame.cols, frame.rows);
      auto position = projector_.project_image_point_detailed(
          anchor.px.x, anchor.px.y, frame.cols, frame.rows, center,
          car_dets[i].plate_assoc_compatible);
      if (position.valid) car_dets[i].sim_position_cm = position.referee_xy;
      projected_batch.push_back(position);
    }
  }
  if (!sim_reader_) tracks = tracker_.update(car_dets, timestamp);

  std::vector<std::pair<int, Box>> armor_query_boxes;
  std::map<int, ProjectionDetail> proj_by_tid;
  std::map<int, ProjectionDetail> box_bot_by_tid;
  std::map<int, std::string> armor_skip_by_tid;

  const int refresh_interval = std::max(1, cfg_.armor_roi.refresh_interval);
  int prio_used = 0;
  const int prio_budget = std::max(0, cfg_.armor_roi.priority_reacq_budget);
  for (VehicleTrack* tr : tracks) {
    if (!tr->observed) {
      tr->last_armor_box.reset();
      tr->last_armor_car_center.reset();
      if (collect_trace) armor_skip_by_tid[tr->track_id] = "unobserved";
      continue;
    }
    Box mbox = tr->measurement_box();
    if (use_plate_team && tr->plate_request < 0) {
      if (collect_trace) armor_skip_by_tid[tr->track_id] = "pool_truncated";
      continue;
    }
    const bool regular_query =
        sim_reader_ || use_plate_team || refresh_interval <= 1 ||
        !identity_->has_confirmed_identity(tr->track_id) ||
        ((frame_index_ + tr->track_id) % refresh_interval == 0);
    const bool prio_query = !regular_query && tr->reacq_unverified && prio_used < prio_budget;
    if (regular_query || prio_query) {
      if (prio_query) ++prio_used;
      armor_query_boxes.emplace_back(tr->track_id, mbox);
      if (collect_trace) armor_skip_by_tid[tr->track_id] = "";
    } else if (collect_trace) {
      armor_skip_by_tid[tr->track_id] = "refresh_skip";
    }
  }

  std::vector<RoiTransform> transforms;
  std::vector<std::vector<ArmorDetection>> armor_dets;
  if (sim_reader_) {
    for (const auto& [tid, box] : armor_query_boxes) {
      transforms.push_back({tid, box});
      armor_dets.push_back({plates.at(tid)});
    }
  } else if (use_plate_team) {
    for (const auto* tr : tracks) {
      if (!tr->observed || tr->plate_request < 0) continue;
      if (static_cast<size_t>(tr->plate_request) >= batch_transforms.size()) {
        if (collect_trace) armor_skip_by_tid[tr->track_id] = "pool_truncated";
        continue;
      }
      auto transform = batch_transforms.at(tr->plate_request);
      transform.track_id = tr->track_id;
      transforms.push_back(transform);
      armor_dets.push_back(std::move(batch.at(tr->plate_request)));
    }
  } else if (armor_query_boxes.size() <= armor_detector_.pool_size()) {
    armor_dets = armor_detector_.detect_rois_async(
        frame, armor_query_boxes, static_cast<float>(cfg_.armor_roi.margin_ratio),
        static_cast<float>(cfg_.armor_conf_threshold), 0.20f, 8, transforms,
        /*drain_all=*/false);
  } else {
    std::map<int, VehicleTrack*> tmap;
    for (VehicleTrack* tr : tracks) tmap[tr->track_id] = tr;
    std::vector<RoiTask> roi_tasks;
    roi_tasks.reserve(armor_query_boxes.size());
    for (const auto& [tid, box] : armor_query_boxes) {
      RoiTask task;
      task.track_id = tid;
      task.box = box;
      task.confirmed = identity_->has_confirmed_identity(tid);
      if (auto tit = tmap.find(tid); tit != tmap.end()) {
        task.reacq_unverified = tit->second->reacq_unverified;
      }
      task.last_evidence_frame = identity_->last_evidence_frame(tid);
      roi_tasks.push_back(task);
    }
    const auto plan = roi_scheduler_.plan(
        roi_tasks,
        armor_detector_.pool_size(),
        cfg_.offline_drain_all_rois,
        static_cast<size_t>(std::max(0, cfg_.realtime_max_rois)));
    std::vector<std::pair<int, Box>> scheduled_boxes;
    scheduled_boxes.reserve(plan.selected.size());
    for (const auto& st : plan.selected) {
      scheduled_boxes.emplace_back(st.track_id, st.box);
    }
    if (collect_trace) {
      for (int trunc_tid : plan.truncated_ids) {
        armor_skip_by_tid[trunc_tid] = "pool_truncated";
      }
    }
    armor_dets = armor_detector_.detect_rois_async(
        frame, scheduled_boxes, static_cast<float>(cfg_.armor_roi.margin_ratio),
        static_cast<float>(cfg_.armor_conf_threshold), 0.20f, 8, transforms,
        /*drain_all=*/true);
  }
  auto t_armor = Clock::now();

  std::set<int> executed_track_ids;
  for (const auto& tf : transforms) {
    executed_track_ids.insert(tf.track_id);
  }

  if (collect_trace) {
    for (const auto& [tid, _] : armor_query_boxes) {
      if (executed_track_ids.count(tid) == 0 && armor_skip_by_tid[tid].empty()) {
        armor_skip_by_tid[tid] = "pool_truncated";
      }
    }
  }

  std::map<int, VehicleTrack*> track_by_id;
  std::vector<int> decay_ids;
  for (VehicleTrack* tr : tracks) {
    track_by_id[tr->track_id] = tr;
    if (tr->state == TrackState::CONFIRMED &&
        (!tr->observed || executed_track_ids.count(tr->track_id) > 0)) {
      decay_ids.push_back(tr->track_id);
    }
  }

  identity_->begin_frame(decay_ids, frame_index_);
  int total_armors = 0;
  int car_dets_high = 0;
  int car_dets_low = 0;
  for (const auto& cd : car_dets) {
    if (cd.confidence >= cfg_.vehicle_tracker.high_confidence) ++car_dets_high;
    else ++car_dets_low;
  }
  int armors_raw = 0;
  int armors_post_topk = 0;
  int armors_in_roster = 0;
  int armors_color_committed = 0;
  int armors_identity_voted = 0;
  int armors_used_for_projection = 0;
  int out_of_roster_armors = 0;
  std::map<std::string, int> out_of_roster_labels;
  std::map<int, int> roi_idx_by_tid;
  std::map<int, RoiTransform> roi_tf_by_tid;
  std::map<int, std::vector<ArmorTrace>> armors_trace_by_tid;

  std::map<std::string, int> trace_raw_oor;
  std::map<std::string, int> trace_verifier_non_pub;
  std::map<std::string, int> trace_bound_illegal;

  std::map<int, bool> std_plate_compat_by_tid;
  std::map<int, std::string> std_plate_reason_by_tid;
  if (!sim_reader_ && !use_plate_team && use_assoc && !transforms.empty()) {
    std::vector<Box> cboxes;
    std::vector<int> tids;
    cboxes.reserve(transforms.size());
    tids.reserve(transforms.size());
    for (size_t i = 0; i < transforms.size(); ++i) {
      int tid = transforms[i].track_id;
      tids.push_back(tid);
      cboxes.push_back(track_by_id[tid]->measurement_box());
    }
    const auto assoc = associate_car_plates(cboxes, armor_dets);
    for (size_t i = 0; i < tids.size(); ++i) {
      std_plate_compat_by_tid[tids[i]] = assoc[i].compatible;
      std_plate_reason_by_tid[tids[i]] = assoc[i].compat_reason;
      // Only overwrite armor_dets when a plate conflict/dedup occurred; preserve single-car raw dets.
      if (assoc[i].selected_plate.has_value()) {
        armor_dets[i].clear();
        armor_dets[i].push_back(*assoc[i].selected_plate);
      } else if (!assoc[i].candidates.empty()) {
        armor_dets[i].clear();
      }
    }
  }

  for (size_t i = 0; i < transforms.size(); ++i) {
    int tid = transforms[i].track_id;
    if (collect_trace) {
      roi_idx_by_tid[tid] = static_cast<int>(i);
      roi_tf_by_tid[tid] = transforms[i];
    }
    VehicleTrack* tr = track_by_id[tid];
    auto& dets = armor_dets[i];
    armors_raw += static_cast<int>(dets.size());
    if (static_cast<int>(dets.size()) > cfg_.armor_roi.top_k) {
      dets.resize(cfg_.armor_roi.top_k);
    }
    armors_post_topk += static_cast<int>(dets.size());

    auto mem_it = color_memories_.find(tid);
    if (mem_it == color_memories_.end()) {
      mem_it = color_memories_.emplace(tid, VehicleColorMemory(cfg_)).first;
    }

    const ArmorDetection* top_armor = nullptr;
    const DigitVerifyMode dv_mode = parse_digit_verify_mode(cfg_.digit_verifier.mode);
    for (const auto& ad : dets) {
      int x1 = std::clamp(static_cast<int>(ad.box.x1), 0, frame.cols);
      int y1 = std::clamp(static_cast<int>(ad.box.y1), 0, frame.rows);
      int x2 = std::clamp(static_cast<int>(ad.box.x2), 0, frame.cols);
      int y2 = std::clamp(static_cast<int>(ad.box.y2), 0, frame.rows);

      cv::Mat armor_roi;
      LightColorEvidence lev;
      if (x2 > x1 && y2 > y1) {
        armor_roi = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
        lev = analyze_armor_light_color(armor_roi, cfg_);
      }

      std::string model_label = ad.class_name;
      double model_conf = ad.confidence;
      bool dv_triggered = false;
      std::string dv_reason;
      std::string dv_pred_digit;
      double dv_pred_conf = 0.0;
      bool dv_applied = false;
      bool dv_suppress = false;
      bool dv_bypassed = false;
      bool dv_non_pub = false;

      if (dv_mode != DigitVerifyMode::OFF && digit_verifier_ != nullptr && !armor_roi.empty()) {
        DigitVerifyTriggerContext tctx;
        tctx.track_confirmed = identity_->has_confirmed_identity(tid);
        tctx.track_confirmed_label = identity_->confirmed_label(tid);
        tctx.raw_class_name = ad.class_name;
        tctx.raw_confidence = ad.confidence;
        tctx.runner_up_confidence =
            (ad.top_k_classes.size() >= 2) ? static_cast<double>(ad.top_k_classes[1].second) : 0.0;
        tctx.light_color = lev.color;
        int last_ev = identity_->last_evidence_frame(tid);
        tctx.frames_since_last_evidence = (last_ev >= 0) ? (frame_index_ - last_ev) : 0;
        tctx.recover_gap_frames = cfg_.digit_verifier.recover_gap_frames;
        tctx.top2_margin_trigger = cfg_.digit_verifier.top2_margin_trigger;

        auto trig = evaluate_digit_verify_trigger(dv_mode, tctx);
        dv_triggered = trig.triggered;
        dv_reason = trig.reason;
        if (dv_triggered) {
          DigitPrediction dp = digit_verifier_->predict(armor_roi);
          dv_pred_digit = dp.digit;
          dv_pred_conf = dp.confidence;
          if (cfg_.digit_verifier.bypass) {
            // Pure bypass mode: log prediction in trace without modifying label/confidence/votes.
            dv_bypassed = true;
            if (dp.ok && !dp.digit.empty() && dp.digit != "reject" &&
                dp.digit != "1" && dp.digit != "3" && dp.digit != "4" && dp.digit != "7") {
              dv_non_pub = true;
              trace_verifier_non_pub[dp.digit] += 1;
            }
          } else {
            std::tie(model_label, model_conf, dv_applied) = apply_digit_verifier_override(
                ad.class_name,
                ad.confidence,
                lev.color,
                mem_it->second.committed_color(),
                dp,
                cfg_.digit_verifier.min_confidence,
                &dv_suppress,
                &dv_non_pub);
            if (dv_non_pub && !dp.digit.empty()) {
              trace_verifier_non_pub[dp.digit] += 1;
            }
          }
        }
      }

      std::string resolved_label = model_label;
      bool used_hold = false;
      bool committed = true;
      if (sim_reader_) {
        // The reader already requires two bars of one color. The vehicle
        // color memory assumes overlapping whole-car boxes between frames.
        committed = !lev.color || lev.color == model_label.front();
      } else if (!dv_suppress && cfg_.vehicle_color.enabled) {
        std::tie(resolved_label, used_hold, committed) = mem_it->second.resolve(
            model_label,
            lev.color,
            tr->measurement_box(),
            frame_index_,
            model_conf,
            lev.confidence,
            std::max(lev.red_bars, lev.blue_bars),
            lev.kind);
      }

      const bool in_roster = !dv_suppress && is_official_roster_role(resolved_label);
      if (!dv_suppress && !resolved_label.empty() && !in_roster) {
        trace_raw_oor[resolved_label] += 1;
        out_of_roster_labels[resolved_label] += 1;
        ++out_of_roster_armors;
      } else if (in_roster) {
        ++armors_in_roster;
      }

      if (collect_trace) {
        ArmorTrace at;
        at.roi_request_idx = static_cast<int>(i);
        at.class_id = ad.class_id;
        at.raw_class_name = ad.class_name;
        at.confidence = ad.confidence;
        at.top_k_classes = ad.top_k_classes;
        at.box = ad.box;
        at.light_color = lev.color;
        at.light_confidence = lev.confidence;
        at.light_kind = lev.kind;
        at.light_bars = std::max(lev.red_bars, lev.blue_bars);
        at.used_color_hold = used_hold;
        at.color_committed = committed && !dv_suppress;
        at.resolved_label = dv_suppress ? "" : resolved_label;
        at.in_roster = in_roster;
        at.digit_verify_triggered = dv_triggered;
        at.digit_verify_reason = dv_reason;
        at.digit_verify_pred = dv_pred_digit;
        at.digit_verify_conf = dv_pred_conf;
        at.digit_verify_applied = dv_applied;
        at.digit_verify_bypassed = dv_bypassed;
        at.digit_verify_non_publishable = dv_non_pub;
        armors_trace_by_tid[tid].push_back(std::move(at));
      }

      if (dv_suppress || !in_roster) {
        if (!dv_suppress && !in_roster && committed && !resolved_label.empty()) {
          identity_->add_out_of_roster_evidence(
              tid, resolved_label, resolved_label[0], frame_index_, timestamp);
        }
        continue;
      }
      if (committed) {
        ++armors_color_committed;
      }

      ArmorEvidence ev;
      ev.track_id = tid;
      ev.label = resolved_label;
      ev.confidence = model_conf;
      ev.box = ad.box;
      ev.light_color = lev.color;
      ev.light_confidence = lev.confidence;
      ev.light_kind = lev.kind;
      ev.light_bars = std::max(lev.red_bars, lev.blue_bars);
      ev.color_committed = committed;
      identity_->add_evidence(ev, frame_index_, timestamp);
      ++armors_identity_voted;
      ++total_armors;

      if (!top_armor || ad.confidence > top_armor->confidence) {
        top_armor = &ad;
      }
    }
    if (top_armor) {
      tr->last_armor_box = top_armor->box;
      Box mbox = tr->measurement_box();
      tr->last_armor_car_center = Point2d{mbox.cx(), mbox.cy()};
    } else {
      tr->last_armor_box.reset();
      tr->last_armor_car_center.reset();
    }
  }

  std::map<int, std::optional<Box>> same_frame_armor_by_tid;
  for (size_t i = 0; i < transforms.size(); ++i) {
    int tid = transforms[i].track_id;
    std::vector<ArmorDetection> geom_cands;
    if (cfg_.allow_out_of_roster_armor_geometry) {
      geom_cands = armor_dets[i];
    } else {
      for (const auto& ad : armor_dets[i]) {
        if (is_official_roster_role(ad.class_name)) geom_cands.push_back(ad);
      }
    }
    if (auto best = select_best_same_frame_armor(geom_cands); best.has_value()) {
      same_frame_armor_by_tid[tid] = best->box;
    }
  }
  std::map<int, AnchorSelection> anchor_by_tid;
  {
    AnchorConfig acfg;
    acfg.point_source = cfg_.point_source;
    acfg.car_x_ratio = cfg_.car_x_ratio;
    acfg.car_y_ratio = cfg_.car_y_ratio;
    acfg.armor_x_ratio = cfg_.armor_x_ratio;
    acfg.armor_y_ratio = cfg_.armor_y_ratio;
    for (VehicleTrack* tr : tracks) {
      if (!tr->observed) continue;
      Box mbox = tr->measurement_box();
      std::optional<Box> same_armor;
      if (auto ait = same_frame_armor_by_tid.find(tr->track_id); ait != same_frame_armor_by_tid.end()) {
        same_armor = ait->second;
      }
      if (!use_plate_team && use_assoc) {
        if (auto cit = std_plate_compat_by_tid.find(tr->track_id); cit != std_plate_compat_by_tid.end() && !cit->second) {
          same_armor.reset();
        }
      }
      const auto anchor = select_projection_anchor(mbox, same_armor, acfg, frame.cols, frame.rows);
      if (anchor.source_used == "armor_bottom" || anchor.source_used == "joint_armor_car") {
        ++armors_used_for_projection;
      }
      const ProjectionDetail proj = fused && tr->plate_request >= 0
          ? projected_batch.at(tr->plate_request)
          : projector_.project_image_point_detailed(anchor.px.x, anchor.px.y, frame.cols, frame.rows);
      anchor_by_tid[tr->track_id] = anchor;
      proj_by_tid[tr->track_id] = proj;
      if (proj.valid) {
        tr->display_measurement = proj.display_xy;
        tr->world_measurement = proj.referee_xy;
      } else {
        tr->display_measurement.reset();
        tr->world_measurement.reset();
      }
      if (collect_trace) {
        box_bot_by_tid[tr->track_id] = projector_.project_image_point_detailed(
            static_cast<double>(mbox.cx()), static_cast<double>(mbox.y2), frame.cols, frame.rows);
      }
    }
  }

  std::map<int, Point2d> world_positions;
  std::map<int, char> committed_colors;
  for (VehicleTrack* tr : tracks) {
    if (tr->world_measurement.has_value()) {
      world_positions[tr->track_id] = *tr->world_measurement;
    }
    if (auto mit = color_memories_.find(tr->track_id); mit != color_memories_.end()) {
      char cc = mit->second.committed_color();
      if (cc == 'R' || cc == 'B') {
        committed_colors[tr->track_id] = cc;
      }
    }
  }
  std::map<int, IdentityAssignDebug> id_debug;
  auto assignments = identity_->assign(
      tracks,
      world_positions,
      collect_trace ? &id_debug : nullptr,
      &committed_colors,
      timestamp);

  AlgorithmFrameResult out;
  std::map<int, std::pair<std::string, TargetOutput>> target_by_tid;
  for (auto& [name, slot] : identity_->slots()) {
    TargetOutput tout;
    tout.name = name;
    tout.confidence = slot.confidence;
    tout.track_id = slot.track_id;
    tout.captured_at = timestamp;
    tout.observed_at = slot.last_measured_time;

    VehicleTrack* tr = nullptr;
    if (auto ait = assignments.find(name); ait != assignments.end()) tr = ait->second;
    if (tr != nullptr) {
      if (auto akit = anchor_by_tid.find(tr->track_id); akit != anchor_by_tid.end()) {
        tout.anchor_px = akit->second.px;
        tout.source_used = akit->second.source_used;
        tout.fallback_reason = akit->second.fallback_reason;
      }
      if (auto prit = proj_by_tid.find(tr->track_id); prit != proj_by_tid.end()) {
        tout.layer = prit->second.layer;
        if (!prit->second.valid) {
          tout.reject_reason = prit->second.reject_reason;
        }
      }
    }
    bool measured = (tr != nullptr && tr->observed && tr->world_measurement.has_value());

    if (measured) {
      const Point2d raw_pos = *tr->world_measurement;
      Point2d pos = slot.world_filter.update(raw_pos, timestamp);
      slot.filter_track_id = tr->track_id;
      slot.last_measured_time = timestamp;
      tout.observed_at = timestamp;
      tout.data_age_s = 0.0;
      slot.last_display_xy = tr->display_measurement;
      slot.guess_index.reset();
      slot.guess_started_at.reset();
      slot.blind_cache.clear();
      if (auto git = blind_progress_.find(name); git != blind_progress_.end()) {
        slot.blind_last_progress = git->second;
      } else {
        slot.blind_last_progress = 0.0;
      }
      tout.state = TargetState::MEASURED;
      tout.raw_position_cm = raw_pos;
      tout.filtered_position_cm = pos;
      // Continue maintaining velocity for lost targets. Do not lag fresh
      // measurements behind the current image during stop-and-go motion.
      tout.position_cm = current_measurement ? raw_pos : pos;
      tout.display_xy = tr->display_measurement;
    } else if (slot.world_filter.initialized() && slot.last_measured_time.has_value()) {
      auto predicted = slot.world_filter.predict(timestamp);
      double age = timestamp - *slot.last_measured_time;
      tout.data_age_s = age;
      if (age <= cfg_.lost_predict_seconds) {
        tout.state = TargetState::OCCLUSION_HOLD;
        tout.predicted_position_cm = predicted;
        tout.position_cm = predicted;
        if (predicted.has_value()) tout.display_xy = display_from_referee(*predicted);
      } else {
        BlindZoneConfig bzc;
        bzc.enabled = cfg_.blind_zone.enabled;
        bzc.mode = cfg_.blind_zone.mode;
        bzc.roles = cfg_.blind_zone.roles;
        bzc.base_time = cfg_.blind_zone.base_time;
        bzc.offset_time = cfg_.blind_zone.offset_time;
        bzc.max_blind_seconds = cfg_.blind_zone.max_blind_seconds;
        bzc.min_speed_cm_s = cfg_.blind_zone.min_speed_cm_s;
        bzc.min_heading_cos = cfg_.blind_zone.min_heading_cos;
        bzc.points = cfg_.blind_zone.points;
        bzc.interior_routes = cfg_.blind_zone.interior_routes;
        const double progress = blind_progress_.count(name) ? blind_progress_.at(name) : 0.0;
        const auto bp = predict_blind_zone(
            name, cfg_.side, bzc,
            slot.world_filter.position(),
            slot.world_filter.last_velocity_snapshot(),
            *slot.last_measured_time,
            timestamp,
            progress,
            slot.blind_cache);
        tout.predicted_position_cm = bp.point_cm;
        tout.position_cm = bp.point_cm;
        tout.blind_stop_reason = bp.stop_reason;
        tout.blind_route_name = bp.route_name;
        tout.state = bp.point_cm.has_value() ? TargetState::BLIND_PREDICTION : TargetState::MISSING;
        if (bp.point_cm.has_value()) tout.display_xy = display_from_referee(*bp.point_cm);
      }
    } else {
      tout.state = TargetState::MISSING;
    }
    if (!is_official_roster_role(name)) {
      if (tout.state != TargetState::MISSING) {
        trace_bound_illegal[name] += 1;
        if (collect_trace) {
          out.trace.out_of_roster_targets.emplace(name, tout);
        }
      }
      continue;
    }
    if (tr) {
      if (!sim_reader_) tout.car_box = tr->measurement_box();
      tout.armor_box = tr->last_armor_box;
      if (collect_trace && tout.state != TargetState::MISSING) {
        target_by_tid[tr->track_id] = {name, tout};
      }
    }
    out.targets.emplace(name, std::move(tout));
  }

  if (collect_trace) {
    out.trace.captured = true;
    out.trace.raw_out_of_roster_counts = std::move(trace_raw_oor);
    out.trace.verifier_non_publishable_counts = std::move(trace_verifier_non_pub);
    out.trace.bound_illegal_role_counts = std::move(trace_bound_illegal);
    out.trace.roi_pool_capacity = armor_detector_.pool_size();
    out.trace.roi_queries_requested = use_plate_team ? car_dets.size() : armor_query_boxes.size();
    out.trace.roi_queries_executed = use_plate_team ? batch.size() : transforms.size();
    out.trace.raw_car_detections = car_dets;
    out.trace.tracks.reserve(tracks.size());
    for (VehicleTrack* tr : tracks) {
      TrackTrace ttr;
      ttr.track_id = tr->track_id;
      ttr.state = tr->state;
      ttr.hits = tr->hits;
      ttr.misses = tr->misses;
      ttr.observed = tr->observed;
      ttr.has_assoc_cost = tr->has_last_assoc_cost;
      ttr.assoc_cost = tr->last_assoc_cost;
      ttr.car_box = tr->measurement_box();

      if (auto sit = armor_skip_by_tid.find(tr->track_id); sit != armor_skip_by_tid.end()) {
        ttr.armor_skip_reason = sit->second;
      }
      if (auto rit = roi_idx_by_tid.find(tr->track_id); rit != roi_idx_by_tid.end()) {
        ttr.armor_queried = true;
        ttr.roi_request_idx = rit->second;
        const auto& rtf = roi_tf_by_tid[tr->track_id];
        ttr.roi_crop_box = rtf.crop_box;
        ttr.roi_scale = rtf.scale;
        ttr.roi_pad_x = rtf.pad_x;
        ttr.roi_pad_y = rtf.pad_y;
      }
      if (auto ait = armors_trace_by_tid.find(tr->track_id); ait != armors_trace_by_tid.end()) {
        ttr.armors = std::move(ait->second);
      }
      if (auto dit = id_debug.find(tr->track_id); dit != id_debug.end()) {
        const auto& d = dit->second;
        ttr.raw_scores = d.raw_scores;
        ttr.total_evidence = d.total_evidence;
        ttr.last_evidence_frame = d.last_evidence_frame;
        ttr.proposed_label = d.proposed_label;
        ttr.confirmed_before = d.confirmed_before;
        ttr.confirmed_after = d.confirmed_after;
        ttr.candidate_label = d.candidate_label;
        ttr.candidate_count = d.candidate_count;
        ttr.identity_reject_reason = d.reject_reason;
      } else {
        ttr.identity_reject_reason = (tr->state == TrackState::CONFIRMED) ? "not_in_assign" : "track_not_confirmed";
      }
      if (auto pit = proj_by_tid.find(tr->track_id); pit != proj_by_tid.end()) {
        const auto& pr = pit->second;
        ttr.has_projection = true;
        ttr.proj_input_px = pr.input_px;
        ttr.proj_layer = pr.layer;
        ttr.proj_clamped = pr.clamped;
        ttr.raw_proj_map_xy = pr.raw_map_xy;
        ttr.raw_clipped_map_xy = pr.clipped_map_xy;
        ttr.raw_proj_referee_xy = pr.raw_referee_xy;
        ttr.raw_clipped_referee_xy = pr.referee_xy;
        ttr.projection_source = pr.projection_source;
        if (use_plate_team && tr->plate_request >= 0 && static_cast<size_t>(tr->plate_request) < car_dets.size()) {
          ttr.plate_assoc_compatible = car_dets[tr->plate_request].plate_assoc_compatible;
          ttr.plate_assoc_reason = car_dets[tr->plate_request].plate_assoc_reason;
          ttr.plate_candidates_summary = car_dets[tr->plate_request].plate_candidates_summary;
        } else if (auto cit = std_plate_compat_by_tid.find(tr->track_id); cit != std_plate_compat_by_tid.end()) {
          ttr.plate_assoc_compatible = cit->second;
          ttr.plate_assoc_reason = std_plate_reason_by_tid[tr->track_id];
        }
        ttr.has_plate_center_px = pr.has_plate_px;
        ttr.plate_center_px = pr.plate_center_px;
        ttr.has_proj_hypotheses = pr.has_ground_car || pr.has_elevated_car;
        ttr.ground_car_ref_xy = pr.ground_car_ref_xy;
        ttr.elevated_car_ref_xy = pr.elevated_car_ref_xy;
        ttr.ground_car_margin = pr.ground_car_margin;
        ttr.elevated_car_margin = pr.elevated_car_margin;
        ttr.has_plate_hypotheses = pr.has_ground_plate || pr.has_elevated_plate;
        ttr.ground_plate_ref_xy = pr.ground_plate_ref_xy;
        ttr.elevated_plate_ref_xy = pr.elevated_plate_ref_xy;
        ttr.ground_plate_margin = pr.ground_plate_margin;
        ttr.elevated_plate_margin = pr.elevated_plate_margin;
        ttr.has_depth_metrics = pr.has_depth_metrics;
        ttr.lateral_residual_cm = pr.lateral_residual_cm;
        ttr.along_ray_delta_cm = pr.along_ray_delta_cm;
        ttr.depth_correction_cm = pr.depth_correction_cm;
        ttr.depth_refined = pr.depth_refined;
        ttr.depth_reject_reason = pr.depth_reject_reason;
      }
      if (auto bbit = box_bot_by_tid.find(tr->track_id); bbit != box_bot_by_tid.end()) {
        ttr.box_bottom_px = bbit->second.input_px;
        ttr.box_bottom_proj_referee_xy = bbit->second.referee_xy;
      }
      if (auto oit = target_by_tid.find(tr->track_id); oit != target_by_tid.end()) {
        ttr.final_target = oit->second.first;
        ttr.final_state = oit->second.second.state;
        ttr.final_confidence = oit->second.second.confidence;
        ttr.filtered_referee_xy = oit->second.second.position_cm;
      }
      out.trace.tracks.push_back(std::move(ttr));
    }
  }

  int visible_tracks = 0;
  int confirmed_tracks = 0;
  for (VehicleTrack* tr : tracks) {
    if (tr->state == TrackState::CONFIRMED) {
      ++confirmed_tracks;
      if (tr->observed) ++visible_tracks;
    }
  }

  if (render_visuals) {
    // Render camera & map overlays
    out.annotated_camera = frame.clone();
    std::map<int, std::string> names_by_track;
    for (const auto& [name, tr] : assignments) {
      names_by_track[tr->track_id] = name;
    }

    for (VehicleTrack* tr : tracks) {
      if (tr->state == TrackState::TENTATIVE && !cfg_.vehicle_tracker.draw_tentative) continue;
      if (tr->state == TrackState::LOST && !cfg_.vehicle_tracker.draw_lost) continue;
      Box mbox = tr->measurement_box();
      cv::Scalar col = tr->observed ? cv::Scalar(30, 210, 30) : cv::Scalar(0, 170, 255);
      cv::rectangle(out.annotated_camera,
                    cv::Point(static_cast<int>(mbox.x1), static_cast<int>(mbox.y1)),
                    cv::Point(static_cast<int>(mbox.x2), static_cast<int>(mbox.y2)),
                    col, 2);
      std::string id_str = names_by_track.count(tr->track_id) ? names_by_track[tr->track_id] : "UNKNOWN";
      char label_buf[96];
      std::snprintf(label_buf, sizeof(label_buf), "T%d %s %s %.2f",
                    tr->track_id, id_str.c_str(), track_state_str(tr->state), tr->confidence);
      if (sim_reader_) {
        cv::Point anchor(static_cast<int>(mbox.x1), std::max(32, static_cast<int>(mbox.y1) - 9));
        cv::putText(out.annotated_camera, id_str, anchor, cv::FONT_HERSHEY_SIMPLEX, 1.1,
                    cv::Scalar::all(0), 7, cv::LINE_AA);
        cv::putText(out.annotated_camera, id_str, anchor, cv::FONT_HERSHEY_SIMPLEX, 1.1,
                    col, 3, cv::LINE_AA);
        continue;
      }
      cv::putText(out.annotated_camera, label_buf,
                  cv::Point(static_cast<int>(mbox.x1), std::max(18, static_cast<int>(mbox.y1) - 7)),
                  cv::FONT_HERSHEY_SIMPLEX, 0.55, col, 2);
      if (tr->last_armor_box.has_value() && tr->observed) {
        Box ab = *tr->last_armor_box;
        if (tr->last_armor_car_center.has_value()) {
          float dx = mbox.cx() - static_cast<float>(tr->last_armor_car_center->x);
          float dy = mbox.cy() - static_cast<float>(tr->last_armor_car_center->y);
          ab.x1 += dx;
          ab.x2 += dx;
          ab.y1 += dy;
          ab.y2 += dy;
        }
        cv::rectangle(out.annotated_camera,
                      cv::Point(static_cast<int>(ab.x1), static_cast<int>(ab.y1)),
                      cv::Point(static_cast<int>(ab.x2), static_cast<int>(ab.y2)),
                      cv::Scalar(255, 220, 20), 2);
      }
    }

    out.annotated_map = projector_.map_background().clone();
    for (const auto& [name, tout] : out.targets) {
      if (!tout.valid() || !tout.display_xy.has_value()) continue;
      cv::Scalar col = (name[0] == 'R') ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 180, 0);
      if (tout.state == TargetState::BLIND_PREDICTION) col = cv::Scalar(0, 215, 255);
      else if (tout.state == TargetState::OCCLUSION_HOLD) col = cv::Scalar(255, 255, 0);
      cv::Point pt(static_cast<int>(tout.display_xy->x), static_cast<int>(tout.display_xy->y));
      auto& trail = map_trails_[name];
      if (tout.state == TargetState::MEASURED) {
        if (trail.empty() || std::hypot(pt.x - trail.back().x, pt.y - trail.back().y) >= 2.0) {
          trail.push_back(pt);
          while (trail.size() > 20) trail.pop_front();
        }
      }
      for (size_t ti = 1; ti < trail.size(); ++ti) {
        cv::line(out.annotated_map, trail[ti - 1], trail[ti], col, 3, cv::LINE_AA);
      }
      int thickness = (name[0] != cfg_.side) ? -1 : 8;
      cv::circle(out.annotated_map, pt, 18, col, thickness);
      cv::putText(out.annotated_map, name, cv::Point(pt.x - 5, pt.y + 5),
                  cv::FONT_HERSHEY_SIMPLEX, 2.5, cv::Scalar(255, 255, 255), 5);
      char pos_buf[96];
      std::snprintf(pos_buf, sizeof(pos_buf), "(%d,%d) %s",
                    static_cast<int>(tout.position_cm->x),
                    static_cast<int>(tout.position_cm->y),
                    target_state_str(tout.state));
      cv::putText(out.annotated_map, pos_buf, cv::Point(pt.x - 100, pt.y + 60),
                  cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(255, 255, 255), 3);
    }
    if (out_of_roster_armors > 0) {
      char oor_buf[64];
      std::snprintf(oor_buf, sizeof(oor_buf), "OOR filtered: %d", out_of_roster_armors);
      cv::putText(out.annotated_camera, oor_buf,
                  cv::Point(std::max(10, out.annotated_camera.cols - 260), 34),
                  cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 140, 255), 2, cv::LINE_AA);
    }
  }

  auto t_end = Clock::now();
  const double armor_ms = std::chrono::duration<double, std::milli>(t_armor - t_car).count();
  const double post_ms = std::chrono::duration<double, std::milli>(t_end - t_armor).count();
  out.diagnostics.vehicle_detections = static_cast<int>(car_dets.size());
  out.diagnostics.car_dets_high = car_dets_high;
  out.diagnostics.car_dets_low = car_dets_low;
  out.diagnostics.active_tracks = static_cast<int>(tracks.size());
  out.diagnostics.visible_tracks = visible_tracks;
  out.diagnostics.confirmed_tracks = confirmed_tracks;
  out.diagnostics.roi_requests = static_cast<int>(armor_query_boxes.size());
  out.diagnostics.armor_detections = armors_in_roster;
  out.diagnostics.armors_raw = armors_raw;
  out.diagnostics.armors_post_topk = armors_post_topk;
  out.diagnostics.armors_in_roster = armors_in_roster;
  out.diagnostics.armors_color_committed = armors_color_committed;
  out.diagnostics.armors_identity_voted = armors_identity_voted;
  out.diagnostics.armors_used_for_projection = armors_used_for_projection;
  out.diagnostics.out_of_roster_armors = out_of_roster_armors;
  out.diagnostics.out_of_roster_labels = std::move(out_of_roster_labels);
  out.diagnostics.car_ms = car_ms;
  out.diagnostics.armor_ms = armor_ms;
  out.diagnostics.post_ms = post_ms;
  out.diagnostics.total_ms = car_ms + armor_ms + post_ms;
  return out;
}

}  // namespace radar
