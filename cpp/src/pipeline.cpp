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

std::vector<std::string> filter_robot_class_names(const std::vector<std::string>& raw) {
  std::vector<std::string> out;
  for (const auto& s : raw) {
    auto mapped = map_armor_class_name(s);
    if (mapped.accepted) {
      out.push_back(mapped.role_name);
    } else {
      std::cerr << "[ArmorClassMap] ignoring model label '" << s
                << "' (" << mapped.reason << ")\n";
    }
  }
  return out;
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
  auto names = filter_robot_class_names(armor_detector_.class_names());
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
  id_opts.reacq_conflict_guard = cfg.identity.reacq_conflict_guard;
  if (cfg.vehicle_tracker.restrict_lost_low_conf_reacq ||
      cfg.identity.per_label_freshness ||
      cfg.identity.release_stale_on_challenger ||
      cfg.identity.revoke_unverified_reacq ||
      cfg.identity.filter_unconfirmable_confirmed_when_stale ||
      cfg.identity.revoke_on_out_of_roster_conflict ||
      cfg.identity.reacq_conflict_guard ||
      cfg.armor_roi.priority_reacq_budget > 0 ||
      cfg.vehicle_tracker.low_conf_position_keep_max_cost > 0.0 ||
      cfg.vehicle_color.compact_pair_window_enabled) {
    std::cerr << "[IdentityT1] restrict_lost_low=" << cfg.vehicle_tracker.restrict_lost_low_conf_reacq
              << " pos_keep_cost=" << cfg.vehicle_tracker.low_conf_position_keep_max_cost
              << " per_label=" << cfg.identity.per_label_freshness
              << " challenger=" << cfg.identity.release_stale_on_challenger
              << " revoke_reacq=" << cfg.identity.revoke_unverified_reacq
              << " reacq_conflict=" << cfg.identity.reacq_conflict_guard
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

void RadarVisionPipeline::reset() {
  tracker_.reset();
  if (identity_) identity_->reset();
  color_memories_.clear();
  blind_progress_.clear();
  map_trails_.clear();
  roi_scheduler_.reset();
  frame_index_ = 0;
}

void RadarVisionPipeline::warmup(int frames) {
  if (frames <= 0) return;
  cv::Mat scratch = cv::Mat::zeros(std::max(64, cfg_.car_img_h), std::max(64, cfg_.car_img_w), CV_8UC3);
  for (int i = 0; i < frames; ++i) {
    process(scratch, static_cast<double>(i + 1) * 0.05, false);
  }
  reset();
}

std::vector<CarDetection> RadarVisionPipeline::detect_cars(const cv::Mat& frame, double* out_car_ms) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  auto dets = car_detector_.detect(
      frame, static_cast<float>(cfg_.vehicle_tracker.low_confidence), 0.50f, 14);
  if (out_car_ms) {
    *out_car_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  }
  return dets;
}

AlgorithmFrameResult RadarVisionPipeline::process(const cv::Mat& frame,
                                                  double timestamp,
                                                  bool render_visuals) {
  double car_ms = 0.0;
  auto car_dets = detect_cars(frame, &car_ms);
  return process_with_cars(frame, car_dets, car_ms, timestamp, render_visuals);
}

AlgorithmFrameResult RadarVisionPipeline::process_with_cars(
    const cv::Mat& frame,
    const std::vector<CarDetection>& car_dets,
    double car_ms,
    double timestamp,
    bool render_visuals) {
  using Clock = std::chrono::steady_clock;
  auto t_car = Clock::now();
  frame_index_ += 1;

  std::vector<VehicleTrack*> tracks = tracker_.update(car_dets, timestamp);

  std::vector<std::pair<int, Box>> armor_query_boxes;
  const int refresh_interval = std::max(1, cfg_.armor_roi.refresh_interval);
  int prio_used = 0;
  const int prio_budget = std::max(0, cfg_.armor_roi.priority_reacq_budget);
  for (VehicleTrack* tr : tracks) {
    if (!tr->observed) {
      tr->last_armor_box.reset();
      continue;
    }
    Box mbox = tr->measurement_box();
    const bool regular_query =
        refresh_interval <= 1 ||
        !identity_->has_confirmed_identity(tr->track_id) ||
        (cfg_.identity.reacq_conflict_guard && identity_->was_conflict_paused(tr->track_id)) ||
        ((frame_index_ + tr->track_id) % refresh_interval == 0);
    const bool prio_query = !regular_query && tr->reacq_unverified && prio_used < prio_budget;
    if (regular_query || prio_query) {
      if (prio_query) ++prio_used;
      armor_query_boxes.emplace_back(tr->track_id, mbox);
    }
  }

  std::vector<RoiTransform> transforms;
  std::vector<std::vector<ArmorDetection>> armor_dets;
  if (armor_query_boxes.size() <= armor_detector_.pool_size()) {
    armor_dets = armor_detector_.detect_rois_async(
        frame,
        armor_query_boxes,
        static_cast<float>(cfg_.armor_roi.margin_ratio),
        static_cast<float>(cfg_.armor_conf_threshold),
        0.20f,
        8,
        transforms,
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
    armor_dets = armor_detector_.detect_rois_async(
        frame,
        scheduled_boxes,
        static_cast<float>(cfg_.armor_roi.margin_ratio),
        static_cast<float>(cfg_.armor_conf_threshold),
        0.20f,
        8,
        transforms,
        /*drain_all=*/true);
  }
  auto t_armor = Clock::now();

  std::set<int> executed_track_ids;
  for (const auto& tf : transforms) {
    executed_track_ids.insert(tf.track_id);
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
  int armors_identity_accepted = 0;
  std::map<std::string, int> armors_identity_rejected;
  int armors_used_for_projection = 0;
  int out_of_roster_armors = 0;
  std::map<std::string, int> out_of_roster_labels;

  std::map<int, bool> std_plate_compat_by_tid;
  const bool use_assoc =
      cfg_.projection_occlusion_aware &&
      (cfg_.projection_occlusion_mode == "full" || cfg_.projection_occlusion_mode == "assoc_only");
  if (use_assoc && !transforms.empty()) {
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
    for (const auto& ad : dets) {
      int x1 = std::clamp(static_cast<int>(ad.box.x1), 0, frame.cols);
      int y1 = std::clamp(static_cast<int>(ad.box.y1), 0, frame.rows);
      int x2 = std::clamp(static_cast<int>(ad.box.x2), 0, frame.cols);
      int y2 = std::clamp(static_cast<int>(ad.box.y2), 0, frame.rows);

      LightColorEvidence lev;
      if (x2 > x1 && y2 > y1) {
        lev = analyze_armor_light_color(frame(cv::Rect(x1, y1, x2 - x1, y2 - y1)), cfg_);
      }

      std::string resolved_label = ad.class_name;
      bool committed = true;
      if (cfg_.vehicle_color.enabled) {
        bool used_hold = false;
        std::tie(resolved_label, used_hold, committed) = mem_it->second.resolve(
            ad.class_name,
            lev.color,
            tr->measurement_box(),
            frame_index_,
            ad.confidence,
            lev.confidence,
            std::max(lev.red_bars, lev.blue_bars),
            lev.kind);
      }

      const bool in_roster = is_official_roster_role(resolved_label);
      if (!resolved_label.empty() && !in_roster) {
        out_of_roster_labels[resolved_label] += 1;
        ++out_of_roster_armors;
        if (committed) {
          identity_->add_out_of_roster_evidence(
              tid, resolved_label, resolved_label[0], frame_index_, timestamp);
        }
        continue;
      }
      if (!in_roster) continue;
      ++armors_in_roster;
      if (committed) {
        ++armors_color_committed;
      }

      ArmorEvidence ev;
      ev.track_id = tid;
      ev.label = resolved_label;
      ev.confidence = ad.confidence;
      ev.box = ad.box;
      ev.light_color = lev.color;
      ev.light_confidence = lev.confidence;
      ev.light_kind = lev.kind;
      ev.light_bars = std::max(lev.red_bars, lev.blue_bars);
      ev.color_committed = committed;
      const auto add_res = identity_->add_evidence(ev, frame_index_, timestamp);
      ++armors_identity_voted;
      if (add_res.accepted) {
        ++armors_identity_accepted;
      } else {
        armors_identity_rejected[add_res.reject_reason] += 1;
      }

      if (!top_armor || ad.confidence > top_armor->confidence) {
        top_armor = &ad;
      }
    }
    if (top_armor) {
      tr->last_armor_box = top_armor->box;
    } else {
      tr->last_armor_box.reset();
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
  std::map<int, ProjectionDetail> proj_by_tid;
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
      if (use_assoc) {
        if (auto cit = std_plate_compat_by_tid.find(tr->track_id);
            cit != std_plate_compat_by_tid.end() && !cit->second) {
          same_armor.reset();
        }
      }
      const auto anchor = select_projection_anchor(mbox, same_armor, acfg, frame.cols, frame.rows);
      if (anchor.source_used == "armor_bottom" || anchor.source_used == "joint_armor_car") {
        ++armors_used_for_projection;
      }
      const ProjectionDetail proj = projector_.project_image_point_detailed(
          anchor.px.x, anchor.px.y, frame.cols, frame.rows);
      anchor_by_tid[tr->track_id] = anchor;
      proj_by_tid[tr->track_id] = proj;
      if (proj.valid) {
        tr->display_measurement = proj.display_xy;
        tr->world_measurement = proj.referee_xy;
      } else {
        tr->display_measurement.reset();
        tr->world_measurement.reset();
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
  auto assignments = identity_->assign(tracks, world_positions, nullptr, &committed_colors, timestamp);

  AlgorithmFrameResult out;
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
      tout.position_cm = pos;
      tout.display_xy = tr->display_measurement;
      tout.observed_at = slot.last_measured_time;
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
    if (tr) {
      tout.car_box = tr->measurement_box();
      tout.armor_box = tr->last_armor_box;
    }
    out.targets.emplace(name, std::move(tout));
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
      cv::putText(out.annotated_camera, label_buf,
                  cv::Point(static_cast<int>(mbox.x1), std::max(18, static_cast<int>(mbox.y1) - 7)),
                  cv::FONT_HERSHEY_SIMPLEX, 0.55, col, 2);
      if (tr->last_armor_box.has_value() && tr->observed) {
        const Box& ab = *tr->last_armor_box;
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
  out.diagnostics.armors_identity_accepted = armors_identity_accepted;
  out.diagnostics.armors_identity_rejected = std::move(armors_identity_rejected);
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
