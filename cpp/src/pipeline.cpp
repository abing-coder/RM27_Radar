#include "radar/pipeline.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>

namespace radar {

namespace {

std::vector<std::string> filter_robot_class_names(const std::vector<std::string>& raw) {
  std::vector<std::string> out;
  for (const auto& s : raw) {
    if (s.size() == 2 && (s[0] == 'R' || s[0] == 'B') && s[1] >= '1' && s[1] <= '7') {
      out.push_back(s);
    }
  }
  return out;
}

}  // namespace

RadarVisionPipeline::RadarVisionPipeline(const RadarConfig& cfg)
    : cfg_(cfg),
      car_detector_(cfg.car_model, cfg.car_img_w, cfg.car_img_h, cfg.openvino_device, "yaml/car.yaml"),
      armor_detector_(cfg.armor_batch_model, cfg.armor_roi.size, cfg.openvino_device, 16, "yaml/armor.yaml"),
      projector_(cfg),
      tracker_(cfg.vehicle_tracker.high_confidence,
               cfg.vehicle_tracker.low_confidence,
               cfg.vehicle_tracker.confirm_hits,
               cfg.vehicle_tracker.remove_seconds) {
  auto names = filter_robot_class_names(armor_detector_.class_names());
  identity_ = std::make_unique<IdentityManager>(
      names,
      cfg.identity.decay,
      cfg.identity.min_confidence,
      cfg.identity.min_margin,
      cfg.identity.confirm_hits,
      cfg.identity.switch_hits);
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

AlgorithmFrameResult RadarVisionPipeline::process(const cv::Mat& frame, double timestamp) {
  using Clock = std::chrono::steady_clock;
  auto t_start = Clock::now();
  frame_index_ += 1;

  auto car_dets = car_detector_.detect(
      frame,
      static_cast<float>(cfg_.vehicle_tracker.low_confidence),
      0.50f,
      14);
  auto t_car = Clock::now();

  std::vector<VehicleTrack*> tracks = tracker_.update(car_dets, timestamp);

  std::vector<std::pair<int, Box>> observed_boxes;
  for (VehicleTrack* tr : tracks) {
    tr->last_armor_box.reset();
    if (!tr->observed) continue;
    Box mbox = tr->measurement_box();
    double px = 0.5 * (mbox.x1 + mbox.x2);
    double py = mbox.y1 + (mbox.y2 - mbox.y1) * cfg_.car_y_ratio;
    Point2d projected = projector_.project_image_point(px, py, frame.cols, frame.rows);
    auto [display, referee] = projector_.convert_map_point(projected);
    tr->display_measurement = display;
    tr->world_measurement = referee;
    observed_boxes.emplace_back(tr->track_id, mbox);
  }

  std::vector<RoiTransform> transforms;
  auto armor_dets = armor_detector_.detect_rois_async(
      frame,
      observed_boxes,
      static_cast<float>(cfg_.armor_roi.margin_ratio),
      static_cast<float>(cfg_.armor_conf_threshold),
      0.20f,
      8,
      transforms);
  auto t_armor = Clock::now();

  std::map<int, VehicleTrack*> track_by_id;
  std::vector<int> confirmed_ids;
  for (VehicleTrack* tr : tracks) {
    track_by_id[tr->track_id] = tr;
    if (tr->state == TrackState::CONFIRMED) confirmed_ids.push_back(tr->track_id);
  }

  identity_->begin_frame(confirmed_ids);
  int total_armors = 0;

  for (size_t i = 0; i < transforms.size(); ++i) {
    int tid = transforms[i].track_id;
    VehicleTrack* tr = track_by_id[tid];
    auto& dets = armor_dets[i];
    if (static_cast<int>(dets.size()) > cfg_.armor_roi.top_k) {
      dets.resize(cfg_.armor_roi.top_k);
    }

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
      identity_->add_evidence(ev);
      ++total_armors;

      if (committed && !resolved_label.empty()) {
        char c = static_cast<char>(std::toupper(static_cast<unsigned char>(resolved_label[0])));
        if (c == 'R' || c == 'B') {
          tr->camp_color = c;
          tr->camp_candidate = '\0';
          tr->camp_hits = 0;
        }
      }

      if (!top_armor || ad.confidence > top_armor->confidence) {
        top_armor = &ad;
      }
    }
    if (top_armor) {
      tr->last_armor_box = top_armor->box;
    }
  }

  for (VehicleTrack* tr : tracks) {
    if (!tr->observed || tr->confidence < cfg_.vehicle_tracker.high_confidence) continue;
    Box mbox = tr->measurement_box();
    int cx1 = std::clamp(static_cast<int>(mbox.x1), 0, frame.cols);
    int cy1 = std::clamp(static_cast<int>(mbox.y1), 0, frame.rows);
    int cx2 = std::clamp(static_cast<int>(mbox.x2), 0, frame.cols);
    int cy2 = std::clamp(static_cast<int>(mbox.y2), 0, frame.rows);
    if (cx2 <= cx1 || cy2 <= cy1) continue;

    char roi_camp = analyze_vehicle_roi_camp_color(
        frame(cv::Rect(cx1, cy1, cx2 - cx1, cy2 - cy1)), cfg_);
    if (roi_camp == 'R' || roi_camp == 'B') {
      if (tr->camp_color == roi_camp) {
        tr->camp_candidate = '\0';
        tr->camp_hits = 0;
      } else {
        if (tr->camp_candidate == roi_camp) {
          tr->camp_hits += 1;
        } else {
          tr->camp_candidate = roi_camp;
          tr->camp_hits = 1;
        }
        int req = (tr->camp_color == '\0') ? 2 : 5;
        if (tr->camp_hits >= req) {
          tr->camp_color = roi_camp;
          tr->camp_candidate = '\0';
          tr->camp_hits = 0;
        }
      }
    }
  }

  std::map<int, Point2d> world_positions;
  for (VehicleTrack* tr : tracks) {
    if (tr->world_measurement.has_value()) {
      world_positions[tr->track_id] = *tr->world_measurement;
    }
  }
  auto assignments = identity_->assign(tracks, world_positions);

  AlgorithmFrameResult out;
  for (auto& [name, slot] : identity_->slots()) {
    TargetOutput tout;
    tout.name = name;
    tout.confidence = slot.confidence;
    tout.track_id = slot.track_id;

    VehicleTrack* tr = nullptr;
    if (auto ait = assignments.find(name); ait != assignments.end()) tr = ait->second;
    bool measured = (tr != nullptr && tr->observed && tr->world_measurement.has_value());

    if (measured) {
      Point2d pos = slot.world_filter.update(*tr->world_measurement, timestamp);
      slot.last_measured_time = timestamp;
      slot.last_display_xy = tr->display_measurement;
      slot.guess_index.reset();
      slot.guess_started_at.reset();
      if (auto git = blind_progress_.find(name); git != blind_progress_.end()) {
        slot.blind_last_progress = git->second;
      } else {
        slot.blind_last_progress = 0.0;
      }
      tout.state = TargetState::MEASURED;
      tout.position_cm = pos;
      tout.display_xy = tr->display_measurement;
    } else if (slot.world_filter.initialized() && slot.last_measured_time.has_value()) {
      auto predicted = slot.world_filter.predict(timestamp);
      double age = timestamp - *slot.last_measured_time;
      if (age <= cfg_.lost_predict_seconds) {
        tout.state = TargetState::OCCLUSION_HOLD;
        tout.position_cm = predicted;
        if (predicted.has_value()) tout.display_xy = display_from_referee(*predicted);
      } else {
        auto bp = blind_point(name, timestamp);
        tout.position_cm = bp;
        tout.state = bp.has_value() ? TargetState::BLIND_PREDICTION : TargetState::MISSING;
        if (bp.has_value()) tout.display_xy = display_from_referee(*bp);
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

  // Build track -> assigned robot ID map before collecting unnumbered camp-only targets
  std::map<int, std::string> names_by_track;
  for (const auto& [name, tr] : assignments) {
    names_by_track[tr->track_id] = name;
  }

  for (VehicleTrack* tr : tracks) {
    if (names_by_track.count(tr->track_id)) continue;
    if (tr->state != TrackState::CONFIRMED || !tr->observed) continue;
    if (!tr->world_measurement.has_value() || !tr->display_measurement.has_value()) continue;
    if (tr->confidence < cfg_.vehicle_tracker.high_confidence) continue;
    if (tr->camp_color != 'R' && tr->camp_color != 'B') continue;
    UnidentifiedTarget ut;
    ut.track_id = tr->track_id;
    ut.camp = tr->camp_color;
    ut.position_cm = *tr->world_measurement;
    ut.display_xy = *tr->display_measurement;
    ut.confidence = tr->confidence;
    ut.car_box = tr->measurement_box();
    out.unidentified_targets.push_back(std::move(ut));
  }

  // Render camera & map overlays
  out.annotated_camera = frame.clone();

  int visible_tracks = 0;
  for (VehicleTrack* tr : tracks) {
    if (tr->state == TrackState::CONFIRMED && tr->observed) ++visible_tracks;
    if (tr->state == TrackState::TENTATIVE && !cfg_.vehicle_tracker.draw_tentative) continue;
    if (tr->state == TrackState::LOST && !cfg_.vehicle_tracker.draw_lost) continue;
    Box mbox = tr->measurement_box();
    cv::Scalar col = tr->observed ? cv::Scalar(30, 210, 30) : cv::Scalar(0, 170, 255);
    cv::rectangle(out.annotated_camera,
                  cv::Point(static_cast<int>(mbox.x1), static_cast<int>(mbox.y1)),
                  cv::Point(static_cast<int>(mbox.x2), static_cast<int>(mbox.y2)),
                  col, 2);
    std::string id_str = "UNKNOWN";
    if (names_by_track.count(tr->track_id)) {
      id_str = names_by_track[tr->track_id];
    } else if ((tr->camp_color == 'R' || tr->camp_color == 'B') &&
               tr->confidence >= cfg_.vehicle_tracker.high_confidence) {
      id_str = std::string(1, tr->camp_color) + "?";
    }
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

  for (const auto& ut : out.unidentified_targets) {
    cv::Scalar col = (ut.camp == 'R') ? cv::Scalar(60, 80, 255) : cv::Scalar(255, 210, 60);
    cv::Point pt(static_cast<int>(ut.display_xy.x), static_cast<int>(ut.display_xy.y));
    cv::circle(out.annotated_map, pt, 18, col, 6);
    cv::circle(out.annotated_map, pt, 5, col, -1);
    std::string tag = std::string(1, ut.camp) + "?";
    cv::putText(out.annotated_map, tag, cv::Point(pt.x - 5, pt.y + 5),
                cv::FONT_HERSHEY_SIMPLEX, 2.2, cv::Scalar(235, 235, 235), 4);
    char pos_buf[96];
    std::snprintf(pos_buf, sizeof(pos_buf), "(%d,%d) T%d",
                  static_cast<int>(ut.position_cm.x),
                  static_cast<int>(ut.position_cm.y),
                  ut.track_id);
    cv::putText(out.annotated_map, pos_buf, cv::Point(pt.x - 100, pt.y + 55),
                cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(220, 220, 220), 2);
  }

  auto t_end = Clock::now();
  out.diagnostics.vehicle_detections = static_cast<int>(car_dets.size());
  out.diagnostics.active_tracks = static_cast<int>(tracks.size());
  out.diagnostics.visible_tracks = visible_tracks;
  out.diagnostics.armor_detections = total_armors;
  out.diagnostics.car_ms = std::chrono::duration<double, std::milli>(t_car - t_start).count();
  out.diagnostics.armor_ms = std::chrono::duration<double, std::milli>(t_armor - t_car).count();
  out.diagnostics.post_ms = std::chrono::duration<double, std::milli>(t_end - t_armor).count();
  out.diagnostics.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return out;
}

}  // namespace radar
