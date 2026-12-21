#include "radar/vehicle_color.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>

namespace radar {

namespace {

struct BarCandidate {
  std::vector<cv::Point> contour;
  double cx = 0.0;
  double cy = 0.0;
  double length = 0.0;
  double angle = 0.0;
  int pixels = 0;
  bool single_eligible = false;
};

struct PairResult {
  int pixels = 0;
  double geometry_score = 0.0;
  int bars = 0;
  std::string kind;
};

std::optional<PairResult> find_light_bar_pair(const cv::Mat& color_mask,
                                              int min_pixels,
                                              const RadarConfig& cfg) {
  const auto& vc = cfg.vehicle_color;
  int height = color_mask.rows;
  int width = color_mask.cols;
  if (height <= 0 || width <= 0) return std::nullopt;

  double side_ratio = std::clamp(vc.side_strip_ratio, 0.1, 0.49);
  cv::Mat side_only = cv::Mat::zeros(height, width, CV_8UC1);
  int left_end = std::max(1, static_cast<int>(std::ceil(width * side_ratio)));
  int right_start = std::min(width - 1, static_cast<int>(std::floor(width * (1.0 - side_ratio))));
  if (left_end > 0) {
    color_mask.colRange(0, left_end).copyTo(side_only.colRange(0, left_end));
  }
  if (right_start < width) {
    color_mask.colRange(right_start, width).copyTo(side_only.colRange(right_start, width));
  }

  cv::Mat kernel = cv::Mat::ones(3, 1, CV_8UC1);
  cv::Mat contour_mask;
  cv::morphologyEx(side_only, contour_mask, cv::MORPH_CLOSE, kernel);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(contour_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  std::vector<BarCandidate> left_bars, right_bars;
  int per_bar_pixels = std::max(1, static_cast<int>(std::ceil(min_pixels / 2.0)));

  for (const auto& contour : contours) {
    cv::Mat comp_mask = cv::Mat::zeros(height, width, CV_8UC1);
    cv::drawContours(comp_mask, std::vector<std::vector<cv::Point>>{contour}, -1, 255, cv::FILLED);
    cv::Mat overlap;
    cv::bitwise_and(comp_mask, side_only, overlap);
    int pixels = cv::countNonZero(overlap);
    if (pixels < per_bar_pixels) continue;

    cv::RotatedRect rr = cv::minAreaRect(contour);
    double rw = rr.size.width;
    double rh = rr.size.height;
    double long_side = std::max(rw, rh);
    double short_side = std::max(std::min(rw, rh), 1.0);
    if (long_side < height * vc.bar_min_height_ratio) continue;

    double aspect_ratio = long_side / short_side;
    bool standard_bar = aspect_ratio >= vc.bar_min_aspect_ratio;
    bool compact_bar = vc.allow_compact_light_pair &&
                       height <= std::max(1, vc.compact_pair_max_armor_height) &&
                       aspect_ratio >= std::max(1.0, vc.compact_pair_min_aspect_ratio);
    if (!standard_bar && !compact_bar) continue;

    double long_angle = (rw >= rh) ? rr.angle : (rr.angle + 90.0);
    long_angle = std::fmod(std::fmod(long_angle, 180.0) + 180.0, 180.0);

    BarCandidate bar{contour, rr.center.x, rr.center.y, long_side, long_angle, pixels, standard_bar};
    if (rr.center.x <= width * side_ratio) {
      left_bars.push_back(std::move(bar));
    } else if (rr.center.x >= width * (1.0 - side_ratio)) {
      right_bars.push_back(std::move(bar));
    }
  }

  const BarCandidate* best_left = nullptr;
  const BarCandidate* best_right = nullptr;
  double best_score = -1.0;

  for (const auto& lb : left_bars) {
    for (const auto& rb : right_bars) {
      double lmax = std::max(lb.length, rb.length);
      double lmin = std::min(lb.length, rb.length);
      double height_sim = (lmax > 0.0) ? (lmin / lmax) : 0.0;
      if (height_sim < vc.bar_min_height_similarity) continue;

      double y_off = std::abs(lb.cy - rb.cy) / std::max(lmax, 1.0);
      if (y_off > vc.bar_max_y_offset_ratio) continue;

      bool compact_cand = (vc.allow_compact_light_pair && height <= std::max(1, vc.compact_pair_max_armor_height)) ||
                          !(lb.single_eligible && rb.single_eligible);
      double angle_diff = std::abs(lb.angle - rb.angle);
      angle_diff = std::min(angle_diff, 180.0 - angle_diff);
      if (!compact_cand && angle_diff > vc.bar_max_angle_difference) continue;

      double angle_score = compact_cand
                               ? 1.0
                               : std::max(0.0, 1.0 - angle_diff / std::max(vc.bar_max_angle_difference, 1.0));
      double score = height_sim * std::max(0.0, 1.0 - y_off) * (0.5 + 0.5 * angle_score);
      if (score > best_score) {
        best_score = score;
        best_left = &lb;
        best_right = &rb;
      }
    }
  }

  if (best_left == nullptr || best_right == nullptr) {
    if (!vc.allow_single_light_bar) return std::nullopt;
    bool compact_size = vc.allow_compact_light_pair && height <= std::max(1, vc.compact_pair_max_armor_height);
    const BarCandidate* best_single = nullptr;
    auto check_list = [&](const std::vector<BarCandidate>& list) {
      for (const auto& b : list) {
        if (!b.single_eligible || compact_size) continue;
        if (!best_single || std::tie(b.pixels, b.length) > std::tie(best_single->pixels, best_single->length)) {
          best_single = &b;
        }
      }
    };
    check_list(left_bars);
    check_list(right_bars);
    if (!best_single) return std::nullopt;
    return PairResult{best_single->pixels, std::clamp(vc.single_bar_confidence_scale, 0.0, 1.0), 1, "single"};
  }

  cv::Mat pair_mask = cv::Mat::zeros(height, width, CV_8UC1);
  cv::drawContours(pair_mask, std::vector<std::vector<cv::Point>>{best_left->contour, best_right->contour}, -1, 255, cv::FILLED);
  cv::Mat pair_overlap;
  cv::bitwise_and(pair_mask, side_only, pair_overlap);
  int pixels = cv::countNonZero(pair_overlap);
  bool compact_pair = (vc.allow_compact_light_pair && height <= std::max(1, vc.compact_pair_max_armor_height)) ||
                      !(best_left->single_eligible && best_right->single_eligible);
  if (compact_pair) {
    best_score *= std::clamp(vc.compact_pair_confidence_scale, 0.0, 1.0);
  }
  return PairResult{pixels, best_score, 2, compact_pair ? "compact_pair" : "pair"};
}

double box_iou_raw(const Box& a, const Box& b) {
  double left = std::max(a.x1, b.x1);
  double top = std::max(a.y1, b.y1);
  double right = std::min(a.x2, b.x2);
  double bottom = std::min(a.y2, b.y2);
  double inter = std::max(0.0, right - left) * std::max(0.0, bottom - top);
  double a_area = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  double b_area = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  double uni = a_area + b_area - inter;
  return (uni > 0.0) ? (inter / uni) : 0.0;
}

std::string extract_label_number(const std::string& label) {
  size_t end = label.size();
  while (end > 0 && std::isdigit(static_cast<unsigned char>(label[end - 1]))) {
    --end;
  }
  return label.substr(end);
}

char extract_label_color(const std::string& label) {
  if (label.empty()) return '\0';
  char c = static_cast<char>(std::toupper(static_cast<unsigned char>(label[0])));
  return (c == 'R' || c == 'B') ? c : '\0';
}

}  // namespace

LightColorEvidence analyze_armor_light_color(const cv::Mat& armor_image, const RadarConfig& cfg) {
  LightColorEvidence ev;
  if (armor_image.empty()) return ev;

  const auto& vc = cfg.vehicle_color;
  cv::Mat hsv;
  cv::cvtColor(armor_image, hsv, cv::COLOR_BGR2HSV);

  cv::Mat red_mask = cv::Mat::zeros(hsv.rows, hsv.cols, CV_8UC1);
  cv::Mat blue_mask = cv::Mat::zeros(hsv.rows, hsv.cols, CV_8UC1);

  int ymin = std::clamp(vc.yellow_hue_min, 0, 179);
  int ymax = std::clamp(vc.yellow_hue_max, 0, 179);
  if (ymin > ymax) std::swap(ymin, ymax);

  for (int y = 0; y < hsv.rows; ++y) {
    const cv::Vec3b* hrow = hsv.ptr<cv::Vec3b>(y);
    uint8_t* rrow = red_mask.ptr<uint8_t>(y);
    uint8_t* brow = blue_mask.ptr<uint8_t>(y);
    for (int x = 0; x < hsv.cols; ++x) {
      int h = hrow[x][0];
      int s = hrow[x][1];
      int v = hrow[x][2];
      if (s < vc.min_saturation || v < vc.min_value) continue;
      bool is_red = (h <= 15 || h >= 165);
      if (vc.yellow_as_red && h >= ymin && h <= ymax) is_red = true;
      if (is_red) rrow[x] = 255;
      if (h >= 90 && h <= 140) brow[x] = 255;
    }
  }

  int required = std::max(1, vc.min_pixels);
  std::optional<PairResult> red_pair, blue_pair;
  int red_count = 0, blue_count = 0;
  double red_geom = 1.0, blue_geom = 1.0;

  if (vc.require_light_bar_pair) {
    red_pair = find_light_bar_pair(red_mask, required, cfg);
    blue_pair = find_light_bar_pair(blue_mask, required, cfg);
    red_count = red_pair ? red_pair->pixels : 0;
    blue_count = blue_pair ? blue_pair->pixels : 0;
    red_geom = red_pair ? red_pair->geometry_score : 0.0;
    blue_geom = blue_pair ? blue_pair->geometry_score : 0.0;
    ev.red_bars = red_pair ? red_pair->bars : 0;
    ev.blue_bars = blue_pair ? blue_pair->bars : 0;
  } else {
    red_count = cv::countNonZero(red_mask);
    blue_count = cv::countNonZero(blue_mask);
  }

  ev.red_pixels = red_count;
  ev.blue_pixels = blue_count;
  double ratio = std::max(1.0, vc.dominance_ratio);
  if (red_count < required && blue_count < required) return ev;

  double geom = 0.0;
  int dominant = 0;
  std::optional<PairResult> selected;
  if (red_count >= required && red_count >= blue_count * ratio) {
    ev.color = 'R';
    dominant = red_count;
    geom = red_geom;
    selected = red_pair;
  } else if (blue_count >= required && blue_count >= red_count * ratio) {
    ev.color = 'B';
    dominant = blue_count;
    geom = blue_geom;
    selected = blue_pair;
  } else {
    return ev;
  }

  int total = red_count + blue_count;
  double purity = (total > 0) ? (static_cast<double>(dominant) / total) : 0.0;
  double support = std::min(1.0, static_cast<double>(dominant) / static_cast<double>(required * 3));
  ev.confidence = purity * (0.5 + 0.5 * support) * geom;
  if (vc.require_light_bar_pair) {
    ev.kind = selected ? (selected->kind.empty() ? "single" : selected->kind) : "";
  } else {
    ev.kind = "pixels";
  }
  return ev;
}

VehicleColorMemory::VehicleColorMemory(const RadarConfig& cfg)
    : max_center_distance_(cfg.vehicle_color.max_center_distance),
      max_size_change_ratio_(cfg.vehicle_color.max_size_change_ratio),
      min_box_iou_(std::clamp(cfg.vehicle_color.min_box_iou, 0.0, 1.0)),
      max_missed_frames_(std::max(0, cfg.vehicle_color.max_missed_frames)),
      confirmation_count_(std::max(1, cfg.vehicle_color.confirmation_count)),
      switch_confirmation_count_(std::max(1, cfg.vehicle_color.switch_confirmation_count)),
      single_bar_confirmation_count_(std::max(1, cfg.vehicle_color.single_bar_confirmation_count)),
      compact_pair_confirmation_count_(std::max(1, cfg.vehicle_color.compact_pair_confirmation_count)),
      compact_pair_window_enabled_(cfg.vehicle_color.compact_pair_window_enabled),
      compact_pair_window_frames_(std::max(1, cfg.vehicle_color.compact_pair_window_frames)),
      compact_pair_window_min_hits_(std::max(1, cfg.vehicle_color.compact_pair_window_min_hits)),
      compact_pair_window_require_model_agreement_(cfg.vehicle_color.compact_pair_window_require_model_agreement),
      model_only_confirmation_count_(std::max(1, cfg.vehicle_color.model_only_confirmation_count)),
      model_only_min_confidence_(std::clamp(cfg.vehicle_color.model_only_min_confidence, 0.0, 1.0)),
      model_only_max_conflicting_light_confidence_(
          std::clamp(cfg.vehicle_color.model_only_max_conflicting_light_confidence, 0.0, 1.0)),
      require_model_agreement_(cfg.vehicle_color.require_model_agreement) {}

VehicleColorMemory::TrackEntry* VehicleColorMemory::find_track(double cx, double cy, double w, double h,
                                                               const Box& box, const std::string& number,
                                                               int current_frame) {
  tracks_.erase(
      std::remove_if(tracks_.begin(), tracks_.end(),
                     [&](const TrackEntry& t) {
                       const int keep = (compact_pair_window_enabled_ && t.committed_color == '\0' &&
                                         !t.compact_window.empty())
                                            ? std::max(max_missed_frames_, compact_pair_window_frames_)
                                            : max_missed_frames_;
                       return current_frame - t.last_seen_frame > keep;
                     }),
      tracks_.end());

  double max_d2 = max_center_distance_ * max_center_distance_;
  TrackEntry* best = nullptr;
  double best_iou = -1.0;
  double best_d2 = max_d2;

  for (auto& t : tracks_) {
    if (t.updated_frame == current_frame) continue;
    if (t.number != number) continue;
    int gap = current_frame - t.last_seen_frame;
    const int keep = (compact_pair_window_enabled_ && t.committed_color == '\0' &&
                      !t.compact_window.empty())
                         ? std::max(max_missed_frames_, compact_pair_window_frames_)
                         : max_missed_frames_;
    if (gap <= 0 || gap > keep) continue;
    if (t.w <= 1.0 || t.h <= 1.0) continue;
    if (std::abs(w - t.w) / t.w > max_size_change_ratio_) continue;
    if (std::abs(h - t.h) / t.h > max_size_change_ratio_) continue;
    double dx = cx - t.cx;
    double dy = cy - t.cy;
    double d2 = dx * dx + dy * dy;
    if (d2 > max_d2) continue;
    double iou = box_iou_raw(box, t.box);
    if (iou < min_box_iou_) continue;
    if (!best || iou > best_iou || (iou == best_iou && d2 < best_d2)) {
      best = &t;
      best_iou = iou;
      best_d2 = d2;
    }
  }
  return best;
}

std::tuple<std::string, bool, bool> VehicleColorMemory::resolve(const std::string& model_label,
                                                                char detected_color,
                                                                const Box& car_box,
                                                                int current_frame,
                                                                double model_confidence,
                                                                double detected_confidence,
                                                                int detected_bars,
                                                                const std::string& detected_kind) {
  std::string number = extract_label_number(model_label);
  if (number.empty()) {
    return {model_label, false, false};
  }

  double cx = car_box.cx();
  double cy = car_box.cy();
  double w = car_box.width();
  double h = car_box.height();
  TrackEntry* track = find_track(cx, cy, w, h, car_box, number, current_frame);

  char raw_light = static_cast<char>(std::toupper(static_cast<unsigned char>(detected_color)));
  if (raw_light != 'R' && raw_light != 'B') raw_light = '\0';
  char model_color = extract_label_color(model_label);
  double mconf = std::clamp(model_confidence, 0.0, 1.0);
  double lconf = std::clamp(detected_confidence, 0.0, 1.0);

  if (!track) {
    TrackEntry entry;
    entry.number = number;
    entry.fallback_color = model_color;
    entry.fallback_confidence = mconf;
    tracks_.push_back(std::move(entry));
    track = &tracks_.back();
  }

  std::string kind = detected_kind;
  for (auto& c : kind) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (kind.empty()) {
    kind = (detected_bars == 1) ? "single" : "pair";
  }

  char reliable = raw_light;
  if (require_model_agreement_ && reliable != '\0' && model_color != '\0' && reliable != model_color) {
    reliable = '\0';
  }

  bool weak_light = (raw_light == '\0' || lconf <= model_only_max_conflicting_light_confidence_);
  if (reliable == '\0' && track->committed_color == '\0' && model_color != '\0' &&
      mconf >= model_only_min_confidence_ && weak_light) {
    reliable = model_color;
    kind = "model_only";
  }

  if (track->committed_color == '\0') {
    track->fallback_color = model_color;
    track->fallback_confidence = mconf;
    if ((raw_light == 'R' || raw_light == 'B') && lconf > track->fallback_confidence) {
      track->fallback_color = raw_light;
      track->fallback_confidence = lconf;
    }
  }

  const bool use_compact_window =
      compact_pair_window_enabled_ && kind == "compact_pair" && track->committed_color == '\0';
  if (use_compact_window) {
    // Prune expired votes outside compact_pair_window_frames_.
    track->compact_window.erase(
        std::remove_if(track->compact_window.begin(), track->compact_window.end(),
                       [&](const std::pair<int, char>& e) {
                         return (current_frame - e.first) > compact_pair_window_frames_;
                       }),
        track->compact_window.end());
    track->candidate_color = '\0';
    track->candidate_count = 0;
    track->candidate_required_count = 0;
    if (raw_light == 'R' || raw_light == 'B') {
      const bool agree_ok =
          !compact_pair_window_require_model_agreement_ ||
          (model_color == '\0') || (raw_light == model_color);
      if (!agree_ok) {
        track->compact_window.clear();
      } else {
        bool color_conflict = false;
        for (const auto& [wf, wc] : track->compact_window) {
          (void)wf;
          if (wc != raw_light) {
            color_conflict = true;
            break;
          }
        }
        if (color_conflict) {
          track->compact_window.clear();
        } else {
          bool already_seen = false;
          for (const auto& [wf, wc] : track->compact_window) {
            (void)wc;
            if (wf == current_frame) {
              already_seen = true;
              break;
            }
          }
          if (!already_seen) {
            track->compact_window.emplace_back(current_frame, raw_light);
          }
          if (static_cast<int>(track->compact_window.size()) >= compact_pair_window_min_hits_) {
            track->committed_color = raw_light;
            track->compact_window.clear();
          }
        }
      }
    }
  } else if (reliable == '\0' || track->committed_color == reliable) {
    track->candidate_color = '\0';
    track->candidate_count = 0;
    track->candidate_required_count = 0;
  } else {
    if (compact_pair_window_enabled_ && raw_light != '\0' && !track->compact_window.empty() &&
        track->compact_window.back().second != raw_light) {
      track->compact_window.clear();
    }
    int ev_req = confirmation_count_;
    if (kind == "model_only") ev_req = model_only_confirmation_count_;
    else if (kind == "compact_pair") ev_req = compact_pair_confirmation_count_;
    else if (detected_bars == 1) ev_req = single_bar_confirmation_count_;

    int req_count = (track->committed_color == '\0') ? ev_req : std::max(switch_confirmation_count_, ev_req);
    if (track->candidate_color == reliable) {
      track->candidate_count += 1;
      track->candidate_required_count = std::max(track->candidate_required_count, req_count);
    } else {
      track->candidate_color = reliable;
      track->candidate_count = 1;
      track->candidate_required_count = req_count;
    }
    if (track->candidate_count >= track->candidate_required_count) {
      track->committed_color = reliable;
      track->candidate_color = '\0';
      track->candidate_count = 0;
      track->candidate_required_count = 0;
    }
  }

  char resolved = '\0';
  bool used_hold = false;
  if (track->committed_color != '\0') {
    resolved = track->committed_color;
    used_hold = (raw_light != resolved);
  } else {
    resolved = (track->fallback_color != '\0') ? track->fallback_color
                                               : ((model_color != '\0') ? model_color : reliable);
  }

  track->cx = cx;
  track->cy = cy;
  track->w = w;
  track->h = h;
  track->box = car_box;
  track->last_seen_frame = current_frame;
  track->updated_frame = current_frame;

  if (track->committed_color != '\0') {
    sticky_committed_color_ = track->committed_color;
  }
  std::string out_label = (resolved != '\0') ? (std::string(1, resolved) + number) : model_label;
  return {out_label, used_hold, track->committed_color != '\0'};
}

}  // namespace radar
