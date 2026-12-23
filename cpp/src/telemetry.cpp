#include "radar/telemetry.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <iostream>

#ifdef RADAR_HAS_ROS2
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#endif

namespace radar {

namespace {

double unix_seconds() {
  return std::chrono::duration<double>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}

nlohmann::json build_robots_json(const AlgorithmFrameResult& result, double source_time) {
  nlohmann::json robots = nlohmann::json::object();
  const char* prefixes[] = {"R", "B"};
  const char* roles[] = {"1", "2", "3", "4", "6", "7"};

  for (const char* prefix : prefixes) {
    for (const char* role : roles) {
      std::string name = std::string(prefix) + role;
      int x = 0, y = 0;
      bool valid = false;
      std::string state = "missing";
      double conf = 0.0;

      const bool reserved_role = is_reserved_telemetry_role(name);
      const bool official_role = is_official_roster_role(name);
      if (!reserved_role && official_role) {
        if (auto it = result.targets.find(name); it != result.targets.end()) {
          const auto& t = it->second;
          if (t.valid() && t.position_cm.has_value() &&
              std::isfinite(t.position_cm->x) && std::isfinite(t.position_cm->y)) {
            int px = static_cast<int>(std::llround(t.position_cm->x));
            int py = static_cast<int>(std::llround(t.position_cm->y));
            if ((px != 0 || py != 0) && px >= 0 && px <= 2800 && py >= 0 && py <= 1500) {
              x = px;
              y = py;
              valid = true;
              state = target_state_str(t.state);
              conf = std::isfinite(t.confidence) ? t.confidence : 0.0;
            }
          }
        }
      }

      nlohmann::json entry = {
          {"position_cm", {{"x", x}, {"y", y}}},
          {"valid", valid},
          {"state", state},
          {"confidence", (valid && state == "measured") ? nlohmann::json(conf) : nlohmann::json(nullptr)},
          {"observed_at", valid ? nlohmann::json(source_time) : nlohmann::json(nullptr)},
      };
      robots[name] = std::move(entry);
    }
  }
  return robots;
}

}  // namespace

std::map<std::string, int> count_serialization_blocked_targets(const AlgorithmFrameResult& result) {
  std::map<std::string, int> blocked;
  for (const auto& [name, t] : result.targets) {
    if (!t.valid()) continue;
    if (!is_official_roster_role(name) || is_reserved_telemetry_role(name)) {
      blocked[name] += 1;
      continue;
    }
    if (!t.position_cm.has_value() ||
        !std::isfinite(t.position_cm->x) || !std::isfinite(t.position_cm->y)) {
      blocked[name + ":non_finite"] += 1;
      continue;
    }
    int px = static_cast<int>(std::llround(t.position_cm->x));
    int py = static_cast<int>(std::llround(t.position_cm->y));
    if ((px == 0 && py == 0) || px < 0 || px > 2800 || py < 0 || py > 1500) {
      blocked[name + ":oob_or_zero"] += 1;
    }
  }
  return blocked;
}

std::string build_telemetry_json(const RadarConfig& cfg,
                                 const AlgorithmFrameResult& result,
                                 double fps,
                                 double inference_ms,
                                 double source_time) {
  nlohmann::json payload = {
      {"schema", "uprising.radar.telemetry.v1"},
      {"source_time", source_time},
      {"side", (cfg.side == 'R') ? "red" : "blue"},
      {"vision", {
          {"camera_ready", true},
          {"model_ready", true},
          {"fps", std::round(fps * 100.0) / 100.0},
          {"processing_fps", std::round(fps * 100.0) / 100.0},
          {"camera_fps", nullptr},
          {"inference_ms", std::round(inference_ms * 100.0) / 100.0},
          {"filter_type", "cpp_tracker"},
      }},
      {"robots", build_robots_json(result, source_time)},
  };
  return payload.dump();
}

std::string build_sim_eval_json(const RadarConfig& cfg,
                                const AlgorithmFrameResult& result,
                                const SimEvalFrameInfo& info) {
  nlohmann::json payload = {
      {"schema", "uprising.radar.sim_eval.v1"},
      {"run_id", cfg.sim_run_id},
      {"side", (cfg.side == 'R') ? "red" : "blue"},
      {"sim_epoch", info.sim_epoch},
      {"rx_seq", info.meta.rx_seq},
      {"proc_seq", info.meta.proc_seq},
      {"has_image_stamp", info.meta.has_image_stamp},
      {"image_stamp_ns",
       info.meta.has_image_stamp ? nlohmann::json(info.meta.image_stamp_ns)
                                 : nlohmann::json(nullptr)},
      {"rx_mono_s", info.meta.rx_mono_sec},
      {"rx_sim_stamp_ns",
       info.meta.rx_sim_stamp_ns >= 0 ? nlohmann::json(info.meta.rx_sim_stamp_ns)
                                      : nlohmann::json(nullptr)},
      {"proc_start_mono_s", info.proc_start_mono_sec},
      {"proc_start_sim_stamp_ns",
       info.proc_start_sim_stamp_ns >= 0 ? nlohmann::json(info.proc_start_sim_stamp_ns)
                                         : nlohmann::json(nullptr)},
      {"decode_wall_ms", std::round(info.meta.decode_wall_ms * 100.0) / 100.0},
      {"diag_write_wall_ms", std::round(info.diag_write_wall_ms * 100.0) / 100.0},
      {"clock_hz_est", std::round(info.meta.clock_hz_est * 100.0) / 100.0},
      {"clock_msg_count", info.meta.clock_msg_count},
      {"proc_done_mono_s", info.proc_done_mono_sec},
      {"infer_ms", std::round(info.inference_ms * 100.0) / 100.0},
      {"infer_unit", "ms"},
      {"fps", std::round(info.fps * 100.0) / 100.0},
      {"source_time", info.source_time},
      {"avail_sim_stamp_ns",
       info.has_avail_sim_stamp ? nlohmann::json(info.avail_sim_stamp_ns)
                                : nlohmann::json(nullptr)},
      {"avail_sim_epoch",
       (info.has_avail_sim_stamp || info.avail_sim_epoch > 0)
           ? nlohmann::json(info.avail_sim_epoch > 0 ? info.avail_sim_epoch : info.sim_epoch)
           : nlohmann::json(nullptr)},
      {"avail_time_source", info.avail_time_source.empty() ? "none" : info.avail_time_source},
      {"robots", build_robots_json(result, info.source_time)},
  };
  return payload.dump();
}

struct TelemetryPublisher::Impl {
#ifdef RADAR_HAS_ROS2
  rclcpp::Node::SharedPtr node;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr sim_eval_pub;
  bool owns_init = false;
#endif
};

TelemetryPublisher::TelemetryPublisher(const RadarConfig& cfg)
    : cfg_(cfg),
      min_interval_sec_(1.0 / std::clamp(cfg.telemetry_rate_hz, 1.0, 30.0)),
      impl_(new Impl()) {
#ifdef RADAR_HAS_ROS2
  const bool need_v1 = (cfg_.referee_transport == "radio_ros");
  const bool need_sim_eval = !cfg_.sim_eval_topic.empty();
  if (need_v1 || need_sim_eval) {
    try {
      if (!rclcpp::ok()) {
        int argc = 0;
        rclcpp::init(argc, nullptr);
        impl_->owns_init = true;
      }
      impl_->node = rclcpp::Node::make_shared("uprising_vision_radar_cpp");
      if (need_v1) {
        impl_->pub = impl_->node->create_publisher<std_msgs::msg::String>(
            "/rm_radar_algorithm/telemetry", 10);
        std::cout << "[ROS2] Publishing telemetry on /rm_radar_algorithm/telemetry\n";
      }
      if (need_sim_eval) {
        auto qos = rclcpp::QoS(rclcpp::KeepLast(50)).reliable();
        impl_->sim_eval_pub = impl_->node->create_publisher<std_msgs::msg::String>(
            cfg_.sim_eval_topic, qos);
        std::cout << "[ROS2] Publishing sim eval frames on " << cfg_.sim_eval_topic
                  << " (run_id=" << (cfg_.sim_run_id.empty() ? "default" : cfg_.sim_run_id) << ")\n";
      }
    } catch (const std::exception& e) {
      std::cerr << "[ROS2] Disabled: " << e.what() << "\n";
      impl_->node.reset();
      impl_->pub.reset();
      impl_->sim_eval_pub.reset();
    }
  }
#endif
}

TelemetryPublisher::~TelemetryPublisher() {
#ifdef RADAR_HAS_ROS2
  impl_->sim_eval_pub.reset();
  impl_->pub.reset();
  impl_->node.reset();
  if (impl_->owns_init && rclcpp::ok()) {
    rclcpp::shutdown();
  }
#endif
  delete impl_;
}

void TelemetryPublisher::publish(const AlgorithmFrameResult& result, double fps, double inference_ms) {
  double now = unix_seconds();
  if (now - last_pub_time_ < min_interval_sec_) return;
  last_pub_time_ = now;

#ifdef RADAR_HAS_ROS2
  if (impl_->pub) {
    std_msgs::msg::String msg;
    msg.data = build_telemetry_json(cfg_, result, fps, inference_ms, now);
    impl_->pub->publish(msg);
  }
#else
  (void)result;
  (void)fps;
  (void)inference_ms;
#endif
}

void TelemetryPublisher::publish_sim_eval(const AlgorithmFrameResult& result,
                                          const SimEvalFrameInfo& info) {
  if (cfg_.sim_eval_topic.empty()) return;
#ifdef RADAR_HAS_ROS2
  if (impl_->sim_eval_pub) {
    SimEvalFrameInfo copy = info;
    if (copy.source_time <= 0.0) {
      copy.source_time = unix_seconds();
    }
    std_msgs::msg::String msg;
    msg.data = build_sim_eval_json(cfg_, result, copy);
    impl_->sim_eval_pub->publish(msg);
  }
#else
  (void)result;
  (void)info;
#endif
}

}  // namespace radar
