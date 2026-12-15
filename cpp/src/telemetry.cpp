#include "radar/telemetry.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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

}  // namespace

std::string build_telemetry_json(const RadarConfig& cfg,
                                 const AlgorithmFrameResult& result,
                                 double fps,
                                 double inference_ms,
                                 double source_time) {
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
      std::optional<double> observed_at;

      const bool reserved_role = (std::strcmp(role, "2") == 0 || std::strcmp(role, "6") == 0);
      if (!reserved_role) {
        if (auto it = result.targets.find(name); it != result.targets.end()) {
          const auto& t = it->second;
          if (t.state != TargetState::MISSING && t.position_cm.has_value() &&
              std::isfinite(t.position_cm->x) && std::isfinite(t.position_cm->y)) {
            int px = static_cast<int>(std::llround(t.position_cm->x));
            int py = static_cast<int>(std::llround(t.position_cm->y));
            if ((px != 0 || py != 0) && px >= 0 && px <= 2800 && py >= 0 && py <= 1500) {
              x = px;
              y = py;
              state = target_state_str(t.state);
              conf = t.confidence;
              observed_at = t.observed_at;
              if (t.state == TargetState::MEASURED && !observed_at.has_value()) {
                observed_at = source_time;
              }
              if (cfg.publish_policy == "allow_hold_valid") {
                valid = true;
              } else {
                valid = (t.state == TargetState::MEASURED);
              }
            }
          }
        }
      }

      nlohmann::json age_json = nullptr;
      if (observed_at.has_value()) {
        double age_s = std::max(0.0, source_time - *observed_at);
        age_json = std::round(age_s * 10000.0) / 10000.0;
      }

      nlohmann::json entry = {
          {"position_cm", {{"x", x}, {"y", y}}},
          {"valid", valid},
          {"state", state},
          {"confidence", (state == "measured" && valid) ? nlohmann::json(conf) : nlohmann::json(nullptr)},
          {"observed_at", observed_at.has_value() ? nlohmann::json(*observed_at) : nlohmann::json(nullptr)},
          {"age_s", age_json},
      };
      robots[name] = std::move(entry);
    }
  }

  nlohmann::json payload = {
      {"schema", "uprising.radar.telemetry.v1"},
      {"source_time", source_time},
      {"publish_policy", cfg.publish_policy},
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
      {"robots", std::move(robots)},
  };
  return payload.dump();
}

struct TelemetryPublisher::Impl {
#ifdef RADAR_HAS_ROS2
  rclcpp::Node::SharedPtr node;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub;
  bool owns_init = false;
#endif
};

TelemetryPublisher::TelemetryPublisher(const RadarConfig& cfg)
    : cfg_(cfg),
      min_interval_sec_(1.0 / std::clamp(cfg.telemetry_rate_hz, 1.0, 30.0)),
      impl_(new Impl()) {
  if (cfg_.referee_transport == "disabled") {
    ready_ = false;
    return;
  }
#ifdef RADAR_HAS_ROS2
  if (cfg_.referee_transport == "radio_ros") {
    try {
      if (!rclcpp::ok()) {
        int argc = 0;
        rclcpp::init(argc, nullptr);
        impl_->owns_init = true;
      }
      impl_->node = rclcpp::Node::make_shared("uprising_vision_radar_cpp");
      impl_->pub = impl_->node->create_publisher<std_msgs::msg::String>(
          "/rm_radar_algorithm/telemetry", 10);
      ready_ = true;
      std::cout << "[ROS2] Publishing telemetry on /rm_radar_algorithm/telemetry\n";
    } catch (const std::exception& e) {
      last_error_ = e.what();
      ready_ = false;
      std::cerr << "[ROS2] Disabled: " << e.what() << "\n";
      impl_->node.reset();
      impl_->pub.reset();
    }
  }
#else
  if (cfg_.referee_transport == "radio_ros") {
    ready_ = false;
    last_error_ = "Binary built without RADAR_ENABLE_ROS2=ON";
  }
#endif
}

TelemetryPublisher::~TelemetryPublisher() {
#ifdef RADAR_HAS_ROS2
  impl_->pub.reset();
  impl_->node.reset();
  if (impl_->owns_init && rclcpp::ok()) {
    rclcpp::shutdown();
  }
#endif
  delete impl_;
}

void TelemetryPublisher::publish(const AlgorithmFrameResult& result, double fps, double inference_ms) {
  if (!ready_) return;
  double now = unix_seconds();
  if (now - last_pub_time_ < min_interval_sec_) return;
  last_pub_time_ = now;

#ifdef RADAR_HAS_ROS2
  if (impl_->pub) {
    std_msgs::msg::String msg;
    msg.data = build_telemetry_json(cfg_, result, fps, inference_ms, now);
    impl_->pub->publish(msg);
    ++published_count_;
  }
#else
  (void)result;
  (void)fps;
  (void)inference_ms;
#endif
}

}  // namespace radar
