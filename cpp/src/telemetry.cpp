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

      if (auto it = result.targets.find(name); it != result.targets.end()) {
        const auto& t = it->second;
        if (t.valid() && t.position_cm.has_value()) {
          int px = static_cast<int>(std::llround(t.position_cm->x));
          int py = static_cast<int>(std::llround(t.position_cm->y));
          if ((px != 0 || py != 0) && px >= 0 && px <= 2800 && py >= 0 && py <= 1500) {
            x = px;
            y = py;
            valid = true;
            state = target_state_str(t.state);
            conf = t.confidence;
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

  nlohmann::json payload = {
      {"schema", "shark.radar.telemetry.v1"},
      {"source_time", source_time},
      {"side", (cfg.side == 'R') ? "red" : "blue"},
      {"vision", {
          {"camera_ready", true},
          {"model_ready", true},
          {"fps", std::round(fps * 100.0) / 100.0},
          {"processing_fps", std::round(fps * 100.0) / 100.0},
          {"camera_fps", nullptr},
          {"inference_ms", std::round(inference_ms * 100.0) / 100.0},
          {"filter_type", "cpp_hkust_tracker"},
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
#ifdef RADAR_HAS_ROS2
  if (cfg_.referee_transport == "radio_ros") {
    try {
      if (!rclcpp::ok()) {
        int argc = 0;
        rclcpp::init(argc, nullptr);
        impl_->owns_init = true;
      }
      impl_->node = rclcpp::Node::make_shared("shark_vision_radar_cpp");
      impl_->pub = impl_->node->create_publisher<std_msgs::msg::String>(
          "/rm_radar_algorithm/telemetry", 10);
      std::cout << "[ROS2] Publishing telemetry on /rm_radar_algorithm/telemetry\n";
    } catch (const std::exception& e) {
      std::cerr << "[ROS2] Disabled: " << e.what() << "\n";
      impl_->node.reset();
      impl_->pub.reset();
    }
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

}  // namespace radar
