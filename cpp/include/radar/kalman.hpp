#pragma once

#include "radar/types.hpp"

#include <Eigen/Dense>

#include <deque>
#include <optional>
#include <string>

namespace radar {

enum class PositionFilterType {
  KALMAN,
  NONE,
  SLIDING_WINDOW,
};

PositionFilterType parse_position_filter_type(const std::string& raw);
const char* position_filter_type_str(PositionFilterType type);

class BoxKalman {
 public:
  BoxKalman() = default;
  BoxKalman(const Box& box, double timestamp);

  void reset(const Box& box, double timestamp);
  Box predict(double timestamp);
  Box update(const Box& box);
  Box box() const;

 private:
  void correct(const Eigen::Vector4d& z);

  Eigen::Matrix<double, 8, 1> x_ = Eigen::Matrix<double, 8, 1>::Zero();
  Eigen::Matrix<double, 8, 8> P_ = Eigen::Matrix<double, 8, 8>::Identity() * 10.0;
  Eigen::Matrix<double, 4, 8> H_ = Eigen::Matrix<double, 4, 8>::Zero();
  Eigen::Matrix<double, 4, 4> R_ = Eigen::Matrix<double, 4, 4>::Identity();
  double last_timestamp_ = 0.0;
  bool initialized_ = false;
};

class WorldKalman {
 public:
  WorldKalman();

  /// Select filtering backend ("kalman", "none", or "sliding_window"). No stacked smoothers.
  void configure(PositionFilterType type, int window_size = 5);
  PositionFilterType filter_type() const { return filter_type_; }
  int window_size() const { return window_size_; }

  void reset(const Point2d& point, double timestamp);
  /// Clear dynamic state and velocity snapshot while preserving filter_type_/window_size_.
  void reset_keep_config();

  std::optional<Point2d> predict(double timestamp);
  Point2d update(const Point2d& point, double timestamp, double reset_distance = 500.0);

  bool initialized() const { return initialized_; }
  Point2d position() const;
  Point2d velocity() const { return {last_vel_.x, last_vel_.y}; }
  Point2d last_velocity_snapshot() const { return last_vel_; }

 private:
  void correct(const Eigen::Vector2d& z);
  void update_velocity_snapshot(const Point2d& raw_pt, double timestamp);

  PositionFilterType filter_type_ = PositionFilterType::KALMAN;
  int window_size_ = 5;

  Eigen::Vector4d x_ = Eigen::Vector4d::Zero();
  Eigen::Matrix4d P_ = Eigen::Matrix4d::Identity() * 100.0;
  Eigen::Matrix<double, 2, 4> H_ = Eigen::Matrix<double, 2, 4>::Zero();
  Eigen::Matrix2d R_ = Eigen::Matrix2d::Identity() * 36.0;

  std::deque<std::pair<double, Point2d>> window_samples_;
  Point2d last_raw_{0.0, 0.0};
  double last_raw_time_ = 0.0;
  bool has_last_raw_ = false;
  Point2d last_vel_{0.0, 0.0};
  Point2d out_pos_{0.0, 0.0};

  double last_timestamp_ = 0.0;
  bool has_timestamp_ = false;
  bool initialized_ = false;
};

}  // namespace radar
