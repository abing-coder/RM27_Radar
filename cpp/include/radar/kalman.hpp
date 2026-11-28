#pragma once

#include "radar/types.hpp"

#include <Eigen/Dense>
#include <optional>

namespace radar {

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

  void reset(const Point2d& point, double timestamp);
  std::optional<Point2d> predict(double timestamp);
  Point2d update(const Point2d& point, double timestamp, double reset_distance = 500.0);

  bool initialized() const { return initialized_; }
  Point2d position() const { return {x_(0), x_(1)}; }
  Point2d velocity() const { return {x_(2), x_(3)}; }

 private:
  void correct(const Eigen::Vector2d& z);

  Eigen::Vector4d x_ = Eigen::Vector4d::Zero();
  Eigen::Matrix4d P_ = Eigen::Matrix4d::Identity() * 100.0;
  Eigen::Matrix<double, 2, 4> H_ = Eigen::Matrix<double, 2, 4>::Zero();
  Eigen::Matrix2d R_ = Eigen::Matrix2d::Identity() * 36.0;
  double last_timestamp_ = 0.0;
  bool has_timestamp_ = false;
  bool initialized_ = false;
};

}  // namespace radar
