#include "radar/kalman.hpp"

#include <algorithm>
#include <cmath>

namespace radar {

namespace {

Eigen::Vector4d box_to_meas(const Box& b) {
  return Eigen::Vector4d(
      0.5 * (b.x1 + b.x2),
      0.5 * (b.y1 + b.y2),
      std::max(static_cast<double>(b.x2 - b.x1), 2.0),
      std::max(static_cast<double>(b.y2 - b.y1), 2.0));
}

Box meas_to_box(const Eigen::Vector4d& v) {
  double w = std::max(v(2), 2.0);
  double h = std::max(v(3), 2.0);
  return Box{
      static_cast<float>(v(0) - 0.5 * w),
      static_cast<float>(v(1) - 0.5 * h),
      static_cast<float>(v(0) + 0.5 * w),
      static_cast<float>(v(1) + 0.5 * h),
  };
}

}  // namespace

BoxKalman::BoxKalman(const Box& box, double timestamp) {
  H_.block<4, 4>(0, 0) = Eigen::Matrix4d::Identity();
  R_ = Eigen::Vector4d(16.0, 16.0, 25.0, 25.0).asDiagonal();
  reset(box, timestamp);
}

void BoxKalman::reset(const Box& box, double timestamp) {
  x_.setZero();
  x_.head<4>() = box_to_meas(box);
  P_ = Eigen::Matrix<double, 8, 8>::Identity() * 10.0;
  last_timestamp_ = timestamp;
  initialized_ = true;
}

void BoxKalman::correct(const Eigen::Vector4d& z) {
  Eigen::Vector4d innov = z - H_ * x_;
  Eigen::Matrix4d S = H_ * P_ * H_.transpose() + R_;
  Eigen::Matrix<double, 8, 4> K = P_ * H_.transpose() * S.completeOrthogonalDecomposition().pseudoInverse();
  x_ = x_ + K * innov;
  Eigen::Matrix<double, 8, 8> I = Eigen::Matrix<double, 8, 8>::Identity();
  Eigen::Matrix<double, 8, 8> C = I - K * H_;
  P_ = C * P_ * C.transpose() + K * R_ * K.transpose();
}

Box BoxKalman::predict(double timestamp) {
  double dt = std::clamp(timestamp - last_timestamp_, 1.0 / 120.0, 0.5);
  Eigen::Matrix<double, 8, 8> F = Eigen::Matrix<double, 8, 8>::Identity();
  F.block<4, 4>(0, 4) = Eigen::Matrix4d::Identity() * dt;

  Eigen::Vector4d accel(4.0, 4.0, 2.0, 2.0);
  Eigen::Matrix<double, 8, 8> Q = Eigen::Matrix<double, 8, 8>::Zero();
  Q.block<4, 4>(0, 0) = (accel * (std::pow(dt, 4) / 4.0)).asDiagonal();
  Q.block<4, 4>(0, 4) = (accel * (std::pow(dt, 3) / 2.0)).asDiagonal();
  Q.block<4, 4>(4, 0) = Q.block<4, 4>(0, 4);
  Q.block<4, 4>(4, 4) = (accel * (dt * dt)).asDiagonal();

  x_ = F * x_;
  P_ = F * P_ * F.transpose() + Q;
  x_(2) = std::max(x_(2), 2.0);
  x_(3) = std::max(x_(3), 2.0);
  last_timestamp_ = timestamp;
  return box();
}

Box BoxKalman::update(const Box& box) {
  correct(box_to_meas(box));
  x_(2) = std::max(x_(2), 2.0);
  x_(3) = std::max(x_(3), 2.0);
  return this->box();
}

Box BoxKalman::box() const {
  return meas_to_box(x_.head<4>());
}

WorldKalman::WorldKalman() {
  H_.block<2, 2>(0, 0) = Eigen::Matrix2d::Identity();
  R_ = Eigen::Matrix2d::Identity() * 36.0;
}

void WorldKalman::reset(const Point2d& point, double timestamp) {
  x_.setZero();
  x_(0) = point.x;
  x_(1) = point.y;
  P_ = Eigen::Matrix4d::Identity() * 100.0;
  last_timestamp_ = timestamp;
  has_timestamp_ = true;
  initialized_ = true;
}

void WorldKalman::correct(const Eigen::Vector2d& z) {
  Eigen::Vector2d innov = z - H_ * x_;
  Eigen::Matrix2d S = H_ * P_ * H_.transpose() + R_;
  Eigen::Matrix<double, 4, 2> K = P_ * H_.transpose() * S.completeOrthogonalDecomposition().pseudoInverse();
  x_ = x_ + K * innov;
  Eigen::Matrix4d I = Eigen::Matrix4d::Identity();
  Eigen::Matrix4d C = I - K * H_;
  P_ = C * P_ * C.transpose() + K * R_ * K.transpose();
}

std::optional<Point2d> WorldKalman::predict(double timestamp) {
  if (!initialized_ || !has_timestamp_) return std::nullopt;
  double dt = std::clamp(timestamp - last_timestamp_, 1.0 / 120.0, 0.5);
  Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
  F(0, 2) = dt;
  F(1, 3) = dt;

  constexpr double q = 40.0;
  double dt2 = dt * dt;
  double dt3 = dt2 * dt * 0.5;
  double dt4 = dt2 * dt2 * 0.25;
  Eigen::Matrix4d Q;
  Q << dt4 * q, 0.0, dt3 * q, 0.0,
       0.0, dt4 * q, 0.0, dt3 * q,
       dt3 * q, 0.0, dt2 * q, 0.0,
       0.0, dt3 * q, 0.0, dt2 * q;

  x_ = F * x_;
  P_ = F * P_ * F.transpose() + Q;
  last_timestamp_ = timestamp;
  return position();
}

Point2d WorldKalman::update(const Point2d& point, double timestamp, double reset_distance) {
  if (!initialized_) {
    reset(point, timestamp);
    return position();
  }
  if (!has_timestamp_ || last_timestamp_ != timestamp) {
    predict(timestamp);
  }
  double dist = std::hypot(point.x - x_(0), point.y - x_(1));
  if (dist > reset_distance) {
    reset(point, timestamp);
  } else {
    correct(Eigen::Vector2d(point.x, point.y));
  }
  return position();
}

}  // namespace radar
