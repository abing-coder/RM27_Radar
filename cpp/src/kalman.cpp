#include "radar/kalman.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace radar {

namespace {

std::string lower_trim(const std::string& raw) {
  size_t a = 0, b = raw.size();
  while (a < b && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
  std::string out;
  out.reserve(b - a);
  for (size_t i = a; i < b; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
  }
  return out;
}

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

PositionFilterType parse_position_filter_type(const std::string& raw) {
  const std::string s = lower_trim(raw);
  if (s.empty() || s == "kalman") return PositionFilterType::KALMAN;
  if (s == "none" || s == "raw" || s == "off") return PositionFilterType::NONE;
  if (s == "sliding_window" || s == "window") return PositionFilterType::SLIDING_WINDOW;
  throw std::invalid_argument("unknown position_filter.type: " + raw);
}

const char* position_filter_type_str(PositionFilterType type) {
  switch (type) {
    case PositionFilterType::KALMAN: return "kalman";
    case PositionFilterType::NONE: return "none";
    case PositionFilterType::SLIDING_WINDOW: return "sliding_window";
  }
  return "kalman";
}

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

void WorldKalman::configure(PositionFilterType type, int window_size) {
  filter_type_ = type;
  window_size_ = std::max(1, window_size);
  reset_keep_config();
}

void WorldKalman::reset_keep_config() {
  x_.setZero();
  P_ = Eigen::Matrix4d::Identity() * 100.0;
  window_samples_.clear();
  last_raw_ = {0.0, 0.0};
  last_raw_time_ = 0.0;
  has_last_raw_ = false;
  last_vel_ = {0.0, 0.0};
  out_pos_ = {0.0, 0.0};
  last_timestamp_ = 0.0;
  has_timestamp_ = false;
  initialized_ = false;
}

void WorldKalman::reset(const Point2d& point, double timestamp) {
  x_.setZero();
  x_(0) = point.x;
  x_(1) = point.y;
  P_ = Eigen::Matrix4d::Identity() * 100.0;
  window_samples_.clear();
  window_samples_.emplace_back(timestamp, point);
  last_raw_ = point;
  last_raw_time_ = timestamp;
  has_last_raw_ = true;
  last_vel_ = {0.0, 0.0};
  out_pos_ = point;
  last_timestamp_ = timestamp;
  has_timestamp_ = true;
  initialized_ = true;
}

Point2d WorldKalman::position() const {
  if (filter_type_ == PositionFilterType::KALMAN) {
    return {x_(0), x_(1)};
  }
  return out_pos_;
}

void WorldKalman::update_velocity_snapshot(const Point2d& raw_pt, double timestamp) {
  if (has_last_raw_ && timestamp > last_raw_time_ + 1e-4) {
    const double dt = timestamp - last_raw_time_;
    if (dt <= 2.0) {
      last_vel_ = {(raw_pt.x - last_raw_.x) / dt, (raw_pt.y - last_raw_.y) / dt};
    } else {
      last_vel_ = {0.0, 0.0};
    }
  }
  last_raw_ = raw_pt;
  last_raw_time_ = timestamp;
  has_last_raw_ = true;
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
  if (timestamp < last_timestamp_) {
    return position();  // ignore backwards timestamp without corrupting state
  }
  const double raw_dt = timestamp - last_timestamp_;
  if (raw_dt <= 1e-9) {
    return position();  // duplicate timestamp: do not advance state
  }

  if (filter_type_ != PositionFilterType::KALMAN) {
    const double dt = std::min(raw_dt, 0.5);
    out_pos_.x += last_vel_.x * dt;
    out_pos_.y += last_vel_.y * dt;
    last_timestamp_ = timestamp;
    return out_pos_;
  }

  double dt = std::clamp(raw_dt, 1.0 / 120.0, 0.5);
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
  last_vel_ = {x_(2), x_(3)};
  out_pos_ = {x_(0), x_(1)};
  return position();
}

Point2d WorldKalman::update(const Point2d& point, double timestamp, double reset_distance) {
  if (!initialized_) {
    reset(point, timestamp);
    return position();
  }
  if (has_timestamp_ && timestamp < last_timestamp_) {
    return position();  // never update backwards in time
  }

  if (filter_type_ == PositionFilterType::NONE) {
    const double dist = std::hypot(point.x - out_pos_.x, point.y - out_pos_.y);
    if (dist > reset_distance) {
      reset(point, timestamp);
    } else {
      update_velocity_snapshot(point, timestamp);
      out_pos_ = point;
      last_timestamp_ = timestamp;
    }
    return out_pos_;
  }

  if (filter_type_ == PositionFilterType::SLIDING_WINDOW) {
    const double dist = std::hypot(point.x - out_pos_.x, point.y - out_pos_.y);
    if (dist > reset_distance) {
      reset(point, timestamp);
      return out_pos_;
    }
    update_velocity_snapshot(point, timestamp);
    window_samples_.emplace_back(timestamp, point);
    while (static_cast<int>(window_samples_.size()) > window_size_) {
      window_samples_.pop_front();
    }
    double sx = 0.0, sy = 0.0;
    for (const auto& [ts, pt] : window_samples_) {
      (void)ts;
      sx += pt.x;
      sy += pt.y;
    }
    const double n = static_cast<double>(window_samples_.size());
    out_pos_ = {sx / n, sy / n};
    last_timestamp_ = timestamp;
    return out_pos_;
  }

  // KALMAN
  if (!has_timestamp_ || timestamp > last_timestamp_) {
    predict(timestamp);
  }
  double dist = std::hypot(point.x - x_(0), point.y - x_(1));
  if (dist > reset_distance) {
    reset(point, timestamp);
  } else {
    correct(Eigen::Vector2d(point.x, point.y));
    last_raw_ = point;
    last_raw_time_ = timestamp;
    has_last_raw_ = true;
    last_vel_ = {x_(2), x_(3)};
    out_pos_ = {x_(0), x_(1)};
  }
  return position();
}

}  // namespace radar
