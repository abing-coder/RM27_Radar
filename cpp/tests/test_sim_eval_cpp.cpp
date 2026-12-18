#include "radar/config.hpp"
#include "radar/frame_clock.hpp"
#include "radar/telemetry.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

radar::RadarConfig make_cfg(char side = 'B') {
  radar::RadarConfig cfg;
  cfg.side = side;
  cfg.sim_run_id = "stageb-test";
  cfg.sim_eval_topic = "/rm_radar_sim/eval_frame";
  return cfg;
}

radar::AlgorithmFrameResult make_sample_result() {
  radar::AlgorithmFrameResult res;
  radar::TargetOutput r1;
  r1.name = "R1";
  r1.state = radar::TargetState::MEASURED;
  r1.position_cm = radar::Point2d{562.4, 653.6};
  r1.confidence = 0.87;
  res.targets["R1"] = r1;
  return res;
}

bool test_ros_stamp_to_ns_precision() {
  const int64_t ns = radar::ros_stamp_to_ns(1796376458, 123456789u);
  if (!check(ns == 1796376458123456789LL, "64-bit ns precision mismatch")) return false;
  if (!check(radar::ros_stamp_to_ns(0, 0u) == 0LL, "zero stamp")) return false;
  if (!check(radar::ros_stamp_to_ns(-1, 0u) == -1LL, "negative sec must be rejected")) return false;
  if (!check(radar::ros_stamp_to_ns(10, 1000000000u) == -1LL, "nanosec overflow must be rejected")) return false;
  return true;
}

bool test_frame_clock_monotonic_dup_ooo_rollback() {
  radar::FrameClockTracker tracker(500000000LL);

  radar::FrameMeta m1;
  m1.has_image_stamp = true;
  m1.image_stamp_ns = 10000000000LL;
  auto u1 = tracker.on_frame(m1, 1.0);
  if (!check(u1.decision == radar::ClockDecision::ACCEPT, "first frame accepted")) return false;
  if (!check(u1.sim_epoch == 1, "initial epoch == 1")) return false;
  if (!check(std::abs(u1.track_ts_sec - 10.0) < 1e-9, "track_ts_sec == 10.0")) return false;

  auto u_dup = tracker.on_frame(m1, 1.05);
  if (!check(u_dup.decision == radar::ClockDecision::DUPLICATE_STAMP, "duplicate rejected")) return false;

  radar::FrameMeta m_ooo;
  m_ooo.has_image_stamp = true;
  m_ooo.image_stamp_ns = 9900000000LL;  // -100ms < 500ms threshold
  auto u_ooo = tracker.on_frame(m_ooo, 1.08);
  if (!check(u_ooo.decision == radar::ClockDecision::OUT_OF_ORDER, "out of order rejected")) return false;
  if (!check(u_ooo.sim_epoch == 1, "epoch unchanged on small OOO")) return false;

  radar::FrameMeta m2;
  m2.has_image_stamp = true;
  m2.image_stamp_ns = 10100000000LL;
  auto u2 = tracker.on_frame(m2, 1.1);
  if (!check(u2.decision == radar::ClockDecision::ACCEPT, "forward frame accepted")) return false;
  if (!check(u2.dt_ns == 100000000LL, "dt_ns == 100ms")) return false;

  radar::FrameMeta m_rb;
  m_rb.has_image_stamp = true;
  m_rb.image_stamp_ns = 1000000000LL;  // -9.1s > 500ms threshold
  auto u_rb = tracker.on_frame(m_rb, 2.0);
  if (!check(u_rb.decision == radar::ClockDecision::CLOCK_ROLLBACK, "rollback detected")) return false;
  if (!check(u_rb.sim_epoch == 2, "epoch incremented on rollback")) return false;

  radar::FrameMeta m_missing;
  m_missing.has_image_stamp = false;
  auto u_miss = tracker.on_frame(m_missing, 42.5);
  if (!check(u_miss.decision == radar::ClockDecision::MISSING_STAMP, "missing stamp flagged")) return false;
  if (!check(std::abs(u_miss.track_ts_sec - 42.5) < 1e-9, "fallback monotonic ts used")) return false;
  return true;
}

bool test_telemetry_v1_schema_compat() {
  auto cfg = make_cfg('B');
  auto res = make_sample_result();
  const std::string raw = radar::build_telemetry_json(cfg, res, 25.0, 40.0, 1700000000.25);
  auto j = nlohmann::json::parse(raw);

  if (!check(j.at("schema") == "uprising.radar.telemetry.v1", "v1 schema preserved")) return false;
  if (!check(j.at("side") == "blue", "side == blue")) return false;
  if (!check(!j.contains("image_stamp_ns") && !j.contains("sim_epoch"),
             "v1 payload must not gain sim_eval fields")) return false;
  const auto& r1 = j.at("robots").at("R1");
  if (!check(r1.at("valid") == true, "R1 valid")) return false;
  if (!check(r1.at("state") == "measured", "R1 state measured")) return false;
  if (!check(r1.at("position_cm").at("x") == 562 && r1.at("position_cm").at("y") == 654, "R1 pos")) return false;
  if (!check(j.at("robots").at("B1").at("valid") == false, "B1 invalid")) return false;
  return true;
}

bool test_sim_eval_v1_json_schema() {
  auto cfg = make_cfg('R');
  auto res = make_sample_result();
  radar::SimEvalFrameInfo info;
  info.meta.rx_seq = 42;
  info.meta.proc_seq = 17;
  info.meta.has_image_stamp = true;
  info.meta.image_stamp_ns = 1796376458987654321LL;
  info.meta.rx_mono_sec = 100.125;
  info.sim_epoch = 2;
  info.fps = 22.5;
  info.inference_ms = 44.4;
  info.proc_done_mono_sec = 100.175;
  info.source_time = 1700000000.5;
  info.has_avail_sim_stamp = true;
  info.avail_sim_stamp_ns = 1796376459032054321LL;
  info.avail_sim_epoch = 2;
  info.avail_time_source = "ros_clock_proc_done";

  const std::string raw = radar::build_sim_eval_json(cfg, res, info);
  auto j = nlohmann::json::parse(raw);
  if (!check(j.at("schema") == "uprising.radar.sim_eval.v1", "sim_eval v1 schema")) return false;
  if (!check(j.at("run_id") == "stageb-test", "run_id")) return false;
  if (!check(j.at("side") == "red", "side == red")) return false;
  if (!check(j.at("sim_epoch") == 2, "sim_epoch")) return false;
  if (!check(j.at("rx_seq") == 42 && j.at("proc_seq") == 17, "rx/proc seq")) return false;
  if (!check(j.at("has_image_stamp") == true, "has_image_stamp")) return false;
  if (!check(j.at("image_stamp_ns").is_number_integer(), "image_stamp_ns must be int")) return false;
  if (!check(j.at("image_stamp_ns").get<int64_t>() == 1796376458987654321LL,
             "exact int64 stamp mismatch")) return false;
  if (!check(j.at("infer_unit") == "ms", "infer_unit == ms")) return false;
  if (!check(j.at("avail_sim_stamp_ns").get<int64_t>() == 1796376459032054321LL,
             "exact avail_sim_stamp_ns mismatch")) return false;
  if (!check(j.at("avail_sim_epoch").get<int>() == 2, "avail_sim_epoch")) return false;
  if (!check(j.at("avail_time_source") == "ros_clock_proc_done", "avail_time_source")) return false;
  if (!check(j.at("robots").at("R1").at("valid") == true, "robots preserved")) return false;
  return true;
}

bool test_sim_eval_default_off_in_config() {
  radar::RadarConfig def;
  if (!check(def.sim_eval_topic.empty(), "default sim_eval_topic must be empty (OFF)")) return false;
  if (!check(def.sim_run_id.empty(), "default sim_run_id must be empty")) return false;

#ifdef RADAR_REPO_ROOT
  const std::string sim_cfg_path = std::string(RADAR_REPO_ROOT) + "/configs/sim.yaml";
  radar::RadarConfig sim_cfg = radar::load_radar_config(sim_cfg_path);
  if (!check(sim_cfg.sim_eval_topic.empty(), "configs/sim.yaml must keep sim_eval_topic OFF")) return false;
#endif
  return true;
}

bool test_frame_clock_sync_missed_reset_via_clock() {
  radar::FrameClockTracker tracker(500000000LL);
  tracker.on_clock(10000000000LL);
  radar::FrameMeta f1;
  f1.has_image_stamp = true;
  f1.image_stamp_ns = 10000000000LL;
  if (!check(tracker.on_frame(f1, 1.0).decision == radar::ClockDecision::ACCEPT, "accept f1")) return false;

  // Gazebo resets /clock to 0.0s -> 0.5s, while image at t=0.0s is dropped/missed.
  tracker.on_clock(0LL);
  tracker.on_clock(500000000LL);
  if (!check(tracker.sim_epoch() == 2, "/clock rollback bumps epoch to 2")) return false;

  // Late pre-reset image 10.05s arrives -> must be rejected as OUT_OF_ORDER, not corrupting epoch 2.
  radar::FrameMeta f_stale;
  f_stale.has_image_stamp = true;
  f_stale.image_stamp_ns = 10050000000LL;
  if (!check(tracker.on_frame(f_stale, 2.0).decision == radar::ClockDecision::OUT_OF_ORDER,
             "late pre-reset frame rejected")) return false;
  if (!check(tracker.clock_rollback_pending(), "pending rollback remains armed")) return false;

  // Post-reset image at 0.500s arrives -> triggers CLOCK_ROLLBACK cleanly with epoch=2.
  radar::FrameMeta f2;
  f2.has_image_stamp = true;
  f2.image_stamp_ns = 500000000LL;
  auto u2 = tracker.on_frame(f2, 2.1);
  if (!check(u2.decision == radar::ClockDecision::CLOCK_ROLLBACK, "post-reset triggers rollback")) return false;
  if (!check(u2.sim_epoch == 2 && !tracker.clock_rollback_pending(), "epoch 2 synced and pending cleared")) return false;
  return true;
}

bool test_frame_clock_late_old_frame_without_clock_rollback() {
  radar::FrameClockTracker tracker(500000000LL);
  tracker.on_clock(10000000000LL);
  radar::FrameMeta f1;
  f1.has_image_stamp = true;
  f1.image_stamp_ns = 10000000000LL;
  if (!check(tracker.on_frame(f1, 1.0).decision == radar::ClockDecision::ACCEPT, "accept 10s")) return false;

  // /clock advances normally to 10.1s (no rollback), but a very late old frame at 9.0s (>500ms) arrives.
  tracker.on_clock(10100000000LL);
  radar::FrameMeta f_old;
  f_old.has_image_stamp = true;
  f_old.image_stamp_ns = 9000000000LL;
  auto u_old = tracker.on_frame(f_old, 1.2);
  if (!check(u_old.decision == radar::ClockDecision::OUT_OF_ORDER,
             "old frame without /clock rollback is OUT_OF_ORDER")) return false;
  if (!check(tracker.sim_epoch() == 1, "epoch must stay 1")) return false;
  return true;
}

bool test_frame_clock_reset_to_zero_and_missing_midstream() {
  radar::FrameClockTracker tracker(500000000LL);
  tracker.on_clock(5000000000LL);
  radar::FrameMeta f1;
  f1.has_image_stamp = true;
  f1.image_stamp_ns = 5000000000LL;
  if (!check(tracker.on_frame(f1, 1.0).decision == radar::ClockDecision::ACCEPT, "accept 5s")) return false;

  // Single missing-stamp frame mid-stream -> must NOT mix monotonic time or alter last_stamp_ns.
  radar::FrameMeta f_missing;
  f_missing.has_image_stamp = false;
  auto u_miss = tracker.on_frame(f_missing, 999.0);
  if (!check(u_miss.decision == radar::ClockDecision::MISSING_STAMP, "missing midstream flagged")) return false;
  if (!check(tracker.last_stamp_ns() == 5000000000LL && tracker.sim_epoch() == 1,
             "missing frame must not touch sim state")) return false;

  // Reset to zero on both /clock and image stamp (stamp == 0).
  tracker.on_clock(0LL);
  radar::FrameMeta f_zero;
  f_zero.has_image_stamp = true;
  f_zero.image_stamp_ns = 0LL;
  auto u_zero = tracker.on_frame(f_zero, 2.0);
  if (!check(u_zero.decision == radar::ClockDecision::CLOCK_ROLLBACK, "reset to 0 triggers rollback")) return false;
  if (!check(u_zero.sim_epoch == 2 && u_zero.track_ts_sec == 0.0, "epoch=2 and track_ts=0")) return false;

  // Recovery frame after rollback.
  radar::FrameMeta f_rec;
  f_rec.has_image_stamp = true;
  f_rec.image_stamp_ns = 50000000LL;
  auto u_rec = tracker.on_frame(f_rec, 2.05);
  if (!check(u_rec.decision == radar::ClockDecision::ACCEPT && u_rec.dt_ns == 50000000LL,
             "recovery frame accepted cleanly")) return false;
  return true;
}

bool test_frame_clock_late_old_frame_after_first_new_frame() {
  radar::FrameClockTracker tracker(500000000LL);
  auto make_f = [](int64_t ms) {
    radar::FrameMeta m;
    m.has_image_stamp = true;
    m.image_stamp_ns = ms * 1000000LL;
    return m;
  };
  // Exact docs/review/stage_c_clock.cpp arrival order:
  // /clock 10.10s -> frame 10.00s -> /clock 1.00s -> frame 1.00s -> /clock 1.10s -> late 10.05s -> good 1.10s
  tracker.on_clock(10100000000LL);
  if (!check(tracker.on_frame(make_f(10000), 1.0).decision == radar::ClockDecision::ACCEPT, "accept 10000ms")) {
    return false;
  }
  tracker.on_clock(1000000000LL);
  if (!check(tracker.on_frame(make_f(1000), 2.0).decision == radar::ClockDecision::CLOCK_ROLLBACK,
             "first new frame 1000ms triggers rollback")) {
    return false;
  }
  tracker.on_clock(1100000000LL);
  // Late pre-reset frames (10.05s, 10.08s) arriving AFTER the first new-epoch frame
  const auto late1 = tracker.on_frame(make_f(10050), 2.05);
  if (!check(late1.decision == radar::ClockDecision::OUT_OF_ORDER,
             "late old frame 10050ms after first new frame must be OUT_OF_ORDER")) {
    return false;
  }
  if (!check(tracker.last_stamp_ns() == 1000000000LL,
             "last_stamp_ns must remain 1000ms after late rejection")) {
    return false;
  }
  const auto late2 = tracker.on_frame(make_f(10080), 2.06);
  if (!check(late2.decision == radar::ClockDecision::OUT_OF_ORDER && tracker.last_stamp_ns() == 1000000000LL,
             "consecutive late frame 10080ms must also be rejected cleanly")) {
    return false;
  }
  // Slightly-ahead normal frame (+150 ms lead over /clock 1100ms due to topic ordering) must still ACCEPT
  const auto good = tracker.on_frame(make_f(1250), 2.10);
  if (!check(good.decision == radar::ClockDecision::ACCEPT && good.sim_epoch == 2 &&
                 tracker.last_stamp_ns() == 1250000000LL,
             "normal new frame with bounded <=500ms clock lead accepted in epoch 2")) {
    return false;
  }
  // Reverse arrival order too: rollback -> late 10050ms -> new 1300ms
  tracker.on_clock(500000000LL);
  if (!check(tracker.on_frame(make_f(10050), 3.0).decision == radar::ClockDecision::OUT_OF_ORDER,
             "late before first new frame rejected")) {
    return false;
  }
  const auto r3 = tracker.on_frame(make_f(500), 3.1);
  if (!check(r3.decision == radar::ClockDecision::CLOCK_ROLLBACK && r3.sim_epoch == 3,
             "first new frame after dropped late triggers epoch 3")) {
    return false;
  }
  return true;
}

bool test_frame_clock_zero_stamp_convention() {
  radar::FrameClockTracker tracker(500000000LL);
  radar::FrameMeta f_zero;
  f_zero.has_image_stamp = true;
  f_zero.image_stamp_ns = 0LL;

  // Before any /clock or accepted frame, stamp=0 is ambiguous/uninitialized -> MISSING_STAMP
  auto u0 = tracker.on_frame(f_zero, 12.3);
  if (!check(u0.decision == radar::ClockDecision::MISSING_STAMP && u0.track_ts_sec == 12.3,
             "stamp=0 before /clock must be treated as MISSING_STAMP")) {
    return false;
  }
  // Once /clock starts at 0 ns and later resets back to 0 ns, stamp=0 is valid exposure timestamp
  tracker.on_clock(0LL);
  auto u_first_zero = tracker.on_frame(f_zero, 12.4);
  if (!check(u_first_zero.decision == radar::ClockDecision::ACCEPT && u_first_zero.track_ts_sec == 0.0,
             "stamp=0 after /clock=0 accepted")) {
    return false;
  }
  tracker.on_clock(5000000000LL);
  radar::FrameMeta f5;
  f5.has_image_stamp = true;
  f5.image_stamp_ns = 5000000000LL;
  if (!check(tracker.on_frame(f5, 17.4).decision == radar::ClockDecision::ACCEPT, "accept 5s")) {
    return false;
  }
  tracker.on_clock(0LL);
  auto u_reset_zero = tracker.on_frame(f_zero, 18.0);
  if (!check(u_reset_zero.decision == radar::ClockDecision::CLOCK_ROLLBACK && u_reset_zero.sim_epoch == 2 &&
                 u_reset_zero.track_ts_sec == 0.0,
             "stamp=0 on reset to 0 accepted in epoch 2")) {
    return false;
  }

  // Also check sim_eval JSON serializes has_image_stamp=true, image_stamp_ns=0 cleanly
  auto cfg = make_cfg('B');
  auto res = make_sample_result();
  radar::SimEvalFrameInfo info;
  info.meta.has_image_stamp = true;
  info.meta.image_stamp_ns = 0;
  info.meta.rx_seq = 1;
  info.meta.proc_seq = 1;
  info.sim_epoch = 2;
  auto parsed = nlohmann::json::parse(radar::build_sim_eval_json(cfg, res, info));
  return check(parsed.at("has_image_stamp").get<bool>() && parsed.at("image_stamp_ns").get<int64_t>() == 0,
               "build_sim_eval_json preserves image_stamp_ns=0");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string name = (argc > 1) ? argv[1] : "";
  if (name == "ros_stamp_to_ns_precision") return test_ros_stamp_to_ns_precision() ? 0 : 1;
  if (name == "frame_clock_monotonic_dup_ooo_rollback") return test_frame_clock_monotonic_dup_ooo_rollback() ? 0 : 1;
  if (name == "telemetry_v1_schema_compat") return test_telemetry_v1_schema_compat() ? 0 : 1;
  if (name == "sim_eval_v1_json_schema") return test_sim_eval_v1_json_schema() ? 0 : 1;
  if (name == "sim_eval_default_off_in_config") return test_sim_eval_default_off_in_config() ? 0 : 1;
  if (name == "frame_clock_sync_missed_reset_via_clock") return test_frame_clock_sync_missed_reset_via_clock() ? 0 : 1;
  if (name == "frame_clock_late_old_frame_without_clock_rollback") return test_frame_clock_late_old_frame_without_clock_rollback() ? 0 : 1;
  if (name == "frame_clock_reset_to_zero_and_missing_midstream") return test_frame_clock_reset_to_zero_and_missing_midstream() ? 0 : 1;
  if (name == "frame_clock_late_old_frame_after_first_new_frame") return test_frame_clock_late_old_frame_after_first_new_frame() ? 0 : 1;
  if (name == "frame_clock_zero_stamp_convention") return test_frame_clock_zero_stamp_convention() ? 0 : 1;
  std::cerr << "Unknown test case: " << name << "\n";
  return 2;
}
