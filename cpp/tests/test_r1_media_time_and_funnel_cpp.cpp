#include "radar/media_clock.hpp"
#include "radar/sha256.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

bool expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    return false;
  }
  return true;
}

bool test_normal_pts_and_zero_start() {
  radar::VideoMediaClock clk(10.0);
  auto s0 = clk.on_frame(0, 0.0);
  auto s1 = clk.on_frame(1, 100.0);
  auto s2 = clk.on_frame(2, 200.0);
  if (!expect(s0.stream_generation == 1 && !s0.reset_required, "gen starts at 1")) return false;
  if (!expect(s0.media_time_source == "pts_msec" && s0.capture_time_ns == 0, "frame 0 pts=0 allowed")) return false;
  if (!expect(s1.media_time_source == "pts_msec" && s1.capture_time_ns == 100'000'000LL, "frame 1 pts")) return false;
  if (!expect(s2.media_time_source == "pts_msec" && s2.capture_time_ns == 200'000'000LL, "frame 2 pts")) return false;
  if (!expect(!clk.fallback_latched(), "no spurious fallback")) return false;
  return true;
}

bool test_stuck_zero_latches_without_oscillation() {
  radar::VideoMediaClock clk(10.0);
  auto s0 = clk.on_frame(0, 0.0);
  auto s1 = clk.on_frame(1, 0.0);
  auto s2 = clk.on_frame(2, 200.0);  // Even if PTS later jumps, latched fallback must NOT oscillate back.
  if (!expect(s0.capture_time_ns == 0, "initial zero")) return false;
  if (!expect(s1.media_time_source == "frame_index_fps" && s1.media_time_fallback_reason == "pts_stuck_zero",
              "stuck zero latched")) return false;
  if (!expect(s1.capture_time_ns == 100'000'000LL, "fallback step 100ms")) return false;
  if (!expect(s2.media_time_source == "frame_index_fps" && s2.capture_time_ns == 200'000'000LL,
              "no oscillation back to pts")) return false;
  return true;
}

bool test_non_monotonic_midstream_stays_monotonic() {
  radar::VideoMediaClock clk(10.0);
  auto s0 = clk.on_frame(100, 5000.0);
  auto s1 = clk.on_frame(101, 5100.0);
  auto s2 = clk.on_frame(102, 5050.0);  // regress!
  auto s3 = clk.on_frame(103, 5200.0);
  if (!expect(s0.capture_time_ns == 5'000'000'000LL, "offset pts ok")) return false;
  if (!expect(s2.media_time_source == "frame_index_fps" && s2.media_time_fallback_reason == "pts_non_monotonic",
              "non monotonic latches")) return false;
  if (!expect(s2.capture_time_ns == 5'200'000'000LL && s2.capture_time_ns > s1.capture_time_ns,
              "latched timestamp stays monotonic")) return false;
  if (!expect(s3.media_time_source == "frame_index_fps" && s3.capture_time_ns == 5'300'000'000LL,
              "stays latched")) return false;
  return true;
}

bool test_generation_bumps_on_loop_seek_and_rollback() {
  radar::VideoMediaClock clk(10.0);
  auto s0 = clk.on_frame(1500, 150000.0);
  auto s1 = clk.on_frame(1501, 150100.0);
  auto s_loop = clk.on_frame(1500, 150000.0, /*boundary_reset=*/true);
  auto s_back = clk.on_frame(1490, 149000.0);
  if (!expect(s0.stream_generation == 1 && s1.stream_generation == 1, "gen 1")) return false;
  if (!expect(s_loop.stream_generation == 2 && s_loop.reset_required, "loop bumps gen to 2")) return false;
  if (!expect(s_back.stream_generation == 3 && s_back.reset_required, "rollback bumps gen to 3")) return false;
  return true;
}

bool test_invalid_pts_and_fps_fallback() {
  radar::VideoMediaClock clk(0.0);
  if (!expect(std::abs(clk.effective_fps() - 30.0) < 1e-6, "invalid fps defaults to 30")) return false;
  auto s0 = clk.on_frame(0, std::numeric_limits<double>::quiet_NaN());
  if (!expect(s0.media_time_source == "frame_index_fps" && s0.media_time_fallback_reason == "pts_unavailable",
              "nan pts falls back")) return false;
  return true;
}

bool test_sha256_nist_abc() {
  const std::string got = radar::sha256_bytes("abc", 3);
  const std::string exp = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
  return expect(got == exp, "sha256('abc') matches NIST vector");
}

}  // namespace

int main() {
  bool ok = true;
  ok &= test_normal_pts_and_zero_start();
  ok &= test_stuck_zero_latches_without_oscillation();
  ok &= test_non_monotonic_midstream_stays_monotonic();
  ok &= test_generation_bumps_on_loop_seek_and_rollback();
  ok &= test_invalid_pts_and_fps_fallback();
  ok &= test_sha256_nist_abc();
  return ok ? 0 : 1;
}
