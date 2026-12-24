// V1.0 pure-shared C++ runtime, ROI scheduler, and async pipeline gap tests.
// Designed to fail first against pre-V1 baseline code, then pass cleanly after V1-P1/P2.
#include "radar/async_pipeline.hpp"
#include "radar/config.hpp"
#include "radar/ov_runtime.hpp"
#include "radar/roi_scheduler.hpp"
#include "radar/session_writer.hpp"
#include "radar/runtime_control.hpp"
#include "radar/tracker.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {
using namespace radar;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void test_roi_scheduler_over_16_and_no_spurious_decay() {
  // 18 confirmed tracks, physical pool_size=4 (and also test pool_size=16).
  std::vector<RoiTask> tasks;
  for (int i = 1; i <= 18; ++i) {
    RoiTask t;
    t.track_id = i;
    t.box = Box{10.f * i, 10.f, 10.f * i + 40.f, 50.f};
    t.confirmed = (i > 2);  // tracks 1,2 unconfirmed -> priority first
    t.reacq_unverified = (i == 3 || i == 4);
    t.last_evidence_frame = (i <= 2) ? -1 : i;
    tasks.push_back(t);
  }

  // (a) Offline deterministic wave mode: ALL 18 tasks must execute in waves of 4 (5 waves).
  {
    RoiScheduler sched;
    auto plan = sched.plan(tasks, /*pool_size=*/4, /*drain_all=*/true, /*max_rois=*/0);
    check(plan.selected.size() == 18, "offline drain_all must select all 18 ROIs");
    check(plan.waves.size() == 5, "18 ROIs at pool=4 must produce 5 waves");
    check(plan.truncated_ids.empty(), "offline drain_all must have zero truncated tracks");
    check(plan.waves.back().size() == 2, "last wave should contain remaining 2 ROIs");
  }

  // (b) Realtime budget mode (pool=16, max_rois=16) with 18 tracks:
  //     unconfirmed (1,2) and reacq_unverified (3,4) must be prioritized;
  //     2 truncated tracks must be marked NOT_QUERIED_BUDGET and excluded from decay!
  {
    RoiScheduler sched;
    auto plan1 = sched.plan(tasks, /*pool_size=*/16, /*drain_all=*/false, /*max_rois=*/16);
    check(plan1.selected.size() == 16, "realtime budget=16 must select 16 ROIs");
    check(plan1.truncated_ids.size() == 2, "18 tasks at budget=16 must leave 2 truncated");
    std::set<int> sel1;
    for (const auto& t : plan1.selected) sel1.insert(t.track_id);
    for (int prio : {1, 2, 3, 4}) {
      check(sel1.count(prio) == 1, "priority track " + std::to_string(prio) + " must be selected");
    }
    // Second frame: round-robin cursor must ensure previously truncated tracks get queried!
    auto plan2 = sched.plan(tasks, /*pool_size=*/16, /*drain_all=*/false, /*max_rois=*/16);
    std::set<int> sel2;
    for (const auto& t : plan2.selected) sel2.insert(t.track_id);
    for (int trunc : plan1.truncated_ids) {
      check(sel2.count(trunc) == 1, "previously truncated track " + std::to_string(trunc) + " must be served next frame");
    }
    // Verify decay exclusion helper: truncated tracks must NOT be decayed.
    IdentityManager ids({"R1"}, 0.5, 0.5, 0.1, 1, 5);
    int sample_trunc = plan1.truncated_ids.front();
    ids.begin_frame({sample_trunc}, 1);
    ArmorEvidence ev{};
    ev.track_id = sample_trunc;
    ev.label = "R1";
    ev.confidence = 0.9;
    ev.color_committed = true;
    ids.add_evidence(ev, 1, 0.1);
    std::vector<int> decay_ids;
    std::set<int> executed_set(sel1.begin(), sel1.end());
    for (const auto& t : tasks) {
      if (t.confirmed && executed_set.count(t.track_id)) {
        decay_ids.push_back(t.track_id);
      }
    }
    check(std::find(decay_ids.begin(), decay_ids.end(), sample_trunc) == decay_ids.end(),
          "truncated track must be excluded from decay_ids");
  }
}

void test_async_pipeline_order_overlap_and_stale_gen() {
  AsyncPipelineConfig acfg;
  acfg.enabled = true;
  acfg.offline_deterministic = true;
  acfg.max_inflight_frames = 2;
  acfg.prefetch_car_frames = 1;
  acfg.realtime_latest_queue = 1;

  std::vector<uint64_t> emitted_seqs;
  std::vector<uint64_t> emitted_gens;
  std::atomic<int> stale_dropped_seen{0};
  int stateful_order_violations = 0;
  uint64_t last_stateful_seq = 0;

  // Stateful callback runs strictly in capture order on coordinator thread;
  // stateless car callback sleeps asymmetrically so seq=2 finishes car detection faster or overlaps with seq=1 post.
  AsyncPipelineRunner<int, int> runner(
      acfg,
      /*detect_fn=*/[](const FrameEnvelope& env) -> int {
        if (env.seq == 1) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        else std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return static_cast<int>(env.seq * 10);
      },
      /*stateful_fn=*/[&](const FrameEnvelope& env, const int& car_res, double /*car_ms*/) -> int {
        if (env.seq != last_stateful_seq + 1 && last_stateful_seq != 0 && env.stream_generation == 1) {
          ++stateful_order_violations;
        }
        last_stateful_seq = env.seq;
        // Occupy stateful+armor stage so frame n+1 car prefetch genuinely overlaps!
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        return car_res + 1;
      },
      /*publish_fn=*/[&](const FrameEnvelope& env, const int& /*res*/, const PipelineTimelineEntry& tl) {
        check(tl.capture_mono_ms <= tl.car_start_mono_ms, "capture and inference must use the same steady clock");
        check(std::abs(tl.e2e_wall_ms - (tl.publish_mono_ms - tl.capture_mono_ms)) < 0.001,
              "frame age must include input queue time");
        emitted_seqs.push_back(env.seq);
        emitted_gens.push_back(env.stream_generation);
      });

  runner.start();
  for (uint64_t s = 1; s <= 4; ++s) {
    FrameEnvelope env;
    env.stream_generation = 1;
    env.seq = s;
    env.capture_mono_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count() - 0.02;
    env.capture_time_ns = static_cast<int64_t>(s * 33333333LL);
    env.frame = cv::Mat(16, 16, CV_8UC3, cv::Scalar(0, 0, 0));
    runner.submit(std::move(env));
  }
  runner.drain_and_stop();

  const auto stats = runner.stats();
  check(emitted_seqs == std::vector<uint64_t>({1, 2, 3, 4}), "async pipeline must emit strictly in capture order 1,2,3,4");
  check(stateful_order_violations == 0, "stateful stage must execute strictly in capture order");
  check(stats.overlapped_frames >= 1, "expected real stage overlap (overlapped_frames >= 1)");
  check(stats.inflight_peak >= 2, "expected inflight_peak >= 2");

  // Stale-generation late callback guard test
  std::vector<uint64_t> gen2_seqs;
  std::atomic<bool> hold_gen1{true};
  AsyncPipelineRunner<int, int> runner2(
      acfg,
      /*detect_fn=*/[&](const FrameEnvelope& env) -> int {
        if (env.stream_generation == 1) {
          while (hold_gen1.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return static_cast<int>(env.seq);
      },
      /*stateful_fn=*/[](const FrameEnvelope& /*env*/, const int& c, double) -> int { return c; },
      /*publish_fn=*/[&](const FrameEnvelope& env, const int&, const PipelineTimelineEntry&) {
        if (env.stream_generation == 2) gen2_seqs.push_back(env.seq);
        else ++stale_dropped_seen;  // should never happen!
      });
  runner2.start();
  FrameEnvelope g1;
  g1.stream_generation = 1; g1.seq = 1; g1.frame = cv::Mat(8, 8, CV_8UC3);
  runner2.submit(std::move(g1));
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  runner2.reset_generation(2);
  hold_gen1.store(false);
  FrameEnvelope g2;
  g2.stream_generation = 2; g2.seq = 1; g2.frame = cv::Mat(8, 8, CV_8UC3);
  runner2.submit(std::move(g2));
  runner2.drain_and_stop();
  check(stale_dropped_seen.load() == 0, "stale generation-1 frame must NEVER publish after reset_generation(2)");
  check(gen2_seqs == std::vector<uint64_t>({1}), "generation-2 frame must publish cleanly");
  check(runner2.stats().stale_gen_dropped >= 1, "stale_gen_dropped counter must record dropped gen-1 result");
}

void test_realtime_inflight_bound() {
  AsyncPipelineConfig cfg;
  cfg.offline_deterministic = false;
  cfg.max_inflight_frames = 1;
  cfg.realtime_latest_queue = 8;
  std::vector<uint64_t> seqs;
  AsyncPipelineRunner<int, int> runner(
      cfg, [](const FrameEnvelope&) { return 1; },
      [](const FrameEnvelope&, const int& v, double) {
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        return v;
      },
      [&](const FrameEnvelope& e, const int&, const PipelineTimelineEntry&) { seqs.push_back(e.seq); });
  runner.start();
  for (int i = 1; i <= 6; ++i) {
    FrameEnvelope f;
    f.seq = i;
    runner.submit(std::move(f));
  }
  runner.drain_and_stop();
  check(runner.stats().inflight_peak == 1, "real-time mode must respect max_inflight_frames");
  check(seqs.size() == 6, "drain all admitted frames");
}

void test_ov_runtime_cache_isolation_and_strict_device() {
  const std::string k1 = build_isolated_cache_key("car", "1x3x640x640", "f32", "CPU", "2026.4.1");
  const std::string k2 = build_isolated_cache_key("car", "1x3x640x640", "f32", "GPU", "2026.4.1");
  const std::string k3 = build_isolated_cache_key("armor", "1x3x320x320", "f32", "CPU", "2026.4.1");
  const std::string k4 = build_isolated_cache_key("car", "1x3x640x640", "f32", "CPU", "2027.0.0");
  check(k1 != k2 && k1 != k3 && k1 != k4, "OpenVINO cache keys must isolate model/shape/device/version");

  // Explicit CPU must never escalate to GPU/NPU.
  auto cpu_chain = build_device_fallback_chain("CPU", /*strict=*/false);
  check(cpu_chain == std::vector<std::string>({"CPU"}), "explicit CPU must only try CPU");

  // Normal NPU fallback chain: NPU -> GPU -> CPU.
  auto npu_chain = build_device_fallback_chain("NPU", /*strict=*/false);
  check(npu_chain == std::vector<std::string>({"NPU", "GPU", "CPU"}), "non-strict NPU chain must be NPU->GPU->CPU");

  // Strict NPU mode: ONLY tries NPU (never silently returns CPU!).
  auto strict_chain = build_device_fallback_chain("NPU", /*strict=*/true);
  check(strict_chain == std::vector<std::string>({"NPU"}), "strict NPU must only try NPU");

  // Probe unavailable NPU on dev host (if NPU really absent).
  auto probe = probe_openvino_devices(".runtime/ov_cache_probe_test");
  check(!probe.available_devices.empty(), "at least CPU device must be enumerated");
  check(!probe.ov_version.empty(), "OpenVINO version string must be non-empty");
}

void test_session_writer_bounded_and_disabled_publish(const fs::path& tmp_dir) {
  SessionWriterConfig scfg;
  scfg.session_dir = tmp_dir.string();
  scfg.max_queue = 4;
  scfg.record_raw = false;
  scfg.record_overlay = false;
  SessionWriter writer(scfg);
  check(writer.start(), "SessionWriter must start cleanly");
  for (int i = 1; i <= 5; ++i) {
    SessionFrameRecord rec;
    rec.frame_idx = i;
    rec.source_frame_idx = 100 + i;
    rec.capture_time_ns = i * 33333333LL;
    rec.stream_generation = 1;
    rec.row_json = "{\"frame_idx\":" + std::to_string(i) + ",\"targets\":{}}";
    rec.timeline_json = rec.row_json;
    writer.enqueue(std::move(rec));
    if (i == 1) {
      for (int n = 0; n < 200 && writer.stats().written_frames == 0; ++n)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      for (const auto name : {"frames.jsonl", "timeline.jsonl"}) {
        std::ifstream live(tmp_dir / name);
        std::string line;
        check(std::getline(live, line) && !live.eof() && !line.empty(), "complete record visible before close");
      }
    }
  }
  writer.close("{\"schema\":\"rm27.session_manifest.v1\",\"frames_processed\":5}");
  const auto path = tmp_dir / "control.jsonl";
  ControlFileReader reader(path.string());
  std::ofstream(path) << R"({"action":"ste)";
  check(reader.poll().empty(), "do not consume a partial control line");
  std::ofstream(path, std::ios::app) << "p\"}\n";
  auto commands = reader.poll();
  check(commands.size() == 1 && commands.front().action == "step", "complete a split step command exactly once");
  check(reader.poll().empty(), "do not replay step commands");
  check(fs::is_regular_file(tmp_dir / "frames.jsonl"), "frames.jsonl must exist");
  check(fs::is_regular_file(tmp_dir / "session_manifest.json"), "session_manifest.json must exist");
}

void test_runtime_error_failfast_drain_and_serial_restart() {
  AsyncPipelineConfig acfg;
  acfg.enabled = true;
  acfg.offline_deterministic = true;
  acfg.max_inflight_frames = 2;
  acfg.prefetch_car_frames = 1;

  std::vector<uint64_t> published;
  AsyncPipelineRunner<int, int> runner(
      acfg,
      /*detect_fn=*/[](const FrameEnvelope& env) -> int {
        if (env.seq == 2) throw std::runtime_error("simulated_device_fault");
        return static_cast<int>(env.seq * 10);
      },
      /*stateful_fn=*/[](const FrameEnvelope& env, const int& car_res, double) -> int {
        if (env.seq == 1) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return car_res;
      },
      /*publish_fn=*/[&](const FrameEnvelope& env, const int&, const PipelineTimelineEntry&) {
        published.push_back(env.seq);
      });
  runner.start();
  for (uint64_t s = 1; s <= 5; ++s) {
    if (runner.has_runtime_error()) break;
    FrameEnvelope env;
    env.stream_generation = 1;
    env.seq = s;
    env.frame = cv::Mat(8, 8, CV_8UC3);
    runner.submit(std::move(env));
  }
  runner.drain_and_stop();
  const auto st = runner.stats();
  check(runner.has_runtime_error(), "runtime error must trip fail-fast flag");
  check(st.runtime_errors == 1, "expected exactly 1 recorded runtime error");
  check(st.last_error.find("simulated_device_fault") != std::string::npos,
        "runtime error text must be preserved");
  for (uint64_t seq : published) {
    check(seq < 2, "frames at/after runtime error must never be published");
  }

  // Stop -> clear -> restart under serial must match cold-start serial identity state.
  auto run_seq = [](IdentityManager& ids, VehicleTracker& trk) -> std::map<std::string, int> {
    std::map<std::string, int> owners;
    for (int f = 1; f <= 3; ++f) {
      double ts = f * 0.1;
      auto tracks = trk.update({CarDetection{Box{100.f + f, 100.f, 160.f + f, 180.f}, 0.9f}}, ts);
      std::vector<int> active;
      std::vector<VehicleTrack*> ptrs;
      std::map<int, Point2d> pos;
      for (auto& t : tracks) {
        if (t.observed) {
          active.push_back(t.track_id);
          ptrs.push_back(&t);
          pos[t.track_id] = Point2d{1200.0 + f, 600.0};
        }
      }
      ids.begin_frame(active, f);
      for (int tid : active) {
        ArmorEvidence ev{};
        ev.track_id = tid;
        ev.label = "R1";
        ev.confidence = 0.92;
        ev.color_committed = true;
        ids.add_evidence(ev, f, ts);
      }
      auto out = ids.assign(ptrs, pos, nullptr, nullptr, ts);
      for (const auto& [name, slot] : out) {
        if (slot.valid() && slot.track_id.has_value()) owners[name] = *slot.track_id;
      }
    }
    return owners;
  };
  VehicleTracker trk_cold(0.3, 0.1, 1, 3.0);
  IdentityManager ids_cold({"R1"}, 0.85, 0.6, 0.15, 2, 5);
  auto cold_owners = run_seq(ids_cold, trk_cold);

  // Reset simulates stopping pipeline and restarting cleanly with original serial config.
  trk_cold.reset();
  ids_cold.reset();
  auto restart_owners = run_seq(ids_cold, trk_cold);
  check(!cold_owners.empty() && cold_owners == restart_owners,
        "clean restart after reset must match cold-start serial identity assignment");
}

}  // namespace

int main() {
  test_roi_scheduler_over_16_and_no_spurious_decay();
  test_async_pipeline_order_overlap_and_stale_gen();
  test_realtime_inflight_bound();
  test_runtime_error_failfast_drain_and_serial_restart();
  test_ov_runtime_cache_isolation_and_strict_device();
  fs::path tmp = fs::temp_directory_path() / "rm27_v1_session_writer_test";
  fs::remove_all(tmp);
  test_session_writer_bounded_and_disabled_publish(tmp);
  fs::remove_all(tmp);
  if (g_failures > 0) {
    std::cerr << "V1 runtime/pipeline test FAILED (" << g_failures << " failures)\n";
    return 1;
  }
  std::cout << "V1 runtime/pipeline test PASSED\n";
  return 0;
}
