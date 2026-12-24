#include "radar/session_writer.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

namespace radar {

SessionWriter::SessionWriter(SessionWriterConfig cfg) : cfg_(std::move(cfg)) {
  if (cfg_.max_queue == 0) cfg_.max_queue = 16;
  if (cfg_.video_fps <= 0.0) cfg_.video_fps = 25.0;
}

SessionWriter::~SessionWriter() {
  close("");
}

bool SessionWriter::start() {
  std::lock_guard<std::mutex> lk(mtx_);
  if (running_) return true;
  if (cfg_.session_dir.empty()) return false;
  try {
    fs::create_directories(cfg_.session_dir);
    fs::create_directories(fs::path(cfg_.session_dir) / "events");
  } catch (const std::exception& e) {
    stats_.write_errors += 1;
    stats_.last_error = e.what();
    return false;
  }
  stopping_ = false;
  running_ = true;
  worker_ = std::thread(&SessionWriter::worker_loop, this);
  return true;
}

void SessionWriter::enqueue(SessionFrameRecord rec) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (!running_ || stopping_) return;
  if (queue_.size() >= cfg_.max_queue) {
    queue_.pop_front();
    stats_.dropped_frames += 1;
  }
  queue_.push_back(std::move(rec));
  cv_.notify_one();
}

void SessionWriter::close(const std::string& manifest_json) {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (running_) {
      stopping_ = true;
      cv_.notify_all();
    }
  }
  if (worker_.joinable()) {
    worker_.join();
  }
  {
    std::lock_guard<std::mutex> lk(mtx_);
    running_ = false;
    stopping_ = false;
  }
  if (!manifest_json.empty() && !cfg_.session_dir.empty()) {
    try {
      fs::create_directories(cfg_.session_dir);
      std::ofstream ofs(fs::path(cfg_.session_dir) / "session_manifest.json",
                        std::ios::out | std::ios::trunc);
      if (!ofs.is_open()) throw std::runtime_error("cannot write session_manifest.json");
      ofs << manifest_json << "\n";
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(mtx_);
      stats_.write_errors += 1;
      stats_.last_error = e.what();
      std::cerr << "[SessionWriter] WARNING: " << e.what() << "\n";
    }
  }
}

SessionWriterStats SessionWriter::stats() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return stats_;
}

void SessionWriter::worker_loop() {
  fs::path base(cfg_.session_dir);
  std::ofstream frames_ofs(base / "frames.jsonl", std::ios::out | std::ios::trunc);
  std::ofstream csv_ofs(base / "targets.csv", std::ios::out | std::ios::trunc);
  std::ofstream tl_ofs;
  bool tl_opened = false;
  if (csv_ofs.is_open()) {
    csv_ofs << "frame_idx,source_frame_idx,capture_time_ns,stream_generation,role,state,valid,x_cm,y_cm,confidence,track_id\n";
  }

  cv::VideoWriter raw_writer;
  cv::VideoWriter overlay_writer;
  const int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');

  while (true) {
    SessionFrameRecord rec;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_.wait(lk, [&]() { return !queue_.empty() || stopping_; });
      if (queue_.empty() && stopping_) break;
      rec = std::move(queue_.front());
      queue_.pop_front();
    }

    try {
      if (!rec.row_json.empty()) {
        if (!frames_ofs.is_open() || !frames_ofs.good()) {
          throw std::runtime_error("frames.jsonl stream error (disk full or permission denied)");
        }
        frames_ofs << rec.row_json << '\n' << std::flush;
        if (!frames_ofs) throw std::runtime_error("cannot flush frames.jsonl");
      }
      if (!rec.csv_rows.empty() && csv_ofs.is_open() && csv_ofs.good()) {
        csv_ofs << rec.csv_rows;
      }
      if (!rec.timeline_json.empty()) {
        if (!tl_opened) {
          tl_ofs.open(base / "timeline.jsonl", std::ios::out | std::ios::trunc);
          tl_opened = true;
        }
        tl_ofs << rec.timeline_json << '\n' << std::flush;
        if (!tl_ofs) throw std::runtime_error("cannot flush timeline.jsonl");
      }
      if (cfg_.record_raw && !rec.raw_frame.empty()) {
        if (!raw_writer.isOpened()) {
          raw_writer.open((base / "raw.mp4").string(), fourcc, cfg_.video_fps, rec.raw_frame.size());
          if (!raw_writer.isOpened()) {
            throw std::runtime_error("failed to open raw.mp4 VideoWriter");
          }
        }
        raw_writer.write(rec.raw_frame);
      }
      if (cfg_.record_overlay && !rec.overlay_frame.empty()) {
        if (!overlay_writer.isOpened()) {
          overlay_writer.open((base / "overlay.mp4").string(), fourcc, cfg_.video_fps, rec.overlay_frame.size());
          if (!overlay_writer.isOpened()) {
            throw std::runtime_error("failed to open overlay.mp4 VideoWriter");
          }
        }
        overlay_writer.write(rec.overlay_frame);
      }
      if (rec.save_snapshot && !rec.overlay_frame.empty()) {
        char name[96];
        std::snprintf(name, sizeof(name), "snap_f%06d%s%s.jpg",
                      rec.frame_idx,
                      rec.snapshot_tag.empty() ? "" : "_",
                      rec.snapshot_tag.c_str());
        if (cv::imwrite((base / "events" / name).string(), rec.overlay_frame, {cv::IMWRITE_JPEG_QUALITY, 90})) {
          std::lock_guard<std::mutex> lk(mtx_);
          stats_.snapshots_saved += 1;
        }
      }
      std::lock_guard<std::mutex> lk(mtx_);
      stats_.written_frames += 1;
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(mtx_);
      stats_.write_errors += 1;
      stats_.last_error = e.what();
      std::cerr << "[SessionWriter] WARNING: " << e.what() << "\n";
    }
  }

  if (raw_writer.isOpened()) raw_writer.release();
  if (overlay_writer.isOpened()) overlay_writer.release();
  if (frames_ofs.is_open()) frames_ofs.flush();
  if (csv_ofs.is_open()) csv_ofs.flush();
  if (tl_ofs.is_open()) tl_ofs.flush();
}

}  // namespace radar
