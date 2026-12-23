#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace radar {

struct ControlCommand {
  std::string action;  // pause, resume, step, seek, set_speed, set_loop, snapshot, restart, stop
  int64_t frame = 0;
  double speed = 1.0;
  bool loop = false;
  std::string tag;
};

class ControlFileReader {
 public:
  explicit ControlFileReader(std::string path);
  std::vector<ControlCommand> poll();
  bool enabled() const { return !path_.empty(); }

 private:
  std::string path_;
  std::streamoff offset_ = 0;
};

}  // namespace radar
