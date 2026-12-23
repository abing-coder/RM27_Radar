#include "radar/runtime_control.hpp"

#include <nlohmann/json.hpp>

#include <fstream>

namespace radar {

ControlFileReader::ControlFileReader(std::string path) : path_(std::move(path)) {}

std::vector<ControlCommand> ControlFileReader::poll() {
  std::vector<ControlCommand> out;
  if (path_.empty()) return out;
  std::ifstream ifs(path_, std::ios::in);
  if (!ifs.is_open()) return out;
  ifs.seekg(0, std::ios::end);
  const std::streamoff end_pos = ifs.tellg();
  if (end_pos < offset_) {
    offset_ = 0;  // file truncated / restarted
  }
  ifs.seekg(offset_, std::ios::beg);
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    try {
      auto j = nlohmann::json::parse(line);
      ControlCommand cmd;
      cmd.action = j.value("action", "");
      cmd.frame = j.value("frame", static_cast<int64_t>(0));
      cmd.speed = j.value("speed", 1.0);
      cmd.loop = j.value("loop", false);
      cmd.tag = j.value("tag", "");
      if (!cmd.action.empty()) out.push_back(std::move(cmd));
    } catch (...) {
      // Ignore partial or malformed command line until next newline.
    }
  }
  ifs.clear();
  ifs.seekg(0, std::ios::end);
  const std::streamoff new_pos = ifs.tellg();
  if (new_pos >= 0) offset_ = new_pos;
  return out;
}

}  // namespace radar
