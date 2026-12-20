"""Offline baseline probe, run against the checked-out FieldProjector.

The half-scale case specifies a continuous vertical map of 750 x 1400 units.
A rejected asset is an acceptable result when metadata is unavailable.
"""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = r"""
#include "radar/projector.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  int failures = 0;
  for (int scale : {1, 2}) {
    for (char side : {'B', 'R'}) {
      radar::RadarConfig cfg{};
      cfg.side = side;
      cfg.calib_red = cfg.calib_blue = argv[1];
      cfg.map_mask = cfg.map_backup = std::string(argv[2]) + std::to_string(scale) + ".png";
      try {
        radar::FieldProjector projector(cfg);
        auto xy = projector.project_image_point(750./scale, 1400./scale, 1500, 2800);
        auto cm = projector.convert_map_point(xy).second;
        bool pass = std::hypot(cm.x - 1400., cm.y - 750.) <= 0.01;
        std::cout << "scale=1/" << scale << " side=" << side << " center_cm="
                  << cm.x << "," << cm.y << (pass ? " OK" : " FAIL") << "\n";
        if (!pass) ++failures;
      } catch (const std::exception& e) {
        // Exceptions require manual review. Never count arbitrary errors as valid rejections.
        std::cerr << "scale=1/" << scale << " side=" << side << " error=" << e.what() << "\n";
        return 2;
      }
    }
  }
  return failures ? 1 : 0;
}
"""


def main():
    with tempfile.TemporaryDirectory(prefix="rm27-probe-") as tmp:
        path = Path(tmp)
        np.save(path / "h.npy", np.stack([np.eye(3)] * 2))
        for scale in (1, 2):
            mask = np.zeros((2800 // scale, 1500 // scale, 3), dtype=np.uint8)
            if not cv2.imwrite(str(path / f"mask{scale}.png"), mask):
                raise OSError("cannot write probe mask")
        flags = shlex.split(subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "opencv4"], text=True))
        exe = path / "probe"
        subprocess.run(["c++", "-std=c++17", "-Icpp/include", "cpp/src/projector.cpp",
                        "cpp/src/npy_loader.cpp", "-x", "c++", "-", "-o", str(exe), *flags],
                       input=SOURCE, text=True, cwd=ROOT, check=True)
        return subprocess.run([str(exe), str(path / "h.npy"), str(path / "mask")]).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"probe setup failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
