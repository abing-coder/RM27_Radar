"""Offline calibration-scale probe, run against the checked-out FieldProjector.

Modes:
  default (M1): verifies (a) standard 1/1 B & R -> (1400, 750) OK,
                (b) half-scale without metadata rejects with calibration_scale_mismatch,
                (c) half-scale with explicit metadata (750x1400) -> B & R (1400, 750) OK.
  --baseline-legacy: runs the original M0 probe logic (fails on half-scale without metadata).
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LEGACY_SOURCE = r"""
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
        std::cerr << "scale=1/" << scale << " side=" << side << " error=" << e.what() << "\n";
        return 2;
      }
    }
  }
  return failures ? 1 : 0;
}
"""

M1_SOURCE = r"""
#include "radar/projector.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const std::string legacy_npy = argv[1];
  const std::string meta_npy = argv[2];
  const std::string mask_prefix = argv[3];
  int failures = 0;

  // (a) Standard 1/1 legacy .npy without metadata must map center to (1400, 750) on B & R.
  for (char side : {'B', 'R'}) {
    radar::RadarConfig cfg{};
    cfg.side = side;
    cfg.calib_red = cfg.calib_blue = legacy_npy;
    cfg.map_mask = cfg.map_backup = mask_prefix + "1.png";
    try {
      radar::FieldProjector projector(cfg);
      auto d = projector.project_image_point_detailed(750.0, 1400.0, 1500, 2800);
      bool pass = d.valid && std::hypot(d.referee_xy.x - 1400.0, d.referee_xy.y - 750.0) <= 0.01;
      std::cout << "case=standard_1_1 side=" << side << " center_cm="
                << d.referee_xy.x << "," << d.referee_xy.y
                << (pass ? " OK" : " FAIL") << "\n";
      if (!pass) ++failures;
    } catch (const std::exception& e) {
      std::cerr << "case=standard_1_1 side=" << side << " unexpected_error=" << e.what() << "\n";
      return 2;
    }
  }

  // (b) Half-scale without metadata must explicitly reject with calibration_scale_mismatch.
  for (char side : {'B', 'R'}) {
    radar::RadarConfig cfg{};
    cfg.side = side;
    cfg.calib_red = cfg.calib_blue = legacy_npy;
    cfg.map_mask = cfg.map_backup = mask_prefix + "2.png";
    try {
      radar::FieldProjector projector(cfg);
      (void)projector;
      std::cout << "case=half_no_meta side=" << side << " UNEXPECTED_ACCEPT FAIL\n";
      ++failures;
    } catch (const std::exception& e) {
      std::string msg = e.what();
      bool pass = msg.find("calibration_scale_mismatch") != std::string::npos;
      std::cout << "case=half_no_meta side=" << side << " rejected=" << (pass ? "calibration_scale_mismatch OK" : msg + " FAIL") << "\n";
      if (!pass) ++failures;
    }
  }

  // (c) Half-scale with explicit metadata (span 750x1400) must give (1400, 750) within 0.01 cm on B & R.
  for (char side : {'B', 'R'}) {
    radar::RadarConfig cfg{};
    cfg.side = side;
    cfg.calib_red = cfg.calib_blue = meta_npy;
    cfg.map_mask = cfg.map_backup = mask_prefix + "2.png";
    try {
      radar::FieldProjector projector(cfg);
      auto d = projector.project_image_point_detailed(375.0, 700.0, 1500, 2800);
      bool pass = d.valid && d.metadata_known &&
                  std::hypot(d.referee_xy.x - 1400.0, d.referee_xy.y - 750.0) <= 0.01;
      std::cout << "case=half_with_meta side=" << side << " center_cm="
                << d.referee_xy.x << "," << d.referee_xy.y
                << (pass ? " OK" : " FAIL") << "\n";
      if (!pass) ++failures;
    } catch (const std::exception& e) {
      std::cerr << "case=half_with_meta side=" << side << " unexpected_error=" << e.what() << "\n";
      return 2;
    }
  }

  return failures ? 1 : 0;
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-legacy", action="store_true", help="Run original M0 probe logic")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="rm27-probe-") as tmp:
        path = Path(tmp)
        np.save(path / "h.npy", np.stack([np.eye(3, dtype=np.float64)] * 2))
        np.save(path / "h_half.npy", np.stack([np.eye(3, dtype=np.float64)] * 2))
        (path / "h_half.meta.json").write_text(
            json.dumps({
                "schema_version": 1,
                "side": "",
                "portrait_roi": {"origin_x": 0.0, "origin_y": 0.0, "span_x": 750.0, "span_y": 1400.0},
                "unit": "half_cm",
            }),
            encoding="utf-8",
        )
        for scale in (1, 2):
            mask = np.zeros((2800 // scale, 1500 // scale, 3), dtype=np.uint8)
            if not cv2.imwrite(str(path / f"mask{scale}.png"), mask):
                raise OSError("cannot write probe mask")
        flags = shlex.split(subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "opencv4"], text=True))
        exe = path / "probe"
        src = LEGACY_SOURCE if args.baseline_legacy else M1_SOURCE
        subprocess.run(
            ["c++", "-std=c++17", "-Icpp/include", "cpp/src/projector.cpp",
             "cpp/src/npy_loader.cpp", "-x", "c++", "-", "-o", str(exe), *flags],
            input=src, text=True, cwd=ROOT, check=True,
        )
        if args.baseline_legacy:
            return subprocess.run([str(exe), str(path / "h.npy"), str(path / "mask")]).returncode
        return subprocess.run(
            [str(exe), str(path / "h.npy"), str(path / "h_half.npy"), str(path / "mask")]
        ).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"probe setup failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
