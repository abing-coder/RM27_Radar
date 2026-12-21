"""T0 fail-first & regression test: monocular_replay_cpp must honor YAML algorithm.identity.* options."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _make_dummy_calib(tmp_path: Path) -> tuple[Path, Path, Path]:
    calib_path = tmp_path / "arrays_blue.npy"
    mask_path = tmp_path / "mask.png"
    backup_path = tmp_path / "backup.png"
    import cv2

    mask = np.zeros((2800, 1500, 3), dtype=np.uint8)
    backup = np.zeros((1500, 2800, 3), dtype=np.uint8)
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(backup_path), backup)
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.save(calib_path, np.stack([H, H], axis=0).astype(np.float64))
    return calib_path, mask_path, backup_path


def _build_replay_cpp(tmp_path: Path) -> Path:
    exe = tmp_path / "monocular_replay_cpp"
    cmd = [
        "c++", "-std=c++17", "-O1",
        f"-I{REPO_ROOT / 'cpp/include'}",
        "-I/usr/include/eigen3",
        str(REPO_ROOT / "cpp/tests/monocular_replay_cpp.cpp"),
        *[str(REPO_ROOT / "cpp/src" / f) for f in (
            "config.cpp", "npy_loader.cpp", "projection_anchor.cpp", "projector.cpp",
            "tracker.cpp", "kalman.cpp", "blind_zone.cpp", "media_clock.cpp",
        )],
    ]
    flags = subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "opencv4"], text=True
    ).split()
    cmd.extend(flags)
    cmd.extend(["-lyaml-cpp", "-o", str(exe)])
    subprocess.check_call(cmd)
    return exe


def test_monocular_replay_cpp_loads_yaml_identity_options(tmp_path: Path) -> None:
    """YAML algorithm.identity.stale_label_timeout_s=1.0 must expire R1 without config_overrides."""
    calib_path, mask_path, backup_path = _make_dummy_calib(tmp_path)
    cfg = {
        "global": {"state": "B", "camera_mode": "test", "map_season": "2027", "map_size": [2800, 1500]},
        "runtime": {"profile": "demo"},
        "paths": {
            "calibration": {"blue": str(calib_path), "red": str(calib_path), "season": "2027"},
            "map_images": {
                "blue": str(backup_path), "red": str(backup_path),
                "mask": str(mask_path), "backup": str(backup_path),
            },
        },
        "algorithm": {
            "vehicle_tracker": {"high_confidence": 0.30, "low_confidence": 0.10, "confirm_hits": 1, "remove_seconds": 3.0},
            "identity": {
                "decay": 0.90,
                "min_confidence": 0.55,
                "min_margin": 0.12,
                "confirm_hits": 2,
                "switch_hits": 5,
                "stale_label_timeout_s": 1.0,
            },
        },
        "projection": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 0.92},
        "blind_zone": {"enabled": False},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # No config_overrides key! Confirm R1 at t=0.2, 0.4, then omit armor until t=2.0 (age=1.6 > 1.0).
    frames = [
        {
            "frame_idx": 1, "timestamp_s": 0.2, "img_w": 1600, "img_h": 1000,
            "car_dets": [{"box": [200, 200, 300, 300], "confidence": 0.9}],
            "armor_evs": [{"car_det_idx": 0, "label": "R1", "confidence": 0.9, "color_committed": True, "light_color": "R"}],
        },
        {
            "frame_idx": 2, "timestamp_s": 0.4, "img_w": 1600, "img_h": 1000,
            "car_dets": [{"box": [200, 200, 300, 300], "confidence": 0.9}],
            "armor_evs": [{"car_det_idx": 0, "label": "R1", "confidence": 0.9, "color_committed": True, "light_color": "R"}],
        },
        {
            "frame_idx": 3, "timestamp_s": 1.8, "img_w": 1600, "img_h": 1000,
            "car_dets": [{"box": [200, 200, 300, 300], "confidence": 0.9}],
            "armor_evs": [],
        },
    ]
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    inp.write_text("\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8")

    exe = _build_replay_cpp(tmp_path)
    res = subprocess.run([str(exe), str(cfg_path), str(inp), str(out)], capture_output=True, text=True)
    assert res.returncode == 0, f"monocular_replay_cpp failed: {res.stderr}"

    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 3
    assert rows[1]["targets"]["R1"]["state"] == "measured", "R1 must be confirmed at frame 2"
    assert rows[2]["targets"]["R1"]["state"] != "measured", (
        "R1 must expire when YAML stale_label_timeout_s=1.0 is honored (age=1.4s > 1.0s)"
    )
