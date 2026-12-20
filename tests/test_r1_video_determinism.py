"""R1 fail-first tests: deterministic video media time, armor funnel parity, and extended diag schema."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import compare_replay_outputs as cmp_out  # noqa: E402

VIDEO = ROOT / "raw" / "ultra2025_radar_data" / "ultra2025_match.mp4"


def _find_cpp_bin() -> Path | None:
    env_bin = os.environ.get("RM27_RADAR_CPP_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    default = ROOT / "cpp" / "build" / "radar_vision_cpp"
    return default if default.is_file() else None


def _make_ultra_cfg(tmp_path: Path, name: str, *, start_frame: int = 1500, playback_speed: float = 1.0) -> Path:
    cfg = yaml.safe_load((ROOT / "configs" / "offline_video_template.yaml").read_text(encoding="utf-8"))
    images = {
        "blue": "raw/ultra2025_radar_data/calibration/map_blue.jpg",
        "mask": "raw/ultra2025_radar_data/calibration/map_mask.ultra2025.png",
        "backup": "raw/ultra2025_radar_data/calibration/map.jpg",
    }
    cfg["global"].update(state="B", map_season="ultra2025", camera_mode="test")
    cfg["global"]["test"].update(
        video_path=str(Path("raw/ultra2025_radar_data/ultra2025_match.mp4")),
        start_frame=start_frame,
        loop=False,
        playback_speed=playback_speed,
    )
    cfg["paths"].update(
        map_images=images,
        map_presets={"ultra2025": images},
        calibration={"blue": "raw/ultra2025_radar_data/calibration/blue.npy", "season": "ultra2025"},
    )
    cfg["inference"]["openvino_cache_dir"] = str(tmp_path / "ov_cache")
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_r1_video_media_time_funnel_and_speed_invariance(tmp_path: Path) -> None:
    cpp_bin = _find_cpp_bin()
    if cpp_bin is None or not VIDEO.is_file():
        pytest.skip("radar_vision_cpp or Ultra2025 video unavailable")

    cfg_fast = _make_ultra_cfg(tmp_path, "fast", start_frame=1500, playback_speed=4.0)
    cfg_slow = _make_ultra_cfg(tmp_path, "slow", start_frame=1500, playback_speed=0.5)
    out_fast = tmp_path / "fast.jsonl"
    out_slow = tmp_path / "slow.jsonl"

    for cfg_p, out_p in ((cfg_fast, out_fast), (cfg_slow, out_slow)):
        proc = subprocess.run(
            [str(cpp_bin), "--headless", "--config", str(cfg_p), "--frames", "40", "--diag-jsonl", str(out_p)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

    rows_fast = [json.loads(l) for l in out_fast.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_slow = [json.loads(l) for l in out_slow.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows_fast) == 40 and len(rows_slow) == 40

    # Deterministic media time: 40 frames at 10 FPS -> 3.900 s span regardless of playback_speed.
    r0 = rows_fast[0]
    assert r0["clock_domain"] == "video_media_time"
    assert r0["source_frame_idx"] == 1500
    assert "stream_generation" in r0
    assert "media_time_source" in r0
    assert "armors_raw" in r0 and "armors_post_topk" in r0 and "armors_in_roster" in r0
    assert "armors_color_committed" in r0 and "armors_identity_voted" in r0
    assert "armors_used_for_projection" in r0 and "out_of_roster_armors" in r0
    assert r0["armors"] == r0["armors_in_roster"]
    span_s = (rows_fast[-1]["capture_time_ns"] - rows_fast[0]["capture_time_ns"]) / 1e9
    assert abs(span_s - 3.9) < 1e-6, f"expected 3.9s media span, got {span_s}"

    # Per-target diagnostic fields must exist.
    r1_entry = rows_fast[-1]["targets"]["R1"]
    for key in ("anchor_px", "source_used", "layer", "reject_reason", "fallback_reason", "observed_at", "data_age_s"):
        assert key in r1_entry, f"missing target diagnostic key: {key}"

    # Frame 1529 (30th frame, index 29) has B2 out-of-roster detections in Ultra2025.
    f1529 = rows_fast[29]
    assert f1529["source_frame_idx"] == 1529
    assert f1529["out_of_roster_armors"] >= 1, f"expected B2 out-of-roster at frame 1529, got {f1529}"
    assert f1529["armors_post_topk"] == f1529["armors_in_roster"] + f1529["out_of_roster_armors"]

    # Playback speed 4.0 vs 0.5 must yield identical timestamps, states, and <=0.01 cm coords.
    ok, diffs = cmp_out.compare_replay_rows(rows_fast, rows_slow, float_tol_cm=0.01, time_tol_ns=0)
    assert ok, f"speed invariance failed: {diffs[:5]}"
    assert cmp_out.count_positive_slots(rows_fast) > 0


def test_r1_fixed_offline_sequences_crossing_occlusion_7to1(tmp_path: Path) -> None:
    replay_bin = None
    env_bin = os.environ.get("RM27_REPLAY_CPP_BIN")
    if env_bin and Path(env_bin).is_file():
        replay_bin = Path(env_bin)
    elif (ROOT / "cpp" / "build" / "monocular_replay_cpp").is_file():
        replay_bin = ROOT / "cpp" / "build" / "monocular_replay_cpp"
    if replay_bin is None:
        pytest.skip("monocular_replay_cpp not found (set RM27_REPLAY_CPP_BIN)")

    import numpy as np
    import cv2

    id_h = tmp_path / "id_h.npy"
    id_mask = tmp_path / "id_mask.png"
    H = np.stack([np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)], axis=0)
    np.save(id_h, H)
    cv2.imwrite(str(id_mask), np.zeros((2800, 1500, 3), dtype=np.uint8))

    cfg_p = tmp_path / "replay.yaml"
    cfg_p.write_text(yaml.safe_dump({
        "global": {"state": "B", "map_size": [2800, 1500]},
        "paths": {
            "calibration": {"blue": str(id_h), "red": str(id_h)},
            "map_images": {"mask": str(id_mask), "backup": str(id_mask)},
        },
        "algorithm": {
            "vehicle_tracker": {"confirm_hits": 1, "low_confidence": 0.1, "high_confidence": 0.3, "remove_seconds": 3.0},
            "identity": {"confirm_hits": 2, "min_confidence": 0.5, "min_margin": 0.1, "decay": 0.85, "switch_hits": 4},
            "lost_target": {"predict_seconds": 1.0},
        },
        "projection": {"point_source": "car_bottom", "car_x_ratio": 0.5, "car_y_ratio": 0.92},
        "blind_zone": {"enabled": False, "mode": "legacy"},
    }), encoding="utf-8")

    # Sequence covering: initial 7-vs-1 confusion, dense crossing (R1/R3), full occlusion, and reappearance.
    seq = []
    for f in range(1, 13):
        ts = f * 0.1
        car_dets = []
        armor_evs = []
        if f <= 3:
            # R7 briefly misclassified once as R1 then R7x2; plus R3 stable.
            car_dets = [
                {"box": [200, 300, 300, 420], "confidence": 0.9},
                {"box": [600, 300, 700, 420], "confidence": 0.9},
            ]
            lbl7 = "R1" if f == 1 else "R7"
            armor_evs = [
                {"car_det_idx": 0, "label": lbl7, "confidence": 0.85, "light_color": "R", "color_committed": True, "box": [230, 360, 270, 390]},
                {"car_det_idx": 1, "label": "R3", "confidence": 0.90, "light_color": "R", "color_committed": True, "box": [630, 360, 670, 390]},
            ]
        elif f <= 6:
            # Dense crossing toward center.
            x0 = 200 + (f - 3) * 100
            x1 = 600 - (f - 3) * 100
            car_dets = [
                {"box": [x0, 300, x0 + 100, 420], "confidence": 0.9},
                {"box": [x1, 300, x1 + 100, 420], "confidence": 0.9},
            ]
            armor_evs = [
                {"car_det_idx": 0, "label": "R7", "confidence": 0.90, "light_color": "R", "color_committed": True, "box": [x0 + 30, 360, x0 + 70, 390]},
                {"car_det_idx": 1, "label": "R3", "confidence": 0.90, "light_color": "R", "color_committed": True, "box": [x1 + 30, 360, x1 + 70, 390]},
            ]
        elif f <= 9:
            # Full occlusion (empty detections).
            pass
        else:
            # Reappearance after occlusion.
            car_dets = [
                {"box": [550, 300, 650, 420], "confidence": 0.9},
                {"box": [250, 300, 350, 420], "confidence": 0.9},
            ]
            armor_evs = [
                {"car_det_idx": 0, "label": "R7", "confidence": 0.92, "light_color": "R", "color_committed": True, "box": [580, 360, 620, 390]},
                {"car_det_idx": 1, "label": "R3", "confidence": 0.92, "light_color": "R", "color_committed": True, "box": [280, 360, 320, 390]},
            ]
        seq.append({"frame_idx": f, "timestamp_s": ts, "clock_domain": "video_media_time", "img_w": 1500, "img_h": 2800, "car_dets": car_dets, "armor_evs": armor_evs})

    inp = tmp_path / "seq.jsonl"
    out1 = tmp_path / "out1.jsonl"
    out2 = tmp_path / "out2.jsonl"
    inp.write_text("\n".join(json.dumps(r) for r in seq) + "\n", encoding="utf-8")
    for op in (out1, out2):
        proc = subprocess.run([str(replay_bin), str(cfg_p), str(inp), str(op)],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr + proc.stdout
    rc = cmp_out.main([str(out1), str(out2), "--require-positive", "--json"])
    assert rc == 0
    rows = [json.loads(l) for l in out1.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(r["targets"].get("R7", {}).get("state") == "measured" for r in rows[1:6])
    assert any(r["targets"].get("R7", {}).get("state") == "occlusion_hold" for r in rows[6:9])
    assert any(r["targets"].get("R7", {}).get("state") == "measured" for r in rows[9:])
