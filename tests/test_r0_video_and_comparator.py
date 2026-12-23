"""R0 fail-first tests: hardened replay comparator, strict video failure handling, and shared template."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import compare_replay_outputs as cmp_out  # noqa: E402


def _make_positive_row(frame_idx: int = 1, *, src_idx: int = 1500, ts_ns: int = 150_000_000_000) -> dict:
    return {
        "frame_idx": frame_idx,
        "source_frame_idx": src_idx,
        "start_frame": 1500,
        "video_sha256": "abc123",
        "capture_time_ns": ts_ns,
        "clock_domain": "video_media_time",
        "point_source": "car_bottom",
        "targets": {
            "R1": {
                "state": "measured",
                "valid": True,
                "track_id": 1,
                "layer": "ground",
                "reject_reason": "",
                "fallback_reason": "",
                "source_used": "car_bottom",
                "anchor_px": [500.0, 600.0],
                "raw_position_cm": [1200.25, 750.40],
                "filtered_position_cm": [1200.20, 750.35],
                "predicted_position_cm": None,
                "position_cm": [1200.20, 750.35],
            }
        },
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    return path


def _find_cpp_bin() -> Path | None:
    env_bin = os.environ.get("RM27_RADAR_CPP_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    default = ROOT / "cpp" / "build" / "radar_vision_cpp"
    if default.is_file():
        return default
    return None


def _make_tiny_video(path: Path, num_frames: int = 5, w: int = 160, h: int = 120) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert writer.isOpened()
    for i in range(num_frames):
        img = np.full((h, w, 3), i * 20, dtype=np.uint8)
        writer.write(img)
    writer.release()
    return path


def test_r0_comparator_rejects_empty_and_missing_required_fields(tmp_path: Path) -> None:
    a = _write_jsonl(tmp_path / "empty_a.jsonl", [])
    b = _write_jsonl(tmp_path / "empty_b.jsonl", [])
    rc = cmp_out.main([str(a), str(b), "--json"])
    assert rc != 0

    # Both sides missing required keys (state/valid/track_id or clock_domain/targets).
    bad_a = [{"frame_idx": 1}]
    bad_b = [{"frame_idx": 1}]
    ok, diffs = cmp_out.compare_replay_rows(bad_a, bad_b)
    assert not ok
    assert diffs

    bad_t_a = [{"frame_idx": 1, "clock_domain": "video_media_time", "targets": {"R1": {"raw_position_cm": [1.0, 2.0]}}}]
    bad_t_b = copy.deepcopy(bad_t_a)
    ok2, diffs2 = cmp_out.compare_replay_rows(bad_t_a, bad_t_b)
    assert not ok2
    assert diffs2


@pytest.mark.parametrize(
    "mutator_name,mutator",
    [
        ("duplicate_frame_idx", lambda rows: rows.append(copy.deepcopy(rows[0]))),
        ("out_of_order_frame_idx", lambda rows: rows.__setitem__(0, {**rows[0], "frame_idx": 2})),
        ("video_sha_mismatch", lambda rows: rows[0].update({"video_sha256": "deadbeef"})),
        ("start_frame_mismatch", lambda rows: rows[0].update({"start_frame": 1501})),
        ("source_frame_idx_mismatch", lambda rows: rows[0].update({"source_frame_idx": 1501})),
        ("capture_time_mismatch", lambda rows: rows[0].update({"capture_time_ns": 150_000_000_001})),
        ("point_source_mismatch", lambda rows: rows[0].update({"point_source": "armor_bottom"})),
        ("nan_coord", lambda rows: rows[0]["targets"]["R1"].update({"raw_position_cm": [float("nan"), 750.0]})),
        ("one_sided_missing", lambda rows: rows[0]["targets"].pop("R1")),
        ("anchor_px_mismatch", lambda rows: rows[0]["targets"]["R1"].update({"anchor_px": [500.5, 600.0]})),
        ("source_used_mismatch", lambda rows: rows[0]["targets"]["R1"].update({"source_used": "armor_bottom"})),
        ("float_delta_over_tol", lambda rows: rows[0]["targets"]["R1"].update({"raw_position_cm": [1200.28, 750.40]})),
        ("int_cm_rounding_mismatch", lambda rows: rows[0]["targets"]["R1"].update({"raw_position_cm": [1200.49, 750.40]})),
    ],
)
def test_r0_comparator_single_field_mutation_fails(mutator_name: str, mutator) -> None:
    base = [_make_positive_row(1, src_idx=1500, ts_ns=150_000_000_000)]
    mut = copy.deepcopy(base)
    if mutator_name == "int_cm_rounding_mismatch":
        base[0]["targets"]["R1"]["raw_position_cm"] = [1200.496, 750.40]
        mut[0]["targets"]["R1"]["raw_position_cm"] = [1200.501, 750.40]
    else:
        mutator(mut)
    ok, diffs = cmp_out.compare_replay_rows(base, mut, float_tol_cm=0.01)
    assert not ok, f"mutation {mutator_name} should have failed"
    assert diffs


def test_r0_comparator_rejects_all_missing_when_positive_required(tmp_path: Path) -> None:
    row = {
        "frame_idx": 1,
        "clock_domain": "video_media_time",
        "targets": {
            "R1": {
                "state": "missing",
                "valid": False,
                "track_id": None,
                "raw_position_cm": None,
                "filtered_position_cm": None,
            }
        },
    }
    a = _write_jsonl(tmp_path / "m_a.jsonl", [row])
    b = _write_jsonl(tmp_path / "m_b.jsonl", [row])
    rc = cmp_out.main([str(a), str(b), "--require-positive", "--json"])
    assert rc != 0


def test_r0_shared_offline_template_exists_and_passes_preflight() -> None:
    tpl = ROOT / "configs" / "offline_video_template.yaml"
    assert tpl.is_file(), "configs/offline_video_template.yaml missing"
    data = yaml.safe_load(tpl.read_text(encoding="utf-8"))
    assert data["referee"]["transport"] == "disabled"
    assert data["global"]["camera_mode"] == "test"
    assert data["runtime"]["warmup_frames"] == 0


def test_r0_cpp_rejects_bad_video_seek_corrupt_and_early_eof(tmp_path: Path) -> None:
    cpp_bin = _find_cpp_bin()
    if cpp_bin is None:
        pytest.skip("radar_vision_cpp binary not found (set RM27_RADAR_CPP_BIN)")

    base_cfg_path = ROOT / "configs" / "offline_video_template.yaml"
    if not base_cfg_path.is_file():
        base_cfg_path = ROOT / "configs" / "demo.yaml"
    if not base_cfg_path.is_file():
        pytest.skip("no offline base template available")
    base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    base_cfg["runtime"]["warmup_frames"] = 0
    base_cfg["referee"]["transport"] = "disabled"
    base_cfg["inference"]["openvino_device"] = "CPU"
    base_cfg["inference"]["car_openvino_device"] = "CPU"
    base_cfg["inference"]["armor_openvino_device"] = "CPU"
    base_cfg["inference"]["openvino_cache_dir"] = str(tmp_path / "cache")

    def run_case(name: str, video_path: str, start_frame: int, frames: int) -> subprocess.CompletedProcess[str]:
        cfg = copy.deepcopy(base_cfg)
        cfg["global"]["camera_mode"] = "test"
        cfg["global"].setdefault("test", {})
        cfg["global"]["test"].update(video_path=video_path, start_frame=start_frame, loop=False)
        cfg_file = tmp_path / f"{name}.yaml"
        diag_file = tmp_path / f"{name}.jsonl"
        cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return subprocess.run(
            [str(cpp_bin), "--headless", "--config", str(cfg_file), "--frames", str(frames), "--diag-jsonl", str(diag_file)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )

    # 1. Missing video must NOT silently fall back to test_img.
    r_missing = run_case("missing", str(tmp_path / "does_not_exist.mp4"), 0, 2)
    assert r_missing.returncode != 0, f"missing video must fail, got rc=0: {r_missing.stdout}"

    # 2. Corrupt video must NOT silently fall back to test_img.
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"NOT_A_VALID_MP4")
    r_corrupt = run_case("corrupt", str(corrupt), 0, 2)
    assert r_corrupt.returncode != 0, f"corrupt video must fail, got rc=0: {r_corrupt.stdout}"

    # 3. Out-of-range seek must fail.
    tiny = _make_tiny_video(tmp_path / "tiny.mp4", num_frames=5)
    r_seek = run_case("seek_oob", str(tiny), 99, 2)
    assert r_seek.returncode != 0, f"out-of-range seek must fail, got rc=0: {r_seek.stdout}"

    # 4. Early EOF before requested --frames must fail.
    r_eof = run_case("early_eof", str(tiny), 0, 10)
    assert r_eof.returncode != 0, f"early EOF must fail, got rc=0: {r_eof.stdout}"


@pytest.mark.parametrize("change", [
    {"state": "occlusion_hold"}, {"state": "blind_prediction"},
    {"valid": False}, {"position_cm": None},
])
def test_require_measured_excludes_non_measurements(tmp_path, capsys, change):
    row = _make_positive_row(1, src_idx=1500, ts_ns=150_000_000_000)
    row["targets"]["R1"].update(change)
    path = _write_jsonl(tmp_path / "no_measurement.jsonl", [row])
    args = [str(path), str(path), "--json"]
    assert cmp_out.main(args + ["--require-positive"]) == 0
    legacy = json.loads(capsys.readouterr().out)
    assert legacy["positive_slots_a"] == 1
    assert legacy["measured_slots_a"] == 0
    assert cmp_out.main(args + ["--require-measured"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "NO_MEASURED_SAMPLES"


def test_require_measured_mixed_states(tmp_path, capsys):
    row = _make_positive_row(1, src_idx=1500, ts_ns=150_000_000_000)
    row["targets"]["B1"] = dict(row["targets"]["R1"], state="occlusion_hold")
    path = _write_jsonl(tmp_path / "mixed.jsonl", [row])
    assert cmp_out.main([str(path), str(path), "--require-measured", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["positive_slots_a"] == report["positive_slots_b"] == 2
    assert report["measured_slots_a"] == report["measured_slots_b"] == 1
    assert report["has_measured_samples"] is True
