"""Unit tests for H2 per-hop simulation timing analyzer (sim/gazebo only)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim/scripts"))
import analyze_sim_timing as ast  # noqa: E402


def test_h2_per_hop_timing_and_clock_domain_separation(tmp_path: Path):
    ev = tmp_path / "eval.jsonl"
    rows = [
        {
            "run_id": "t", "side": "blue", "sim_epoch": 1, "avail_sim_epoch": 1,
            "rx_seq": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "rx_sim_stamp_ns": 1_200_000_000, "proc_start_sim_stamp_ns": 1_220_000_000,
            "avail_sim_stamp_ns": 1_300_000_000,
            "rx_mono_s": 100.0, "proc_start_mono_s": 100.015, "proc_done_mono_s": 100.055,
            "eval_rx_mono_s": 100.060, "decode_wall_ms": 12.0, "infer_ms": 38.0,
            "diag_write_wall_ms": 5.0, "clock_hz_est": 100.0,
            "robots": {"R1": {"gt_status": "ok"}, "B1": {"gt_status": "no_gt"}},
        },
        {
            "run_id": "t", "side": "blue", "sim_epoch": 1, "avail_sim_epoch": 1,
            "rx_seq": 3, "proc_seq": 2, "image_stamp_ns": 1_250_000_000,
            "rx_sim_stamp_ns": 1_700_000_000, "proc_start_sim_stamp_ns": 1_720_000_000,
            "avail_sim_stamp_ns": 1_850_000_000,
            "rx_mono_s": 100.25, "proc_start_mono_s": 100.270, "proc_done_mono_s": 100.320,
            "eval_rx_mono_s": 100.325, "decode_wall_ms": 14.0, "infer_ms": 48.0,
            "diag_write_wall_ms": 22.0, "clock_hz_est": 100.0,
            "robots": {"R1": {"gt_status": "ok"}, "B1": {"gt_status": "ok"}},
        },
    ]
    ev.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = ast.analyze_timing_run(tmp_path)
    assert rep["frames"] == 2
    assert rep["dropped_rx_seq"] == 1
    assert rep["already_stale_frames"] == 1  # 600ms > 500ms; 300ms <= 500ms
    assert rep["already_stale_rate"] == 0.5
    assert rep["gt_unknown_rate"] == 0.25
    assert rep["sim_clock_ms"]["img_to_rx_sim"]["med"] == 325.0
    assert rep["sim_clock_ms"]["img_to_avail_sim"]["med"] == 450.0
    assert rep["wall_clock_ms"]["decode_wall"]["med"] == 13.0
    assert rep["wall_clock_ms"]["infer_wall"]["med"] == 43.0
    assert rep["wall_clock_ms"]["diag_write_wall"]["med"] == 13.5
