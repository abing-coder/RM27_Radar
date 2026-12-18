"""Phase 2 tests: independent GT-to-camera-box track labeling & isolation invariants."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_SCRIPTS = REPO_ROOT / "sim" / "scripts"
if str(SIM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SIM_SCRIPTS))

from eval_e2_projection import PinholeCameraModel  # noqa: E402
from label_patrol_tracks_independent import label_patrol_sequence, project_gt_robot_bbox  # noqa: E402


def test_independent_labeler_mutation_invariance_and_overlap(tmp_path: Path) -> None:
    cam_r = PinholeCameraModel.from_gazebo_side("R")

    # Separate targets seen by Red camera:
    # R1 around (877, 490, -6.9), R3 around (1170, 1020, 22.8)
    # Overlapping pair near Blue high/ground side seen by Red camera:
    # B4=(1640, 960, 24.4) and B1=(1660, 965, -6.9)
    gt_rows = [
        {"target": "R1", "stamp_ns": 1_000_000_000, "x_cm": 877.0, "y_cm": 490.0, "z_cm": -6.9},
        {"target": "R3", "stamp_ns": 1_000_000_000, "x_cm": 1170.0, "y_cm": 1020.0, "z_cm": 22.8},
        {"target": "B4", "stamp_ns": 1_000_000_000, "x_cm": 1640.0, "y_cm": 960.0, "z_cm": 24.4},
        {"target": "B1", "stamp_ns": 1_000_000_000, "x_cm": 1650.0, "y_cm": 958.0, "z_cm": 24.4},
    ]
    gt_path = tmp_path / "eval.gt.jsonl"
    gt_path.write_text("\n".join(json.dumps(r) for r in gt_rows) + "\n", encoding="utf-8")

    p_r1 = project_gt_robot_bbox(cam_r, 877.0, 490.0, -6.9)
    p_b4 = project_gt_robot_bbox(cam_r, 1640.0, 960.0, 24.4)
    assert p_r1 is not None and p_b4 is not None

    diag_a = {
        "proc_seq": 1,
        "side": "red",
        "image_stamp_ns": 1_010_000_000,
        "tracks": [
            {
                "track_id": 10,
                "car_box": list(p_r1["bbox"]),
                "final_target": "R7",
                "proposed_label": "R5",
                "armors": [{"resolved_label": "R7", "confidence": 0.99}],
            },
            {
                "track_id": 11,
                "car_box": list(p_b4["bbox"]),
                "final_target": "B4",
                "armors": [{"resolved_label": "B4", "confidence": 0.95}],
            },
            {
                "track_id": 12,
                "observed": True,
                "car_box": [20.0, 800.0, 80.0, 880.0],
                "final_target": "B3",
            },
            {
                "track_id": 13,
                "observed": False,
                "car_box": [120.0, 400.0, 170.0, 450.0],
                "final_target": "R4",
            },
        ],
    }
    diag_b = json.loads(json.dumps(diag_a))
    diag_b["tracks"][0]["final_target"] = "R1"
    diag_b["tracks"][0]["err_cm"] = 9999.0
    diag_b["tracks"][0]["armors"] = [{"resolved_label": "B1", "confidence": 0.01}]
    diag_b["tracks"][1]["final_target"] = "R5"

    p_diag_a = tmp_path / "diag_a.jsonl"
    p_diag_b = tmp_path / "diag_b.jsonl"
    p_out_a = tmp_path / "labels_a.jsonl"
    p_out_b = tmp_path / "labels_b.jsonl"
    p_diag_a.write_text(json.dumps(diag_a) + "\n", encoding="utf-8")
    p_diag_b.write_text(json.dumps(diag_b) + "\n", encoding="utf-8")

    label_patrol_sequence(p_diag_a, gt_path, p_out_a, side="R")
    label_patrol_sequence(p_diag_b, gt_path, p_out_b, side="R")

    assert p_out_a.read_text(encoding="utf-8") == p_out_b.read_text(encoding="utf-8")
    row = json.loads(p_out_a.read_text(encoding="utf-8").strip())
    assert row["tracks"]["10"]["true_label"] == "R1"
    assert row["tracks"]["10"]["unjudgeable"] is False
    assert row["tracks"]["10"]["occluded"] is False
    assert row["tracks"]["11"]["unjudgeable"] is True
    assert row["tracks"]["11"]["occluded"] is True
    assert row["tracks"]["11"]["true_label"] == ""
    assert row["tracks"]["12"]["true_label"] == "reject"
    assert row["tracks"]["12"]["unjudgeable"] is False
    assert row["tracks"]["13"]["unjudgeable"] is True
    assert row["tracks"]["13"]["true_label"] == ""
    assert row["tracks"]["13"]["reason"] == "unobserved_lost_track"


def test_independent_labeler_missing_inputs_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        label_patrol_sequence(tmp_path / "missing_diag.jsonl", tmp_path / "missing.gt.jsonl", tmp_path / "out.jsonl")


def test_independent_labeler_blue_side_string_matches_b(tmp_path: Path) -> None:
    cam_b = PinholeCameraModel.from_gazebo_side("B")
    p_b1 = project_gt_robot_bbox(cam_b, 2220.0, 1010.0, -6.9)
    assert p_b1 is not None
    gt_path = tmp_path / "eval.gt.jsonl"
    gt_path.write_text(
        json.dumps({"target": "B1", "stamp_ns": 1_000_000_000, "x_cm": 2220.0, "y_cm": 1010.0, "z_cm": -6.9}) + "\n",
        encoding="utf-8",
    )
    diag_path = tmp_path / "diag.jsonl"
    diag_path.write_text(
        json.dumps(
            {
                "proc_seq": 1,
                "side": "blue",
                "image_stamp_ns": 1_000_000_000,
                "tracks": [{"track_id": 4, "observed": True, "car_box": list(p_b1["bbox"])}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_blue = tmp_path / "labels_blue.jsonl"
    label_patrol_sequence(diag_path, gt_path, out_blue, side="blue")
    row = json.loads(out_blue.read_text(encoding="utf-8").strip())
    assert row["tracks"]["4"]["true_label"] == "B1"
    assert row["tracks"]["4"]["unjudgeable"] is False
