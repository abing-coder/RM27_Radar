from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_e1a_forensics  # noqa: E402
import sim_scenes  # noqa: E402


def test_e1a_scenarios_cover_all_isolated_and_swapped_cases() -> None:
    scenarios = run_e1a_forensics.build_e1a_scenarios()
    names = [s.name for s in scenarios]
    assert names == [
        "blue_B1_only",
        "blue_B7_only",
        "blue_B1_B7_native",
        "blue_B1_B7_swapped",
        "blue_B3_only",
        "blue_far_R1_R7",
        "red_R1_only",
        "red_R7_only",
        "red_R1_R7_native",
        "red_R1_R7_swapped",
        "red_R3_only",
        "red_far_B1_B7",
    ]
    # Isolated ROS domain IDs & Gazebo ports (no collisions across the 12 runs)
    assert len({s.ros_domain_id for s in scenarios}) == len(scenarios)
    assert len({s.gazebo_port for s in scenarios}) == len(scenarios)


def test_e1a_pose_swap_preserves_physical_models_and_swaps_slots() -> None:
    base = sim_scenes.get_scene("rules_2027_8car")
    scenarios = {s.name: s for s in run_e1a_forensics.build_e1a_scenarios()}

    blue_swap = run_e1a_forensics.materialize_scene_specs(scenarios["blue_B1_B7_swapped"], base)
    assert set(blue_swap.keys()) == {"rm_robot_b1", "rm_robot_b7"}
    assert blue_swap["rm_robot_b1"].target == "B1"
    assert blue_swap["rm_robot_b1"].number == "1"
    assert blue_swap["rm_robot_b7"].target == "B7"
    assert blue_swap["rm_robot_b7"].number == "7"
    assert blue_swap["rm_robot_b1"].spawn_pose == base["rm_robot_b7"].spawn_pose
    assert blue_swap["rm_robot_b7"].spawn_pose == base["rm_robot_b1"].spawn_pose

    red_swap = run_e1a_forensics.materialize_scene_specs(scenarios["red_R1_R7_swapped"], base)
    assert set(red_swap.keys()) == {"rm_robot_r1", "rm_robot_r7"}
    assert red_swap["rm_robot_r1"].target == "R1"
    assert red_swap["rm_robot_r7"].target == "R7"
    assert red_swap["rm_robot_r1"].spawn_pose == base["rm_robot_r7"].spawn_pose
    assert red_swap["rm_robot_r7"].spawn_pose == base["rm_robot_r1"].spawn_pose


def test_e1a_summarizer_reports_raw_armor_out_of_roster_and_unexpected_ids(tmp_path: Path) -> None:
    scenarios = {s.name: s for s in run_e1a_forensics.build_e1a_scenarios()}
    scen = scenarios["red_R3_only"]
    specs = run_e1a_forensics.materialize_scene_specs(scen)

    diag_dir = tmp_path / "diag"
    diag_dir.mkdir(parents=True)
    eval_path = tmp_path / "eval.jsonl"

    diag_record = {
        "proc_seq": 1,
        "armor_class_names": ["B1", "B2", "B3", "B4", "B5", "B7", "R1", "R2", "R3", "R4", "R5", "R7"],
        "raw_car_detections": [{"box": [100.0, 200.0, 180.0, 300.0], "confidence": 0.9}],
        "tracks": [
            {
                "track_id": 7,
                "armor_queried": True,
                "armor_skip_reason": "",
                "roi_crop_file": "crops/f000001_t7.png",
                "armors": [
                    {
                        "raw_class_name": "R5",
                        "confidence": 0.88,
                        "light_color": "R",
                        "used_color_hold": False,
                        "resolved_label": "R5",
                        "armor_crop_file": "crops/f000001_t7_a0.png",
                        "top_k": [
                            {"class_id": 10, "class_name": "R5", "score": 0.88},
                            {"class_id": 8, "class_name": "R3", "score": 0.09},
                        ],
                    }
                ],
                "raw_scores": {"R5": 0.88},
                "proposed_label": "R5",
                "confirmed_after": "R5",
                "identity_reject_reason": "",
                "raw_proj_referee_xy": [1000.0, 1100.0],
                "box_bottom_proj_referee_xy": [1010.0, 1100.0],
            }
        ],
        "out_of_roster_targets": {"R5": {"x_cm": 1000.0, "y_cm": 1100.0}},
        "targets": {},
    }
    (diag_dir / "diag_frames.jsonl").write_text(json.dumps(diag_record) + "\n", encoding="utf-8")

    eval_record = {
        "unexpected_valid_ids": ["R5"],
        "robots": {
            "R3": {"state": "missing", "err_cm": None},
        },
    }
    eval_path.write_text(json.dumps(eval_record) + "\n", encoding="utf-8")

    summary = run_e1a_forensics.summarize_e1a_scenario(scen, specs, diag_dir, eval_path)
    assert summary["raw_armor_class_counts"] == {"R5": 1}
    assert summary["top2_runner_up_counts"] == {"R5->R3": 1}
    assert summary["resolved_label_counts"] == {"R5": 1}
    assert summary["out_of_roster_counts"] == {"R5": 1}
    assert summary["unexpected_eval_ids"] == {"R5": 1}
    assert summary["proj_092_vs_100_diff_cm"] == {"count": 1, "mean": 10.0, "max": 10.0}

    md = run_e1a_forensics.format_forensic_markdown([summary])
    assert "red_R3_only" in md
    assert "R5:1" in md
