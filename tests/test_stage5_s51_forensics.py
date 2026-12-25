from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_s51_funnel_invariants_and_skip_breakdown(tmp_path: Path) -> None:
    import eval_e2_projection as e2
    import robot_profiles as rp
    import stage4_visibility_eval as sve
    import stage5_funnel_and_forensics as s5f

    cam = e2.PinholeCameraModel.from_profile("rm27_s98_hd", "B")
    vis_scene = sve.VisibilityScene(cam, has_complete_field_geometry=True, armor_width_m=0.14, armor_height_m=0.125)
    geom_by_role = {r: rp.get_robot_geometry_spec("shared_2026", r) for r in ("1", "3", "4", "7")}
    # Place 3 visible enemy cars in front of Blue camera (world x < 0, facing +X -> yaw=0)
    gt_map = {}
    for tgt, wx, wy in (("R1", -1.0, -1.5), ("R3", -2.0, 0.0), ("R4", -1.5, 1.5)):
        rx, ry = e2.world_xy_to_referee_cm(wx, wy)
        gt_map[tgt] = {"x_cm": rx, "y_cm": ry, "z_cm": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
    vis_map = vis_scene.evaluate_frame_visibility(gt_map, geom_by_role)
    assert all(vis_map[t]["body_is_visible"] for t in gt_map)
    r1_corners = vis_map["R1"]["armors"]["front"]["corners_uv"]
    r1_arm = [
        min(p[0] for p in r1_corners), min(p[1] for p in r1_corners),
        max(p[0] for p in r1_corners), max(p[1] for p in r1_corners),
    ]

    _write_jsonl(tmp_path / "eval.gt.jsonl", [
        {"run_id": "fn1", "sim_epoch": 1, "target": t, "stamp_ns": 1_000_000_000, **v}
        for t, v in gt_map.items()
    ])
    # R1: full hit & measured <80cm; R3: low-conf only (0.10 < 0.18); R4: confirmed track with refresh_skip
    _write_jsonl(tmp_path / "diag" / "diag_frames.jsonl", [
        {
            "run_id": "fn1", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "roi_queries_requested": 1, "roi_queries_executed": 1,
            "raw_car_detections": [
                {"box": list(vis_map["R1"]["bbox"]), "confidence": 0.85},
                {"box": list(vis_map["R3"]["bbox"]), "confidence": 0.10},
                {"box": list(vis_map["R4"]["bbox"]), "confidence": 0.55},
            ],
            "tracks": [
                {
                    "track_id": 1, "state": "confirmed", "observed": True, "car_box": list(vis_map["R1"]["bbox"]),
                    "armor_queried": True, "roi_request_idx": 0, "armor_skip_reason": "",
                    "has_projection": True, "raw_clipped_referee_xy": [gt_map["R1"]["x_cm"], gt_map["R1"]["y_cm"]],
                    "armors": [{"raw_class_name": "R1", "resolved_label": "R1", "in_roster": True, "confidence": 0.85,
                                "color_committed": True, "light_color": "R", "box": r1_arm}],
                    "final_target": "R1", "final_state": "measured",
                },
                {
                    "track_id": 2, "state": "confirmed", "observed": True, "car_box": list(vis_map["R4"]["bbox"]),
                    "armor_queried": False, "armor_skip_reason": "refresh_skip",
                    "has_projection": True, "raw_clipped_referee_xy": [gt_map["R4"]["x_cm"], gt_map["R4"]["y_cm"]],
                    "armors": [], "final_target": "", "final_state": "",
                },
            ],
        }
    ])
    _write_jsonl(tmp_path / "eval.jsonl", [
        {
            "run_id": "fn1", "sim_epoch": 1, "proc_seq": 1, "image_stamp_ns": 1_000_000_000,
            "robots": {
                "R1": {"gt_status": "ok", "gt_selected_method": "exact", "state": "measured", "err_cm": 22.0},
                "R3": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"},
                "R4": {"gt_status": "ok", "gt_selected_method": "exact", "state": "missing"},
            },
        }
    ])

    replay_rows: list[dict] = []
    res = s5f.analyze_run_funnel(tmp_path, side="B", camera_profile="rm27_s98_hd", field_scene=None, replay_rows_out=replay_rows, has_complete_field_geometry=True)
    en = res["enemy"]
    assert en["s1_visible_body_gt"] == 3
    assert en["s2_raw_car_det_ge_low"] == 3
    assert en["s3_high_conf_eligible"] == 2
    assert en["s4_confirmed_obs_track"] == 2
    assert en["s5_armor_queried"] == 1
    assert en["s6_executed_transform"] == 1
    assert en["s7_own_plate_matched"] == 1
    assert en["s8_id_correct"] == 1
    assert en["s9_measured_lt80"] == 1
    assert en["drop_low_conf_no_track"] == 1
    assert en["drop_refresh_skip"] == 1
    assert en["roi_req_eq_exec_ok"] == 1
    assert en["track_queried_eq_frame_exec"] == 1
    # Monotonic funnel invariant
    vals = [
        en["s1_visible_body_gt"], en["s2_raw_car_det_ge_low"], en["s3_high_conf_eligible"],
        en["s4_confirmed_obs_track"], en["s5_armor_queried"], en["s6_executed_transform"],
        en["s7_own_plate_matched"], en["s8_id_correct"], en["s9_measured_lt80"],
    ]
    assert vals == sorted(vals, reverse=True)
    assert len(replay_rows) == 1 and len(replay_rows[0]["tracks"]) == 2


def test_s51_make_swapped_world_color_and_pose(tmp_path: Path) -> None:
    import stage5_funnel_and_forensics as s5f

    base_xml = """<sdf version="1.7"><world name="w">
      <include><uri>model://rm_robot_r1</uri><pose>1 2 0 0 0 0</pose></include>
      <include><uri>model://rm_robot_b1</uri><pose>10 2 0 0 0 3.14</pose></include>
      <include><uri>model://rm_robot_r7</uri><pose>3 4 0 0 0 0</pose></include>
      <include><uri>model://rm_robot_b7</uri><pose>8 4 0 0 0 3.14</pose></include>
    </world></sdf>"""
    bw = tmp_path / "base.world"
    bw.write_text(base_xml, encoding="utf-8")

    cw = s5f._make_swapped_world(bw, tmp_path / "color.world", swap_colors=True, swap_near_far_roles=False)
    croot = ET.fromstring(cw.read_text(encoding="utf-8"))
    by_uri = {inc.find("uri").text: inc.find("pose").text for inc in croot.findall(".//include")}
    # Poses swapped between R1/B1 and R7/B7 while URIs (model names) stay consistent with GT!
    assert by_uri["model://rm_robot_b1"] == "1 2 0 0 0 0"
    assert by_uri["model://rm_robot_r1"] == "10 2 0 0 0 3.14"
    assert by_uri["model://rm_robot_b7"] == "3 4 0 0 0 0"
    assert by_uri["model://rm_robot_r7"] == "8 4 0 0 0 3.14"

    pw = s5f._make_swapped_world(bw, tmp_path / "pose.world", swap_colors=False, swap_near_far_roles=True)
    proot = ET.fromstring(pw.read_text(encoding="utf-8"))
    p_by_uri = {inc.find("uri").text: inc.find("pose").text for inc in proot.findall(".//include")}
    assert p_by_uri["model://rm_robot_r1"] == "3 4 0 0 0 0"
    assert p_by_uri["model://rm_robot_r7"] == "1 2 0 0 0 0"
    assert p_by_uri["model://rm_robot_b1"] == "8 4 0 0 0 3.14"
    assert p_by_uri["model://rm_robot_b7"] == "10 2 0 0 0 3.14"


def test_s51_replay_schema_when_output_present() -> None:
    out_p = Path.home() / ".gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage5_logs/s51_identity_offline_ablation.json"
    if not out_p.is_file():
        pytest.skip("Offline replay JSON not yet generated")
    doc = json.loads(out_p.read_text(encoding="utf-8"))
    assert doc["schema"] == "uprising.radar.s51_identity_offline_ablation.v1"
    assert doc["run_count"] == 12
    names = {v["variant"] for v in doc["variants"]}
    assert {"I0", "C1", "C2_p0.5_f2", "C3_p0.5_f2"}.issubset(names)
