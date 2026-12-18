from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools" / "digit_verifier"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import export_crops_and_manifest  # noqa: E402
import export_mobilenetv2_ov  # noqa: E402


def test_e3_manifest_separates_sim_and_real_domains(tmp_path: Path) -> None:
    diag_dir = tmp_path / "blue_B7_only" / "diag"
    crops_dir = diag_dir / "crops"
    crops_dir.mkdir(parents=True)
    img = np.zeros((16, 24, 3), dtype=np.uint8)
    crop_file = crops_dir / "f000001_t1_a0.png"
    roi_file = crops_dir / "f000001_t1.png"
    cv2.imwrite(str(crop_file), img)
    cv2.imwrite(str(roi_file), img)

    rec = {
        "proc_seq": 1,
        "tracks": [
            {
                "track_id": 1,
                "roi_crop_file": "crops/f000001_t1.png",
                "armors": [
                    {
                        "raw_class_name": "B1",
                        "confidence": 0.22,
                        "light_color": "B",
                        "resolved_label": "B1",
                        "armor_crop_file": "crops/f000001_t1_a0.png",
                        "top_k": [
                            {"class_name": "B1", "score": 0.22},
                            {"class_name": "B7", "score": 0.01},
                        ],
                    }
                ],
            }
        ],
    }
    (diag_dir / "diag_frames.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    out_csv = tmp_path / "manifest.csv"
    out_json = tmp_path / "manifest.json"
    summary = export_crops_and_manifest.collect_manifest_from_e1a_dir(
        tmp_path, source_domain="sim", out_csv=out_csv, out_json=out_json
    )
    assert summary["source_domain"] == "sim"
    assert summary["total_armor_crops"] == 1
    assert summary["rows"][0]["raw_class"] == "B1"
    assert summary["rows"][0]["suggested_true_label"] == "B7"
    assert summary["rows"][0]["label_status"] == "isolated_gt_hint"
    assert out_csv.is_file()
    assert out_json.is_file()


def test_e3_preprocess_matches_cpp_square_pad_and_imagenet_norm() -> None:
    roi = np.zeros((20, 40, 3), dtype=np.uint8)
    roi[:, :] = [255, 128, 0]  # BGR
    nchw = export_mobilenetv2_ov.preprocess_roi_bgr_to_nchw(roi, input_size=64)
    assert nchw.shape == (1, 3, 64, 64)
    assert nchw.dtype == np.float32
    # Black zero pad top row, center column -> RGB=(0,0,0) normalized
    np.testing.assert_allclose(nchw[0, 0, 2, 32], (0.0 - 0.485) / 0.229, atol=1e-4)
    # Center pixel RGB=(0, 128, 255) normalized
    np.testing.assert_allclose(nchw[0, 0, 32, 32], (0.0 - 0.485) / 0.229, atol=1e-4)
    np.testing.assert_allclose(nchw[0, 1, 32, 32], ((128.0 / 255.0) - 0.456) / 0.224, atol=1e-4)
    np.testing.assert_allclose(nchw[0, 2, 32, 32], (1.0 - 0.406) / 0.225, atol=1e-4)


def test_e3_rm27_class_contract_and_export_if_torch_available(tmp_path: Path) -> None:
    assert export_mobilenetv2_ov.RM27_DIGIT_CLASSES == ["1", "2", "3", "4", "7", "reject"]
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("onnx")
    pytest.importorskip("openvino")
    meta = export_mobilenetv2_ov.export_and_benchmark(tmp_path / "ov", iters=5)
    assert meta["weight_status"] == "untrained_benchmark_only"
    assert meta["classes"] == ["1", "2", "3", "4", "7", "reject"]
    assert Path(meta["variants"]["fp16"]["xml_path"]).is_file()
    assert Path(meta["variants"]["fp32"]["xml_path"]).is_file()


def test_p4_manifest_dedup_cluster_and_no_cross_split_leakage(tmp_path: Path) -> None:
    import cv2
    import numpy as np
    import export_crops_and_manifest as ecm

    # Build 2 runs: run_train has 10 identical + 2 distinct crops; run_test has 1 unique + 1 identical leak
    runs_dir = tmp_path / "runs"
    for ridx, (rname, rsplit, side) in enumerate([("run_tr", "train", "B"), ("run_val", "val", "R"), ("run_te", "blind_test", "B")]):
        crops = runs_dir / rname / "crops"
        crops.mkdir(parents=True, exist_ok=True)
        # Deterministic synthetic pattern per run + shared leak pattern
        rng = np.random.default_rng(100 + ridx)
        base = rng.integers(20, 230, size=(32, 32, 3), dtype=np.uint8)
        cv2.putText(base, str(ridx + 1), (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for rep in range(5):
            cv2.imwrite(str(crops / f"uniq_{rep}.png"), base)

        roi = np.zeros((48, 48, 3), dtype=np.uint8)
        roi[10:38, 10:38] = (20 + ridx * 50, 80, 200)
        cv2.imwrite(str(crops / "empty_roi.png"), roi)

        # Shared duplicate image placed into both train and blind_test to verify quarantine/zero-leakage
        shared = np.full((28, 28, 3), 77, dtype=np.uint8)
        cv2.rectangle(shared, (4, 4), (24, 24), (255, 0, 0), 2)
        cv2.imwrite(str(crops / "shared.png"), shared)

    raw_records = []
    for rname, rsplit, side, td in [
        ("run_tr", "train", "B", "1"),
        ("run_val", "val", "R", "3"),
        ("run_te", "blind_test", "B", "7"),
    ]:
        for rep in range(5):
            raw_records.append(
                {
                    "run_id": rname,
                    "split": rsplit,
                    "scenario": "test_scen",
                    "camera_side": side,
                    "capture_mode": "patrol",
                    "source_domain": "sim_gazebo",
                    "frame_idx": rep + 1,
                    "track_id": 1,
                    "has_armor_candidate": True,
                    "armor_crop_path": str(runs_dir / rname / "crops" / f"uniq_{rep}.png"),
                    "roi_crop_path": str(runs_dir / rname / "crops" / "empty_roi.png"),
                    "raw_armor_class": f"{side}{td}",
                    "raw_armor_conf": 0.65,
                    "true_digit": td,
                    "true_target": f"{side}{td}",
                    "label_source": "independent_gt_box",
                    "review_status": "verified",
                    "license_info": "internal_sim",
                }
            )
        # Empty-armor visible box entry
        raw_records.append(
            {
                "run_id": rname,
                "split": rsplit,
                "scenario": "test_scen",
                "camera_side": side,
                "capture_mode": "patrol",
                "source_domain": "sim_gazebo",
                "frame_idx": 99,
                "track_id": 2,
                "has_armor_candidate": False,
                "armor_crop_path": "",
                "roi_crop_path": str(runs_dir / rname / "crops" / "empty_roi.png"),
                "raw_armor_class": "",
                "raw_armor_conf": 0.0,
                "true_digit": "4",
                "true_target": f"{side}4",
                "label_source": "independent_gt_box",
                "review_status": "verified",
                "license_info": "internal_sim",
            }
        )
        raw_records.append(
            {
                "run_id": rname,
                "split": rsplit,
                "scenario": "test_scen",
                "camera_side": side,
                "capture_mode": "patrol",
                "source_domain": "sim_gazebo",
                "frame_idx": 50,
                "track_id": 3,
                "has_armor_candidate": True,
                "armor_crop_path": str(runs_dir / rname / "crops" / "shared.png"),
                "roi_crop_path": str(runs_dir / rname / "crops" / "empty_roi.png"),
                "raw_armor_class": "B1",
                "raw_armor_conf": 0.50,
                "true_digit": td,
                "true_target": f"{side}{td}",
                "label_source": "independent_gt_box",
                "review_status": "verified",
                "license_info": "internal_sim",
            }
        )

    out_csv = tmp_path / "manifest.csv"
    out_summary = tmp_path / "manifest_summary.json"
    out_gate = tmp_path / "quality_gate.json"
    summary = ecm.build_dedup_dataset_manifest(
        raw_records, out_csv=out_csv, out_summary=out_summary, out_quality_gate=out_gate
    )
    # 5 repeats of uniq_0..4 collapse into 1 unique content/pixel/cluster per run!
    # Plus shared.png across splits must be resolved with ZERO cross-split leakage
    assert summary["cross_split_leakage"]["content_sha256"] == 0
    assert summary["cross_split_leakage"]["pixel_sha256"] == 0
    assert summary["cross_split_leakage"]["near_dup_cluster_id"] == 0
    assert summary["cross_split_leakage"]["run_id"] == 0
    assert summary["empty_armor_visible_entries"] == 3
    gate = json.loads(out_gate.read_text(encoding="utf-8"))
    assert "gate_passed" in gate
    assert gate["cross_split_leakage"]["near_dup_cluster_id"] == 0


def test_p4_missing_inputs_and_no_hardcoded_scratch_paths(tmp_path: Path) -> None:
    import export_crops_and_manifest as ecm

    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "tools/digit_verifier/export_crops_and_manifest.py",
        "tools/digit_verifier/export_mobilenetv2_ov.py",
        "sim/scripts/run_e1a_forensics.py",
    ):
        txt = (repo_root / rel).read_text(encoding="utf-8")
        assert "/home/abing/.gemini/" not in txt, f"Hardcoded user scratch path left in {rel}"

    with pytest.raises((FileNotFoundError, SystemExit)):
        ecm.main(["--e1a-root", str(tmp_path / "missing_dir"), "--out-csv", str(tmp_path / "m.csv"), "--out-json", str(tmp_path / "s.json")])
