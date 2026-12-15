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
