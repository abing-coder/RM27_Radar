"""R2 fail-first tests: generation/checksum-bound calibration bundles, runtime C++ metadata checks, and strict bounds."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import calibration_solver as cs  # noqa: E402
import preflight_check as pc  # noqa: E402


def test_r2_atomic_bundle_binds_generation_and_hashes_and_rolls_back(tmp_path: Path) -> None:
    npy = tmp_path / "cal.npy"
    meta_p = cs.calibration_meta_path_for(npy)
    npz = tmp_path / "pts.npz"
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(mask), np.zeros((2800, 1500, 3), dtype=np.uint8))

    H1 = np.stack([np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)], axis=0)
    H2 = np.stack([np.eye(3, dtype=np.float64) * 2.0, np.eye(3, dtype=np.float64)], axis=0)
    H2[0, 2, 2] = 1.0

    m1 = cs.build_calibration_metadata(
        side="B", map_season="2027", map_mask_path=mask, image_width=1600, image_height=1000
    )
    cs.save_calibration_bundle_atomic(npy, H1, m1, points_npz_path=npz, points_payload={"pts": np.zeros((4, 2))})
    saved_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert saved_meta.get("generation_id"), "metadata must include generation_id"
    assert saved_meta.get("npy_sha256") == cs.sha256_file(npy), "metadata must bind npy_sha256"
    assert saved_meta.get("npz_sha256") == cs.sha256_file(npz), "metadata must bind npz_sha256"

    # Simulated crash halfway through replacing bundle must roll back cleanly to gen 1.
    m2 = cs.build_calibration_metadata(
        side="B", map_season="2027", map_mask_path=mask, image_width=1600, image_height=1000
    )
    with pytest.raises(RuntimeError):
        cs.save_calibration_bundle_atomic(
            npy, H2, m2, points_npz_path=npz, points_payload={"pts": np.ones((4, 2))}, fail_after_meta_for_test=True
        )
    after_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert after_meta["generation_id"] == saved_meta["generation_id"]
    assert after_meta["npy_sha256"] == cs.sha256_file(npy)
    assert np.allclose(np.load(npy), H1)

    # Simulate torn mix-up (gen2 .npy paired with gen1 .meta.json): preflight MUST reject.
    np.save(npy, H2)
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(yaml.safe_dump({
        "runtime": {"profile": "demo"},
        "global": {"state": "B", "map_season": "2027", "camera_mode": "test"},
        "referee": {"transport": "disabled"},
        "paths": {
            "map_images": {"mask": str(mask), "backup": str(mask)},
            "calibration": {"blue": str(npy), "season": "2027"},
            "models": {"car": str(ROOT / "models/car_openvino_model"), "armor_batch": str(ROOT / "models/armor_batch_openvino_model")},
        },
    }), encoding="utf-8")
    rep = pc.run_preflight_check(cfg_p, repo_root=ROOT)
    assert not rep["ok"]
    assert any("calibration_generation_mismatch" in c["detail"] for c in rep["checks"] if not c["ok"])


def test_r2_preflight_checks_season_mask_and_crop_scale(tmp_path: Path) -> None:
    npy = tmp_path / "cal.npy"
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(mask), np.zeros((2800, 1500, 3), dtype=np.uint8))
    H = np.stack([np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)], axis=0)
    meta = cs.build_calibration_metadata(
        side="B", map_season="2026", map_mask_path=mask, image_width=1600, image_height=1000, scale_x=0.0
    )
    cs.save_calibration_bundle_atomic(npy, H, meta)
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(yaml.safe_dump({
        "runtime": {"profile": "demo"},
        "global": {"state": "B", "map_season": "2027", "camera_mode": "test"},
        "referee": {"transport": "disabled"},
        "paths": {
            "map_images": {"mask": str(mask), "backup": str(mask)},
            "calibration": {"blue": str(npy), "season": "2027"},
            "models": {"car": str(ROOT / "models/car_openvino_model"), "armor_batch": str(ROOT / "models/armor_batch_openvino_model")},
        },
    }), encoding="utf-8")
    rep = pc.run_preflight_check(cfg_p, repo_root=ROOT)
    assert not rep["ok"]
    details = " ".join(c["detail"] for c in rep["checks"] if not c["ok"])
    assert "calibration_season_mismatch" in details or "calibration_crop_scale_invalid" in details


def test_r2_holdout_splits_pixel_residual_and_cm_error() -> None:
    H = np.eye(3, dtype=np.float64)
    img_pts = [[100.0, 200.0], [1400.0, 200.0], [1400.0, 2600.0], [100.0, 2600.0]]
    map_pts = [[100.0, 200.0], [1400.0, 200.0], [1400.0, 2600.0], [100.0, 2600.0]]
    # Holdout has a 2 px shift in x -> on 1500x2800 cm map, 2 px == 2.0 cm.
    hold_img = [[752.0, 1400.0], [752.0, 50.0]]
    hold_map = [[750.0, 1400.0], [750.0, 50.0]]
    hold_meta = [{"layer": "ground", "distance_m": 10.0}, {"layer": "slope_edge", "distance_m": 22.0, "is_edge": True}]
    res = cs.solve_homography(
        img_pts, map_pts, side="B", img_size=(1500, 2800), map_span=(1500.0, 2800.0),
        holdout_image_pts=hold_img, holdout_map_pts=hold_map, holdout_meta=hold_meta,
    )
    hm = res.holdout_metrics
    assert abs(hm["reproj_px"]["mean"] - 2.0) < 1e-3
    assert abs(hm["error_cm"]["mean"] - 2.0) < 1e-3
    assert "slope_edge" in hm["by_layer_cm"]
    assert "near" in hm["by_range_cm"] and "far" in hm["by_range_cm"]
    assert "edge" in hm["by_region_cm"] and "interior" in hm["by_region_cm"]
