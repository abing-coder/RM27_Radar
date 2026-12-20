"""Tests for M1 robust homography solver, holdout evaluation, and atomic calibration bundle writer."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from calibration_solver import (
    CalibrationValidationError,
    build_calibration_metadata,
    calibration_meta_path_for,
    save_calibration_bundle_atomic,
    solve_homography,
    validate_undistortion_policy,
)


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    hom = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    q = hom @ H.T
    return q[:, :2] / q[:, 2:3]


def test_m1_four_point_compat_and_multipoint_ransac_with_holdout():
    H_true = np.array([
        [0.9, 0.05, 100.0],
        [-0.02, 1.5, 200.0],
        [1e-5, 2e-5, 1.0],
    ], dtype=np.float64)
    img_4 = np.array([[100, 100], [900, 120], [950, 700], [80, 680]], dtype=np.float64)
    map_4 = _project(H_true, img_4)
    r4 = solve_homography(img_4, map_4, side="B", img_size=(1600, 1000), map_span=(1500, 2800))
    assert r4.is_four_point_compat is True
    assert r4.reproj_max_px < 1e-2

    # Multi-point with one gross outlier must be rejected by RANSAC+LS.
    img_m = np.array([
        [100, 100], [500, 110], [900, 120],
        [110, 400], [520, 410], [930, 420],
        [90, 700], [510, 710], [940, 720],
    ], dtype=np.float64)
    map_m = _project(H_true, img_m)
    map_m[4] += np.array([180.0, -140.0])  # gross outlier

    hold_img = np.array([[300, 250], [750, 550], [200, 800]], dtype=np.float64)
    hold_map = _project(H_true, hold_img)
    hold_meta = [
        {"layer": "ground", "distance_m": 10.0},
        {"layer": "elevated", "distance_m": 20.0},
        {"layer": "ground", "distance_m": 22.0, "is_edge": True},
    ]
    rm = solve_homography(
        img_m, map_m, side="B", img_size=(1600, 1000), map_span=(1500, 2800),
        holdout_image_pts=hold_img, holdout_map_pts=hold_map, holdout_meta=hold_meta,
    )
    assert rm.is_four_point_compat is False
    assert not rm.inlier_mask[4]
    assert rm.inlier_mask.sum() == 8
    assert rm.holdout_metrics["error_cm"]["max"] < 0.05
    assert rm.holdout_metrics["by_layer_cm"]["ground"]["count"] == 2
    assert rm.holdout_metrics["by_layer_cm"]["elevated"]["count"] == 1
    assert rm.holdout_metrics["by_range_cm"]["near"]["count"] == 1
    assert rm.holdout_metrics["by_range_cm"]["far"]["count"] == 2
    assert rm.holdout_metrics["by_region_cm"]["edge"]["count"] >= 1


@pytest.mark.parametrize("case,img,mp,kwargs,expected_code", [
    (
        "collinear",
        [[100, 100], [200, 200], [300, 300], [400, 400]],
        [[10, 10], [20, 40], [60, 40], [60, 80]],
        {},
        "collinear_points",
    ),
    (
        "duplicate",
        [[100, 100], [100, 100], [300, 100], [100, 300]],
        [[10, 10], [20, 40], [60, 40], [60, 80]],
        {},
        "duplicate_points",
    ),
    (
        "non_finite",
        [[100, 100], [float("nan"), 100], [300, 100], [100, 300]],
        [[10, 10], [20, 40], [60, 40], [60, 80]],
        {},
        "non_finite_points",
    ),
    (
        "inverted",
        [[100, 100], [300, 100], [300, 300], [100, 300]],
        [[300, 100], [100, 100], [100, 300], [300, 300]],
        {},
        "inverted_orientation",
    ),
    (
        "resolution_mismatch",
        [[100, 100], [1900, 100], [300, 300], [100, 300]],
        [[100, 100], [300, 100], [300, 300], [100, 300]],
        {"img_size": (1600, 1000)},
        "resolution_mismatch",
    ),
    (
        "double_undistortion",
        [[100, 100], [300, 100], [300, 300], [100, 300]],
        [[100, 100], [300, 100], [300, 300], [100, 300]],
        {"points_already_undistorted": True, "apply_undistort_now": True},
        "double_undistortion",
    ),
])
def test_m1_rejects_invalid_calibration_inputs(case, img, mp, kwargs, expected_code):
    with pytest.raises(CalibrationValidationError) as exc:
        solve_homography(img, mp, **kwargs)
    assert exc.value.code == expected_code, f"{case}: got {exc.value.code}"


def test_m1_double_undistortion_helper():
    validate_undistortion_policy(False, True)
    validate_undistortion_policy(True, False)
    with pytest.raises(CalibrationValidationError) as exc:
        validate_undistortion_policy(True, True)
    assert exc.value.code == "double_undistortion"


def test_m1_atomic_bundle_save_preserves_old_on_failure(tmp_path):
    npy_path = tmp_path / "calib_b.npy"
    meta_path = calibration_meta_path_for(npy_path)
    npz_path = tmp_path / "calib_b_points.npz"

    m_old = np.stack([np.eye(3, dtype=np.float64)] * 2)
    meta_old = build_calibration_metadata(
        side="B", map_season="2027", map_mask_path=None,
        image_width=1600, image_height=1000, span_x=1500.0, span_y=2800.0,
    )
    save_calibration_bundle_atomic(
        npy_path, m_old, meta_old,
        points_npz_path=npz_path,
        points_payload={"matrices": m_old},
    )
    assert npy_path.is_file() and meta_path.is_file() and npz_path.is_file()
    old_meta_text = meta_path.read_text(encoding="utf-8")
    old_npy_bytes = npy_path.read_bytes()

    m_new = m_old * 2.0
    meta_new = dict(meta_old, image_width=1920)
    with pytest.raises(RuntimeError, match="injected atomic swap failure"):
        save_calibration_bundle_atomic(
            npy_path, m_new, meta_new,
            points_npz_path=npz_path,
            points_payload={"matrices": m_new},
            fail_after_meta_for_test=True,
        )
    assert meta_path.read_text(encoding="utf-8") == old_meta_text
    assert npy_path.read_bytes() == old_npy_bytes
    assert json.loads(meta_path.read_text(encoding="utf-8"))["image_width"] == 1600
