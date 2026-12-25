"""Robust multi-point homography solver, holdout evaluator, and atomic bundle writer (M1)."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import uuid

import cv2
import numpy as np

FIELD_LENGTH_CM = 2800.0
FIELD_WIDTH_CM = 1500.0


class CalibrationValidationError(ValueError):
    """Raised with an explicit error code when calibration inputs fail validation."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass
class HomographyFitResult:
    matrix: np.ndarray
    inlier_mask: np.ndarray
    is_four_point_compat: bool
    reproj_mean_px: float
    reproj_median_px: float
    reproj_p95_px: float
    reproj_max_px: float
    condition_number: float
    jacobian_det_center: float
    holdout_metrics: dict[str, Any] = field(default_factory=dict)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibration_meta_path_for(calib_npy_path: str | Path) -> Path:
    p = Path(calib_npy_path)
    if p.suffix == ".npy":
        return p.with_suffix(".meta.json")
    return Path(str(p) + ".meta.json")


def map_point_to_referee_cm(
    xy: np.ndarray,
    side: str,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    span_x: float = FIELD_WIDTH_CM,
    span_y: float = FIELD_LENGTH_CM,
) -> np.ndarray:
    pts = np.asarray(xy, dtype=np.float64)
    u = (pts[..., 0] - origin_x) / span_x
    v = (pts[..., 1] - origin_y) / span_y
    if side == "R":
        rx = FIELD_LENGTH_CM * (1.0 - v)
        ry = FIELD_WIDTH_CM * (1.0 - u)
    elif side == "B":
        rx = FIELD_LENGTH_CM * v
        ry = FIELD_WIDTH_CM * u
    else:
        raise CalibrationValidationError("invalid_side", f"expected R or B, got {side!r}")
    return np.stack([rx, ry], axis=-1)


def _check_points_array(pts: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 4:
        raise CalibrationValidationError("insufficient_points", f"{label} must have shape (N>=4, 2)")
    if not np.all(np.isfinite(arr)):
        raise CalibrationValidationError("non_finite_points", f"{label} contains NaN or Inf")
    return arr


def _check_duplicates(pts: np.ndarray, label: str, eps: float = 1e-3) -> None:
    n = pts.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]) < eps:
                raise CalibrationValidationError(
                    "duplicate_points", f"{label} points {i} and {j} are duplicated"
                )


def _check_non_collinear(pts: np.ndarray, label: str, min_norm_sv: float = 1e-3) -> None:
    centered = pts - pts.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(centered))
    if scale < 1e-6:
        raise CalibrationValidationError("collinear_points", f"{label} points collapse to a single point")
    _, s, _ = np.linalg.svd(centered / scale, full_matrices=False)
    if s.size < 2 or s[1] < min_norm_sv:
        raise CalibrationValidationError("collinear_points", f"{label} points are collinear or near-collinear")


def _check_bounds(
    pts: np.ndarray,
    label: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    if (
        np.any(pts[:, 0] < x_min - 1e-6)
        or np.any(pts[:, 0] > x_max + 1e-6)
        or np.any(pts[:, 1] < y_min - 1e-6)
        or np.any(pts[:, 1] > y_max + 1e-6)
    ):
        raise CalibrationValidationError(
            "resolution_mismatch",
            f"{label} points lie outside expected bounds [{x_min},{x_max}] x [{y_min},{y_max}]",
        )


def _jacobian_det_at(H: np.ndarray, pt: np.ndarray) -> float:
    x, y = float(pt[0]), float(pt[1])
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if not math.isfinite(w) or abs(w) < 1e-9:
        raise CalibrationValidationError("near_singular_homography", "degenerate denominator at centroid")
    u = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
    v = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    j00 = (H[0, 0] - u * H[2, 0]) / w
    j01 = (H[0, 1] - u * H[2, 1]) / w
    j10 = (H[1, 0] - v * H[2, 0]) / w
    j11 = (H[1, 1] - v * H[2, 1]) / w
    return float(j00 * j11 - j01 * j10)


def validate_undistortion_policy(
    points_already_undistorted: bool,
    apply_undistort_now: bool,
) -> None:
    if points_already_undistorted and apply_undistort_now:
        raise CalibrationValidationError(
            "double_undistortion",
            "input pixels are already undistorted; refusing to apply undistortion a second time",
        )


def _summarize_errors(vals: np.ndarray) -> dict[str, Optional[float]]:
    if vals.size == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(np.max(vals)),
    }


def evaluate_holdout_cm(
    H: np.ndarray,
    holdout_image_pts: Sequence[Sequence[float]],
    holdout_map_pts: Sequence[Sequence[float]],
    side: str,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    span_x: float = FIELD_WIDTH_CM,
    span_y: float = FIELD_LENGTH_CM,
    holdout_meta: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    img = np.asarray(holdout_image_pts, dtype=np.float64)
    mp = np.asarray(holdout_map_pts, dtype=np.float64)
    if img.ndim != 2 or mp.ndim != 2 or img.shape != mp.shape or img.shape[1] != 2 or img.shape[0] == 0:
        raise CalibrationValidationError("invalid_holdout", "holdout arrays must be non-empty matching (M, 2)")
    if not np.all(np.isfinite(img)) or not np.all(np.isfinite(mp)):
        raise CalibrationValidationError("non_finite_points", "holdout points contain NaN or Inf")

    hom = np.concatenate([img, np.ones((img.shape[0], 1), dtype=np.float64)], axis=1)
    proj_h = hom @ H.T
    if np.any(~np.isfinite(proj_h[:, 2])) or np.any(np.abs(proj_h[:, 2]) < 1e-9):
        raise CalibrationValidationError("near_singular_homography", "degenerate denominator on holdout point")
    proj_map = proj_h[:, :2] / proj_h[:, 2:3]
    pred_cm = map_point_to_referee_cm(proj_map, side, origin_x, origin_y, span_x, span_y)
    gt_cm = map_point_to_referee_cm(mp, side, origin_x, origin_y, span_x, span_y)
    errs_cm = np.linalg.norm(pred_cm - gt_cm, axis=1)
    reproj_px = np.linalg.norm(proj_map - mp, axis=1)

    by_layer: dict[str, list[float]] = {}
    by_range: dict[str, list[float]] = {}
    by_region: dict[str, list[float]] = {}
    if holdout_meta is not None:
        if len(holdout_meta) != errs_cm.size:
            raise CalibrationValidationError("invalid_holdout", "holdout_meta length mismatch")
        for idx, meta in enumerate(holdout_meta):
            e = float(errs_cm[idx])
            if "layer" in meta:
                by_layer.setdefault(str(meta["layer"]), []).append(e)
            if "range_band" in meta:
                by_range.setdefault(str(meta["range_band"]), []).append(e)
            elif "distance_m" in meta:
                band = "near" if float(meta["distance_m"]) < 15.0 else "far"
                by_range.setdefault(band, []).append(e)
            edge_flag = bool(meta.get("is_edge", False))
            if not edge_flag:
                u = (mp[idx, 0] - origin_x) / span_x
                v = (mp[idx, 1] - origin_y) / span_y
                edge_flag = u <= 0.1 or u >= 0.9 or v <= 0.1 or v >= 0.9
            by_region.setdefault("edge" if edge_flag else "interior", []).append(e)
    else:
        for idx in range(errs_cm.size):
            u = (mp[idx, 0] - origin_x) / span_x
            v = (mp[idx, 1] - origin_y) / span_y
            edge_flag = u <= 0.1 or u >= 0.9 or v <= 0.1 or v >= 0.9
            by_region.setdefault("edge" if edge_flag else "interior", []).append(float(errs_cm[idx]))

    return {
        "error_cm": _summarize_errors(errs_cm),
        "reproj_px": _summarize_errors(reproj_px),
        "by_layer_cm": {k: _summarize_errors(np.asarray(v, dtype=np.float64)) for k, v in sorted(by_layer.items())},
        "by_range_cm": {k: _summarize_errors(np.asarray(v, dtype=np.float64)) for k, v in sorted(by_range.items())},
        "by_region_cm": {k: _summarize_errors(np.asarray(v, dtype=np.float64)) for k, v in sorted(by_region.items())},
    }


def _eval_single_plane_holdout(
    H: np.ndarray,
    image_pts: Sequence[Sequence[float]],
    map_pts: Sequence[Sequence[float]],
    *,
    side: str,
    origin_x: float,
    origin_y: float,
    span_x: float,
    span_y: float,
    meta: Optional[Sequence[Mapping[str, Any]]] = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    img = np.asarray(image_pts, dtype=np.float64)
    mp = np.asarray(map_pts, dtype=np.float64)
    if img.size == 0 and mp.size == 0:
        empty = _summarize_errors(np.array([], dtype=np.float64))
        return (
            {
                "count": 0,
                "error_cm": empty,
                "map_unit": dict(empty),
                "reproj_px": dict(empty),
                "by_layer_cm": {},
                "by_range_cm": {},
                "by_region_cm": {},
            },
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
    if img.ndim != 2 or mp.ndim != 2 or img.shape != mp.shape or img.shape[1] != 2:
        raise CalibrationValidationError("invalid_holdout", "holdout arrays must have matching shape (M, 2)")
    base = evaluate_holdout_cm(
        H, img, mp, side=side, origin_x=origin_x, origin_y=origin_y, span_x=span_x, span_y=span_y, holdout_meta=meta
    )
    hom = np.concatenate([img, np.ones((img.shape[0], 1), dtype=np.float64)], axis=1)
    proj_h = hom @ H.T
    proj_map = proj_h[:, :2] / proj_h[:, 2:3]
    map_unit_errs = np.linalg.norm(proj_map - mp, axis=1)
    pred_cm = map_point_to_referee_cm(proj_map, side, origin_x, origin_y, span_x, span_y)
    gt_cm = map_point_to_referee_cm(mp, side, origin_x, origin_y, span_x, span_y)
    cm_errs = np.linalg.norm(pred_cm - gt_cm, axis=1)

    px_errs = np.array([], dtype=np.float64)
    try:
        H_inv = np.linalg.inv(H)
        mp_hom = np.concatenate([mp, np.ones((mp.shape[0], 1), dtype=np.float64)], axis=1)
        inv_h = mp_hom @ H_inv.T
        if np.all(np.isfinite(inv_h[:, 2])) and np.all(np.abs(inv_h[:, 2]) >= 1e-9):
            proj_img = inv_h[:, :2] / inv_h[:, 2:3]
            px_errs = np.linalg.norm(proj_img - img, axis=1)
    except np.linalg.LinAlgError:
        px_errs = np.array([], dtype=np.float64)

    return (
        {
            "count": int(cm_errs.size),
            "error_cm": base["error_cm"],
            "map_unit": _summarize_errors(map_unit_errs),
            "reproj_px": _summarize_errors(px_errs),
            "by_layer_cm": base["by_layer_cm"],
            "by_range_cm": base["by_range_cm"],
            "by_region_cm": base["by_region_cm"],
        },
        cm_errs,
        map_unit_errs,
        px_errs,
    )


def evaluate_two_plane_holdout(
    matrices: np.ndarray,
    ground_holdout_image_pts: Sequence[Sequence[float]],
    ground_holdout_map_pts: Sequence[Sequence[float]],
    elevated_holdout_image_pts: Sequence[Sequence[float]],
    elevated_holdout_map_pts: Sequence[Sequence[float]],
    *,
    side: str,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    span_x: float = FIELD_WIDTH_CM,
    span_y: float = FIELD_LENGTH_CM,
    ground_meta: Optional[Sequence[Mapping[str, Any]]] = None,
    elevated_meta: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate independent holdout accuracy on both homography planes, separating px, map_unit, and cm."""
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.shape != (2, 3, 3) or not np.all(np.isfinite(arr)):
        raise CalibrationValidationError("invalid_matrices", f"expected finite (2,3,3) array, got {arr.shape}")
    g_res, g_cm, g_mu, g_px = _eval_single_plane_holdout(
        arr[0], ground_holdout_image_pts, ground_holdout_map_pts,
        side=side, origin_x=origin_x, origin_y=origin_y, span_x=span_x, span_y=span_y, meta=ground_meta,
    )
    e_res, e_cm, e_mu, e_px = _eval_single_plane_holdout(
        arr[1], elevated_holdout_image_pts, elevated_holdout_map_pts,
        side=side, origin_x=origin_x, origin_y=origin_y, span_x=span_x, span_y=span_y, meta=elevated_meta,
    )
    all_cm = np.concatenate([g_cm, e_cm]) if (g_cm.size or e_cm.size) else np.array([], dtype=np.float64)
    all_mu = np.concatenate([g_mu, e_mu]) if (g_mu.size or e_mu.size) else np.array([], dtype=np.float64)
    all_px = np.concatenate([g_px, e_px]) if (g_px.size or e_px.size) else np.array([], dtype=np.float64)
    return {
        "ground": g_res,
        "elevated": e_res,
        "overall": {
            "count": int(all_cm.size),
            "error_cm": _summarize_errors(all_cm),
            "map_unit": _summarize_errors(all_mu),
            "reproj_px": _summarize_errors(all_px),
        },
    }


def solve_homography(
    image_pts: Sequence[Sequence[float]],
    map_pts: Sequence[Sequence[float]],
    *,
    side: str = "B",
    img_size: Optional[tuple[int, int]] = None,
    map_origin: tuple[float, float] = (0.0, 0.0),
    map_span: Optional[tuple[float, float]] = None,
    ransac_reproj_thresh: float = 5.0,
    min_inliers: int = 4,
    max_cond_number: float = 1e7,
    check_orientation: bool = True,
    points_already_undistorted: bool = False,
    apply_undistort_now: bool = False,
    holdout_image_pts: Optional[Sequence[Sequence[float]]] = None,
    holdout_map_pts: Optional[Sequence[Sequence[float]]] = None,
    holdout_meta: Optional[Sequence[Mapping[str, Any]]] = None,
) -> HomographyFitResult:
    validate_undistortion_policy(points_already_undistorted, apply_undistort_now)
    img = _check_points_array(np.asarray(image_pts, dtype=np.float64), "image_pts")
    mp = _check_points_array(np.asarray(map_pts, dtype=np.float64), "map_pts")
    if img.shape[0] != mp.shape[0]:
        raise CalibrationValidationError("point_count_mismatch", "image_pts and map_pts lengths differ")
    _check_duplicates(img, "image_pts")
    _check_duplicates(mp, "map_pts")
    _check_non_collinear(img, "image_pts")
    _check_non_collinear(mp, "map_pts")

    if img_size is not None:
        iw, ih = img_size
        if iw <= 0 or ih <= 0:
            raise CalibrationValidationError("resolution_mismatch", f"invalid img_size={img_size}")
        _check_bounds(img, "image_pts", 0.0, float(iw), 0.0, float(ih))
    ox, oy = float(map_origin[0]), float(map_origin[1])
    sx, sy = (float(map_span[0]), float(map_span[1])) if map_span is not None else (FIELD_WIDTH_CM, FIELD_LENGTH_CM)
    if sx <= 0.0 or sy <= 0.0 or not (math.isfinite(sx) and math.isfinite(sy)):
        raise CalibrationValidationError("calibration_scale_mismatch", "map_span must be finite and positive")
    if map_span is not None:
        _check_bounds(mp, "map_pts", ox, ox + sx, oy, oy + sy)

    n = img.shape[0]
    is_four_pt = n == 4
    if is_four_pt:
        H = cv2.getPerspectiveTransform(img.astype(np.float32), mp.astype(np.float32)).astype(np.float64)
        inlier_mask = np.ones(4, dtype=bool)
    else:
        H_ransac, mask = cv2.findHomography(
            img.astype(np.float64),
            mp.astype(np.float64),
            method=cv2.RANSAC,
            ransacReprojThreshold=float(ransac_reproj_thresh),
        )
        if H_ransac is None or mask is None:
            raise CalibrationValidationError("fit_failed", "RANSAC homography estimation returned None")
        inlier_mask = mask.reshape(-1).astype(bool)
        if int(inlier_mask.sum()) < max(4, int(min_inliers)):
            raise CalibrationValidationError(
                "insufficient_inliers", f"only {int(inlier_mask.sum())} inliers (< {max(4, int(min_inliers))})"
            )
        _check_non_collinear(img[inlier_mask], "inlier image_pts")
        _check_non_collinear(mp[inlier_mask], "inlier map_pts")
        H, _ = cv2.findHomography(img[inlier_mask], mp[inlier_mask], method=0)
        if H is None:
            raise CalibrationValidationError("fit_failed", "LS refinement on RANSAC inliers failed")
        H = H.astype(np.float64)

    if not np.all(np.isfinite(H)):
        raise CalibrationValidationError("non_finite_homography", "estimated homography contains NaN or Inf")
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]

    # Condition number on normalized matrix prevents false positives from unit scaling.
    s_img = max(float(np.std(img)), 1.0)
    s_map = max(float(np.std(mp)), 1.0)
    T_img = np.array([[1.0 / s_img, 0.0, -img[:, 0].mean() / s_img],
                      [0.0, 1.0 / s_img, -img[:, 1].mean() / s_img],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
    T_map = np.array([[1.0 / s_map, 0.0, -mp[:, 0].mean() / s_map],
                      [0.0, 1.0 / s_map, -mp[:, 1].mean() / s_map],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
    H_norm = T_map @ H @ np.linalg.inv(T_img)
    cond = float(np.linalg.cond(H_norm))
    if not math.isfinite(cond) or cond > max_cond_number:
        raise CalibrationValidationError(
            "near_singular_homography", f"normalized condition number {cond:.2e} exceeds {max_cond_number:.2e}"
        )

    jdet = _jacobian_det_at(H, img[inlier_mask].mean(axis=0))
    if check_orientation and jdet <= 0.0:
        raise CalibrationValidationError(
            "inverted_orientation", f"homography reverses orientation (Jacobian det={jdet:.3e})"
        )

    hom = np.concatenate([img[inlier_mask], np.ones((int(inlier_mask.sum()), 1), dtype=np.float64)], axis=1)
    proj_h = hom @ H.T
    if np.any(~np.isfinite(proj_h[:, 2])) or np.any(np.abs(proj_h[:, 2]) < 1e-9):
        raise CalibrationValidationError("near_singular_homography", "degenerate denominator on training point")
    proj = proj_h[:, :2] / proj_h[:, 2:3]
    errs = np.linalg.norm(proj - mp[inlier_mask], axis=1)

    holdout_metrics: dict[str, Any] = {}
    if holdout_image_pts is not None and holdout_map_pts is not None:
        holdout_metrics = evaluate_holdout_cm(
            H, holdout_image_pts, holdout_map_pts, side=side,
            origin_x=ox, origin_y=oy, span_x=sx, span_y=sy,
            holdout_meta=holdout_meta,
        )

    return HomographyFitResult(
        matrix=H,
        inlier_mask=inlier_mask,
        is_four_point_compat=is_four_pt,
        reproj_mean_px=float(np.mean(errs)),
        reproj_median_px=float(np.median(errs)),
        reproj_p95_px=float(np.percentile(errs, 95)),
        reproj_max_px=float(np.max(errs)),
        condition_number=cond,
        jacobian_det_center=jdet,
        holdout_metrics=holdout_metrics,
    )


def build_calibration_metadata(
    *,
    side: str,
    map_season: str,
    map_mask_path: Optional[str | Path],
    image_width: int,
    image_height: int,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    span_x: float = FIELD_WIDTH_CM,
    span_y: float = FIELD_LENGTH_CM,
    unit: str = "cm",
    ground_height_cm: float = 0.0,
    elevated_height_cm: float = 30.0,
    intrinsics_source: str = "unknown",
    distortion_source: str = "none",
    undistorted: bool = False,
    crop_x: float = 0.0,
    crop_y: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    ground_fit: Optional[HomographyFitResult] = None,
    elevated_fit: Optional[HomographyFitResult] = None,
    ground_points_count: int = 0,
    elevated_points_count: int = 0,
) -> dict[str, Any]:
    if side not in ("R", "B"):
        raise CalibrationValidationError("invalid_side", f"expected R or B, got {side!r}")
    if span_x <= 0.0 or span_y <= 0.0 or not (math.isfinite(span_x) and math.isfinite(span_y)):
        raise CalibrationValidationError("calibration_scale_mismatch", "span_x and span_y must be positive")
    mask_sha = sha256_file(map_mask_path) if map_mask_path and Path(map_mask_path).is_file() else ""
    meta: dict[str, Any] = {
        "schema_version": 1,
        "side": side,
        "map_season": str(map_season),
        "map_mask_sha256": mask_sha,
        "image_width": int(image_width),
        "image_height": int(image_height),
        "crop_x": float(crop_x),
        "crop_y": float(crop_y),
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
        "intrinsics_source": str(intrinsics_source),
        "distortion_source": str(distortion_source),
        "undistorted": bool(undistorted),
        "portrait_roi": {
            "origin_x": float(origin_x),
            "origin_y": float(origin_y),
            "span_x": float(span_x),
            "span_y": float(span_y),
        },
        "unit": str(unit),
        "ground_height_cm": float(ground_height_cm),
        "elevated_height_cm": float(elevated_height_cm),
        "calibration_points": {
            "ground_count": int(ground_points_count),
            "elevated_count": int(elevated_points_count),
        },
    }
    if ground_fit is not None:
        meta["ground_fit"] = {
            "is_four_point_compat": ground_fit.is_four_point_compat,
            "inliers": int(ground_fit.inlier_mask.sum()),
            "total": int(ground_fit.inlier_mask.size),
            "reproj_mean_px": ground_fit.reproj_mean_px,
            "reproj_p95_px": ground_fit.reproj_p95_px,
            "reproj_max_px": ground_fit.reproj_max_px,
            "condition_number": ground_fit.condition_number,
            "holdout": ground_fit.holdout_metrics,
        }
    if elevated_fit is not None:
        meta["elevated_fit"] = {
            "is_four_point_compat": elevated_fit.is_four_point_compat,
            "inliers": int(elevated_fit.inlier_mask.sum()),
            "total": int(elevated_fit.inlier_mask.size),
            "reproj_mean_px": elevated_fit.reproj_mean_px,
            "reproj_p95_px": elevated_fit.reproj_p95_px,
            "reproj_max_px": elevated_fit.reproj_max_px,
            "condition_number": elevated_fit.condition_number,
            "holdout": elevated_fit.holdout_metrics,
        }
    return meta


def _write_and_fsync(path: Path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def save_calibration_bundle_atomic(
    calib_npy_path: str | Path,
    matrices: np.ndarray,
    metadata: Mapping[str, Any],
    *,
    points_npz_path: Optional[str | Path] = None,
    points_payload: Optional[Mapping[str, Any]] = None,
    fail_after_meta_for_test: bool = False,
) -> Path:
    npy_path = Path(calib_npy_path)
    meta_path = calibration_meta_path_for(npy_path)
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.shape != (2, 3, 3) or not np.all(np.isfinite(arr)):
        raise CalibrationValidationError("invalid_matrices", f"expected finite (2,3,3) array, got {arr.shape}")
    if metadata.get("side") not in ("R", "B"):
        raise CalibrationValidationError("invalid_side", f"metadata side must be R or B")
    roi = metadata.get("portrait_roi") or {}
    sx = float(roi.get("span_x", metadata.get("span_x", -1.0)))
    sy = float(roi.get("span_y", metadata.get("span_y", -1.0)))
    if sx <= 0.0 or sy <= 0.0 or not (math.isfinite(sx) and math.isfinite(sy)):
        raise CalibrationValidationError("calibration_scale_mismatch", "metadata span_x/span_y must be positive")

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = npy_path.with_name(npy_path.name + ".tmp")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    tmp_npz = Path(str(points_npz_path) + ".tmp") if points_npz_path and points_payload is not None else None

    old_npy_bytes = npy_path.read_bytes() if npy_path.exists() else None
    old_meta_bytes = meta_path.read_bytes() if meta_path.exists() else None
    old_npz_bytes = (
        Path(points_npz_path).read_bytes()
        if (tmp_npz is not None and points_npz_path and Path(points_npz_path).exists())
        else None
    )

    try:
        with open(tmp_npy, "wb") as f:
            np.save(f, arr)
            f.flush()
            os.fsync(f.fileno())
        npy_sha = sha256_file(tmp_npy)
        npz_sha = ""
        if tmp_npz is not None and points_payload is not None:
            with open(tmp_npz, "wb") as f:
                np.savez(f, **dict(points_payload))
                f.flush()
                os.fsync(f.fileno())
            npz_sha = sha256_file(tmp_npz)

        meta_obj = dict(metadata)
        meta_obj.setdefault("generation_id", uuid.uuid4().hex)
        meta_obj["npy_sha256"] = npy_sha
        if npz_sha:
            meta_obj["npz_sha256"] = npz_sha
        meta_bytes = (json.dumps(meta_obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        _write_and_fsync(tmp_meta, meta_bytes)

        # Commit payload files first, metadata last, rolling back on any failure.
        os.replace(tmp_npy, npy_path)
        if tmp_npz is not None and points_npz_path is not None:
            os.replace(tmp_npz, Path(points_npz_path))
        if fail_after_meta_for_test:
            raise RuntimeError("injected atomic swap failure before final metadata commit")
        os.replace(tmp_meta, meta_path)
    except Exception:
        for p in (tmp_npy, tmp_meta, tmp_npz):
            if p is not None and p.exists():
                p.unlink(missing_ok=True)
        # Roll back already-replaced files to preserve previous valid bundle.
        if old_meta_bytes is not None:
            _write_and_fsync(meta_path, old_meta_bytes)
        elif meta_path.exists():
            meta_path.unlink(missing_ok=True)
        if old_npy_bytes is not None:
            _write_and_fsync(npy_path, old_npy_bytes)
        elif npy_path.exists():
            npy_path.unlink(missing_ok=True)
        if tmp_npz is not None and points_npz_path is not None:
            npz_p = Path(points_npz_path)
            if old_npz_bytes is not None:
                _write_and_fsync(npz_p, old_npz_bytes)
            elif npz_p.exists():
                npz_p.unlink(missing_ok=True)
        raise

    return meta_path
