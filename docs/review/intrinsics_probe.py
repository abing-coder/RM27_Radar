"""Synthetic two-plane calibration check. No camera or match data required."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from calibration_solver import CalibrationValidationError, solve_homography


SIZE = (1920, 1080)
K = np.array([[1100., 0., 960.], [0., 1100., 540.], [0., 0., 1.]])
D = np.array([-.18, .04, .001, -.0006, 0.])


def samples(height, distortion):
    # Camera coordinates before pitch: right, down, forward. Units are metres.
    corners = [(-4., 6.), (4., 6.), (4., 22.), (-4., 22.)]
    interior = [(x, z) for z in np.linspace(7., 21., 8) for x in np.linspace(-3.8, 3.8, 9)]
    x, z = np.array(corners + interior).T
    points = np.column_stack((x, np.full_like(x, 3.78 - height), z))
    pixels = cv2.projectPoints(points, np.array([.34, 0., 0.]), np.zeros(3), K, distortion)[0][:, 0, :]
    if not ((pixels >= 0).all() and (pixels < SIZE).all()):
        raise ValueError("synthetic sample outside image")
    return pixels, np.column_stack((750. + 100. * x, 2800. - 100. * z))


def correct(pixels, distortion):
    return cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, distortion, P=K)[:, 0, :]


def residual_cm(matrix, pixels, truth):
    xy = cv2.perspectiveTransform(pixels[4:, None, :], matrix)[:, 0, :]
    return np.linalg.norm(xy - truth[4:], axis=1)


def evaluate(height, distortion):
    raw, truth = samples(height, distortion)
    fixed = correct(raw, distortion)

    def fit(pixels, **options):
        return solve_homography(pixels[:4], truth[:4], img_size=SIZE, **options).matrix

    baseline = fit(raw)
    reference = fit(fixed, points_already_undistorted=True)
    cases = {"raw": (baseline, raw), "only_at_runtime": (baseline, fixed),
             "both": (reference, fixed), "double_at_runtime": (reference, correct(fixed, distortion))}
    results = {}
    for name, (matrix, pixels) in cases.items():
        err = residual_cm(matrix, pixels, truth)
        if not np.isfinite(err).all():
            raise ValueError("nonfinite residual")
        results[name] = float(np.percentile(err, 95))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if requesting correction without K,D succeeds")
    args = parser.parse_args()
    for h in (0., .3):
        for name, dist in (("zero", np.zeros_like(D)), ("synthetic", D)):
            scores = evaluate(h, dist)
            print(f"z={h:.1f}m {name} p95_cm", *(f"{k}={v:.5f}" for k, v in scores.items()))
            if scores["both"] > .1 or (name == "zero" and max(scores.values()) > .1):
                return 2
    pixels, truth = samples(0., D)
    try:
        requested = solve_homography(pixels[:4], truth[:4], img_size=SIZE, apply_undistort_now=True)
    except CalibrationValidationError as exc:
        print("apply_undistort_now without K,D rejected:", exc.code)
        return 0 if exc.code == "missing_intrinsics" else 2
    raw = solve_homography(pixels[:4], truth[:4], img_size=SIZE)
    print("apply_undistort_now without K,D silently accepted, identical_H=",
          np.array_equal(requested.matrix, raw.matrix))
    return 1 if args.check else 0


if __name__ == "__main__":
    raise SystemExit(main())
