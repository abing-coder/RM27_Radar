"""Reproduce the red camera overlap with no ROS, models or external recordings."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim/scripts"))
import sim_camera_profiles as cameras


def center(case):
    x1, y1, x2, y2 = case["armor_box"]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


def check_plate_origin(data):
    first = data["cases"][0]
    profile = cameras.get_camera_profile(data["profile"])
    k, rot, trans, _ = cameras.camera_matrices_from_profile(profile, data["side"])
    offsets = np.array(list(data["plate_centers_m"].values()))
    for name, pose in data["frame4_poses"].items():
        left, right = pose["bracket_ns"]
        if not left <= first["image_stamp_ns"] <= right:
            raise ValueError("Pose bracket does not cover image")
        origin = np.array([pose["x_cm"] - 1400, pose["y_cm"] - 750, pose["z_cm"]]) / 100
        orientation = Rotation.from_euler("xyz", [pose[a] for a in ("roll", "pitch", "yaw")])
        points = origin + orientation.apply(offsets)
        image = (k @ (rot @ points.T + trans.reshape(3, 1))).T
        if np.any(image[:, 2] <= 0):
            raise ValueError("Plate behind camera")
        distances = np.linalg.norm(image[:, :2] / image[:, 2:] - center(first), axis=1)
        print(f"frame 4 {name} nearest plate center = {min(distances):.3f} px")


def replay(data, work):
    binary = work / "project"
    deps = subprocess.check_output(["pkg-config", "--cflags", "--libs", "opencv4"], text=True)
    subprocess.run(["c++", "-std=c++17", "-Icpp/include", "docs/review/red_plate_probe.cpp",
                    "cpp/src/projector.cpp", "cpp/src/npy_loader.cpp", "-o", binary,
                    *shlex.split(deps)], cwd=ROOT, check=True)
    calib = work / "calib.npy"
    np.save(calib, data["homographies"])
    stdin = "".join(" ".join(map(str, [*r["anchor"], *center(r)])) + "\n" for r in data["cases"])
    return subprocess.check_output([binary, calib], cwd=ROOT, text=True, input=stdin).splitlines()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="require a measured error below 80 cm for every case")
    args = ap.parse_args()
    data = json.loads(Path(__file__).with_name("red_plate_cases.json").read_text())
    mask = ROOT / "assets/maps/2027/map_mask27.png"
    if hashlib.sha256(mask.read_bytes()).hexdigest() != data["mask_sha256"]:
        raise ValueError("Unexpected map mask revision")
    check_plate_origin(data)
    with tempfile.TemporaryDirectory() as tmp:
        rows = replay(data, Path(tmp))
    failed = False
    for case, line in zip(data["cases"], rows, strict=True):
        label = f"frame {case['seq']} {case['label']}"
        if line.startswith("rejected "):
            print(label, line)
            failed = True
            continue
        layer, x, y = line.split()
        xy = np.array([float(x), float(y)])
        err = np.linalg.norm(xy - case["gt_xy"])
        delta = np.linalg.norm(xy - case["raw_xy"])
        print(f"{label} {layer} error={err:.3f} cm  delta_from_original={delta:.4f} cm")
        failed |= not (err < 80)
    return int(args.check and failed)


if __name__ == "__main__":
    raise SystemExit(main())
