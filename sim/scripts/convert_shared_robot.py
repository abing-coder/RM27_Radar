#!/usr/bin/env python3
"""Build one local visual surrogate from the Artisans chassis and ZJU Omni gimbal."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import convert_cad_robots as cad

SOURCES = {
    "1": ("Artisans_2026_hero.step", "https://bbs.robomaster.com/article/1685269?source=8",
          "71d6ddb07672028613c03ab2abca508cd616f93a3e2b5481b6696a063b86dd6e"),
    "omni": ("ZJU_2026_Omni.STEP", "https://bbs.robomaster.com/article/1937989?source=11",
             "47e6aab908c3fbb443b9f3d950e77144ea2bc7baf6e6aa9d8a754174e822ed7f"),
}


def convert(cache: Path, ocp_python: Path) -> None:
    for name, _, expected in SOURCES.values():
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected STEP revision: {name}. Check units and mounting before adapting.")
    out = cache / "shared_2026"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as raw:
        for role, (name, _, _) in SOURCES.items():
            subprocess.run([str(ocp_python), cad.__file__, "--ocp-extract-only", "--role", role,
                            "--step-file", str(cache / name), "--work-dir", str(Path(raw) / role)], check=True)
        assemble(Path(raw), out)


def assemble(raw: Path, out: Path) -> None:
    budgets = {"aluminum": 14000, "rubber": 4600, "carbon": 3800, "dark": 3800, "shell": 2200}
    parts = {}
    for bucket, budget in budgets.items():
        tris = cad.load_stl_triangles_any_numpy(raw / "1" / f"raw_{bucket}.stl")
        # Retain the running gear and deck, discard the original upper assembly.
        tris = tris[tris[:, :, 2].max(axis=1) <= 0.30]
        parts[bucket] = cad.decimate_triangles(tris, budget, boundary_weight=1.0)
    # Restore the STEP yaw origin, seat the Omni yaw plate (Y_raw=-97.95 mm)
    # on a small adapter. Lower motor and feed components fit inside the body.
    omni = cad.load_stl_triangles_any_numpy(raw / "omni/raw_aluminum.stl")
    shift = json.loads((raw / "omni/raw_extract_meta.json").read_text())["shift_m"]
    head = cad.decimate_triangles(omni, 17000, boundary_weight=1.0)
    head = head - np.array(shift) + [0, 0, 0.39795]
    adapter = cad.box_triangles((-0.105, 0.135, -0.104, 0.104, 0.230, 0.300))
    parts["dark"] = np.concatenate([parts["dark"], adapter])
    parts["aluminum"] = np.concatenate([parts["aluminum"], head])

    bottom = min(t[:, :, 2].min() for t in parts.values())
    meshes = {}
    for bucket, tris in parts.items():
        tris[:, :, 2] -= bottom
        path = out / f"{bucket}.stl"
        cad.write_binary_stl_triangles(path, tris)
        meshes[bucket] = {"lod0_stl": path.name, "triangles": len(tris),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    points = np.concatenate(list(parts.values())).reshape(-1, 3)
    meta = cad.ROLE_ROBOT_METADATA["1"].copy()
    hx, hy = np.maximum(np.abs(points[:, :2]).max(axis=0), meta["bumper_half_xy"])
    height = float(points[:, 2].max())
    meta.update(bumper_half_xy=[hx, hy], bbox_min_xyz=[-hx, -hy, 0.0],
                bbox_max_xyz=[hx, hy, height], swept_radius_m=math.hypot(hx, hy),
                required_headroom_m=height + 0.05, meshes=meshes)
    data = {"schema": "shared_2026.v1", "redistributable": False, "is_2027_real_robot": False,
            "sources": [{"file": f, "url": url, "sha256": sha} for f, url, sha in SOURCES.values()],
            "roles": {"shared": meta}}
    (out / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")
    print(out, "bbox", meta["bbox_max_xyz"], "triangles", len(points) // 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=cad.DEFAULT_CACHE_DIR)
    parser.add_argument("--ocp-python", type=Path)
    args = parser.parse_args()
    convert(args.cache_dir, args.ocp_python or args.cache_dir / "cad_venv/bin/python")
