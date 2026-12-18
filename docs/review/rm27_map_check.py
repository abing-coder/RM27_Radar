"""Read-only RMUC 2027 field checks. Run with the radar Python environment."""
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim/scripts"))
import audit_field_terrain as terrain
import generate_sim_assets as assets
from eval_e2_projection import PinholeCameraModel

FIELD = terrain.OFFICIAL_MODEL_DIR
MAP = ROOT / "assets/maps/2027"


def fingerprint():
    source = ROOT / "raw/cad/RMUC2027_V1.0.0.stp"
    if not source.exists():
        return {"available": False}
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
    manifest = json.loads((FIELD / "cad_mesh_manifest.json").read_text())
    return {"bytes": source.stat().st_size, "sha256": sha.hexdigest(),
            "matches_manifest": sha.hexdigest() == manifest["source_sha256"],
            "matches_bbs_1970956_size_md5": source.stat().st_size == 653443279
            and md5.hexdigest() == "3d3d6a411f44e9a4983794261b3f0bf7"}


def bounds(points):
    points = points.reshape(-1, 3)
    return np.array([points.min(axis=0), points.max(axis=0)])


def visual_check():
    # The current exporter writes one Z-up, unit-scale mesh at each link origin.
    links = ET.parse(FIELD / "model.sdf").findall("model/link")
    dae, stl, delta = {}, {}, {}
    for link in links:
        files = []
        for kind in ("visual", "collision"):
            nodes = link.findall(kind)
            if len(nodes) != 1 or nodes[0].find("pose") is not None or nodes[0].find("geometry/mesh/scale") is not None:
                raise ValueError(f"Expected a single untransformed {kind} at {link.get('name')}")
            files.append(FIELD / nodes[0].findtext("geometry/mesh/uri").split("/", 3)[3])
        visual, collision = files
        if visual not in dae:
            tree = ET.parse(visual)
            if (tree.findtext(".//{*}up_axis") != "Z_UP" or
                    float(tree.find(".//{*}unit").get("meter")) != 1 or
                    any(tree.findall(".//{*}node/{*}" + op) for op in ("matrix", "scale", "translate", "rotate"))):
                raise ValueError(f"Nontrivial COLLADA transform in {visual}")
            v = tree.find(".//{*}float_array[@id='positions-array']")
            dae[visual] = bounds(np.fromstring(v.text, sep=" "))
        if collision not in stl:
            stl[collision] = bounds(terrain.load_binary_stl_triangles(collision))
        delta[link.get("name")] = float(np.abs(dae[visual] - stl[collision]).max())
    return {"links": len(links), "dae": len(dae), "stl": len(stl),
            "max_local_aabb_delta_mm": round(max(delta.values()) * 1000, 5),
            "over_1mm": [name for name, diff in delta.items() if diff > 0.001]}


def cast(scene, origins, directions):
    rays = np.hstack((np.broadcast_to(origins, directions.shape), directions)).astype(np.float32)
    return scene.cast_rays(o3d.core.Tensor(rays))


def field_grid():
    # First vertical hit on a 10 cm grid. Retain only the two known crowned surfaces.
    field = terrain.FieldCollisionAudit()
    scene = o3d.t.geometry.RaycastingScene()
    for mesh in field.meshes:
        points = mesh["tris"].reshape(-1, 3).astype(np.float32)
        indices = np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
        mesh["gid"] = scene.add_triangles(o3d.core.Tensor(points), o3d.core.Tensor(indices))
    x, y = np.meshgrid((np.arange(280) + 0.5) / 10 - 14, (np.arange(150) + 0.5) / 10 - 7.5)
    origin = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 6.0)))
    hits = cast(scene, origin, np.tile([0, 0, -1], (x.size, 1)))
    pos = origin.copy()
    pos[:, 2] -= hits["t_hit"].numpy()
    gid = hits["geometry_ids"].numpy()
    layers = np.full(len(pos), -1)
    for name, level in [("cad_0", 0), ("cad_8", 1)]:
        m = next(m for m in field.meshes if m["link"] == name)
        expected = 0.30 * level - np.abs(pos[:, 1]) * np.tan(np.deg2rad(1.5))
        on_top = (gid == m["gid"]) & (np.abs(expected - pos[:, 2]) < 0.005)
        layers[on_top] = level
    ok = layers >= 0
    return scene, pos[ok], layers[ok]


def check_side(scene, pos, layers, side, mask):
    side_key = {"B": "blue", "R": "red"}[side]
    camera = PinholeCameraModel.from_gazebo_side(side)
    world = ROOT / f"sim/gazebo/worlds/rmuc2027_radar_{side_key}.world"
    includes = {n.findtext("uri"): n for n in ET.parse(world).findall("world/include")}
    field_pose = terrain.parse_pose(includes["model://rmuc2027_official"].findtext("pose"))
    cam_pose = terrain.parse_pose(includes["model://radar_camera"].findtext("pose"))
    if any(field_pose) or not np.allclose(cam_pose, assets.CAMERA_POSES[side_key], atol=1e-7, rtol=0):
        raise ValueError(f"Unexpected world pose in {world}")
    direction = pos - camera.origin_world
    optical = direction @ camera.R_ow.T
    uvw = optical @ camera.K.T
    uv = uvw[:, :2] / uvw[:, 2:]
    inside = (optical[:, 2] > 0) & ((uv >= 0) & (uv < [camera.width, camera.height])).all(axis=1)
    # A hit at t=1 is the queried point. Allow 1 cm for mesh/raycast round-off.
    t = cast(scene, camera.origin_world, direction)["t_hit"].numpy()
    visible = inside & (np.abs(t - 1) * np.linalg.norm(direction, axis=1) <= 0.01)
    hom = np.load(ROOT / f"sim/calibration/arrays_sim_{side_key}.npy", allow_pickle=False)
    expected = [assets.compute_exact_homography(cam_pose, side, z_plane=z) for z in (0.0, 0.30)]
    out = {"npy_matches_nominal": bool(np.allclose(hom, expected, atol=1e-4, rtol=1e-5)),
           "inside_image": int(inside.sum()), "visible": int(visible.sum())}
    # Match FieldProjector: float pixels, perspective transform, truncate and clamp.
    pixels = uv[visible].astype(np.float32).reshape(-1, 1, 2)
    xy = np.stack([cv2.perspectiveTransform(pixels, h)[:, 0].astype(int) for h in hom])
    clipped = np.clip(xy, 0, [mask.shape[1] - 1, mask.shape[0] - 1])
    u, v = clipped[0].T
    choice = np.any(mask[v, u] != 0, axis=1).astype(int)
    selected = clipped[choice, np.arange(len(choice))]
    ref = selected[:, ::-1] if side == "B" else [2800, 1500] - selected[:, ::-1]
    err = np.linalg.norm(ref - (pos[visible, :2] + [14, 7.5]) * 100, axis=1)
    for level, name in enumerate(("cad_0", "cad_8")):
        subset = layers[visible] == level
        out[name] = {"points": int(subset.sum()), "other_layer": int((choice[subset] != level).sum()),
                     "ground_lookup_clamped": int((xy[0, subset] != clipped[0, subset]).any(axis=1).sum()),
                     "p50_p95_cm": np.round(np.percentile(err[subset], [50, 95]), 2).tolist()}
    return out


def main():
    sensor = ET.parse(ROOT / "sim/gazebo/models/radar_camera/model.sdf").find("model/link/sensor/camera")
    intrinsics = (int(sensor.findtext("image/width")), int(sensor.findtext("image/height")),
                  float(sensor.findtext("horizontal_fov")))
    if intrinsics != (assets.CAM_WIDTH, assets.CAM_HEIGHT, assets.CAM_HFOV):
        raise ValueError("Camera SDF and generator disagree")
    blue, red, backup, mask = [cv2.imread(str(MAP / name)) for name in
                               ("blue.jpg", "red.jpg", "image_2027.jpg", "map_mask27.png")]
    if blue.shape != red.shape or mask.shape != blue.shape or mask.shape != (2800, 1500, 3):
        raise ValueError("Unexpected map dimensions")
    scene, points, levels = field_grid()
    report = {"step": fingerprint(), "meshes": visual_check(), "grid_points": 42000,
              "crown_points": len(points), "camera_wh_hfov": intrinsics,
              "blue_vs_red_rot180_mae": round(float(cv2.absdiff(blue, red[::-1, ::-1]).mean()), 4),
              "blue_vs_backup_cw90_mae": round(float(cv2.absdiff(blue, np.rot90(backup, -1)).mean()), 4)}
    for side in "BR":
        report[side] = check_side(scene, points, levels, side, mask)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
