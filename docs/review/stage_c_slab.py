"""Screen the original level, yaw-only route poses for points inside cad_8.

Uses the repository's vertical intersection engine, bypassing its support heuristic.
A single interval per ray is required. This is not a general mesh collision check.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim" / "scripts"))
import audit_field_terrain as terrain
from sim_eval import PATROL_ROUTES

# Stage C used (name, x, y). C2 adds the contact point's local z.
OFFSETS = (terrain.WHEEL_CENTERS_LOCAL if hasattr(terrain, "WHEEL_CENTERS_LOCAL")
           else terrain.WHEEL_OFFSETS_LOCAL)


def inside_slab(engine, x, y, z):
    hits = engine.vertical_hits(x, y)
    faces = {(h["z_m"], h["normal_z"] > 0) for h in hits if h["link"] == "cad_8"}
    if not faces:
        return False
    if len(faces) != 2:
        raise ValueError(f"Check ambiguous cad_8 section at {(x,y)}: {faces}")
    (bottom, up1), (top, up2) = sorted(faces)
    if up1 or not up2:
        raise ValueError(f"Check cad_8 normals at {(x,y)}")
    return bottom + 0.005 < z < top - 0.005


def inspect_pose(engine, x, y, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    points = [inside_slab(engine, x + c*dx - s*dy, y + s*dx + c*dy, z)
              for _, dx, dy, *_ in OFFSETS]
    return {"center": points[0], "any_wheel": any(points[1:]),
            "wheel_only": any(points[1:]) and not points[0], "all_wheels": all(points[1:])}


def positions(waypoints):
    # Same 0.10 m sampling as audit_all. Corners use the outgoing yaw.
    for a, b in zip(waypoints, waypoints[1:] + waypoints[:1]):
        count = max(2, math.ceil(math.dist(a[:2], b[:2]) / 0.10))
        yaw = math.atan2(b[1]-a[1], b[0]-a[0])
        for i in range(count):
            yield (*[u+(v-u)*(i/count) for u, v in zip(a, b)], yaw)


def main():
    engine = terrain.FieldCollisionAudit()
    if hasattr(terrain, "parse_world_spawns"):
        spawns = terrain.parse_world_spawns()
    else:
        poses = terrain._parse_world_spawns_6dof(terrain.BLUE_WORLD_PATH)
        if any(abs(roll) + abs(pitch) > 1e-6 for _, _, _, roll, pitch, _ in poses.values()):
            raise ValueError("This historical probe requires the level legacy world")
        spawns = {name: (x, y, z, yaw) for name, (x, y, z, _, _, yaw) in poses.items()}
    for model, (target, route, _) in PATROL_ROUTES.items():
        spawn = inspect_pose(engine, *spawns[model])
        counts = Counter()
        for pose in positions(route):
            counts["samples"] += 1
            counts.update(inspect_pose(engine, *pose))
        print(json.dumps({"target": target, "spawn": spawn, "route": counts}))


if __name__ == "__main__":
    main()
