"""Regression tests for Stage C terrain STL raycast & RMUC 2027 collision audit."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "scripts"))

import audit_field_terrain as aft  # noqa: E402


def _write_binary_stl(path: Path, triangles: list[tuple[tuple[float, float, float], ...]]) -> None:
    header = b"synthetic_stl".ljust(80, b"\x00")
    chunks = [header, struct.pack("<I", len(triangles))]
    for v0, v1, v2 in triangles:
        p0, p1, p2 = np.array(v0), np.array(v1), np.array(v2)
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm > 0:
            n = n / norm
        chunks.append(struct.pack("<12fH", *n, *v0, *v1, *v2, 0))
    path.write_bytes(b"".join(chunks))


def test_stl_loader_and_rpy_raycast(tmp_path: Path) -> None:
    """Verify binary STL load, SDF RPY transform, and exact sloped triangle height query."""
    model_dir = tmp_path / "model"
    meshes_dir = model_dir / "meshes"
    meshes_dir.mkdir(parents=True)
    # Single sloped quad from (0,0,0) to (2,0,0.4) to (2,2,0.4) to (0,2,0)
    _write_binary_stl(
        meshes_dir / "ramp.stl",
        [
            ((0.0, 0.0, 0.0), (2.0, 0.0, 0.4), (2.0, 2.0, 0.4)),
            ((0.0, 0.0, 0.0), (2.0, 2.0, 0.4), (0.0, 2.0, 0.0)),
        ],
    )
    (model_dir / "model.sdf").write_text(
        """<?xml version="1.0"?>
<sdf version="1.6"><model name="test_field"><static>true</static>
  <link name="ramp_link"><pose>1.0 0.0 0.1 0 0 0</pose>
    <collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/ramp.stl</uri></mesh></geometry></collision>
  </link>
</model></sdf>""",
        encoding="utf-8",
    )

    eng = aft.FieldCollisionAudit(model_dir)
    # World point (2.5, 1.0) maps to local (1.5, 1.0), strictly inside tri 0 -> z_local = 0.3, z_world = 0.4
    hits = eng.vertical_hits(2.5, 1.0)
    assert len(hits) == 1
    assert abs(hits[0]["z_m"] - 0.4) < 1e-5
    assert hits[0]["normal_z"] > 0.9


def test_official_r3_b3_vertical_profile_and_six_route_audit() -> None:
    """Audit real official SDF/STL meshes and reproduce R3/B3 platform overlap and 6-route completeness."""
    report = aft.audit_all(step_m=0.25)
    assert report["mesh_count"] == 81
    assert len(report["spawns"]) == 6
    assert len(report["routes"]) == 6

    r3_hits = report["profiles"]["R3_spawn"]["center_hits"]
    b3_hits = report["profiles"]["B3_spawn"]["center_hits"]
    # Both R3 (-3.2, 2.6) and B3 (3.2, -2.6) intersect upper slab 0_1_1_11.stl around +0.231 m
    # and floor slab 0_1_1_2.stl around -0.069 m.
    r3_upward_meshes = {h["mesh"]: h["z_m"] for h in r3_hits if h["normal_z"] > 0.5}
    b3_upward_meshes = {h["mesh"]: h["z_m"] for h in b3_hits if h["normal_z"] > 0.5}
    assert "0_1_1_11.stl" in r3_upward_meshes
    assert abs(r3_upward_meshes["0_1_1_11.stl"] - 0.230917) < 0.002
    assert "0_1_1_2.stl" in r3_upward_meshes
    assert "0_1_1_11.stl" in b3_upward_meshes
    assert abs(b3_upward_meshes["0_1_1_11.stl"] - 0.230917) < 0.002

    routes_by_target = {r["target"]: r for r in report["routes"]}
    assert set(routes_by_target) == {"R1", "R3", "R4", "B1", "B3", "B4"}
    assert routes_by_target["R3"]["mask_layer_mismatch_samples"] > 0
    assert routes_by_target["R4"]["overhead_multi_hit_samples"] == 0


def _make_closed_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> list[tuple[tuple[float, float, float], ...]]:
    """Generate outward-facing watertight triangles for an axis-aligned solid box."""
    p000, p100, p110, p010 = (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)
    p001, p101, p111, p011 = (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)
    return [
        # top (+Z)
        (p001, p101, p111), (p001, p111, p011),
        # bottom (-Z)
        (p000, p110, p100), (p000, p010, p110),
        # +X
        (p100, p110, p111), (p100, p111, p101),
        # -X
        (p000, p001, p011), (p000, p011, p010),
        # +Y
        (p010, p011, p111), (p010, p111, p110),
        # -Y
        (p000, p100, p101), (p000, p101, p001),
    ]


def test_stage_c2_legacy_solid_occupancy_wheel_and_naive_lift_failures() -> None:
    """Old audit missed buried R3 spawn, wheel-only cad_8 intrusion, R1 mound hit, and failed naive z-lifts."""
    spawns_report = aft.audit_all(step_m=0.10)
    by_target = {row["target"]: row for row in spawns_report["spawns"]}

    # 1. R3/B3 legacy spawns sit inside solid cad_8 slab -> must report solid_occupied & >200 mm penetration (not 0 mm)
    assert by_target["R3"]["status"] == "solid_occupied"
    assert by_target["R3"]["max_penetration_mm"] > 200.0
    assert by_target["B3"]["status"] == "solid_occupied"
    assert by_target["B3"]["max_penetration_mm"] > 200.0

    # 2. Route checks must track wheel-only intrusions and R1/B1 cad_69/cad_70 mound hits
    routes_by_target = {r["target"]: r for r in spawns_report["routes"]}
    assert routes_by_target["R3"]["wheel_only_solid_samples"] > 0
    assert routes_by_target["B3"]["wheel_only_solid_samples"] > 0
    assert routes_by_target["R1"]["penetration_samples"] > 0
    assert routes_by_target["B1"]["penetration_samples"] > 0

    # 3. Naive z-only lifts at legacy R3 (-3.2, 2.6) and B3 (3.2, -2.6) still fail at wheels/edge
    eng = aft.FieldCollisionAudit()
    r3_naive_231 = aft.audit_pose_3d(eng, -3.2, 2.6, 0.231, 0.0, 0.0, -0.35, tol_m=0.005)
    assert not r3_naive_231["passed"]
    assert r3_naive_231["max_penetration_mm"] > 45.0  # rear-left wheel hits cad_10 at ~0.282m
    r3_naive_300 = aft.audit_pose_3d(eng, -3.2, 2.6, 0.30, 0.0, 0.0, -0.35, tol_m=0.005)
    assert not r3_naive_300["passed"]
    assert r3_naive_300["max_hover_mm"] > 50.0
    b3_naive_231 = aft.audit_pose_3d(eng, 3.2, -2.6, 0.231, 0.0, 0.0, 3.4916, tol_m=0.005)
    assert not b3_naive_231["passed"]
    assert b3_naive_231["max_hover_mm"] > 250.0  # rear-left wheel drops off cad_8 edge onto cad_0 (-0.074m)


def test_stage_c2_synthetic_geometry_regimes(tmp_path: Path) -> None:
    """Synthetic STL tests: flat ground, solid slab, bridge lower/upper, 10deg ramp, wall, void, open mesh."""
    import math
    model_dir = tmp_path / "synth_field"
    meshes_dir = model_dir / "meshes"
    meshes_dir.mkdir(parents=True)

    # Solid floor slab [-10,10]x[-6,6]x[-0.2, 0.0]
    _write_binary_stl(meshes_dir / "floor.stl", _make_closed_box(-10.0, 10.0, -6.0, 6.0, -0.2, 0.0))
    # Solid elevated slab [2,5]x[-2,2]x[-0.05, 0.30]
    _write_binary_stl(meshes_dir / "slab.stl", _make_closed_box(2.0, 5.0, -2.0, 2.0, -0.05, 0.30))
    # Overpass bridge deck [-2,2]x[-2,2]x[1.00, 1.15] (headroom 1.00 m >= 0.55 m over floor)
    _write_binary_stl(meshes_dir / "bridge.stl", _make_closed_box(-2.0, 2.0, -2.0, 2.0, 1.00, 1.15))
    # Low ceiling overhead [-5,-3]x[2,4]x[0.55, 0.70] (clears turret 0.54m but < 0.58m headroom -> no_headroom)
    _write_binary_stl(meshes_dir / "low_ceil.stl", _make_closed_box(-5.0, -3.0, 2.0, 4.0, 0.55, 0.70))
    # Vertical wall inside [-5,-3]x[-4,-2]x[0.0, 0.80]
    _write_binary_stl(meshes_dir / "wall.stl", _make_closed_box(-4.1, -3.9, -4.0, -2.0, 0.0, 0.80))
    # 10-degree sloped ramp along +X at [6, 9]x[-2, 2], z(x) = (x - 6)*tan(10deg)
    tan10 = math.tan(math.radians(10.0))
    z_hi = 3.0 * tan10
    p000, p100, p110, p010 = (6.0, -2.0, -0.1), (9.0, -2.0, z_hi - 0.1), (9.0, 2.0, z_hi - 0.1), (6.0, 2.0, -0.1)
    p001, p101, p111, p011 = (6.0, -2.0, 0.0), (9.0, -2.0, z_hi), (9.0, 2.0, z_hi), (6.0, 2.0, 0.0)
    ramp_tris = [
        (p001, p101, p111), (p001, p111, p011),
        (p000, p110, p100), (p000, p010, p110),
        (p100, p110, p111), (p100, p111, p101),
        (p000, p001, p011), (p000, p011, p010),
        (p010, p011, p111), (p010, p111, p110),
        (p000, p100, p101), (p000, p101, p001),
    ]
    _write_binary_stl(meshes_dir / "ramp10.stl", ramp_tris)
    # Open single-face sheet at [-8,-6]x[2,4]z=0.50 (unclosed -> unknown if queried inside ambiguous region)
    _write_binary_stl(
        meshes_dir / "open_sheet.stl",
        [(( -8.0, 2.0, 0.5), (-6.0, 2.0, 0.5), (-6.0, 4.0, 0.5)), ((-8.0, 2.0, 0.5), (-6.0, 4.0, 0.5), (-8.0, 4.0, 0.5))],
    )

    (model_dir / "model.sdf").write_text(
        """<?xml version="1.0"?>
<sdf version="1.6"><model name="synth_field"><static>true</static>
  <link name="floor"><collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/floor.stl</uri></mesh></geometry></collision></link>
  <link name="slab"><collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/slab.stl</uri></mesh></geometry></collision></link>
  <link name="bridge"><collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/bridge.stl</uri></mesh></geometry></collision></link>
  <link name="low_ceil"><collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/low_ceil.stl</uri></mesh></geometry></collision></link>
  <link name="wall"><collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/wall.stl</uri></mesh></geometry></collision></link>
  <link name="ramp10"><collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/ramp10.stl</uri></mesh></geometry></collision></link>
  <link name="open_sheet"><collision name="c"><geometry><mesh><uri>model://rmuc2027_official/meshes/open_sheet.stl</uri></mesh></geometry></collision></link>
</model></sdf>""",
        encoding="utf-8",
    )

    eng = aft.FieldCollisionAudit(model_dir)
    # 1. Flat clean ground
    assert aft.audit_pose_3d(eng, -7.0, 0.0, 0.0, 0.0, 0.0, 0.0)["passed"]
    # 2. Buried inside solid slab vs on top of solid slab
    assert aft.audit_pose_3d(eng, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0)["status"] == "solid_occupied"
    assert aft.audit_pose_3d(eng, 3.5, 0.0, 0.30, 0.0, 0.0, 0.0)["passed"]
    # 3. Overpass bridge: lower deck passes with sufficient headroom, upper deck passes cleanly
    under = aft.audit_pose_3d(eng, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert under["passed"] and abs(under["support_z_m"] - 0.0) < 1e-4 and under["min_headroom_m"] >= 0.99
    over = aft.audit_pose_3d(eng, 0.0, 0.0, 1.15, 0.0, 0.0, 0.0)
    assert over["passed"] and abs(over["support_z_m"] - 1.15) < 1e-4
    # 4. Low ceiling below 0.55 m headroom must fail clearance
    assert aft.audit_pose_3d(eng, -4.0, 3.0, 0.0, 0.0, 0.0, 0.0)["status"] == "no_headroom"
    # 5. Vertical wall encroachment
    assert aft.audit_pose_3d(eng, -4.0, -3.0, 0.0, 0.0, 0.0, 0.0)["status"] == "solid_occupied"
    # 6. 10-deg ramp: aligned pitch passes; level pitch fails wheel delta
    zc = (7.5 - 6.0) * tan10
    assert aft.audit_pose_3d(eng, 7.5, 0.0, zc, 0.0, -math.radians(10.0), 0.0)["passed"]
    assert not aft.audit_pose_3d(eng, 7.5, 0.0, zc, 0.0, 0.0, 0.0)["passed"]
    # 7. Outside arena -> no_support
    assert aft.audit_pose_3d(eng, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0)["status"] == "no_support"
    # 8. Unclosed open sheet -> unknown
    assert aft.audit_pose_3d(eng, -7.0, 3.0, 0.50, 0.0, 0.0, 0.0)["status"] == "unknown"


def test_stage_c2_candidate_scene_passes_full_3d_audit_and_separation(tmp_path: Path) -> None:
    """candidate_c2 worlds generate deterministically and pass 100% of 0.05m 3D poses & 6-car separation."""
    import hashlib
    from generate_sim_assets import write_worlds

    out1 = tmp_path / "gen1"
    out2 = tmp_path / "gen2"
    write_worlds(output_dir=out1, scene_name="candidate_c2")
    write_worlds(output_dir=out2, scene_name="candidate_c2")
    for fn in ("rmuc2027_radar_blue.world", "rmuc2027_radar_red.world", "scene.json"):
        assert hashlib.sha256((out1 / fn).read_bytes()).hexdigest() == hashlib.sha256((out2 / fn).read_bytes()).hexdigest()

    report = aft.audit_all(
        step_m=0.05,
        scene="candidate_c2",
        scene_file=out1 / "scene.json",
        world_path=out1 / "rmuc2027_radar_blue.world",
        tol_mm=5.0,
    )
    assert report["all_passed"] is True
    assert report["inter_robot_separation"]["passed"] is True
    assert report["inter_robot_separation"]["min_xy_m"] >= 0.90
    for sp in report["spawns"]:
        assert sp["passed"] and sp["status"] == "ok" and sp["spawn_to_wp0_m"] == 0.0
    for rt in report["routes"]:
        assert rt["passed"] and rt["pass_rate"] == 1.0
        assert rt["solid_occupied_samples"] == 0 and rt["max_penetration_mm"] <= 5.0 and rt["max_hover_mm"] <= 5.0
        assert rt["mask_layer_mismatch_samples"] == 0 and rt["mask_proj_mismatch_samples"] == 0
