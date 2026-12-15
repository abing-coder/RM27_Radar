from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_field_terrain as aft  # noqa: E402
import eval_e2_projection as e2  # noqa: E402


def test_e2_camera_and_referee_coordinate_roundtrip() -> None:
    for side in ("B", "R"):
        cam = e2.PinholeCameraModel.from_gazebo_side(side)
        for wx, wy, wz in ((-6.0, 2.0, 0.0), (5.5, -2.0, 0.0), (0.0, 0.0, 0.30), (1.0, 2.0, 0.30)):
            uv = cam.project_world(wx, wy, wz)
            assert uv is not None
            rx, ry = e2.world_xy_to_referee_cm(wx, wy)
            wx2, wy2 = e2.referee_cm_to_world_xy(rx, ry)
            assert abs(wx2 - wx) < 1e-9
            assert abs(wy2 - wy) < 1e-9

            g0 = e2.Homography2LayerProjector(side)
            res = g0.project(uv[0], uv[1])
            assert res.ok
            assert res.referee_xy_cm is not None
            err = np.hypot(res.referee_xy_cm[0] - rx, res.referee_xy_cm[1] - ry)
            assert err < 1.0, f"G0 round-trip error too high on side={side}: {err}"


def test_e2_g1_local_planes_subcm_on_crowned_ground_and_elevated() -> None:
    for side in ("B", "R"):
        cam = e2.PinholeCameraModel.from_gazebo_side(side)
        g1 = e2.LocalTerrainPlanesProjector(cam, audit=None)
        for wx, wy, zone in ((-6.5, 2.0, "cad_0"), (6.5, -2.0, "cad_0"), (1.8, 2.5, "cad_8"), (-1.8, -2.5, "cad_8")):
            import sim_scenes

            wz = sim_scenes.surface_z_for_zone(wy, zone)
            uv = cam.project_world(wx, wy, wz)
            assert uv is not None
            r = g1.project(uv[0], uv[1])
            assert r.ok and r.referee_xy_cm is not None
            gt = e2.world_xy_to_referee_cm(wx, wy)
            assert np.hypot(r.referee_xy_cm[0] - gt[0], r.referee_xy_cm[1] - gt[1]) < 1.0


def test_e2_g2_open3d_raycast_accuracy_and_invalid_reasons() -> None:
    pytest.importorskip("open3d")
    audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
    bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(audit)

    for side in ("B", "R"):
        cam = e2.PinholeCameraModel.from_gazebo_side(side)
        g2 = e2.RayMeshOpen3DProjector(cam, bundle)

        # Sky ray must report no_hit
        sky = g2.project(float(cam.width // 2), 5.0)
        assert not sky.ok
        assert sky.invalid_reason == "no_hit"

        # Steep central obstacle / pillar ray must report steep_wall_or_obstacle
        wall_uv = cam.project_world(0.0, 0.0, 1.4)
        assert wall_uv is not None
        wall = g2.project(*wall_uv)
        assert not wall.ok
        assert wall.invalid_reason == "steep_wall_or_obstacle"

        # Ideal CAD drivable point round-trip must be sub-2cm
        pts = e2.filter_unoccluded_points(e2.sample_ideal_field_control_points(audit, cam), g2)
        assert len(pts) >= 40
        errs = []
        for p in pts[:40]:
            r = g2.project(p["u"], p["v"])
            if r.ok and r.referee_xy_cm is not None:
                errs.append(np.hypot(r.referee_xy_cm[0] - p["ref_xy"][0], r.referee_xy_cm[1] - p["ref_xy"][1]))
        assert len(errs) >= 35
        assert max(errs) < 2.0
