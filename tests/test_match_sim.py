"""Regression checks for tactical motion and time-aligned observer map."""
import math
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim/scripts"))
import sim_scenes as scenes


def test_match_motion_continuity_and_spacing(tmp_path):
    specs = scenes.get_scene("match_2027")
    assert len(specs) == 8
    path = tmp_path / "scene.json"
    scenes.save_scene_json(path, "match_2027", specs)
    assert scenes.load_scene_json(path) == specs
    for spec in specs.values():
        assert scenes.sample_robot_pose(spec, 0) == pytest.approx(spec.spawn_pose)
        assert sum(spec.leg_seconds) + sum(spec.hold_seconds) == pytest.approx(
            {"B1": 36, "B7": 34.5}.get(spec.target, 32))
        if spec.number in "34":
            assert min(p[0] for p in spec.waypoints) < 0 < max(p[0] for p in spec.waypoints)
    prev = {}
    for step in range(1602):
        current = {k: scenes.sample_robot_pose(s, step * .02) for k, s in specs.items()}
        for k, p in current.items():
            if prev:
                assert math.dist(p[:2], prev[k][:2]) <= specs[k].speed_mps * .02 + 1e-6
                assert abs(math.remainder(p[5] - prev[k][5], 2*math.pi)) < .04
            assert min(math.dist(p[:2], q[:2]) for j, q in current.items() if j != k) > 1.53
        prev = current


def test_unscheduled_route_keeps_arc_length_motion():
    pts = [(-8.0, -2.5), (-5.0, -2.5), (-5.0, -1.5), (-8.0, -1.5)]
    wps = [scenes._crowned_pose(x, y, 0.0, "cad_0") for x, y in pts]
    spec = scenes.RobotRouteSpec("r1", "rm_robot_r1", "red", "1", "R1", wps[0], wps, 1.1, "cad_0")
    for t in (0, 1, 10, 89.31):
        assert scenes.sample_robot_pose(spec, t) == scenes.sample_closed_route_6dof(
            spec.waypoints, spec.speed_mps, t)


def test_match_staggered_departure_crown_alignment_and_periodicity():
    specs = scenes.get_scene("match_2027")
    for name in "1347":
        red, blue = (specs["rm_robot_" + side + name] for side in "rb")
        assert scenes.sample_robot_pose(red, .1) == red.spawn_pose
        assert red.hold_seconds != blue.hold_seconds
        for spec in (red, blue):
            period = sum(spec.hold_seconds) + sum(spec.leg_seconds)
            for t in (spec.hold_seconds[0], 4.56, 12.7, 22.13, period - .01):
                pose = scenes.sample_robot_pose(spec, t)
                repeated = scenes.sample_robot_pose(spec, t + period)
                assert repeated[:5] == pytest.approx(pose[:5])
                assert abs(math.remainder(repeated[5] - pose[5], 2*math.pi)) < 1e-8
                normal = tuple(r[2] for r in scenes.rpy_to_matrix(*pose[3:]))
                assert normal == pytest.approx(scenes.surface_normal_for_crown(pose[1]))


def test_compare_map_coordinates_and_missing_gt():
    import sim_compare_map as cm
    assert cm.pixel((0, 0)) == (cm.LEFT, cm.TOP + cm.HEIGHT - 1)
    assert cm.pixel((2800, 1500)) == (cm.LEFT + cm.WIDTH - 1, cm.TOP)
    slot = dict(gt_status="ok", gt_xy=[450, 850], vis_xy=[450, 830], state="measured", err_cm=20)
    assert cm.markers(slot) == (cm.pixel(slot["gt_xy"]), cm.pixel(slot["vis_xy"]), 20)
    assert cm.markers(dict(slot, gt_status="pending_expired")) == (None, cm.pixel(slot["vis_xy"]), None)
    for state in ("occlusion_hold", "blind_prediction", "invalid", "missing"):
        gt, observed, err = cm.markers(dict(slot, state=state))
        assert err is None and gt is not None
        assert (observed is None) == (state in ("invalid", "missing"))


def test_compare_map_partial_record_weighting_and_epoch():
    import io
    import json
    import sim_compare_map as cm
    slot = dict(gt_status="ok", gt_xy=[100, 200], vis_xy=[100, 240], state="measured", err_cm=40)
    row = dict(schema="uprising.radar.sim_eval_record.v2", run_id="trial", side="red",
               sim_epoch=1, proc_seq=1, image_stamp_ns=1234, robots={"B1": slot})
    source = io.BytesIO(json.dumps(row).encode())
    view = cm.Comparison()
    assert not cm.read_available(source, view)
    pos = source.tell()
    source.seek(0, 2)
    source.write(b"\n")
    source.seek(pos)
    assert cm.read_available(source, view)
    assert not view.add(row)
    assert view.add(dict(row, proc_seq=2, robots={"B1": slot, "B3": dict(slot, err_cm=10)}))
    assert view.pairs == 2 and view.current == 25 and view.total / view.count == 30
    assert view.add(dict(row, sim_epoch=2, robots={"B1": dict(slot, state="blind_prediction")}))
    assert view.current is None and view.count == 0
