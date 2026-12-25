"""Replay F1 through the real node callbacks with an in-memory ROS transport."""
import json
import re
import runpy
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_a1_freeze_truth_must_come_from_actual_pose_not_route_start(monkeypatch, capsys):
    root = Path(__file__).resolve().parents[1] / "sim"
    sys.path.insert(0, str(root / "scripts"))
    import sim_scenes
    specs = sim_scenes.get_scene("match_2027")
    poses = {model_name: list(spec.spawn_pose[:3]) for model_name, spec in specs.items()}
    assert len(poses) == 8
    pending = []
    timers = []
    reads = []

    class Client:
        def __init__(self, topic):
            self.topic = topic

        def service_is_ready(self):
            return True

        def call_async(self, request):
            assert self.topic.endswith("/get_entity_state"), "freeze must never write poses"
            assert request.reference_frame == "world"
            reads.append(request.name)
            x, y, z = poses[request.name]
            response = SimpleNamespace(
                success=True,
                header=SimpleNamespace(frame_id="world", stamp=SimpleNamespace(sec=len(reads), nanosec=0)),
                state=SimpleNamespace(name=request.name, pose=SimpleNamespace(
                    position=SimpleNamespace(x=x, y=y, z=z))),
            )
            future = Future()
            pending.append((future, response))
            return future

    class Node:
        def __init__(self, name):
            pass

        def create_client(self, service, topic):
            return Client(topic)

        def create_timer(self, period, callback):
            timers.append((period, callback))

        def create_subscription(self, msg_type, topic, callback, depth):
            self.receive = callback

        def get_logger(self):
            return SimpleNamespace(info=lambda msg: None)

    # Keep the same test runnable against 8474061, which predates sim_eval.py.
    modules = {
        "rclpy": {},
        "rclpy.node": {"Node": Node},
        "rclpy.executors": {"ExternalShutdownException": Exception},
        "gazebo_msgs.msg": {"EntityState": SimpleNamespace},
        "gazebo_msgs.srv": {"GetEntityState": SimpleNamespace(Request=SimpleNamespace),
                            "SetEntityState": SimpleNamespace(Request=SimpleNamespace)},
        "geometry_msgs.msg": {"Quaternion": SimpleNamespace},
        "std_msgs.msg": {"String": SimpleNamespace},
    }
    with monkeypatch.context() as patch:
        patch.setattr(sys, "path", sys.path.copy())
        for name, fields in modules.items():
            patch.setitem(sys.modules, name, SimpleNamespace(**fields))
        api = runpy.run_path(str(root / "scripts/sim_patrol_and_eval.py"))

    if "build_arg_parser" in api:
        args = api["build_arg_parser"]().parse_args(["--freeze", "--side", "B"])
        node = api["SimPatrolAndEvalNode"](args)
    else:
        node = api["SimPatrolAndEvalNode"](freeze=True, rate_hz=20.0)

    # Finish requests after timer callbacks release the node lock.
    poll, report = [callback for _, callback in sorted(timers, key=lambda pair: pair[0])]
    for _ in range(2):
        poll()
        for future, response in pending:
            future.set_result(response)
        pending.clear()

    robots = {name[-2:].upper(): {"valid": False, "state": "missing",
                                  "position_cm": {"x": 0, "y": 0}} for name in poses}
    for target, x, y in (("R4", 1184, 525), ("B4", 1635, 968)):
        robots[target] = {"valid": True, "state": "measured", "position_cm": {"x": x, "y": y}}
    node.receive(SimpleNamespace(data=json.dumps({
        "schema": "uprising.radar.telemetry.v1", "source_time": time.time(),
        "side": "blue", "robots": robots,
    })))
    report()
    output = capsys.readouterr().out
    match = re.search(r"\bmean_(?:err|cm)=([0-9.]+)", output)
    assert match, output
    # Expected mean error against match_2027 spawn poses for R4 and B4
    import math
    r4_gt = ((poses["rm_robot_r4"][0] + 14.0) * 100.0, (poses["rm_robot_r4"][1] + 7.5) * 100.0)
    b4_gt = ((poses["rm_robot_b4"][0] + 14.0) * 100.0, (poses["rm_robot_b4"][1] + 7.5) * 100.0)
    expected_mean = 0.5 * (math.dist(r4_gt, (1184.0, 525.0)) + math.dist(b4_gt, (1635.0, 968.0)))
    assert float(match[1]) == pytest.approx(expected_mean, abs=0.05), output
    assert set(reads) == set(poses)
    for name, (x, y, _) in poses.items():
        target = name[-2:].upper()
        assert f"{target}: GT=({(x + 14) * 100:.1f},{(y + 7.5) * 100:.1f})" in output
    assert "gt=8 measured=2" in output and "writes=0" in output
