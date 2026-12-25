"""Fail-first ROS client fault-injection tests for SimPatrolAndEvalNode."""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class FakeFuture:
    def __init__(self, *, inline_result=None, inline_exc: Exception | None = None) -> None:
        self._callbacks = []
        self._done = False
        self._result = inline_result
        self._exc = inline_exc
        if inline_result is not None or inline_exc is not None:
            self._done = True

    def add_done_callback(self, cb) -> None:
        self._callbacks.append(cb)
        if self._done:
            cb(self)

    def resolve(self, value) -> None:
        self._result = value
        self._done = True
        for cb in list(self._callbacks):
            cb(self)

    def reject(self, exc: Exception) -> None:
        self._exc = exc
        self._done = True
        for cb in list(self._callbacks):
            cb(self)

    def result(self):
        if self._exc is not None:
            raise self._exc
        return self._result

    def exception(self):
        return self._exc


class FakeClient:
    def __init__(self, srv_name: str) -> None:
        self.srv_name = srv_name
        self.ready = True
        self.requests = []
        self.pending = []
        self.removed = []
        self.next_handler = None

    def service_is_ready(self) -> bool:
        return self.ready

    def wait_for_service(self, timeout_sec: float = 0.0) -> bool:
        return self.ready

    def call_async(self, req):
        self.requests.append(req)
        if self.next_handler is not None:
            out = self.next_handler(req)
            if isinstance(out, Exception):
                raise out
            fut = out
        else:
            fut = FakeFuture()
        if not fut._done:
            self.pending.append(fut)
        return fut

    def remove_pending_request(self, future) -> None:
        self.removed.append(future)
        if future in self.pending:
            self.pending.remove(future)


class _StubLogger:
    def info(self, msg: str) -> None:
        pass

    def warn(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        pass


class FakeNode:
    def __init__(self, name: str) -> None:
        self.name = name
        self.clients = {}
        self.timers = []
        self.subscriptions = []
        self._logger = _StubLogger()

    def create_client(self, srv_type, srv_name: str, **_kwargs):
        c = FakeClient(srv_name)
        self.clients[srv_name] = c
        return c

    def create_subscription(self, msg_type, topic: str, callback, qos, **_kwargs):
        self.subscriptions.append((topic, callback, qos))
        return None

    def create_timer(self, period_sec: float, callback, **_kwargs):
        self.timers.append((period_sec, callback))
        return None

    def get_logger(self):
        return self._logger


def _load_node_module():
    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.init = lambda *a, **k: None
    rclpy_mod.ok = lambda: True
    rclpy_mod.shutdown = lambda: None

    node_mod = types.ModuleType("rclpy.node")
    node_mod.Node = FakeNode

    cb_mod = types.ModuleType("rclpy.callback_groups")
    cb_mod.ReentrantCallbackGroup = lambda: object()

    exec_mod = types.ModuleType("rclpy.executors")
    exec_mod.MultiThreadedExecutor = lambda *a, **k: object()
    exec_mod.ExternalShutdownException = type("ExternalShutdownException", (Exception,), {})

    qos_mod = types.ModuleType("rclpy.qos")
    qos_mod.QoSProfile = lambda **k: k
    qos_mod.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1, RELIABLE=2)
    qos_mod.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)

    class _Header:
        def __init__(self, frame_id: str = "world", sec: int = 1, nanosec: int = 0) -> None:
            self.frame_id = frame_id
            self.stamp = types.SimpleNamespace(sec=sec, nanosec=nanosec)

    class _EntityState:
        def __init__(self, name: str = "", x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
            self.name = name
            self.pose = types.SimpleNamespace(
                position=types.SimpleNamespace(x=x, y=y, z=z),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
            self.twist = types.SimpleNamespace(
                linear=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                angular=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
            )
            self.reference_frame = "world"

    class _GetEntityStateReq:
        def __init__(self) -> None:
            self.name = ""
            self.reference_frame = "world"

    class _GetEntityStateResp:
        def __init__(self, *, success: bool = True, name: str = "", frame_id: str = "world", x: float = 0.0, y: float = 0.0, z: float = 0.0, sec: int = 1, nanosec: int = 0) -> None:
            self.success = success
            self.header = _Header(frame_id=frame_id, sec=sec, nanosec=nanosec)
            self.state = _EntityState(name=name, x=x, y=y, z=z)

    class _SetEntityStateReq:
        def __init__(self) -> None:
            self.state = _EntityState()

    gazebo_msgs_mod = types.ModuleType("gazebo_msgs")
    gazebo_msg_mod = types.ModuleType("gazebo_msgs.msg")
    gazebo_msg_mod.EntityState = _EntityState
    gazebo_srv_mod = types.ModuleType("gazebo_msgs.srv")
    gazebo_srv_mod.GetEntityState = types.SimpleNamespace(
        Request=_GetEntityStateReq, Response=_GetEntityStateResp
    )
    gazebo_srv_mod.SetEntityState = types.SimpleNamespace(Request=_SetEntityStateReq)

    geom_msgs_mod = types.ModuleType("geometry_msgs")
    geom_msg_mod = types.ModuleType("geometry_msgs.msg")
    geom_msg_mod.Quaternion = lambda **k: types.SimpleNamespace(**k)

    std_msgs_mod = types.ModuleType("std_msgs")
    std_msg_mod = types.ModuleType("std_msgs.msg")
    std_msg_mod.String = types.SimpleNamespace

    rosgraph_msgs_mod = types.ModuleType("rosgraph_msgs")
    rosgraph_msg_mod = types.ModuleType("rosgraph_msgs.msg")
    rosgraph_msg_mod.Clock = types.SimpleNamespace

    stubs = {
        "rclpy": rclpy_mod,
        "rclpy.node": node_mod,
        "rclpy.callback_groups": cb_mod,
        "rclpy.executors": exec_mod,
        "rclpy.qos": qos_mod,
        "gazebo_msgs": gazebo_msgs_mod,
        "gazebo_msgs.msg": gazebo_msg_mod,
        "gazebo_msgs.srv": gazebo_srv_mod,
        "geometry_msgs": geom_msgs_mod,
        "geometry_msgs.msg": geom_msg_mod,
        "std_msgs": std_msgs_mod,
        "std_msgs.msg": std_msg_mod,
        "rosgraph_msgs": rosgraph_msgs_mod,
        "rosgraph_msgs.msg": rosgraph_msg_mod,
    }

    sim_scripts_dir = str(ROOT / "sim" / "scripts")
    if sim_scripts_dir not in sys.path:
        sys.path.insert(0, sim_scripts_dir)

    spec = importlib.util.spec_from_file_location(
        "sim_patrol_and_eval_fault_test",
        ROOT / "sim" / "scripts" / "sim_patrol_and_eval.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod, _GetEntityStateResp


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        freeze=True,
        rate=20.0,
        side="B",
        gt_rate=10.0,
        report_interval=2.0,
        telemetry_timeout=3.0,
        gt_ttl=2.0,
        service_timeout=1.0,
        freeze_stable_tol_cm=1.0,
        freeze_stable_reads=2,
        window_size=100,
        telemetry_topic="/rm_radar_algorithm/telemetry",
        run_id="fault-test",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_call_async_sync_exception_does_not_wedge_inflight() -> None:
    """If call_async throws synchronously for one car, others still poll and slot clears."""
    mod, resp_cls = _load_node_module()
    with patch.object(mod.time, "monotonic", return_value=10.0):
        node = mod.SimPatrolAndEvalNode(_make_args())

    get_client = node.clients["/gazebo/get_entity_state"]

    def handler(req):
        if req.name == "rm_robot_r1":
            raise RuntimeError("boom")
        return FakeFuture(
            inline_result=resp_cls(
                success=True, name=req.name, frame_id="world", x=1.0, y=0.5, z=0.0, sec=10
            )
        )

    get_client.next_handler = handler
    with patch.object(mod.time, "monotonic", return_value=10.1):
        node._on_gt_poll()

    assert not node.read_tracker.in_flight("rm_robot_r1")
    assert node.read_tracker.exception_count == 1
    # Remaining 5 cars succeeded cleanly even though add_done_callback ran inline!
    snap = node.evaluator.gt.snapshot(now=10.2, mode="patrol")
    for model_name, target in node.expected_models.items():
        if model_name == "rm_robot_r1":
            assert snap[target].status == "no_gt"
        else:
            assert snap[target].status == "ok"


def test_timeout_removes_pending_request_and_keeps_inflight_bounded() -> None:
    """Timed-out GT request cancels pending future via client.remove_pending_request and isolates 1 car."""
    mod, resp_cls = _load_node_module()
    with patch.object(mod.time, "monotonic", return_value=0.0):
        node = mod.SimPatrolAndEvalNode(_make_args(service_timeout=1.0))

    get_client = node.clients["/gazebo/get_entity_state"]
    r1_futures = []

    def handler(req):
        if req.name == "rm_robot_r1":
            fut = FakeFuture()
            r1_futures.append(fut)
            return fut
        return FakeFuture(
            inline_result=resp_cls(
                success=True, name=req.name, frame_id="world", x=2.0, y=1.0, z=0.0, sec=2
            )
        )

    get_client.next_handler = handler

    # t=1.0: r1 hangs in flight, other 5 succeed
    with patch.object(mod.time, "monotonic", return_value=1.0):
        node._on_gt_poll()
    assert len(r1_futures) == 1
    assert node.read_tracker.in_flight("rm_robot_r1") is True
    assert len(get_client.pending) == 1  # only r1 pending

    # t=2.5 (>1.0s timeout): r1 must be expired + removed from client pending list
    with patch.object(mod.time, "monotonic", return_value=2.5):
        node._on_gt_poll()

    assert r1_futures[0] in get_client.removed
    assert len(r1_futures) == 2  # re-issued once after expiry
    assert len(get_client.pending) <= 1

    # Late callback from hung gen-1 future resolves -> ignored cleanly
    r1_futures[0].resolve(
        resp_cls(success=True, name="rm_robot_r1", frame_id="world", x=-5.0, y=0.0, z=0.0, sec=1)
    )
    assert node.read_tracker.late_response_count == 1
    snap = node.evaluator.gt.snapshot(now=2.6, mode="patrol")
    assert snap["R1"].status == "no_gt"


def test_corrupt_get_entity_state_readback_rejected() -> None:
    """Corrupt frame_id, mismatched state.name, or NaN pose must count as read failure."""
    mod, resp_cls = _load_node_module()
    with patch.object(mod.time, "monotonic", return_value=0.0):
        node = mod.SimPatrolAndEvalNode(_make_args())

    get_client = node.clients["/gazebo/get_entity_state"]

    def handler(req):
        if req.name == "rm_robot_r1":
            return FakeFuture(
                inline_result=resp_cls(
                    success=True, name="rm_robot_r1", frame_id="bad_frame", x=0.0, y=0.0, z=0.0, sec=1
                )
            )
        if req.name == "rm_robot_r3":
            return FakeFuture(
                inline_result=resp_cls(
                    success=True, name="rm_robot_b3", frame_id="world", x=0.0, y=0.0, z=0.0, sec=1
                )
            )
        if req.name == "rm_robot_r4":
            return FakeFuture(
                inline_result=resp_cls(
                    success=True, name="rm_robot_r4", frame_id="world", x=math.nan, y=0.0, z=0.0, sec=1
                )
            )
        return FakeFuture(
            inline_result=resp_cls(
                success=True, name=req.name, frame_id="world", x=1.0, y=0.5, z=0.0, sec=1
            )
        )

    get_client.next_handler = handler
    with patch.object(mod.time, "monotonic", return_value=1.0):
        node._on_gt_poll()

    snap = node.evaluator.gt.snapshot(now=1.1, mode="patrol")
    assert snap["R1"].status == "no_gt"
    assert snap["R3"].status == "no_gt"
    assert snap["R4"].status == "no_gt"
    assert snap["B1"].status == "ok"
    assert sum(node.evaluator.gt.rejected.values()) >= 3
    assert node.read_tracker.failure_count >= 3


def test_term_finishes_spin_before_ros_context_shutdown():
    import signal
    mod, _ = _load_node_module()
    events = []
    node = types.SimpleNamespace(destroy_node=lambda: events.append("destroy"))
    original = signal.getsignal(signal.SIGTERM)

    def spin_once(timeout_sec):
        assert 0 < timeout_sec <= 0.2
        events.append("spin")
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler) and handler != original
        handler(signal.SIGTERM, None)
        assert events == ["spin"]

    executor = types.SimpleNamespace(add_node=lambda n: None, spin_once=spin_once,
                                     remove_node=lambda n: events.append("detach"))
    signals = types.SimpleNamespace(SignalHandlerOptions=types.SimpleNamespace(NO=0))
    mod.rclpy.get_global_executor = lambda: executor
    mod.rclpy.shutdown = lambda: events.append("shutdown")
    mod.SimPatrolAndEvalNode = lambda args: node
    with patch.dict(sys.modules, {"rclpy.signals": signals}), patch.object(sys, "argv", ["patrol"]):
        mod.main()
    assert events == ["spin", "detach", "destroy", "shutdown"]
    assert signal.getsignal(signal.SIGTERM) == original
