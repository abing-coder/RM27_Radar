#!/usr/bin/env python3
"""
RMUC 2027 雷达仿真：巡逻控制 + 真值读回 + 遥测评估节点（ROS 2 Humble）。

职责划分（评分逻辑全部在 sim_eval.py，本节点只负责订阅、服务、时钟与日志）：
  * 巡逻控制：通过 /gazebo/set_entity_state 异步写入期望轨迹（--freeze 时完全不写）。
  * 实际真值：通过 /gazebo/get_entity_state 异步读回六台车 world 位姿。
  * 遥测评估：订阅 /rm_radar_algorithm/telemetry，每条合格消息结算一次。

动态巡逻在“按图像采集时刻配对”（阶段 B）完成前一律标记为 unaligned，不输出动态精度结论。
"""
from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim_eval import (  # noqa: E402
    EXPECTED_MODELS,
    PATROL_ROUTES,
    EvalConfig,
    InFlightRequestTracker,
    SimClockTracker,
    SimEvaluator,
    StageBConfig,
    StageBEvaluator,
    is_finite_number,
    normalize_side,
    sample_closed_route,
    world_to_referee_cm,
)
import sim_scenes  # noqa: E402
from sim_scenes import get_scene, rpy_to_quat, sample_robot_pose, scene_expected_models  # noqa: E402

import rclpy  # noqa: E402
from gazebo_msgs.msg import EntityState  # noqa: E402
from gazebo_msgs.srv import GetEntityState, SetEntityState  # noqa: E402
from geometry_msgs.msg import Quaternion  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import String  # noqa: E402

try:  # noqa: E402
    from rosgraph_msgs.msg import Clock  # noqa: E402
except ImportError:  # pragma: no cover - minimal stub environments
    Clock = None  # type: ignore[assignment]

try:  # noqa: E402
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
except ImportError:  # pragma: no cover - minimal stub environments
    QoSProfile = None  # type: ignore[assignment]
    ReliabilityPolicy = None  # type: ignore[assignment]
    HistoryPolicy = None  # type: ignore[assignment]

__all__ = [
    "PATROL_ROUTES",
    "sample_closed_route",
    "world_to_referee_cm",
    "SimPatrolAndEvalNode",
]


def yaw_to_quat(yaw: float) -> Quaternion:
    return pose_rpy_to_quat(0.0, 0.0, yaw)


def pose_rpy_to_quat(roll: float, pitch: float, yaw: float) -> Quaternion:
    qx, qy, qz, qw = rpy_to_quat(roll, pitch, yaw)
    q = Quaternion()
    q.x, q.y, q.z, q.w = qx, qy, qz, qw
    return q


def _quat_to_rpy(ori: Any) -> Optional[tuple[float, float, float]]:
    if ori is None:
        return None
    qx = getattr(ori, "x", None)
    qy = getattr(ori, "y", None)
    qz = getattr(ori, "z", None)
    qw = getattr(ori, "w", None)
    if not all(is_finite_number(v) for v in (qx, qy, qz, qw)):
        return None
    fx, fy, fz, fw = float(qx), float(qy), float(qz), float(qw)
    norm = math.sqrt(fx * fx + fy * fy + fz * fz + fw * fw)
    if norm <= 1e-12:
        return None
    fx, fy, fz, fw = fx / norm, fy / norm, fz / norm, fw / norm
    roll = math.atan2(2.0 * (fw * fx + fy * fz), 1.0 - 2.0 * (fx * fx + fy * fy))
    sinp = 2.0 * (fw * fy - fz * fx)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    yaw = math.atan2(2.0 * (fw * fz + fx * fy), 1.0 - 2.0 * (fy * fy + fz * fz))
    return roll, pitch, yaw


class SimPatrolAndEvalNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("rm27_sim_patrol_eval")
        self.freeze: bool = bool(args.freeze)
        self.mode = "freeze" if self.freeze else "patrol"
        self.rate_hz = max(1.0, float(args.rate))
        self.gt_rate_hz = max(0.5, float(args.gt_rate))
        self.eval_topic = str(getattr(args, "eval_topic", "") or "").strip()
        self.scene_name = str(getattr(args, "scene", "legacy") or "legacy").strip()
        scene_file_raw = str(getattr(args, "scene_file", "") or "").strip()
        self.scene_file = Path(scene_file_raw) if scene_file_raw else None
        self.scene_specs = (
            get_scene(self.scene_name, self.scene_file)
            if (self.scene_name != "legacy" or self.scene_file is not None)
            else None
        )
        self.expected_models = (
            scene_expected_models(self.scene_specs)
            if self.scene_specs is not None
            else dict(EXPECTED_MODELS)
        )

        self.lock = threading.Lock()
        self.clock_tracker = SimClockTracker()
        self.evaluator = SimEvaluator(
            EvalConfig(
                mode=self.mode,
                expected_side=normalize_side(args.side),
                telemetry_timeout_s=args.telemetry_timeout,
                gt_ttl_s=args.gt_ttl,
                freeze_stable_tol_cm=args.freeze_stable_tol_cm,
                freeze_stable_reads=args.freeze_stable_reads,
                window_size=args.window_size,
                run_id=args.run_id,
                expected_models=self.expected_models,
            )
        )
        self.stage_b: Optional[StageBEvaluator] = None
        if self.eval_topic:
            jsonl_raw = str(getattr(args, "eval_jsonl", "") or "").strip()
            self.stage_b = StageBEvaluator(
                StageBConfig(
                    mode=self.mode,
                    expected_side=normalize_side(args.side),
                    expected_run_id=args.run_id,
                    motion_mode=str(getattr(args, "motion_mode", "discrete") or "discrete"),
                    motion_source=str(getattr(args, "motion_source", "") or "") or None,
                    telemetry_timeout_s=args.telemetry_timeout,
                    gt_ttl_s=args.gt_ttl,
                    freeze_stable_tol_cm=args.freeze_stable_tol_cm,
                    freeze_stable_reads=args.freeze_stable_reads,
                    max_align_dt_ms=float(getattr(args, "max_align_dt_ms", 80.0)),
                    pending_wait_s=float(getattr(args, "pending_wait_s", 0.6)),
                    window_size=max(100, int(args.window_size)),
                    jsonl_path=jsonl_raw or None,
                    expected_models=self.expected_models,
                )
            )
        self.write_tracker = InFlightRequestTracker(timeout_s=args.service_timeout)
        self.read_tracker = InFlightRequestTracker(timeout_s=args.service_timeout)

        self.set_clients = [
            self.create_client(SetEntityState, "/gazebo/set_entity_state"),
            self.create_client(SetEntityState, "/set_entity_state"),
        ]
        self.get_clients = [
            self.create_client(GetEntityState, "/gazebo/get_entity_state"),
            self.create_client(GetEntityState, "/get_entity_state"),
        ]

        self.last_step_time = time.monotonic()
        self.sim_elapsed = 0.0
        self._patrol_clock_ns: Optional[int] = None
        self._timing_trace_path = str(getattr(args, "timing_trace_jsonl", "") or "").strip()
        self._timing_trace_fh = None
        self._last_trace_clock_ns: Optional[int] = None
        if self._timing_trace_path:
            Path(self._timing_trace_path).parent.mkdir(parents=True, exist_ok=True)
            self._timing_trace_fh = open(self._timing_trace_path, "a", encoding="utf-8")

        if Clock is not None:
            clock_qos = 10
            if QoSProfile is not None:
                clock_qos = QoSProfile(
                    history=HistoryPolicy.KEEP_LAST,
                    depth=10,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                )
            self.create_subscription(Clock, "/clock", self._on_clock, clock_qos)

        if self.eval_topic:
            eval_qos = 50
            if QoSProfile is not None:
                eval_qos = QoSProfile(
                    history=HistoryPolicy.KEEP_LAST,
                    depth=50,
                    reliability=ReliabilityPolicy.RELIABLE,
                )
            self.create_subscription(String, self.eval_topic, self._on_sim_eval, eval_qos)

        self.create_subscription(String, args.telemetry_topic, self._on_telemetry, 10)

        if not self.freeze:
            self.create_timer(1.0 / self.rate_hz, self._on_patrol_step)
        self.create_timer(1.0 / self.gt_rate_hz, self._on_gt_poll)
        self.create_timer(max(0.5, float(args.report_interval)), self._on_report)
        self.get_logger().info(
            f"SimPatrolAndEval ready (mode={self.mode}, scene={self.scene_name}, write_rate={self.rate_hz:.1f} Hz, "
            f"gt_rate={self.gt_rate_hz:.1f} Hz, side={args.side or 'any'}, run_id={args.run_id}"
            f"{f', eval_topic={self.eval_topic}' if self.eval_topic else ''})"
        )

    # ---- 服务客户端选择 ----
    @staticmethod
    def _ready(clients):
        for c in clients:
            if c.service_is_ready():
                return c
        return None

    @staticmethod
    def _cancel_expired(expired_handles) -> None:
        for _model_name, handle in expired_handles:
            if not handle:
                continue
            client, future = handle
            remove_fn = getattr(client, "remove_pending_request", None)
            if callable(remove_fn):
                try:
                    remove_fn(future)
                except Exception:  # noqa: BLE001
                    pass

    def _dispatch_requests(
        self,
        client,
        tracker: InFlightRequestTracker,
        items,
        done_callback,
        req_epoch: int,
    ) -> None:
        for model_name, generation, req in items:
            try:
                future = client.call_async(req)
            except Exception as exc:  # noqa: BLE001
                err_now = time.monotonic()
                with self.lock:
                    if req_epoch == self.clock_tracker.sim_epoch:
                        tracker.complete(
                            model_name,
                            generation,
                            success=False,
                            error=f"call_async_exc:{exc!r}",
                            now=err_now,
                            exception=True,
                        )
                continue
            with self.lock:
                if req_epoch == self.clock_tracker.sim_epoch:
                    tracker.attach_handle(model_name, generation, (client, future))
            try:
                future.add_done_callback(partial(done_callback, model_name, generation, req_epoch))
            except Exception as exc:  # noqa: BLE001
                err_now = time.monotonic()
                with self.lock:
                    if req_epoch == self.clock_tracker.sim_epoch:
                        tracker.complete(
                            model_name,
                            generation,
                            success=False,
                            error=f"callback_exc:{exc!r}",
                            now=err_now,
                            exception=True,
                        )

    def _emit_trace(self, rec: Dict[str, Any]) -> None:
        if self._timing_trace_fh is None:
            return
        try:
            import json as _json
            self._timing_trace_fh.write(_json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception:  # noqa: BLE001
            pass

    # ---- 仿真 /clock ----
    def _on_clock(self, msg) -> None:
        stamp = getattr(msg, "clock", None)
        if stamp is None:
            return
        sec = getattr(stamp, "sec", None)
        nsec = getattr(stamp, "nanosec", None)
        if (
            isinstance(sec, bool)
            or not isinstance(sec, int)
            or isinstance(nsec, bool)
            or not isinstance(nsec, int)
            or sec < 0
            or nsec < 0
            or nsec >= 1_000_000_000
        ):
            return
        stamp_ns = sec * 1_000_000_000 + nsec
        now = time.monotonic()
        cancelled_r = []
        cancelled_w = []
        with self.lock:
            upd = self.clock_tracker.update(stamp_ns, now)
            if self._timing_trace_fh is not None and (
                upd.rollback
                or self._last_trace_clock_ns is None
                or stamp_ns < self._last_trace_clock_ns
                or (stamp_ns - self._last_trace_clock_ns) >= 40_000_000
            ):
                self._emit_trace({
                    "kind": "clock",
                    "epoch": upd.sim_epoch,
                    "stamp_ns": stamp_ns,
                    "mono_s": round(now, 6),
                    "rollback": bool(upd.rollback),
                })
                self._last_trace_clock_ns = stamp_ns
            if self.stage_b is not None:
                self.stage_b.on_clock_msg(stamp_ns, now)
            if upd.rollback:
                cancelled_r = self.read_tracker.invalidate_all()
                cancelled_w = self.write_tracker.invalidate_all()
                self.evaluator.gt.reset()
                self.sim_elapsed = 0.0
                self._patrol_clock_ns = stamp_ns
                self.get_logger().warn(
                    f"Simulation /clock rollback detected; reset GT & patrol state (epoch={upd.sim_epoch})"
                )
        if cancelled_r:
            self._cancel_expired(cancelled_r)
        if cancelled_w:
            self._cancel_expired(cancelled_w)

    # ---- 巡逻写入（冻结模式不会创建此定时器） ----
    def _on_patrol_step(self) -> None:
        now = time.monotonic()
        to_dispatch = []
        client = None
        req_epoch = 1
        with self.lock:
            expired = self.write_tracker.expire_timeouts_with_handles(now)
            req_epoch = self.clock_tracker.sim_epoch
            waiting_first_clock = (
                self.stage_b is not None and self.clock_tracker.last_stamp_ns is None
            )
            clock_paused = (
                self.clock_tracker.last_stamp_ns is not None
                and self.clock_tracker.is_paused(now)
            )
            if self.clock_tracker.last_stamp_ns is not None:
                if clock_paused:
                    self.last_step_time = now
                    dt = 0.0
                else:
                    cur_ns = self.clock_tracker.last_stamp_ns
                    if self._patrol_clock_ns is None:
                        dt = 0.0
                    else:
                        dt = max(0.0, (cur_ns - self._patrol_clock_ns) * 1e-9)
                    self._patrol_clock_ns = cur_ns
                    self.last_step_time = now
            else:
                dt = min(max(now - self.last_step_time, 0.0), 0.10)
                self.last_step_time = now

            client = self._ready(self.set_clients)
            if client is None:
                # 服务不可用：不推进路线，也不制造任何“成功巡逻”的假象
                self.write_tracker.record_service_unavailable(now)
            elif waiting_first_clock or clock_paused:
                # 阶段 B 尚未收到首个仿真时钟或仿真处于暂停状态：禁止推进和写入
                self.write_tracker.mark_service_available()
            else:
                self.write_tracker.mark_service_available()
                self.sim_elapsed += dt
                elapsed = self.sim_elapsed

                if self.scene_specs is not None:
                    for model_name, spec in self.scene_specs.items():
                        generation = self.write_tracker.issue(model_name, now)
                        if generation is None:
                            continue
                        x, y, z, roll, pitch, yaw = sample_robot_pose(spec, elapsed)
                        req = SetEntityState.Request()
                        state = EntityState()
                        state.name = model_name
                        state.reference_frame = "world"
                        state.pose.position.x = x
                        state.pose.position.y = y
                        state.pose.position.z = z
                        state.pose.orientation = pose_rpy_to_quat(roll, pitch, yaw)
                        req.state = state
                        to_dispatch.append((model_name, generation, req))
                        if self._timing_trace_fh is not None:
                            self._emit_trace({
                                "kind": "cmd_issue",
                                "model": model_name,
                                "gen": generation,
                                "epoch": req_epoch,
                                "sim_elapsed": round(elapsed, 6),
                                "clock_ns": self.clock_tracker.last_stamp_ns,
                                "arc_s": round(elapsed * float(spec.speed_mps), 6),
                                "xyz": [round(x, 4), round(y, 4), round(z, 4)],
                                "mono_s": round(now, 6),
                            })
                else:
                    for model_name, (_target, waypoints, speed) in PATROL_ROUTES.items():
                        generation = self.write_tracker.issue(model_name, now)
                        if generation is None:
                            continue
                        x, y, z, yaw = sample_closed_route(waypoints, speed, elapsed)
                        req = SetEntityState.Request()
                        state = EntityState()
                        state.name = model_name
                        state.reference_frame = "world"
                        state.pose.position.x = x
                        state.pose.position.y = y
                        state.pose.position.z = z
                        state.pose.orientation = yaw_to_quat(yaw)
                        req.state = state
                        to_dispatch.append((model_name, generation, req))
                        if self._timing_trace_fh is not None:
                            self._emit_trace({
                                "kind": "cmd_issue",
                                "model": model_name,
                                "gen": generation,
                                "epoch": req_epoch,
                                "sim_elapsed": round(elapsed, 6),
                                "clock_ns": self.clock_tracker.last_stamp_ns,
                                "arc_s": round(elapsed * float(spec.speed_mps), 6),
                                "xyz": [round(x, 4), round(y, 4), round(z, 4)],
                                "mono_s": round(now, 6),
                            })

        self._cancel_expired(expired)
        if client is not None and to_dispatch:
            self._dispatch_requests(
                client, self.write_tracker, to_dispatch, self._on_write_done, req_epoch
            )

    def _on_write_done(self, model_name: str, generation: int, req_epoch: int, future) -> None:
        now = time.monotonic()
        try:
            resp = future.result()
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                if req_epoch != self.clock_tracker.sim_epoch:
                    self.write_tracker.late_response_count += 1
                    return
                self.write_tracker.complete(
                    model_name, generation, success=False, error=f"exception:{exc!r}",
                    now=now, exception=True,
                )
            return
        ok = bool(getattr(resp, "success", False))
        with self.lock:
            if req_epoch != self.clock_tracker.sim_epoch:
                self.write_tracker.late_response_count += 1
                return
            self.write_tracker.complete(
                model_name, generation, success=ok,
                error=None if ok else f"set_failed:{model_name}", now=now,
            )
            if self._timing_trace_fh is not None:
                self._emit_trace({
                    "kind": "cmd_done",
                    "model": model_name,
                    "gen": generation,
                    "epoch": req_epoch,
                    "ok": ok,
                    "clock_ns": self.clock_tracker.last_stamp_ns,
                    "mono_s": round(now, 6),
                })

    # ---- 真值读回（冻结、巡逻都执行） ----
    def _on_gt_poll(self) -> None:
        now = time.monotonic()
        to_dispatch = []
        client = None
        req_epoch = 1
        with self.lock:
            expired = self.read_tracker.expire_timeouts_with_handles(now)
            req_epoch = self.clock_tracker.sim_epoch
            client = self._ready(self.get_clients)
            if client is None:
                self.read_tracker.record_service_unavailable(now)
            else:
                self.read_tracker.mark_service_available()
                for model_name in self.expected_models:
                    generation = self.read_tracker.issue(model_name, now)
                    if generation is None:
                        continue
                    req = GetEntityState.Request()
                    req.name = model_name
                    req.reference_frame = "world"
                    to_dispatch.append((model_name, generation, req))

        self._cancel_expired(expired)
        if client is not None and to_dispatch:
            self._dispatch_requests(
                client, self.read_tracker, to_dispatch, self._on_read_done, req_epoch
            )

    def _on_read_done(self, model_name: str, generation: int, req_epoch: int, future) -> None:
        now = time.monotonic()
        try:
            resp = future.result()
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                if req_epoch != self.clock_tracker.sim_epoch:
                    self.read_tracker.late_response_count += 1
                    return
                self.read_tracker.complete(
                    model_name, generation, success=False, error=f"exception:{exc!r}",
                    now=now, exception=True,
                )
            return

        valid_resp = False
        err_reason = None
        x_m = y_m = z_m = stamp_sec = 0.0
        stamp_ns = 0
        rpy_val: Optional[tuple[float, float, float]] = None
        frame_id = "world"
        if not bool(getattr(resp, "success", False)):
            err_reason = f"get_failed:{model_name}"
        else:
            state = getattr(resp, "state", None)
            header = getattr(resp, "header", None)
            name = getattr(state, "name", None)
            frame_id = getattr(header, "frame_id", None)
            pose = getattr(state, "pose", None)
            pos = getattr(pose, "position", None)
            stamp = getattr(header, "stamp", None)
            if not isinstance(name, str) or name not in ("", model_name):
                err_reason = f"bad_name:{model_name}"
            elif not isinstance(frame_id, str) or frame_id not in ("", "world"):
                err_reason = f"bad_frame:{model_name}"
            elif pos is None or stamp is None:
                err_reason = f"missing_fields:{model_name}"
            else:
                raw_x = getattr(pos, "x", None)
                raw_y = getattr(pos, "y", None)
                raw_z = getattr(pos, "z", None)
                raw_sec = getattr(stamp, "sec", None)
                raw_nsec = getattr(stamp, "nanosec", None)
                if (
                    all(is_finite_number(v) for v in (raw_x, raw_y, raw_z))
                    and isinstance(raw_sec, int)
                    and not isinstance(raw_sec, bool)
                    and isinstance(raw_nsec, int)
                    and not isinstance(raw_nsec, bool)
                    and raw_sec >= 0
                    and 0 <= raw_nsec < 1_000_000_000
                ):
                    x_m = float(raw_x)
                    y_m = float(raw_y)
                    z_m = float(raw_z)
                    stamp_ns = int(raw_sec) * 1_000_000_000 + int(raw_nsec)
                    stamp_sec = float(raw_sec) + float(raw_nsec) * 1e-9
                    rpy_val = _quat_to_rpy(getattr(pose, "orientation", None))
                    valid_resp = True
                else:
                    err_reason = f"non_finite:{model_name}"

        with self.lock:
            if req_epoch != self.clock_tracker.sim_epoch:
                self.read_tracker.late_response_count += 1
                return
            adopted, rtt_s = self.read_tracker.complete_with_rtt(
                model_name, generation, success=valid_resp, error=err_reason, now=now,
            )
            if not adopted:
                return
            if not valid_resp:
                if err_reason:
                    key = err_reason.split(":", 1)[0]
                    self.evaluator.gt.rejected[key] += 1
                    if self.stage_b is not None:
                        self.stage_b.gt.rejected[key] += 1
                return
            self.evaluator.record_gt_readback(
                model_name,
                success=True,
                x_m=x_m,
                y_m=y_m,
                z_m=z_m,
                stamp_sec=stamp_sec,
                received_at=now,
                reference_frame=frame_id,
                stamp_ns=stamp_ns,
                rtt_s=rtt_s,
            )
            if self.stage_b is not None:
                gt_rpy_kw: Dict[str, Any] = {}
                if rpy_val is not None:
                    gt_rpy_kw = {"roll_rad": rpy_val[0], "pitch_rad": rpy_val[1], "yaw_rad": rpy_val[2]}
                self.stage_b.record_gt_readback(
                    model_name,
                    success=True,
                    x_m=x_m,
                    y_m=y_m,
                    z_m=z_m,
                    stamp_sec=stamp_sec,
                    received_at=now,
                    reference_frame=frame_id,
                    stamp_ns=stamp_ns,
                    rtt_s=rtt_s,
                    **gt_rpy_kw,
                )
            if self._timing_trace_fh is not None:
                self._emit_trace({
                    "kind": "gt_read",
                    "model": model_name,
                    "gen": generation,
                    "epoch": req_epoch,
                    "gt_stamp_ns": stamp_ns,
                    "rx_mono_s": round(now, 6),
                    "rtt_ms": round(rtt_s * 1000.0, 3) if rtt_s is not None else None,
                    "xyz": [round(x_m, 4), round(y_m, 4), round(z_m, 4)],
                })

    # ---- 遥测结算（每条合格消息仅一次） ----
    def _on_telemetry(self, msg: String) -> None:
        now = time.monotonic()
        with self.lock:
            self.evaluator.ingest_telemetry(msg.data, now)

    def _on_sim_eval(self, msg: String) -> None:
        now = time.monotonic()
        with self.lock:
            if self.stage_b is not None:
                self.stage_b.ingest_eval_frame(
                    msg.data,
                    now,
                    eval_rx_sim_stamp_ns=self.clock_tracker.last_stamp_ns,
                    eval_rx_sim_epoch=self.clock_tracker.sim_epoch,
                )
            if self._timing_trace_fh is not None:
                img_ns = None
                try:
                    import json as _json
                    img_ns = _json.loads(msg.data).get("image_stamp_ns")
                except Exception:  # noqa: BLE001
                    pass
                self._emit_trace({
                    "kind": "eval_rx",
                    "epoch": self.clock_tracker.sim_epoch,
                    "clock_ns": self.clock_tracker.last_stamp_ns,
                    "mono_s": round(now, 6),
                    "image_stamp_ns": img_ns,
                })

    # ---- 定时展示（只读，不结算） ----
    def _on_report(self) -> None:
        now = time.monotonic()
        with self.lock:
            expired_w = self.write_tracker.expire_timeouts_with_handles(now)
            expired_r = self.read_tracker.expire_timeouts_with_handles(now)
            control: Dict[str, Any] = {
                "writes": self.write_tracker.issued_count,
                "control_fault": self.write_tracker.fault_summary(),
                "gt_fault": self.read_tracker.fault_summary(),
            }
            if self.stage_b is not None:
                self.stage_b.try_settle_pending(now)
                line = self.stage_b.format_report(now, control)
            else:
                line = self.evaluator.format_report(now, control)
        self._cancel_expired(expired_w)
        self._cancel_expired(expired_r)
        print(line, flush=True)

    def destroy_node(self) -> None:
        now = time.monotonic()
        with self.lock:
            if self.stage_b is not None:
                self.stage_b.close(now=now)
            if self._timing_trace_fh is not None:
                try:
                    self._timing_trace_fh.flush()
                    self._timing_trace_fh.close()
                except Exception:  # noqa: BLE001
                    pass
                self._timing_trace_fh = None
        super().destroy_node()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RM27 Gazebo patrol / ground-truth / telemetry evaluator")
    p.add_argument("--freeze", action="store_true", help="冻结车辆：完全不写位置，仅读回真值并评分")
    p.add_argument("--rate", type=float, default=20.0, help="巡逻写入频率 Hz（默认 20）")
    p.add_argument("--side", default=None, help="预期遥测阵营 B/R/blue/red；不一致的遥测会被拒收")
    p.add_argument("--gt-rate", type=float, default=5.0, help="GetEntityState 读回频率 Hz（默认 5）")
    p.add_argument("--report-interval", type=float, default=2.0, help="[SimEval] 输出间隔 s（默认 2.0）")
    p.add_argument("--telemetry-timeout", type=float, default=3.0, help="遥测过期阈值 s（默认 3.0）")
    p.add_argument("--gt-ttl", type=float, default=2.0, help="真值读回有效期 s（默认 2.0）")
    p.add_argument("--service-timeout", type=float, default=1.0, help="服务请求超时 s（默认 1.0）")
    p.add_argument("--freeze-stable-tol-cm", type=float, default=1.0, help="冻结稳定判定容差 cm（默认 1.0）")
    p.add_argument("--freeze-stable-reads", type=int, default=2, help="冻结需连续稳定读回次数（默认 2）")
    p.add_argument("--window-size", type=int, default=100, help="滚动统计窗口（遥测帧数，默认 100）")
    p.add_argument("--telemetry-topic", default="/rm_radar_algorithm/telemetry", help="遥测话题")
    p.add_argument("--eval-topic", default="", help="阶段 B 对齐评估话题（默认空=关闭，兼容阶段 A）")
    p.add_argument("--eval-jsonl", default="", help="阶段 B 逐帧配对 JSONL 输出路径（默认空=关闭）")
    p.add_argument("--timing-trace-jsonl", default="", help="可选隔离时序追踪 JSONL 输出路径（默认空=关闭）")
    p.add_argument("--motion-mode", default="discrete", choices=("discrete", "continuous"), help="阶段 B 真值配对模式")
    p.add_argument("--motion-source", default="", help="阶段 B 运动驱动来源标注（可选）")
    p.add_argument("--max-align-dt-ms", type=float, default=80.0, help="阶段 B 真值括号最大邻近时间差 ms")
    p.add_argument("--pending-wait-s", type=float, default=0.6, help="阶段 B 图像先于真值等待上限 s")
    p.add_argument("--scene", default="legacy", choices=sorted(sim_scenes.BUILTIN_SCENES), help="巡逻与出生场景名")
    p.add_argument("--scene-file", default="", help="可选共享 scene.json 路径（覆盖 --scene）")
    p.add_argument("--run-id", default=f"run-{os.getpid()}", help="本次运行标识（用于去重键）")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    from rclpy.signals import SignalHandlerOptions

    # Defer shutdown until spin_once exits. Humble can otherwise invalidate
    # its wait set while a timer or service callback is still running.
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        node = SimPatrolAndEvalNode(args)
        executor = rclpy.get_global_executor()
        try:
            executor.add_node(node)
            while not stopping and rclpy.ok():
                executor.spin_once(timeout_sec=0.1)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            executor.remove_node(node)
            node.destroy_node()
    finally:
        try:
            if rclpy.ok():
                rclpy.shutdown()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    main()
