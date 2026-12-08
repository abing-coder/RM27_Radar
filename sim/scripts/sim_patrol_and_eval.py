#!/usr/bin/env python3
"""
ROS 2 Humble patrol & ground-truth evaluation node for the RMUC 2027 radar simulation.

- Moves the 6 simulated RM27 robots smoothly along arena patrol routes via /gazebo/set_entity_state
  (supports --freeze for static interactive calibration with python/calibration.py).
- Subscribes to /rm_radar_algorithm/telemetry and prints live GT vs Vision error (cm).
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from typing import Dict, List, Tuple

from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Quaternion
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String


Waypoint = Tuple[float, float, float]  # (x_m, y_m, z_m)

PATROL_ROUTES: Dict[str, Tuple[str, List[Waypoint], float]] = {
    # model_name: (telemetry_target_key, closed_loop_waypoints_m, speed_mps)
    # Routes stay clear of the central Energy Mechanism gantry (|x|<1.6, |y|<1.6) and field walls.
    "rm_robot_r1": (
        "R1",
        [(-8.2, -1.8, 0.0), (-6.0, -0.8, 0.0), (-5.5, 2.2, 0.0), (-7.8, 1.8, 0.0)],
        1.1,
    ),
    "rm_robot_r3": (
        "R3",
        [(-3.4, 2.5, 0.0), (-2.0, 4.2, 0.20), (-0.6, 3.8, 0.20), (-2.6, 2.0, 0.0)],
        1.2,
    ),
    "rm_robot_r4": (
        "R4",
        [(-2.5, -1.6, 0.30), (-1.4, -2.8, 0.30), (0.6, -2.8, 0.30), (-1.6, -2.0, 0.30)],
        1.0,
    ),
    "rm_robot_b1": (
        "B1",
        [(6.8, 1.8, 0.0), (5.2, 0.6, 0.0), (4.6, -2.0, 0.0), (6.5, -1.5, 0.0)],
        1.1,
    ),
    "rm_robot_b3": (
        "B3",
        [(3.4, -2.5, 0.0), (2.0, -4.2, 0.20), (0.6, -3.8, 0.20), (2.6, -2.0, 0.0)],
        1.2,
    ),
    "rm_robot_b4": (
        "B4",
        [(2.5, 1.6, 0.30), (1.4, 2.8, 0.30), (-0.6, 2.8, 0.30), (1.6, 2.0, 0.30)],
        1.0,
    ),
}


def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


def world_to_referee_cm(wx: float, wy: float) -> Tuple[float, float]:
    return (wx + 14.0) * 100.0, (wy + 7.5) * 100.0


def sample_closed_route(waypoints: List[Waypoint], speed: float, elapsed: float) -> Tuple[float, float, float, float]:
    segs = []
    total_len = 0.0
    n = len(waypoints)
    for i in range(n):
        p0 = waypoints[i]
        p1 = waypoints[(i + 1) % n]
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        segs.append((p0, p1, max(dist, 1e-4)))
        total_len += max(dist, 1e-4)

    s = (elapsed * speed) % total_len
    for p0, p1, dist in segs:
        if s <= dist:
            t = s / dist
            x = p0[0] + t * (p1[0] - p0[0])
            y = p0[1] + t * (p1[1] - p0[1])
            z = p0[2] + t * (p1[2] - p0[2])
            yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            return x, y, z, yaw
        s -= dist
    p0 = waypoints[0]
    p1 = waypoints[1]
    return p0[0], p0[1], p0[2], math.atan2(p1[1] - p0[1], p1[0] - p0[0])


class SimPatrolAndEvalNode(Node):
    def __init__(self, freeze: bool, rate_hz: float) -> None:
        super().__init__("rm27_sim_patrol_eval")
        self.freeze = freeze
        self.rate_hz = max(1.0, rate_hz)
        self.last_step_time = time.monotonic()
        self.sim_elapsed = 0.0

        self.cli = self.create_client(SetEntityState, "/gazebo/set_entity_state")
        if not self.cli.service_is_ready():
            self.cli_fallback = self.create_client(SetEntityState, "/set_entity_state")
        else:
            self.cli_fallback = None

        self.lock = threading.Lock()
        self.gt_ref_cm: Dict[str, Tuple[float, float, float]] = {}
        self.last_telemetry: Dict[str, dict] = {}
        self.last_eval_print = 0.0
        self.pending_futures = []

        self.sub = self.create_subscription(
            String,
            "/rm_radar_algorithm/telemetry",
            self._on_telemetry,
            10,
        )
        self.timer = self.create_timer(1.0 / self.rate_hz, self._on_step)
        self.eval_timer = self.create_timer(2.0, self._on_eval_report)
        self.get_logger().info(
            f"SimPatrolAndEval ready (freeze={self.freeze}, rate={self.rate_hz:.1f} Hz)"
        )

    def _active_client(self):
        if self.cli.service_is_ready():
            return self.cli
        if self.cli_fallback is None:
            self.cli_fallback = self.create_client(SetEntityState, "/set_entity_state")
        if self.cli_fallback.service_is_ready():
            return self.cli_fallback
        return None

    def _on_telemetry(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            robots = payload.get("robots", {})
            with self.lock:
                self.last_telemetry = robots
        except Exception as exc:
            self.get_logger().warn(f"Failed to parse telemetry JSON: {exc}")

    def _on_step(self) -> None:
        self.pending_futures = [f for f in self.pending_futures if not f.done()]
        now = time.monotonic()
        dt = min(max(now - self.last_step_time, 0.0), 0.10)
        self.last_step_time = now
        if not self.freeze:
            self.sim_elapsed += dt
        elapsed = self.sim_elapsed

        client = self._active_client()
        can_send = client is not None and not self.freeze and len(self.pending_futures) < 6
        snapshot_gt: Dict[str, Tuple[float, float, float]] = {}
        for model_name, (target_key, waypoints, speed) in PATROL_ROUTES.items():
            x, y, z, yaw = sample_closed_route(waypoints, speed, elapsed)
            rx, ry = world_to_referee_cm(x, y)
            snapshot_gt[target_key] = (rx, ry, z * 100.0)

            if can_send:
                req = SetEntityState.Request()
                state = EntityState()
                state.name = model_name
                state.reference_frame = "world"
                state.pose.position.x = x
                state.pose.position.y = y
                state.pose.position.z = z
                state.pose.orientation = yaw_to_quat(yaw)
                req.state = state
                self.pending_futures.append(client.call_async(req))

        with self.lock:
            self.gt_ref_cm = snapshot_gt

    def _on_eval_report(self) -> None:
        with self.lock:
            gt = dict(self.gt_ref_cm)
            telem = dict(self.last_telemetry)
        if not gt:
            return
        lines = []
        errs = []
        for target_key in ("R1", "R3", "R4", "B1", "B3", "B4"):
            gx, gy, gz = gt[target_key]
            info = telem.get(target_key)
            vx = vy = None
            if info and info.get("valid"):
                pos_cm = info.get("position_cm")
                if isinstance(pos_cm, dict) and pos_cm.get("x") is not None and pos_cm.get("y") is not None:
                    vx, vy = float(pos_cm["x"]), float(pos_cm["y"])
                elif info.get("x_cm") is not None and info.get("y_cm") is not None:
                    vx, vy = float(info["x_cm"]), float(info["y_cm"])
            if vx is not None and vy is not None:
                err = math.hypot(vx - gx, vy - gy)
                errs.append(err)
                lines.append(
                    f"{target_key}: GT=({gx:6.1f},{gy:6.1f}) Vis=({vx:6.1f},{vy:6.1f}) err={err:5.1f}cm [{info.get('state','')}]"
                )
            else:
                lines.append(f"{target_key}: GT=({gx:6.1f},{gy:6.1f}) Vis=---")
        mean_str = f"mean_err={sum(errs)/len(errs):.1f}cm ({len(errs)}/6 matched)" if errs else "waiting telemetry"
        print(f"[SimEval] {mean_str} | " + " ; ".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="RM27 Gazebo patrol & GT accuracy evaluator")
    parser.add_argument("--freeze", action="store_true", help="Keep robots stationary for manual calibration")
    parser.add_argument("--rate", type=float, default=20.0, help="State update rate in Hz")
    args = parser.parse_args()

    rclpy.init()
    node = SimPatrolAndEvalNode(freeze=args.freeze, rate_hz=args.rate)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
