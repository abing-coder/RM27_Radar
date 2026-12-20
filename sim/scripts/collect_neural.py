"""Randomized, stationary eight-car training captures from a dedicated Gazebo world."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import time

import cv2
import numpy as np

import sim_scenes as scenes


def arrangement(rng):
    """Shuffle IDs independently of support zone, distance and heading."""
    routes = scenes.get_scene("rules_2027_8car")
    locations = list(routes.values())
    rng.shuffle(locations)
    poses = {}
    for name, route in zip(routes, locations):
        x, y, z, roll, pitch, yaw = scenes.sample_closed_route_6dof(
            route.waypoints, route.speed_mps, rng.uniform(0, 30))
        poses[name] = (x, y, z, roll, pitch, yaw)
    return poses


def stamp(msg):
    t = msg.header.stamp
    return t.sec * 10**9 + t.nanosec


def capture(args):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from gazebo_msgs.srv import SetEntityState, GetEntityState

    rclpy.init()
    node = rclpy.create_node("rm27_training_capture")
    writer = node.create_client(SetEntityState, "/gazebo/set_entity_state")
    reader = node.create_client(GetEntityState, "/gazebo/get_entity_state")
    current = [None]
    node.create_subscription(Image, "/radar/camera/image_raw",
                             lambda msg: current.__setitem__(0, msg), qos_profile_sensor_data)

    def wait(done, timeout=20):
        start = time.monotonic()
        while not done():
            if time.monotonic() - start > timeout:
                raise TimeoutError("Training scene or camera unavailable")
            rclpy.spin_once(node, timeout_sec=0.1)

    def resolve(client, requests):
        # All vehicles are stationary here. Repeating the same pose is idempotent.
        for attempt in range(3):
            futures = [client.call_async(req) for req in requests]
            try:
                wait(lambda: all(f.done() for f in futures), 3)
                break
            except TimeoutError:
                for f in futures:
                    if not f.done():
                        client.remove_pending_request(f)
                if attempt == 2:
                    raise
        if not all(f.result().success for f in futures):
            raise RuntimeError("Gazebo rejected a pose request")
        return [f.result() for f in futures]

    rng = random.Random(args.seed)
    wait(lambda: writer.service_is_ready() and reader.service_is_ready() and current[0] is not None, 60)
    with (args.out / "labels.jsonl").open("x") as sink:
        for i in range(args.count):
            poses = arrangement(rng)
            writes = []
            for name, (x, y, z, *rpy) in poses.items():
                req = SetEntityState.Request()
                req.state.name, req.state.reference_frame = name, "world"
                p = req.state.pose
                p.position.x, p.position.y, p.position.z = x, y, z
                q = p.orientation
                q.x, q.y, q.z, q.w = scenes.rpy_to_quat(*rpy)
                writes.append(req)
            resolve(writer, writes)
            states = resolve(reader, [GetEntityState.Request(name=k, reference_frame="world")
                              for k in poses])
            for state, (x, y, z, *rpy) in zip(states, poses.values()):
                pos, q = state.state.pose.position, state.state.pose.orientation
                if (not np.allclose([pos.x, pos.y, pos.z], [x, y, z], atol=1e-5)
                        or abs(np.dot([q.x, q.y, q.z, q.w], scenes.rpy_to_quat(*rpy))) < .99999):
                    raise RuntimeError("Readback differs from command")
            # A sensor image may already be in flight during a set/get round trip.
            after = max(map(stamp, states)) + 150_000_000
            wait(lambda: stamp(current[0]) >= after)
            msg = current[0]
            if msg.encoding not in ("rgb8", "bgr8") or (msg.width, msg.height) != (3200, 2000):
                raise ValueError("Expected the HD RGB camera")
            pixels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            im = pixels[:, :3*msg.width].reshape(msg.height, msg.width, 3)
            if msg.encoding == "rgb8":
                im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            path = args.out / f"{i:04d}.png"
            if not cv2.imwrite(str(path), im, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError(path)
            print(json.dumps(dict(file=path.name, stamp_ns=stamp(msg), side=args.side, seed=args.seed,
                                  profile="rm27_s98_hd_offset", poses=poses,
                                  sha256=hashlib.sha256(im.tobytes()).hexdigest())), file=sink, flush=True)
            if i % 20 == 0:
                print(args.side, i, stamp(msg), flush=True)
    node.destroy_node()
    rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--side", choices=["R", "B"], required=True)
    ap.add_argument("--domain", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--count", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1", GAZEBO_IP="127.0.0.1",
                      FASTRTPS_DEFAULT_PROFILES_FILE=str(root / "sim/fastdds_hd.xml"))
    cmd = ["bash", "scripts/sim_radar.sh", "--freeze", "--headless", "--no-vision",
           "--run-dir", str(args.out / "run"), "--side", args.side, "--gazebo-port", str(args.port),
           "--robot-profile", "shared_2026", "--camera-profile", "rm27_s98_hd_offset",
           "--lighting-profile", "realistic"]
    with (args.out / "launch.log").open("w") as log:
        p = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            capture(args)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


if __name__ == "__main__":
    main()
