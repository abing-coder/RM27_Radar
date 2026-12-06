#!/usr/bin/env python3
"""Minimal ROS 2 first-person radar camera viewer for Gazebo simulation."""
from __future__ import annotations

import argparse
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def decode_image(msg: Image) -> np.ndarray | None:
    if msg.width == 0 or msg.height == 0 or not msg.data:
        return None
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    enc = msg.encoding
    if enc in ("rgb8", "bgr8"):
        img = arr.reshape((msg.height, msg.step // 3, 3))[:, : msg.width]
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()
    if enc in ("rgba8", "bgra8"):
        img = arr.reshape((msg.height, msg.step // 4, 4))[:, : msg.width]
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR) if enc == "rgba8" else cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "mono8":
        img = arr.reshape((msg.height, msg.step))[:, : msg.width]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="View ROS 2 simulated radar camera feed")
    parser.add_argument("--topic", default="/radar/camera/image_raw", help="Image topic name")
    parser.add_argument("--width", type=int, default=960, help="Initial window width")
    parser.add_argument("--height", type=int, default=600, help="Initial window height")
    args = parser.parse_args()

    lock = threading.Lock()
    state = {"frame": None, "seq": 0}

    rclpy.init()
    node = rclpy.create_node("rm27_sim_camera_viewer")
    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
    )

    def _on_image(msg: Image) -> None:
        img = decode_image(msg)
        if img is None:
            return
        with lock:
            state["frame"] = img
            state["seq"] += 1

    node.create_subscription(Image, args.topic, _on_image, qos)
    win_name = "sim_radar_camera"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, args.width, args.height)
    cv2.moveWindow(win_name, 20, 40)

    last_seq = 0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            frame = None
            with lock:
                if state["seq"] != last_seq and state["frame"] is not None:
                    frame = state["frame"].copy()
                    last_seq = state["seq"]
            if frame is not None:
                cv2.imshow(win_name, frame)
            key = cv2.waitKey(10) & 0xFF
            if key == 27 or key == ord("q"):
                break
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
