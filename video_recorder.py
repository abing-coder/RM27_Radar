import math
import time
from pathlib import Path

import cv2


class MatchVideoRecorder:
    """Write synchronized map and camera videos at a stable wall-clock frame rate."""

    def __init__(self, output_directory, fps=20.0, codec="mp4v", max_catchup_seconds=2.0):
        self.output_directory = Path(output_directory)
        self.fps = float(fps)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("录像帧率必须大于 0")
        self.codec = str(codec or "mp4v")
        self.max_catchup_frames = max(1, int(round(float(max_catchup_seconds) * self.fps)))
        self.map_writer = None
        self.camera_writer = None
        self.map_path = None
        self.camera_path = None
        self.map_size = None
        self.camera_size = None
        self.started_at = None
        self.frames_written = 0

    @property
    def is_open(self):
        return bool(
            self.map_writer is not None
            and self.camera_writer is not None
            and self.map_writer.isOpened()
            and self.camera_writer.isOpened()
        )

    def _candidate_codecs(self):
        primary_extension = "avi" if self.codec.upper() in ("MJPG", "XVID") else "mp4"
        candidates = [(self.codec, primary_extension), ("mp4v", "mp4"), ("MJPG", "avi")]
        unique = []
        seen = set()
        for codec, extension in candidates:
            key = (codec, extension)
            if key not in seen:
                unique.append(key)
                seen.add(key)
        return unique

    @staticmethod
    def _frame_size(frame):
        if frame is None or len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError("录像画面必须是 BGR 三通道图像")
        return int(frame.shape[1]), int(frame.shape[0])

    def _open(self, map_frame, camera_frame):
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.map_size = self._frame_size(map_frame)
        self.camera_size = self._frame_size(camera_frame)

        failures = []
        for codec, extension in self._candidate_codecs():
            map_path = self.output_directory / f"map.{extension}"
            camera_path = self.output_directory / f"camera.{extension}"
            fourcc = cv2.VideoWriter_fourcc(*codec)
            map_writer = cv2.VideoWriter(str(map_path), fourcc, self.fps, self.map_size)
            camera_writer = cv2.VideoWriter(str(camera_path), fourcc, self.fps, self.camera_size)
            if map_writer.isOpened() and camera_writer.isOpened():
                self.map_writer = map_writer
                self.camera_writer = camera_writer
                self.map_path = map_path
                self.camera_path = camera_path
                return

            map_writer.release()
            camera_writer.release()
            for failed_path in (map_path, camera_path):
                try:
                    failed_path.unlink()
                except FileNotFoundError:
                    pass
            failures.append(codec)

        raise RuntimeError(f"无法创建录像文件，已尝试编码器: {', '.join(failures)}")

    @staticmethod
    def _normalize_frame(frame, expected_size):
        current_size = (int(frame.shape[1]), int(frame.shape[0]))
        if current_size == expected_size:
            return frame
        return cv2.resize(frame, expected_size)

    def write(self, map_frame, camera_frame, now=None):
        if not self.is_open:
            self._open(map_frame, camera_frame)

        now = time.monotonic() if now is None else float(now)
        if self.started_at is None:
            self.started_at = now

        elapsed_frames = (now - self.started_at) * self.fps
        expected_total = int(math.floor(elapsed_frames + 1e-6)) + 1
        frames_due = expected_total - self.frames_written
        if frames_due <= 0:
            return 0
        if frames_due > self.max_catchup_frames:
            skipped = frames_due - self.max_catchup_frames
            self.started_at += skipped / self.fps
            frames_due = self.max_catchup_frames

        map_frame = self._normalize_frame(map_frame, self.map_size)
        camera_frame = self._normalize_frame(camera_frame, self.camera_size)
        for _ in range(frames_due):
            self.map_writer.write(map_frame)
            self.camera_writer.write(camera_frame)
        self.frames_written += frames_due
        return frames_due

    def release(self):
        for writer in (self.map_writer, self.camera_writer):
            if writer is not None:
                writer.release()
        self.map_writer = None
        self.camera_writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
