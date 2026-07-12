import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from video_recorder import MatchVideoRecorder


class MatchVideoRecorderTest(unittest.TestCase):
    def test_writes_synchronized_readable_videos(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            map_frame = np.full((48, 64, 3), (20, 80, 160), dtype=np.uint8)
            camera_frame = np.full((60, 80, 3), (160, 80, 20), dtype=np.uint8)
            recorder = MatchVideoRecorder(temporary_directory, fps=10.0, codec="MJPG")

            self.assertEqual(recorder.write(map_frame, camera_frame, now=100.0), 1)
            self.assertEqual(recorder.write(map_frame, camera_frame, now=100.2), 2)
            map_path = recorder.map_path
            camera_path = recorder.camera_path
            recorder.release()

            for path, expected_size in ((map_path, (64, 48)), (camera_path, (80, 60))):
                self.assertTrue(Path(path).exists())
                self.assertGreater(Path(path).stat().st_size, 0)
                capture = cv2.VideoCapture(str(path))
                self.assertTrue(capture.isOpened())
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), expected_size[0])
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), expected_size[1])
                capture.release()

    def test_rejects_invalid_frame_rate(self):
        with self.assertRaises(ValueError):
            MatchVideoRecorder("unused", fps=0)


if __name__ == "__main__":
    unittest.main()
