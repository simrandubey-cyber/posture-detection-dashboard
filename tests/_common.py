"""Shared helpers for the test scripts. Run every test from the project
root, e.g.  python tests/test_side_camera_capture.py --seconds 300"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np


def parse_source(value):
    """'1' -> camera index 1, anything else -> video file path,
    'synthetic' -> generated frames, 'image:<path>' -> still photo
    served as a 30 FPS camera (no hardware needed)."""
    if value == "synthetic" or value.startswith("image:"):
        return value
    try:
        return int(value)
    except ValueError:
        return value


class SyntheticCamera:
    """Stand-in for CameraStream when no camera is attached: 640x480
    frames at ~30 FPS with a moving frame counter. Optionally built from
    a still image (e.g. a photo of a person) instead of a grey frame."""

    def __init__(self, fps=30, image_path=None):
        self.fps = fps
        self.base = None
        if image_path:
            self.base = cv2.resize(cv2.imread(image_path), (640, 480))
        self.t0 = time.time()
        self.read_ok = 0
        self.read_failed = 0
        self.reconnects = 0

    def start(self):
        return self

    def latest(self):
        n = int((time.time() - self.t0) * self.fps) + 1
        if n != self.read_ok:
            self.read_ok = n
        if self.base is not None:
            img = self.base.copy()
        else:
            img = np.full((480, 640, 3), 90, np.uint8)
            cv2.rectangle(img, (280, 80), (340, 360), (160, 140, 120), -1)
        cv2.putText(img, f"synthetic #{n}", (380, 460), 0, 0.8,
                    (255, 255, 255), 2)
        return n, img, time.time()

    def seconds_since_last_frame(self):
        return 0.0

    def stop(self):
        pass


def open_stream(source, name):
    if source == "synthetic":
        return SyntheticCamera().start()
    if isinstance(source, str) and source.startswith("image:"):
        return SyntheticCamera(image_path=source[len("image:"):]).start()
    from prediction.camera_stream import CameraStream
    return CameraStream(source, name=name).start()
