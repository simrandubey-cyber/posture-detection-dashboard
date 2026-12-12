"""
Regression tests that need NO camera (only the model files in models/).

  python tests/test_regression_no_camera.py
"""
import sys
import time
import traceback

import _common  # noqa: F401

import av
import cv2
import numpy as np

from prediction import side_prediction as side

RESULTS = []


def check(name):
    def wrap(fn):
        try:
            fn()
            RESULTS.append((name, True, ""))
        except Exception as e:
            traceback.print_exc()
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return wrap


KP = np.array([[300, 100, .9], [310, 180, .85], [315, 260, .8], [312, 340, .9]], float)


@check("_draw_spine_overlay draws in place AND returns the frame")
def _():
    img = np.zeros((480, 640, 3), np.uint8)
    out = side._draw_spine_overlay(img, KP)
    assert out is img, "must return the same frame"
    assert img.any(), "must draw on the frame"


@check("SideCameraProcessor.recv survives detected keypoints (the freeze bug)")
def _():
    from prediction.live_webrtc import SideCameraProcessor
    p = SideCameraProcessor()
    with p.lock:
        p.latest_keypoints = KP.copy()
    frame = av.VideoFrame.from_ndarray(np.full((480, 640, 3), 90, np.uint8), format="bgr24")
    for _ in range(30):
        out = p.recv(frame)
        assert isinstance(out, av.VideoFrame)
    arr = out.to_ndarray(format="bgr24")
    assert arr.shape == (480, 640, 3)
    assert p.recv_error_count == 0, p.recv_error_count
    p.on_ended()


@check("SideCameraProcessor.recv never raises even if drawing fails")
def _():
    from prediction.live_webrtc import SideCameraProcessor
    p = SideCameraProcessor()
    orig = side._draw_spine_overlay
    side._draw_spine_overlay = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        with p.lock:
            p.latest_keypoints = KP.copy()
        frame = av.VideoFrame.from_ndarray(np.zeros((480, 640, 3), np.uint8), format="bgr24")
        out = p.recv(frame)
        assert isinstance(out, av.VideoFrame) and p.recv_error_count == 1
    finally:
        side._draw_spine_overlay = orig
        p.on_ended()


@check("YOLO worker keeps running after an inference exception")
def _():
    from prediction.live_webrtc import SideCameraProcessor
    p = SideCameraProcessor()
    real = p.yolo_model
    calls = {"n": 0}

    class Flaky:
        def predict(self, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated YOLO failure")
            return real.predict(**kw)
    p.yolo_model = Flaky()
    frame = av.VideoFrame.from_ndarray(np.zeros((480, 640, 3), np.uint8), format="bgr24")
    t0 = time.time()
    while time.time() - t0 < 10 and p.processed_count < 3:
        p.recv(frame)
        time.sleep(0.05)
    assert p.worker.is_alive() and p.processed_count >= 3, p.get_status()
    p.on_ended()
    p.worker.join(2)
    assert not p.worker.is_alive(), "worker must stop after on_ended()"


@check("CameraStream reconnects after the camera stops delivering frames")
def _():
    from prediction import camera_stream as cs

    class FakeCap:
        opened = 0

        def __init__(self, *a):
            FakeCap.opened += 1
            self.gen, self.n = FakeCap.opened, 0

        def isOpened(self): return True
        def set(self, *a): return True
        def release(self): pass

        def read(self):
            self.n += 1
            time.sleep(0.01)
            if self.gen == 1 and self.n > 50:   # first device "dies"
                return False, None
            return True, np.zeros((48, 64, 3), np.uint8)

    real = cs.cv2.VideoCapture
    cs.cv2.VideoCapture = FakeCap
    try:
        s = cs.CameraStream(1, max_consecutive_failures=10, name="fake").start()
        time.sleep(2.0)
        fid1 = s.latest()[0]
        time.sleep(0.5)
        assert s.reconnects >= 1, "no reconnect happened"
        assert s.latest()[0] > fid1, "frames did not resume after reconnect"
        s.stop()
    finally:
        cs.cv2.VideoCapture = real


@check("side_live.main runs end-to-end on a video file without stopping")
def _():
    import tempfile, os
    from prediction import side_live
    path = os.path.join(tempfile.mkdtemp(), "clip.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for i in range(60):
        img = np.full((480, 640, 3), 80, np.uint8)
        cv2.putText(img, str(i), (50, 50), 0, 1, (255, 255, 255), 2)
        w.write(img)
    w.release()
    cv2.imshow = lambda *a: None          # headless
    cv2.waitKey = lambda *a: -1
    cv2.destroyAllWindows = lambda: None
    stats = side_live.main(camera_source=path, max_seconds=12)
    assert stats["processed_frames"] > 30, stats


if __name__ == "__main__":
    print()
    for name, ok, msg in RESULTS:
        print(("PASS " if ok else "FAIL ") + name + (f"  -> {msg}" if msg else ""))
    sys.exit(0 if all(ok for _, ok, _ in RESULTS) else 1)
