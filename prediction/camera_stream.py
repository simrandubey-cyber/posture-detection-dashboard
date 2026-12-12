"""
Thread-safe camera acquisition for the live OpenCV scripts.

One background thread owns the cv2.VideoCapture object and is the only
code that calls read() on it. Consumers call latest() to get the newest
frame; no frame queue can grow, and slow inference never blocks capture.
When reads fail repeatedly (USB hiccup, driver stall), the thread
releases and reopens the same camera index with the same backend.
"""

import sys
import threading
import time
import traceback

import cv2


def default_backend():
    """DirectShow on Windows (as in the original scripts), auto elsewhere."""
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


class CameraStream:

    def __init__(
        self,
        source,
        backend=None,
        width=640,
        height=480,
        fps=30,
        use_mjpg=True,
        max_consecutive_failures=30,
        stall_timeout=3.0,
        name="camera",
    ):
        self.source = source
        self.backend = default_backend() if backend is None else backend
        self.width = width
        self.height = height
        self.fps = fps
        self.use_mjpg = use_mjpg
        self.max_consecutive_failures = max_consecutive_failures
        self.stall_timeout = stall_timeout
        self.name = name

        self._is_file = isinstance(source, str)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._capture = None
        self._thread = None

        # Statistics
        self.read_ok = 0
        self.read_failed = 0
        self.reconnects = 0
        self.last_error = None

    # ---------------- public API ----------------

    def start(self, open_timeout=10.0):
        """Open the camera, start the reader thread, wait for frame 1."""
        if not self._open():
            raise RuntimeError(
                f"Could not open {self.name} (source {self.source!r})."
            )

        self._thread = threading.Thread(
            target=self._reader, name=f"{self.name}-reader", daemon=True
        )
        self._thread.start()

        deadline = time.time() + open_timeout
        while time.time() < deadline:
            if self._frame_id > 0:
                return self
            if not self._thread.is_alive():
                break
            time.sleep(0.02)

        self.stop()
        raise RuntimeError(
            f"{self.name} opened but delivered no frames within "
            f"{open_timeout:.0f}s (source {self.source!r})."
        )

    def latest(self):
        """Return (frame_id, frame, capture_time). frame is not copied:
        treat it as read-only or copy it before drawing on it."""
        with self._lock:
            return self._frame_id, self._frame, self._frame_time

    def seconds_since_last_frame(self):
        with self._lock:
            return time.time() - self._frame_time if self._frame_id else None

    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        self._release()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---------------- internals ----------------

    def _open(self):
        self._release()
        if self._is_file:
            capture = cv2.VideoCapture(self.source)
        else:
            capture = cv2.VideoCapture(self.source, self.backend)

        if not capture.isOpened():
            capture.release()
            return False

        if not self._is_file:
            # MJPG needs far less USB bandwidth than raw YUY2, which
            # matters when two USB cameras share one controller.
            if self.use_mjpg:
                capture.set(
                    cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")
                )
            if self.width:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if self.fps:
                capture.set(cv2.CAP_PROP_FPS, self.fps)
            # Keep the driver buffer short so frames are always fresh.
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._capture = capture
        return True

    def _release(self):
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass

    def _reconnect(self, reason):
        self.reconnects += 1
        print(
            f"{self.name.upper()}: {reason} - reconnecting "
            f"(attempt #{self.reconnects})",
            flush=True,
        )
        delay = 0.5
        while not self._stop.is_set():
            if self._open():
                print(f"{self.name.upper()}: reconnected.", flush=True)
                return True
            time.sleep(delay)
            delay = min(delay * 2, 5.0)
        return False

    def _reader(self):
        consecutive_failures = 0
        last_good = time.time()
        frame_period = 1.0 / self.fps if (self._is_file and self.fps) else 0

        while not self._stop.is_set():
            try:
                started = time.time()
                ok, frame = self._capture.read()

                if ok and frame is not None:
                    consecutive_failures = 0
                    last_good = time.time()
                    self.read_ok += 1
                    with self._lock:
                        self._frame = frame
                        self._frame_id += 1
                        self._frame_time = last_good

                    if frame_period:  # pace video files like a camera
                        time.sleep(max(0, frame_period - (time.time() - started)))
                    continue

                self.read_failed += 1
                consecutive_failures += 1

                if self._is_file:
                    # End of a test video: loop it.
                    self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if consecutive_failures < 3:
                        continue

                if (
                    consecutive_failures >= self.max_consecutive_failures
                    or time.time() - last_good > self.stall_timeout
                ):
                    if not self._reconnect(
                        f"{consecutive_failures} failed reads"
                    ):
                        break
                    consecutive_failures = 0
                    last_good = time.time()
                else:
                    time.sleep(0.01)

            except Exception as error:
                self.last_error = f"{type(error).__name__}: {error}"
                print(f"{self.name.upper()} reader error:", flush=True)
                traceback.print_exc()
                time.sleep(0.2)
                if not self._reconnect("reader exception"):
                    break

        self._release()
