"""
STEP 3 - side camera capture only (no YOLO, no Random Forest).

Opens camera index 1, displays live video, prints read status and FPS
every second, runs for --seconds (default 300 = 5 minutes).

  python tests/test_side_camera_capture.py                 # threaded CameraStream
  python tests/test_side_camera_capture.py --raw           # plain cap.read() loop
  python tests/test_side_camera_capture.py --no-display --seconds 600

Exit code 0 = no gap longer than --max-gap seconds between frames.
"""
import argparse
import sys
import time

import _common  # noqa: F401  (adds project root to sys.path)
from _common import parse_source

import cv2

from prediction.camera_stream import CameraStream, default_backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="1")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--raw", action="store_true",
                    help="plain VideoCapture.read() loop (tests the driver)")
    ap.add_argument("--no-mjpg", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-gap", type=float, default=1.0)
    args = ap.parse_args()
    source = parse_source(args.source)

    if args.raw:
        cap = cv2.VideoCapture(source, default_backend()) \
            if isinstance(source, int) else cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"FAIL: could not open {source!r}")
            return 2
        print("Opened (raw):",
              int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
              int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
              "reported FPS", cap.get(cv2.CAP_PROP_FPS))
        stream = None
    else:
        stream = CameraStream(source, use_mjpg=not args.no_mjpg,
                              name="side camera").start()
        cap = None
        print("Opened (threaded CameraStream)")

    start = last_print = last_frame_time = time.time()
    frames = failures = window_frames = 0
    last_id = 0
    max_gap = 0.0

    try:
        while time.time() - start < args.seconds:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    print(f"[{time.time()-start:7.1f}s] read() returned False"
                          f" (total failures {failures})", flush=True)
                    time.sleep(0.05)
                    continue
            else:
                fid, frame, _ = stream.latest()
                if fid == last_id:
                    if not args.no_display:
                        cv2.waitKey(1)
                    time.sleep(0.002)
                    now = time.time()
                    max_gap = max(max_gap, now - last_frame_time)
                    continue
                last_id = fid

            now = time.time()
            max_gap = max(max_gap, now - last_frame_time)
            last_frame_time = now
            frames += 1
            window_frames += 1

            if now - last_print >= 1.0:
                extra = "" if stream is None else (
                    f" failed_reads={stream.read_failed}"
                    f" reconnects={stream.reconnects}")
                print(f"[{now-start:7.1f}s] status=OK fps={window_frames/(now-last_print):5.1f}"
                      f" frames={frames} shape={frame.shape}"
                      f" max_gap={max_gap:.2f}s{extra}", flush=True)
                last_print = now
                window_frames = 0

            if not args.no_display:
                cv2.imshow("TEST side camera capture", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if cap is not None:
            cap.release()
        if stream is not None:
            stream.stop()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.time() - start
    print(f"\nRESULT: {frames} frames in {elapsed:.0f}s "
          f"(avg {frames/max(elapsed,1e-9):.1f} fps), "
          f"read failures={failures if cap is not None else stream.read_failed}, "
          f"longest gap {max_gap:.2f}s")
    ok = max_gap <= args.max_gap and frames > 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
