"""
STEP 4 - side camera + YOLO11 (no Random Forest).

Capture runs in its own thread (CameraStream); the main thread always
takes the NEWEST frame for YOLO, so slow inference drops frames instead
of queueing them. Prints camera FPS, YOLO FPS and inference time.

  python tests/test_side_yolo.py --seconds 300
  python tests/test_side_yolo.py --source synthetic --no-display --seconds 60
"""
import argparse
import sys
import time

import _common  # noqa: F401
from _common import parse_source, open_stream

import cv2
import numpy as np

from prediction import side_prediction as side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="1")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    yolo, _ = side._load_models()
    stream = open_stream(parse_source(args.source), "side camera")

    start = last_print = time.time()
    last_id = 0
    processed = window_processed = detections = 0
    reads_at_print = stream.read_ok
    times = []
    try:
        while time.time() - start < args.seconds:
            fid, frame, _ = stream.latest()
            if fid == last_id:
                time.sleep(0.002)
                continue
            last_id = fid
            frame = frame.copy()

            t = time.perf_counter()
            result = yolo.predict(source=frame, imgsz=side.YOLO_IMAGE_SIZE,
                                  conf=side.YOLO_CONFIDENCE, verbose=False)[0]
            times.append((time.perf_counter() - t) * 1000)
            processed += 1
            window_processed += 1

            if result.keypoints is not None and len(result.keypoints.data) > 0:
                kp = result.keypoints.data[0].cpu().numpy()
                if kp.shape == (4, 3) and np.isfinite(kp).all():
                    detections += 1
                    side._draw_spine_overlay(frame, kp)

            now = time.time()
            if now - last_print >= 2.0:
                span = now - last_print
                print(f"[{now-start:7.1f}s] camera {(stream.read_ok-reads_at_print)/span:5.1f} fps"
                      f" | YOLO {window_processed/span:5.1f} fps"
                      f" | inference median {np.median(times[-50:]):.0f} ms"
                      f" max {max(times[-50:]):.0f} ms | detections {detections}",
                      flush=True)
                last_print, window_processed = now, 0
                reads_at_print = stream.read_ok

            if not args.no_display:
                cv2.imshow("TEST side camera + YOLO11", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stream.stop()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.time() - start
    print(f"\nRESULT: {processed} YOLO frames in {elapsed:.0f}s "
          f"({processed/elapsed:.1f} fps), inference median "
          f"{np.median(times):.0f} ms, p95 {np.percentile(times,95):.0f} ms, "
          f"frames with 4 keypoints: {detections}")
    return 0 if processed > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
