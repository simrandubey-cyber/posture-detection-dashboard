"""
STEP 5 - complete pipeline exactly as the Streamlit app runs it.

Feeds camera frames through streamlit-webrtc's own AsyncVideoProcessTrack
(the same wrapper webrtc_streamer() uses) around
live_webrtc.SideCameraProcessor (YOLO11 -> keypoints -> features ->
Random Forest -> spine overlay), and optionally FrontCameraProcessor
at the same time. Fails if the output image stops changing (freeze),
if the track dies, if the YOLO worker dies or if predictions stop.

  python tests/test_webrtc_pipeline.py --seconds 600                      # side camera 1
  python tests/test_webrtc_pipeline.py --both --seconds 600               # front 0 + side 1
  python tests/test_webrtc_pipeline.py --side-source synthetic --spine-stub --no-display

--spine-stub is ONLY for running without a person/real weights: it
replaces YOLO's keypoints with a plausible spine after real inference.
"""
import argparse
import asyncio
import fractions
import logging
import sys
import time

import _common  # noqa: F401
from _common import parse_source, open_stream

import av
import cv2
import numpy as np
from aiortc.mediastreams import MediaStreamTrack
from streamlit_webrtc.process import AsyncVideoProcessTrack

from prediction import live_webrtc

logging.basicConfig(level=logging.ERROR, format="%(name)s: %(message)s")


class StreamTrack(MediaStreamTrack):
    """aiortc video track fed from a CameraStream (like the browser)."""
    kind = "video"

    def __init__(self, stream, fps=30):
        super().__init__()
        self.stream, self.fps, self.n, self.last_id = stream, fps, 0, 0

    async def recv(self):
        while True:
            fid, frame, _ = self.stream.latest()
            if fid != self.last_id:
                break
            await asyncio.sleep(0.003)
        self.last_id = fid
        self.n += 1
        out = av.VideoFrame.from_ndarray(frame, format="bgr24")
        out.pts, out.time_base = self.n, fractions.Fraction(1, self.fps)
        return out


class SpineStub:
    def __init__(self, model):
        self.model = model

    def predict(self, **kw):
        import torch
        res = self.model.predict(**kw)
        pts = np.array([[300, 100], [310, 180], [315, 260], [312, 340]]) \
            + np.random.normal(0, 2, (4, 2))
        data = torch.tensor(np.c_[pts, [0.9, 0.85, 0.8, 0.9]][None],
                            dtype=torch.float32)
        res[0].keypoints = type("K", (), {"data": data})()
        return res


async def run_track(name, track, proc, seconds, display, report):
    t0 = time.monotonic()
    last_sig, frozen_since = None, None
    n, window_n, last_print = 0, 0, t0
    while time.monotonic() - t0 < seconds:
        try:
            out = await track.recv()
        except Exception as e:
            report["error"] = f"track died: {type(e).__name__}: {e}"
            return
        img = out.to_ndarray(format="bgr24")
        now = time.monotonic()
        sig = hash(img[::8, ::8].tobytes())
        if sig == last_sig:
            frozen_since = frozen_since or now
            if now - frozen_since > 3:
                report["error"] = f"output frozen at {frozen_since - t0:.1f}s"
                return
        else:
            frozen_since = None
        last_sig = sig
        n += 1
        window_n += 1
        if display:
            cv2.imshow(f"TEST {name}", img)
            cv2.waitKey(1)
        if now - last_print >= 10:
            st = proc.get_status() if hasattr(proc, "get_status") else {
                "prediction": getattr(proc, "prediction", None)}
            print(f"[{now - t0:7.1f}s] {name}: output {window_n / (now - last_print):5.1f} fps | {st}",
                  flush=True)
            report.setdefault("history", []).append(st)
            last_print, window_n = now, 0
    report["frames"] = n
    report["seconds"] = time.monotonic() - t0


async def main_async(args):
    jobs, reports, cleanup = [], {}, []

    side_stream = open_stream(parse_source(args.side_source), "side camera")
    cleanup.append(side_stream)
    side_proc = live_webrtc.SideCameraProcessor()
    if args.spine_stub:
        side_proc.yolo_model = SpineStub(side_proc.yolo_model)
    side_track = AsyncVideoProcessTrack(StreamTrack(side_stream), side_proc)
    reports["side"] = {}
    jobs.append(run_track("side", side_track, side_proc, args.seconds,
                          not args.no_display, reports["side"]))

    front_track = None
    if args.both:
        front_stream = open_stream(parse_source(args.front_source), "front camera")
        cleanup.append(front_stream)
        front_proc = live_webrtc.FrontCameraProcessor()
        front_track = AsyncVideoProcessTrack(StreamTrack(front_stream), front_proc)
        reports["front"] = {}
        jobs.append(run_track("front", front_track, front_proc, args.seconds,
                              not args.no_display, reports["front"]))

    try:
        await asyncio.gather(*jobs)
    finally:
        side_track.stop()
        if front_track is not None:
            front_track.stop()
        for s in cleanup:
            s.stop()
        cv2.destroyAllWindows()

    # get_status() exists only in the fixed processor; this also lets the
    # test run against backup_original/ to demonstrate the old freeze.
    status = side_proc.get_status() if hasattr(side_proc, "get_status") \
        else {"worker_alive": side_proc.worker.is_alive()}
    hist = reports["side"].get("history", [])
    ok = True
    print("\n================ RESULT ================")
    for name, rep in reports.items():
        if "error" in rep:
            ok = False
            print(f"{name}: FAIL - {rep['error']}")
        else:
            print(f"{name}: {rep['frames']} output frames in {rep['seconds']:.0f}s "
                  f"({rep['frames'] / rep['seconds']:.1f} fps), never frozen")
    print("side final status:", status)
    if not status["worker_alive"]:
        ok = False
        print("FAIL: side YOLO worker thread is not alive")
    if len(hist) >= 2 and hist[-1]["processed"] <= hist[-2]["processed"]:
        ok = False
        print("FAIL: YOLO stopped processing new frames")
    if args.spine_stub and len(hist) >= 2 and \
            hist[-1]["predictions"] <= hist[-2]["predictions"]:
        ok = False
        print("FAIL: Random Forest predictions stopped updating")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side-source", default="1")
    ap.add_argument("--front-source", default="0")
    ap.add_argument("--both", action="store_true")
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--spine-stub", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
